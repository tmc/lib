// SPDX-License-Identifier: Apache-2.0
//
// Third-party notices (BSD-3-Clause NVBit header interfaces; Apache-2.0 cuFuzz
// edge-hash algorithm) are recorded in NOTICE.

package nvbitcov

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

const (
	// EnvNVBitPath locates an external NVBit installation (either the release
	// root containing core/libnvbit.a or the core directory itself).
	EnvNVBitPath = "NVBIT_PATH"

	// EnvOutPath sets the output file path written by libnvbit_bb_cov.so.
	EnvOutPath = "NVBITCOV_OUT"

	// EnvNativeGate enables native GB10 NVBit tests when set to "1".
	EnvNativeGate = "NVBITCOV_NATIVE"

	// FormatVersion is the NVBITCOV wire-format version emitted by
	// tool/nvbit_bb_cov.cu and accepted by [Parse].
	FormatVersion = 1

	// MapSize matches x/isa/sass.CoverageMapSize (65,536 edge slots).
	MapSize = sass.CoverageMapSize
)

var (
	// ErrNVBitNotFound reports that NVBIT_PATH is unset or does not contain
	// libnvbit.a, nvbit.h, and nvbit_tool.h.
	ErrNVBitNotFound = errors.New("nvbit installation not found")

	// ErrNoCoverage reports a fail-closed liveness failure when an NVBit run
	// observed zero kernel launches or zero executed basic blocks.
	ErrNoCoverage = errors.New("no basic-block coverage recorded")
)

// NVBitInstallation describes a validated external NVBit installation located
// via NVBIT_PATH. Files are referenced in place and never copied into the repo.
type NVBitInstallation struct {
	Root           string
	CoreDir        string
	LibPath        string
	HeaderPath     string
	ToolHeaderPath string
}

// LocateNVBit locates libnvbit.a, nvbit.h, and nvbit_tool.h under override
// (if non-empty) or the NVBIT_PATH environment variable. It accepts either the
// NVBit release root (containing core/) or the core directory directly.
func LocateNVBit(override string) (NVBitInstallation, error) {
	raw := strings.TrimSpace(override)
	if raw == "" {
		raw = strings.TrimSpace(os.Getenv(EnvNVBitPath))
	}
	if raw == "" {
		return NVBitInstallation{}, fmt.Errorf("locate nvbit: %w (%s unset)", ErrNVBitNotFound, EnvNVBitPath)
	}
	abs, err := filepath.Abs(raw)
	if err != nil {
		return NVBitInstallation{}, fmt.Errorf("locate nvbit: resolve %q: %w", raw, err)
	}

	candidates := []struct {
		root string
		core string
	}{
		{root: abs, core: filepath.Join(abs, "core")},
		{root: filepath.Dir(abs), core: abs},
	}

	for _, c := range candidates {
		lib := filepath.Join(c.core, "libnvbit.a")
		hdr := filepath.Join(c.core, "nvbit.h")
		toolHdr := filepath.Join(c.core, "nvbit_tool.h")
		if isRegularFile(lib) && isRegularFile(hdr) && isRegularFile(toolHdr) {
			return NVBitInstallation{
				Root:           c.root,
				CoreDir:        c.core,
				LibPath:        lib,
				HeaderPath:     hdr,
				ToolHeaderPath: toolHdr,
			}, nil
		}
	}
	return NVBitInstallation{}, fmt.Errorf("locate nvbit in %q: %w (need libnvbit.a, nvbit.h, nvbit_tool.h)", abs, ErrNVBitNotFound)
}

func isRegularFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

// BlockID returns the deterministic positive int32 block identifier for
// (kernelName, bbIndex), matching the FNV-1a calculation in tool/nvbit_bb_cov.cu.
// Pass the returned ID to [sass.EdgeIndex] to compute aligned edge map indices.
func BlockID(kernelName string, bbIndex int) int32 {
	const (
		offset32 = 2166136261
		prime32  = 16777619
	)
	h := uint32(offset32)
	for i := 0; i < len(kernelName); i++ {
		h ^= uint32(kernelName[i])
		h *= prime32
	}
	h ^= uint32(bbIndex)
	h *= prime32
	id := int32(h & 0x7fffffff)
	if id == 0 {
		return 1
	}
	return id
}

// Bucket reduces a raw execution count to the 0..7 cuFuzz/AFL hit-count bucket
// used by [sass.EdgeCoverage.Bitmap].
func Bucket(n uint64) byte {
	switch {
	case n <= 2:
		return byte(n)
	case n < 512:
		return 3
	case n < 4096:
		return 4
	case n < 16384:
		return 5
	case n < 65536:
		return 6
	default:
		return 7
	}
}

// BasicBlock holds static metadata and dynamic warp-entry counts for one SASS
// basic block in a kernel's NVBit CFG.
type BasicBlock struct {
	Index      int    // 0-based position in NVBit CFG_t.bbs
	Offset     uint32 // SASS PC byte offset of the block's first instruction
	BlockID    int32  // deterministic ID aligned with sass.EdgeIndex
	InstrCount int    // static SASS instructions in the block
	Hits       uint64 // observed warp entries
}

// KernelCoverage records basic-block coverage for one instrumented kernel.
type KernelCoverage struct {
	ID         uint32
	Name       string
	Launches   uint64
	Degenerate bool // true when NVBit CFG_t.is_degenerate (indirect branches)
	Blocks     []BasicBlock
}

// TotalBlocks returns the number of basic blocks in the kernel's CFG.
func (k *KernelCoverage) TotalBlocks() int {
	if k == nil {
		return 0
	}
	return len(k.Blocks)
}

// CoveredBlocks returns the number of basic blocks with at least one hit.
func (k *KernelCoverage) CoveredBlocks() int {
	if k == nil {
		return 0
	}
	n := 0
	for _, bb := range k.Blocks {
		if bb.Hits > 0 {
			n++
		}
	}
	return n
}

// CoverageRatio returns CoveredBlocks / TotalBlocks, or 0 when TotalBlocks is 0.
func (k *KernelCoverage) CoverageRatio() float64 {
	total := k.TotalBlocks()
	if total == 0 {
		return 0
	}
	return float64(k.CoveredBlocks()) / float64(total)
}

// TotalHits returns the sum of warp entries across all basic blocks.
func (k *KernelCoverage) TotalHits() uint64 {
	if k == nil {
		return 0
	}
	var sum uint64
	for _, bb := range k.Blocks {
		sum += bb.Hits
	}
	return sum
}

// BlockBitmap returns one bucketed byte (0..7) per basic block in CFG order.
func (k *KernelCoverage) BlockBitmap() []byte {
	if k == nil {
		return nil
	}
	out := make([]byte, len(k.Blocks))
	for i, bb := range k.Blocks {
		out[i] = Bucket(bb.Hits)
	}
	return out
}

// CoverageMap holds per-kernel basic-block coverage and the 65,536-slot edge
// counter table aligned with [sass.EdgeIndex]. Its zero value is empty and
// ready to use.
type CoverageMap struct {
	Kernels []*KernelCoverage
	Edges   [MapSize]uint32
}

// Kernel returns the KernelCoverage matching name, or nil if absent.
func (m *CoverageMap) Kernel(name string) *KernelCoverage {
	if m == nil {
		return nil
	}
	for _, k := range m.Kernels {
		if k.Name == name {
			return k
		}
	}
	return nil
}

// TotalLaunches returns the sum of kernel launches across all kernels.
func (m *CoverageMap) TotalLaunches() uint64 {
	if m == nil {
		return 0
	}
	var sum uint64
	for _, k := range m.Kernels {
		sum += k.Launches
	}
	return sum
}

// TotalBlocks returns the total number of CFG basic blocks across all kernels.
func (m *CoverageMap) TotalBlocks() int {
	if m == nil {
		return 0
	}
	n := 0
	for _, k := range m.Kernels {
		n += k.TotalBlocks()
	}
	return n
}

// CoveredBlocks returns the number of basic blocks with Hits > 0 across all kernels.
func (m *CoverageMap) CoveredBlocks() int {
	if m == nil {
		return 0
	}
	n := 0
	for _, k := range m.Kernels {
		n += k.CoveredBlocks()
	}
	return n
}

// CoveredEdges returns the number of nonzero entries in Edges.
func (m *CoverageMap) CoveredEdges() int {
	if m == nil {
		return 0
	}
	n := 0
	for _, c := range m.Edges {
		if c > 0 {
			n++
		}
	}
	return n
}

// EdgeBitmap returns a MapSize (65,536) byte slice bucketed identically to
// [sass.EdgeCoverage.Bitmap].
func (m *CoverageMap) EdgeBitmap() []byte {
	out := make([]byte, MapSize)
	if m == nil {
		return out
	}
	for i, c := range m.Edges {
		if c > 0 {
			out[i] = Bucket(uint64(c))
		}
	}
	return out
}

// FoldCounters projects per-kernel basic-block hits and edge counts into a
// fixed-length slice of bucketed 8-bit counters suitable for kernelfuzz /
// extcoverage tables. When slots <= 0, FoldCounters returns nil.
func (m *CoverageMap) FoldCounters(slots int) []byte {
	if slots <= 0 {
		return nil
	}
	out := make([]byte, slots)
	if m == nil {
		return out
	}
	for _, k := range m.Kernels {
		for _, bb := range k.Blocks {
			if bb.Hits == 0 {
				continue
			}
			idx := int(uint32(bb.BlockID) % uint32(slots))
			if b := Bucket(bb.Hits); b > out[idx] {
				out[idx] = b
			}
		}
	}
	for i, c := range m.Edges {
		if c == 0 {
			continue
		}
		idx := i % slots
		if b := Bucket(uint64(c)); b > out[idx] {
			out[idx] = b
		}
	}
	return out
}

// CheckLiveness verifies fail-closed that at least one kernel launch and at
// least one basic-block entry were observed.
func (m *CoverageMap) CheckLiveness() error {
	if m == nil || len(m.Kernels) == 0 {
		return fmt.Errorf("nvbitcov liveness: %w (0 kernels observed)", ErrNoCoverage)
	}
	if m.TotalLaunches() == 0 {
		return fmt.Errorf("nvbitcov liveness: %w (0 launches observed)", ErrNoCoverage)
	}
	if m.CoveredBlocks() == 0 {
		return fmt.Errorf("nvbitcov liveness: %w (0 basic blocks executed across %d launches)", ErrNoCoverage, m.TotalLaunches())
	}
	return nil
}

// RecordEdge records a single transition into (kernelName, bbIndex) from prev
// using [sass.EdgeIndex] and returns the edge index and next location.
func (m *CoverageMap) RecordEdge(prev uint64, kernelName string, bbIndex int) (index int, next uint64) {
	index, next = sass.EdgeIndex(prev, BlockID(kernelName, bbIndex))
	if m != nil {
		m.Edges[index]++
	}
	return index, next
}

// Merge accumulates all kernel launches, basic-block hits, and edge counts
// from other into m. Kernels are matched by Name.
func (m *CoverageMap) Merge(other *CoverageMap) {
	if m == nil || other == nil {
		return
	}
	for _, ok := range other.Kernels {
		dst := m.Kernel(ok.Name)
		if dst == nil {
			cp := &KernelCoverage{
				ID:         uint32(len(m.Kernels)),
				Name:       ok.Name,
				Launches:   ok.Launches,
				Degenerate: ok.Degenerate,
				Blocks:     slices.Clone(ok.Blocks),
			}
			m.Kernels = append(m.Kernels, cp)
			continue
		}
		dst.Launches += ok.Launches
		dst.Degenerate = dst.Degenerate || ok.Degenerate
		if len(ok.Blocks) > len(dst.Blocks) {
			extra := make([]BasicBlock, len(ok.Blocks))
			copy(extra, dst.Blocks)
			dst.Blocks = extra
		}
		for i, ob := range ok.Blocks {
			if dst.Blocks[i].BlockID == 0 {
				dst.Blocks[i] = ob
			} else {
				dst.Blocks[i].Hits += ob.Hits
			}
		}
	}
	for i, c := range other.Edges {
		if c == 0 {
			continue
		}
		if sum := uint64(m.Edges[i]) + uint64(c); sum > uint64(^uint32(0)) {
			m.Edges[i] = ^uint32(0)
		} else {
			m.Edges[i] = uint32(sum)
		}
	}
}

// DiffBlocks returns the number of basic blocks covered (Hits > 0) in m that
// are not covered in other.
func (m *CoverageMap) DiffBlocks(other *CoverageMap) int {
	if m == nil {
		return 0
	}
	novel := 0
	for _, k := range m.Kernels {
		var ok *KernelCoverage
		if other != nil {
			ok = other.Kernel(k.Name)
		}
		for i, bb := range k.Blocks {
			if bb.Hits == 0 {
				continue
			}
			if ok == nil || i >= len(ok.Blocks) || ok.Blocks[i].Hits == 0 {
				novel++
			}
		}
	}
	return novel
}

// WriteTo encodes m in the canonical NVBITCOV 1 line-oriented format.
func (m *CoverageMap) WriteTo(w io.Writer) (int64, error) {
	var total int64
	writeLine := func(format string, args ...any) error {
		n, err := fmt.Fprintf(w, format, args...)
		total += int64(n)
		return err
	}
	if err := writeLine("NVBITCOV %d\n", FormatVersion); err != nil {
		return total, fmt.Errorf("write nvbitcov header: %w", err)
	}
	if m != nil {
		for idx, k := range m.Kernels {
			deg := 0
			if k.Degenerate {
				deg = 1
			}
			cleanName := strings.NewReplacer("\r", " ", "\n", " ").Replace(k.Name)
			if err := writeLine("KERNEL %d %d %d %d %s\n", idx, k.Launches, deg, len(k.Blocks), cleanName); err != nil {
				return total, fmt.Errorf("write nvbitcov kernel %q: %w", k.Name, err)
			}
			for _, bb := range k.Blocks {
				if err := writeLine("BB %d %d 0x%x %d %d %d\n", idx, bb.Index, bb.Offset, bb.BlockID, bb.InstrCount, bb.Hits); err != nil {
					return total, fmt.Errorf("write nvbitcov bb %d.%d: %w", idx, bb.Index, err)
				}
			}
		}
		for i, c := range m.Edges {
			if c > 0 {
				if err := writeLine("EDGE %d %d\n", i, c); err != nil {
					return total, fmt.Errorf("write nvbitcov edge %d: %w", i, err)
				}
			}
		}
	}
	if err := writeLine("END\n"); err != nil {
		return total, fmt.Errorf("write nvbitcov trailer: %w", err)
	}
	return total, nil
}

// Parse reads a CoverageMap encoded in NVBITCOV 1 format from r.
// Parse fails closed on unsupported versions, malformed records, out-of-range
// indices, or a missing END trailer.
func Parse(r io.Reader) (*CoverageMap, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	m := &CoverageMap{}
	byID := make(map[uint32]*KernelCoverage)
	sawHeader := false
	sawEnd := false
	lineNo := 0

	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if !sawHeader {
			fields := strings.Fields(line)
			if len(fields) != 2 || fields[0] != "NVBITCOV" {
				return nil, fmt.Errorf("parse nvbitcov line %d: want NVBITCOV header, got %q", lineNo, line)
			}
			ver, err := strconv.Atoi(fields[1])
			if err != nil || ver != FormatVersion {
				return nil, fmt.Errorf("parse nvbitcov line %d: unsupported format version %q", lineNo, fields[1])
			}
			sawHeader = true
			continue
		}
		if line == "END" {
			sawEnd = true
			break
		}

		tag, rest, _ := strings.Cut(line, " ")
		switch tag {
		case "KERNEL":
			// KERNEL <id> <launches> <degenerate> <bb_count> <name...>
			parts := strings.SplitN(strings.TrimSpace(rest), " ", 5)
			if len(parts) < 5 {
				return nil, fmt.Errorf("parse nvbitcov line %d: malformed KERNEL record %q", lineNo, line)
			}
			kid, err := strconv.ParseUint(parts[0], 10, 32)
			if err != nil {
				return nil, fmt.Errorf("parse nvbitcov line %d: kernel id: %w", lineNo, err)
			}
			if _, dup := byID[uint32(kid)]; dup {
				return nil, fmt.Errorf("parse nvbitcov line %d: duplicate kernel id %d", lineNo, kid)
			}
			launches, err := strconv.ParseUint(parts[1], 10, 64)
			if err != nil {
				return nil, fmt.Errorf("parse nvbitcov line %d: launches: %w", lineNo, err)
			}
			deg, err := strconv.Atoi(parts[2])
			if err != nil || (deg != 0 && deg != 1) {
				return nil, fmt.Errorf("parse nvbitcov line %d: invalid degenerate flag %q", lineNo, parts[2])
			}
			bbCount, err := strconv.Atoi(parts[3])
			if err != nil || bbCount < 0 {
				return nil, fmt.Errorf("parse nvbitcov line %d: invalid bb count %q", lineNo, parts[3])
			}
			name := strings.TrimSpace(parts[4])
			if name == "" {
				return nil, fmt.Errorf("parse nvbitcov line %d: empty kernel name", lineNo)
			}
			kc := &KernelCoverage{
				ID:         uint32(kid),
				Name:       name,
				Launches:   launches,
				Degenerate: deg == 1,
				Blocks:     make([]BasicBlock, bbCount),
			}
			byID[uint32(kid)] = kc
			m.Kernels = append(m.Kernels, kc)

		case "BB":
			// BB <kernel_id> <bb_idx> <offset_hex> <block_id> <instrs> <hits>
			fields := strings.Fields(rest)
			if len(fields) != 6 {
				return nil, fmt.Errorf("parse nvbitcov line %d: malformed BB record %q", lineNo, line)
			}
			kid, err := strconv.ParseUint(fields[0], 10, 32)
			if err != nil {
				return nil, fmt.Errorf("parse nvbitcov line %d: bb kernel id: %w", lineNo, err)
			}
			kc := byID[uint32(kid)]
			if kc == nil {
				return nil, fmt.Errorf("parse nvbitcov line %d: unknown kernel id %d", lineNo, kid)
			}
			bbIdx, err := strconv.Atoi(fields[1])
			if err != nil || bbIdx < 0 || bbIdx >= len(kc.Blocks) {
				return nil, fmt.Errorf("parse nvbitcov line %d: bb index %q out of range [0,%d)", lineNo, fields[1], len(kc.Blocks))
			}
			off, err := strconv.ParseUint(fields[2], 0, 32)
			if err != nil {
				return nil, fmt.Errorf("parse nvbitcov line %d: bb offset: %w", lineNo, err)
			}
			bid, err := strconv.ParseInt(fields[3], 10, 32)
			if err != nil {
				return nil, fmt.Errorf("parse nvbitcov line %d: block id: %w", lineNo, err)
			}
			instrs, err := strconv.Atoi(fields[4])
			if err != nil || instrs < 0 {
				return nil, fmt.Errorf("parse nvbitcov line %d: instr count: %w", lineNo, err)
			}
			hits, err := strconv.ParseUint(fields[5], 10, 64)
			if err != nil {
				return nil, fmt.Errorf("parse nvbitcov line %d: hits: %w", lineNo, err)
			}
			kc.Blocks[bbIdx] = BasicBlock{
				Index:      bbIdx,
				Offset:     uint32(off),
				BlockID:    int32(bid),
				InstrCount: instrs,
				Hits:       hits,
			}

		case "EDGE":
			// EDGE <index> <hits>
			fields := strings.Fields(rest)
			if len(fields) != 2 {
				return nil, fmt.Errorf("parse nvbitcov line %d: malformed EDGE record %q", lineNo, line)
			}
			idx, err := strconv.Atoi(fields[0])
			if err != nil || idx < 0 || idx >= MapSize {
				return nil, fmt.Errorf("parse nvbitcov line %d: edge index %q out of range [0,%d)", lineNo, fields[0], MapSize)
			}
			hits, err := strconv.ParseUint(fields[1], 10, 32)
			if err != nil {
				return nil, fmt.Errorf("parse nvbitcov line %d: edge hits: %w", lineNo, err)
			}
			m.Edges[idx] = uint32(hits)

		default:
			return nil, fmt.Errorf("parse nvbitcov line %d: unknown record tag %q", lineNo, tag)
		}
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("parse nvbitcov: scan: %w", err)
	}
	if !sawHeader {
		return nil, fmt.Errorf("parse nvbitcov: empty input (missing NVBITCOV header)")
	}
	if !sawEnd {
		return nil, fmt.Errorf("parse nvbitcov: truncated input (missing END trailer)")
	}
	return m, nil
}

// ParseFile reads and parses an NVBITCOV report file at path.
func ParseFile(path string) (*CoverageMap, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open nvbitcov report: %w", err)
	}
	defer f.Close()
	return Parse(f)
}

// BuildConfig configures compilation of libnvbit_bb_cov.so via build.sh.
type BuildConfig struct {
	NVBitPath string // optional override; falls back to NVBIT_PATH
	OutDir    string // required directory outside the repo for build outputs
	Arch      string // nvcc -arch target (default sm_121a)
	NVCC      string // optional nvcc binary path
	CXX       string // optional host C++ compiler path
}

// PackageDir returns the absolute source directory of package nvbitcov.
func PackageDir() (string, error) {
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		return "", fmt.Errorf("locate nvbitcov package dir: runtime.Caller unavailable")
	}
	return filepath.Dir(file), nil
}

// BuildTool builds libnvbit_bb_cov.so into cfg.OutDir using build.sh and an
// external NVBit installation located via cfg.NVBitPath or NVBIT_PATH.
// When NVBIT_PATH is absent or incomplete, BuildTool returns an error wrapping
// [ErrNVBitNotFound] without invoking nvcc.
func BuildTool(ctx context.Context, cfg BuildConfig) (string, error) {
	if strings.TrimSpace(cfg.OutDir) == "" {
		return "", fmt.Errorf("build nvbitcov tool: empty OutDir")
	}
	inst, err := LocateNVBit(cfg.NVBitPath)
	if err != nil {
		return "", err
	}
	pkgDir, err := PackageDir()
	if err != nil {
		return "", err
	}
	script := filepath.Join(pkgDir, "build.sh")
	args := []string{
		script,
		"--strict",
		"--nvbit-path", inst.CoreDir,
		"--out-dir", cfg.OutDir,
	}
	if cfg.Arch != "" {
		args = append(args, "--arch", cfg.Arch)
	}
	if cfg.NVCC != "" {
		args = append(args, "--nvcc", cfg.NVCC)
	}
	if cfg.CXX != "" {
		args = append(args, "--cxx", cfg.CXX)
	}
	cmd := exec.CommandContext(ctx, "bash", args...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("build nvbitcov tool: %w\n%s", err, strings.TrimSpace(string(out)))
	}
	soPath := filepath.Join(cfg.OutDir, "libnvbit_bb_cov.so")
	if !isRegularFile(soPath) {
		return "", fmt.Errorf("build nvbitcov tool: expected output %q not found", soPath)
	}
	return soPath, nil
}

// HarnessEnv returns a copy of base environment variables configured to load
// toolSO into a C++ c-archive harness and write coverage output to outPath.
// When useCUDAInjection is true, CUDA_INJECTION64_PATH is set; otherwise
// LD_PRELOAD is set.
func HarnessEnv(base []string, toolSO, outPath string, useCUDAInjection bool) []string {
	env := make([]string, 0, len(base)+4)
	for _, kv := range base {
		if strings.HasPrefix(kv, "LD_PRELOAD=") ||
			strings.HasPrefix(kv, "CUDA_INJECTION64_PATH=") ||
			strings.HasPrefix(kv, EnvOutPath+"=") ||
			strings.HasPrefix(kv, "NOBANNER=") {
			continue
		}
		env = append(env, kv)
	}
	if useCUDAInjection {
		env = append(env, "CUDA_INJECTION64_PATH="+toolSO)
	} else {
		env = append(env, "LD_PRELOAD="+toolSO)
	}
	env = append(env, EnvOutPath+"="+outPath, "NOBANNER=1")
	return env
}

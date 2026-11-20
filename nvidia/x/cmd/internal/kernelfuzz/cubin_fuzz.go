package kernelfuzz

import (
	"bytes"
	"context"
	"crypto/sha256"
	stdelf "debug/elf"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/fuzztape"
	hostelf "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

// CubinInfo records pure-Go ELF inspection metadata for an external CUDA cubin.
// External third-party cubins remain outside the repository; only digests and
// structured reports are recorded.
type CubinInfo struct {
	Path    string           // file path inspected by [InspectCubin] (empty for [InspectCubinBytes])
	Size    int              // raw cubin length in bytes
	SHA256  string           // lowercase hex SHA-256 digest of the raw cubin bytes
	Arch    int              // SM architecture number (for example 90 or 121)
	Machine stdelf.Machine   // ELF e_machine (EM_CUDA)
	Class   stdelf.Class     // ELF class (ELFCLASS64 or ELFCLASS32)
	ABIVer  uint8            // ELF EI_ABIVERSION (7 for CUDA 12 legacy, 8+ for CUDA 13)
	Symbols []string         // sorted, unique defined STT_FUNC symbol names
	Kernels []hostelf.Kernel // decoded .nv.info kernel metadata, when present
}

// Kernel returns the decoded [hostelf.Kernel] metadata for name, if present.
func (info *CubinInfo) Kernel(name string) (hostelf.Kernel, bool) {
	if info == nil {
		return hostelf.Kernel{}, false
	}
	for _, k := range info.Kernels {
		if k.Name == name {
			return k, true
		}
	}
	return hostelf.Kernel{}, false
}

// InspectCubinBytes parses raw CUDA cubin ELF bytes in pure Go via
// [hostelf.Arch], [hostelf.OpenCubin], and [hostelf.Kernels], returning the
// SHA-256 digest, SM architecture, ELF metadata, defined STT_FUNC symbols, and
// any decoded .nv.info kernel descriptors.
func InspectCubinBytes(image []byte) (*CubinInfo, error) {
	if len(image) == 0 {
		return nil, fmt.Errorf("inspect cubin: empty image")
	}
	if hostelf.IsFatbin(image) {
		return nil, fmt.Errorf("inspect cubin: expected raw cubin ELF, got fatbin container")
	}

	r := bytes.NewReader(image)
	arch, err := hostelf.Arch(r)
	if err != nil {
		return nil, fmt.Errorf("inspect cubin arch: %w", err)
	}
	f, err := hostelf.OpenCubin(r)
	if err != nil {
		return nil, fmt.Errorf("inspect cubin elf: %w", err)
	}
	defer f.Close()

	syms, err := f.Symbols()
	if err != nil && !errors.Is(err, stdelf.ErrNoSymbols) {
		return nil, fmt.Errorf("inspect cubin symbols: %w", err)
	}
	var names []string
	for _, s := range syms {
		if s.Name == "" || stdelf.ST_TYPE(s.Info) != stdelf.STT_FUNC || s.Section == stdelf.SHN_UNDEF {
			continue
		}
		names = append(names, s.Name)
	}
	slices.Sort(names)
	names = slices.Compact(names)

	kernels, err := hostelf.Kernels(f)
	if err != nil {
		return nil, fmt.Errorf("inspect cubin nvinfo: %w", err)
	}

	sum := sha256.Sum256(image)
	return &CubinInfo{
		Size:    len(image),
		SHA256:  hex.EncodeToString(sum[:]),
		Arch:    arch,
		Machine: f.Machine,
		Class:   f.Class,
		ABIVer:  f.ABIVersion,
		Symbols: names,
		Kernels: kernels,
	}, nil
}

// InspectCubin reads path from disk and parses it with [InspectCubinBytes].
func InspectCubin(path string) (*CubinInfo, error) {
	if path == "" {
		return nil, fmt.Errorf("inspect cubin: empty path")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("inspect cubin %q: %w", path, err)
	}
	info, err := InspectCubinBytes(data)
	if err != nil {
		return nil, fmt.Errorf("inspect cubin %q: %w", path, err)
	}
	info.Path = path
	return info, nil
}

// CheckExternalCubinPath resolves path and verifies it lies outside repoRoot so
// third-party cubin binaries are never stored inside or loaded from the
// repository tree. If repoRoot is empty, it walks upward from the working
// directory to locate the enclosing .git root and fails closed if none is found.
func CheckExternalCubinPath(path, repoRoot string) (string, error) {
	return checkExternalCubinPathFrom(path, repoRoot, os.Getwd)
}

func checkExternalCubinPathFrom(path, repoRoot string, getwd func() (string, error)) (string, error) {
	if strings.TrimSpace(path) == "" {
		return "", fmt.Errorf("check external cubin path: empty path")
	}
	absPath, err := filepath.Abs(path)
	if err != nil {
		return "", fmt.Errorf("check external cubin path: resolve %q: %w", path, err)
	}
	root := strings.TrimSpace(repoRoot)
	if root == "" {
		root = findGitRootFrom(getwd)
	}
	if root == "" {
		return "", fmt.Errorf("check external cubin path: cannot determine repository root (pass explicit repoRoot)")
	}
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return "", fmt.Errorf("check external cubin path: resolve repo root %q: %w", root, err)
	}
	if pathWithinDir(absPath, absRoot) {
		return "", fmt.Errorf("check external cubin path: %q lies inside repository root %q", path, absRoot)
	}
	evalPath := resolvePathWithParentSymlinks(absPath)
	evalRoot := resolvePathWithParentSymlinks(absRoot)
	if pathWithinDir(evalPath, evalRoot) {
		return "", fmt.Errorf("check external cubin path: %q resolves inside repository root %q", path, evalRoot)
	}
	return absPath, nil
}

func pathWithinDir(target, dir string) bool {
	rel, err := filepath.Rel(dir, target)
	if err != nil {
		return false
	}
	if rel == "." {
		return true
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

func resolvePathWithParentSymlinks(p string) string {
	if resolved, err := filepath.EvalSymlinks(p); err == nil {
		return resolved
	}
	dir := filepath.Dir(p)
	if dir == p {
		return p
	}
	if resolvedDir, err := filepath.EvalSymlinks(dir); err == nil {
		return filepath.Join(resolvedDir, filepath.Base(p))
	}
	return p
}

func findGitRootFrom(getwd func() (string, error)) string {
	dir, err := getwd()
	if err != nil || dir == "" {
		return ""
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, ".git")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}

// CubinParamKind describes how a kernel parameter slot is populated from a
// [fuzztape.Tape] when fuzzing an external cubin.
type CubinParamKind uint8

const (
	ParamDevicePtr   CubinParamKind = iota // 8-byte device buffer pointer (registered with sanpatch)
	ParamElemCount                         // 4-byte int32 element count (rows * cols)
	ParamElemCount64                       // 8-byte int64 element count (rows * cols)
	ParamRows                              // 4-byte int32 row count
	ParamCols                              // 4-byte int32 column count
	ParamScalarF32                         // 4-byte float32 scalar decoded from tape
	ParamScalarI32                         // 4-byte int32 positive scalar decoded from tape
	ParamScalarU64                         // 8-byte uint64 positive scalar decoded from tape
	ParamZeroBytes                         // zero-initialized parameter of Size bytes
)

// String returns the canonical token name of k matching [ParseCubinParamSpecs].
func (k CubinParamKind) String() string {
	switch k {
	case ParamDevicePtr:
		return "ptr"
	case ParamElemCount:
		return "n"
	case ParamElemCount64:
		return "n64"
	case ParamRows:
		return "rows"
	case ParamCols:
		return "cols"
	case ParamScalarF32:
		return "f32"
	case ParamScalarI32:
		return "i32"
	case ParamScalarU64:
		return "u64"
	case ParamZeroBytes:
		return "zero"
	default:
		return fmt.Sprintf("param(%d)", uint8(k))
	}
}

// CubinParamSpec specifies one kernel parameter slot for external cubin fuzzing.
type CubinParamSpec struct {
	Kind CubinParamKind
	Size int // byte size; 0 selects the default for Kind
}

// ParseCubinParamSpecs parses a comma-separated parameter layout such as
// "ptr,ptr,n,f32" or "ptr,ptr,rows,cols,zero:16".
func ParseCubinParamSpecs(spec string) ([]CubinParamSpec, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return nil, fmt.Errorf("parse cubin param specs: empty spec")
	}
	parts := strings.Split(spec, ",")
	out := make([]CubinParamSpec, 0, len(parts))
	for i, raw := range parts {
		tok := strings.TrimSpace(raw)
		if tok == "" {
			return nil, fmt.Errorf("parse cubin param specs: empty token at index %d", i)
		}
		if rest, ok := strings.CutPrefix(tok, "zero:"); ok {
			sz, err := strconv.Atoi(rest)
			if err != nil || sz <= 0 || sz > 4096 {
				return nil, fmt.Errorf("parse cubin param specs: invalid zero size %q", tok)
			}
			out = append(out, CubinParamSpec{Kind: ParamZeroBytes, Size: sz})
			continue
		}
		switch tok {
		case "ptr":
			out = append(out, CubinParamSpec{Kind: ParamDevicePtr, Size: 8})
		case "n":
			out = append(out, CubinParamSpec{Kind: ParamElemCount, Size: 4})
		case "n64":
			out = append(out, CubinParamSpec{Kind: ParamElemCount64, Size: 8})
		case "rows":
			out = append(out, CubinParamSpec{Kind: ParamRows, Size: 4})
		case "cols":
			out = append(out, CubinParamSpec{Kind: ParamCols, Size: 4})
		case "f32":
			out = append(out, CubinParamSpec{Kind: ParamScalarF32, Size: 4})
		case "i32":
			out = append(out, CubinParamSpec{Kind: ParamScalarI32, Size: 4})
		case "u64":
			out = append(out, CubinParamSpec{Kind: ParamScalarU64, Size: 8})
		default:
			return nil, fmt.Errorf("parse cubin param specs: unknown token %q at index %d", tok, i)
		}
	}
	return out, nil
}

// InferCubinParamSpecs derives a safe default parameter layout from decoded
// .nv.info EIATTR_KPARAM_INFO entries: 8-byte slots map to device pointers,
// a single 4-byte slot maps to element count n, two or more 4-byte slots map
// first to (rows, cols) and then bounded positive integers, and any other size
// maps to zero-initialized bytes.
func InferCubinParamSpecs(k hostelf.Kernel) []CubinParamSpec {
	if len(k.Params) == 0 {
		return nil
	}
	fourByteCount := 0
	for _, p := range k.Params {
		if p.Size == 4 {
			fourByteCount++
		}
	}
	specs := make([]CubinParamSpec, 0, len(k.Params))
	fourIdx := 0
	for _, p := range k.Params {
		switch p.Size {
		case 8:
			specs = append(specs, CubinParamSpec{Kind: ParamDevicePtr, Size: 8})
		case 4:
			var kind CubinParamKind
			switch {
			case fourByteCount == 1:
				kind = ParamElemCount
			case fourIdx == 0:
				kind = ParamRows
			case fourIdx == 1:
				kind = ParamCols
			default:
				kind = ParamScalarI32
			}
			fourIdx++
			specs = append(specs, CubinParamSpec{Kind: kind, Size: 4})
		default:
			sz := p.Size
			if sz <= 0 {
				sz = 4
			}
			specs = append(specs, CubinParamSpec{Kind: ParamZeroBytes, Size: sz})
		}
	}
	return specs
}

// CubinFuzzConfig configures external-cubin fuzz input generation and execution.
type CubinFuzzConfig struct {
	CubinPath          string           // path to external .cubin (must lie outside repo)
	RepoRoot           string           // optional repository root override for boundary validation
	Symbol             string           // kernel symbol name; empty selects the first kernel or symbol
	DType              DType            // tensor element dtype (zero defaults to DTypeF32)
	AllowNaNInf        bool             // allow NaN/±Inf in ValuesSpecial and ValuesMixed profiles
	MaxRows            int              // maximum DecodeShape rows (<= 0 defaults to 4)
	MaxCols            int              // maximum DecodeShape cols (<= 0 defaults to 64)
	Tile               int              // DecodeShape tile width for ragged-shape bias (<= 0 defaults to 16)
	Block              [3]uint32        // optional CTA shape override (zero uses ReqNTID or [32, 1, 1])
	Grid               [3]uint32        // optional grid shape override (zero computes 1D grid from n and Block)
	MaxGridX           uint32           // safety cap on 1D grid X blocks (0 defaults to 64)
	DynamicSharedBytes uint32           // dynamic shared memory bytes per CTA
	ParamSpecs         []CubinParamSpec // explicit parameter layout; empty infers from .nv.info
}

func (cfg CubinFuzzConfig) withDefaults() CubinFuzzConfig {
	if cfg.MaxRows <= 0 {
		cfg.MaxRows = 4
	}
	if cfg.MaxCols <= 0 {
		cfg.MaxCols = 64
	}
	if cfg.Tile <= 0 {
		cfg.Tile = 16
	}
	if cfg.MaxGridX == 0 {
		cfg.MaxGridX = 64
	}
	return cfg
}

// CubinArg holds one decoded kernel argument for an external cubin launch.
type CubinArg struct {
	Kind  CubinParamKind
	Bytes []byte    // populated for ParamDevicePtr and ParamZeroBytes
	FP64  []float64 // exact FP64 values matching Bytes for ParamDevicePtr
	I32   int32
	I64   int64
	U64   uint64
	F32   float32
}

// CubinInput is one deterministic tape-decoded launch configuration and argument
// vector for an external cubin.
type CubinInput struct {
	SeedIndex int
	Seed      []byte
	Shape     Shape
	DType     DType
	Profile   ValueProfile
	Grid      [3]uint32
	Block     [3]uint32
	Args      []CubinArg
}

// CubinLaunchStats records sanitizer instrumentation counts from one launch.
type CubinLaunchStats struct {
	Accesses       uint64
	Violations     uint64
	FirstViolation sanpatch.Violation
	HasViolation   bool
}

// CubinExecFunc executes one decoded [CubinInput] against the inspected cubin
// and returns its sanitizer launch statistics.
type CubinExecFunc func(ctx context.Context, info *CubinInfo, symbol string, in CubinInput) (CubinLaunchStats, error)

// CubinFuzzResult summarizes a [FuzzCubinInputs] run over deterministic seeds.
type CubinFuzzResult struct {
	Info            *CubinInfo
	Symbol          string
	ParamSpecs      []CubinParamSpec
	ExecCount       int
	RaggedCount     int
	TotalAccesses   uint64
	TotalViolations uint64
	FirstFailSeed   int // -1 when zero violations occurred
	FirstViolation  sanpatch.Violation
	HasViolation    bool
}

// SelectCubinSymbol resolves the kernel entry symbol and parameter layout for
// info under cfg.
func SelectCubinSymbol(info *CubinInfo, cfg CubinFuzzConfig) (string, []CubinParamSpec, error) {
	if info == nil {
		return "", nil, fmt.Errorf("select cubin symbol: nil cubin info")
	}
	sym := cfg.Symbol
	if sym == "" {
		switch {
		case len(info.Kernels) > 0:
			sym = info.Kernels[0].Name
		case len(info.Symbols) > 0:
			sym = info.Symbols[0]
		default:
			return "", nil, fmt.Errorf("select cubin symbol: cubin %s has no defined STT_FUNC symbols", info.SHA256)
		}
	} else if !slices.Contains(info.Symbols, sym) {
		if _, ok := info.Kernel(sym); !ok {
			return "", nil, fmt.Errorf("select cubin symbol: symbol %q not found in cubin %s (have %v)", sym, info.SHA256, info.Symbols)
		}
	}

	specs := slices.Clone(cfg.ParamSpecs)
	if len(specs) == 0 {
		if k, ok := info.Kernel(sym); ok && len(k.Params) > 0 {
			specs = InferCubinParamSpecs(k)
		}
	}
	if len(specs) == 0 {
		return "", nil, fmt.Errorf("select cubin symbol: kernel %q has no .nv.info parameter metadata and no ParamSpecs were provided", sym)
	}

	ptrCount := 0
	for _, s := range specs {
		if s.Kind == ParamDevicePtr {
			ptrCount++
		}
	}
	if ptrCount > sanpatch.MaxRanges {
		return "", nil, fmt.Errorf("select cubin symbol: kernel %q has %d pointer params, exceeding sanpatch.MaxRanges (%d)", sym, ptrCount, sanpatch.MaxRanges)
	}
	return sym, specs, nil
}

// BuildCubinInput deterministically decodes seed into a ragged, dtype-aware
// [CubinInput] matching info, symbol, specs, and cfg.
func BuildCubinInput(info *CubinInfo, symbol string, specs []CubinParamSpec, cfg CubinFuzzConfig, seedIdx int, seed []byte) (CubinInput, error) {
	if info == nil {
		return CubinInput{}, fmt.Errorf("build cubin input: nil cubin info")
	}
	cfg = cfg.withDefaults()
	t := fuzztape.New(seed)
	sh := DecodeShape(t, cfg.MaxRows, cfg.MaxCols, cfg.Tile)
	n := sh.Rows * sh.Cols

	block := resolveCubinBlock(info, symbol, cfg.Block)
	var grid [3]uint32
	if cfg.Grid[0] > 0 {
		grid = [3]uint32{cfg.Grid[0], max1u32(cfg.Grid[1]), max1u32(cfg.Grid[2])}
	} else {
		threads := uint64(block[0]) * uint64(block[1]) * uint64(block[2])
		gridX := uint32((uint64(n) + threads - 1) / threads)
		if gridX == 0 {
			gridX = 1
		}
		if gridX > cfg.MaxGridX {
			gridX = cfg.MaxGridX
		}
		grid = [3]uint32{gridX, 1, 1}
	}

	args := make([]CubinArg, 0, len(specs))
	var firstProf ValueProfile
	profSet := false
	for _, spec := range specs {
		switch spec.Kind {
		case ParamDevicePtr:
			raw, f64, prof := DecodeTensor(t, cfg.DType, n, sh.Cols, cfg.AllowNaNInf)
			if !profSet {
				firstProf = prof
				profSet = true
			}
			args = append(args, CubinArg{
				Kind:  ParamDevicePtr,
				Bytes: raw,
				FP64:  f64,
			})
		case ParamElemCount:
			args = append(args, CubinArg{Kind: ParamElemCount, I32: int32(n)})
		case ParamElemCount64:
			args = append(args, CubinArg{Kind: ParamElemCount64, I64: int64(n)})
		case ParamRows:
			args = append(args, CubinArg{Kind: ParamRows, I32: int32(sh.Rows)})
		case ParamCols:
			args = append(args, CubinArg{Kind: ParamCols, I32: int32(sh.Cols)})
		case ParamScalarF32:
			args = append(args, CubinArg{Kind: ParamScalarF32, F32: decodeFiniteScaleF32(t)})
		case ParamScalarI32:
			args = append(args, CubinArg{Kind: ParamScalarI32, I32: int32(1 + t.IntN(max(1, n)))})
		case ParamScalarU64:
			args = append(args, CubinArg{Kind: ParamScalarU64, U64: uint64(1 + t.IntN(max(1, n)))})
		case ParamZeroBytes:
			sz := spec.Size
			if sz <= 0 {
				sz = 8
			}
			args = append(args, CubinArg{Kind: ParamZeroBytes, Bytes: make([]byte, sz)})
		default:
			return CubinInput{}, fmt.Errorf("build cubin input: unsupported parameter kind %v", spec.Kind)
		}
	}

	return CubinInput{
		SeedIndex: seedIdx,
		Seed:      slices.Clone(seed),
		Shape:     sh,
		DType:     cfg.DType,
		Profile:   firstProf,
		Grid:      grid,
		Block:     block,
		Args:      args,
	}, nil
}

func resolveCubinBlock(info *CubinInfo, symbol string, override [3]uint32) [3]uint32 {
	if override[0] > 0 {
		return [3]uint32{override[0], max1u32(override[1]), max1u32(override[2])}
	}
	if k, ok := info.Kernel(symbol); ok {
		if k.ReqNTID[0] > 0 {
			return [3]uint32{uint32(k.ReqNTID[0]), max1u32(uint32(max(0, k.ReqNTID[1]))), max1u32(uint32(max(0, k.ReqNTID[2])))}
		}
		if k.MaxNTID[0] > 0 && k.MaxNTID[0] < 32 {
			return [3]uint32{uint32(k.MaxNTID[0]), 1, 1}
		}
	}
	return [3]uint32{32, 1, 1}
}

func max1u32(v uint32) uint32 {
	if v == 0 {
		return 1
	}
	return v
}

func decodeFiniteScaleF32(t *fuzztape.Tape) float32 {
	// Deterministic non-zero scale in [-4, 4] avoiding NaN/Inf.
	v := float32(t.IntN(65)-32) * 0.125
	if v == 0 || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
		return 1.25
	}
	return v
}

// DefaultCubinSeeds returns count deterministic fuzztape seeds that sweep
// [DecodeShape] ragged modes and [DecodeTensor] value profiles.
func DefaultCubinSeeds(count int) [][]byte {
	if count <= 0 {
		return nil
	}
	return makeSeedTapes(count)
}

// FuzzCubinInputs validates that cfg.CubinPath lies outside the repository,
// inspects the cubin ELF with [InspectCubin], resolves the target symbol and
// parameter layout, decodes each seed into a ragged dtype-aware [CubinInput],
// and runs exec across all seeds.
func FuzzCubinInputs(ctx context.Context, cfg CubinFuzzConfig, seeds [][]byte, exec CubinExecFunc) (*CubinFuzzResult, error) {
	if len(seeds) == 0 {
		return nil, fmt.Errorf("fuzz cubin inputs: at least one seed is required")
	}
	extPath, err := CheckExternalCubinPath(cfg.CubinPath, cfg.RepoRoot)
	if err != nil {
		return nil, fmt.Errorf("fuzz cubin inputs: %w", err)
	}
	info, err := InspectCubin(extPath)
	if err != nil {
		return nil, fmt.Errorf("fuzz cubin inputs: %w", err)
	}
	symbol, specs, err := SelectCubinSymbol(info, cfg)
	if err != nil {
		return nil, fmt.Errorf("fuzz cubin inputs: %w", err)
	}

	res := &CubinFuzzResult{
		Info:          info,
		Symbol:        symbol,
		ParamSpecs:    specs,
		FirstFailSeed: -1,
	}
	for i, seed := range seeds {
		if err := ctx.Err(); err != nil {
			return res, fmt.Errorf("fuzz cubin inputs: seed %d: %w", i, err)
		}
		in, err := BuildCubinInput(info, symbol, specs, cfg, i, seed)
		if err != nil {
			return res, fmt.Errorf("fuzz cubin inputs: seed %d: %w", i, err)
		}
		if in.Shape.Cols%in.Shape.Tile != 0 {
			res.RaggedCount++
		}
		if exec != nil {
			st, err := exec(ctx, info, symbol, in)
			if err != nil {
				return res, fmt.Errorf("fuzz cubin inputs: seed %d (%s): %w", i, symbol, err)
			}
			res.TotalAccesses += st.Accesses
			res.TotalViolations += st.Violations
			if st.Violations > 0 && res.FirstFailSeed < 0 {
				res.FirstFailSeed = i
				res.FirstViolation = st.FirstViolation
				res.HasViolation = st.HasViolation || st.Violations > 0
			}
		}
		res.ExecCount++
	}
	return res, nil
}

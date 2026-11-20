package hostemu

import (
	"context"
	_ "embed"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// HazardHeader is the filename of the host hazard-sanitizer C++ header.
const HazardHeader = "hazard.h"

//go:embed hazard.h
var hazardHeaderBytes []byte

// HazardKind classifies a GPU synchronization or uniformity hazard caught on the host CPU.
type HazardKind string

const (
	HazardSharedRace        HazardKind = "shared_memory_race"
	HazardDSMEMBeforeWait   HazardKind = "dsmem_before_cluster_wait"
	HazardWGMMADivergence   HazardKind = "wgmma_warpgroup_divergence"
	HazardNamedBarrierCount HazardKind = "named_barrier_count_mismatch"
)

// Hazard describes a single detected concurrency or uniformity violation.
type Hazard struct {
	Kind    HazardKind
	CTA     int
	Thread  int
	PeerTID int
	Offset  int
	Detail  string

	tags string // the checker's tags: a race's conflict, and "copy"
}

// HazardReport summarizes hazards observed during an emulated kernel launch.
type HazardReport struct {
	Hazards  []Hazard
	Coverage HazardCoverage
}

// HazardCoverage counts what a CheckHazards run tracked. A report with no
// hazards is evidence only about these accesses and synchronizations: a
// kernel whose shared memory the checker could not instrument shows zero
// tracked bytes, not an absence of races.
type HazardCoverage struct {
	SharedReadBytes  int64            // bytes of shared memory read by threads
	SharedWriteBytes int64            // bytes of shared memory written by threads
	CopyWriteBytes   int64            // bytes of shared memory written by cp.async and bulk copies
	Syncs            map[string]int64 // synchronization events by kind, such as "__syncthreads" or "mbarrier.wait"

	// RawPointers reports whether the run checked the kernel source's
	// accesses through raw pointers (see Launch.NoRawPointers). Without
	// it, only the arrays the checker rewrites were checked.
	RawPointers bool
}

// Has reports whether r contains at least one hazard of the given kind.
func (r *HazardReport) Has(kind HazardKind) bool {
	if r == nil {
		return false
	}
	for _, h := range r.Hazards {
		if h.Kind == kind {
			return true
		}
	}
	return false
}

// Count returns the number of hazards in r matching kind.
func (r *HazardReport) Count(kind HazardKind) int {
	if r == nil {
		return 0
	}
	n := 0
	for _, h := range r.Hazards {
		if h.Kind == kind {
			n++
		}
	}
	return n
}

// A Race is a pair of shared memory accesses, one a write, that no
// happens-before edge orders: a [HazardSharedRace] in structured form.
type Race struct {
	Conflict string // "read-after-write", "write-after-read" or "write-after-write"
	CTA      int    // linear index of the CTA whose shared memory both touch
	Offset   int    // byte offset in that CTA's shared memory
	Thread   int    // thread of the later access, or the issuer of its copy
	Peer     int    // thread of the earlier access, or the issuer of its copy
	Copy     bool   // either access is a cp.async or bulk copy's write
	Detail   string // the checker's account, naming any ordering edge an mbarrier qualifier or a fence scope dropped
}

// Races returns the shared memory races in r, in the order found. A
// report with no races is evidence only about the accesses and
// synchronizations that r.Coverage counts.
func (r *HazardReport) Races() []Race {
	if r == nil {
		return nil
	}
	var out []Race
	for _, h := range r.Hazards {
		if h.Kind != HazardSharedRace {
			continue
		}
		conflict, rest, _ := strings.Cut(h.tags, ",")
		out = append(out, Race{
			Conflict: conflict,
			CTA:      h.CTA,
			Offset:   h.Offset,
			Thread:   h.Thread,
			Peer:     h.PeerTID,
			Copy:     rest == "copy",
			Detail:   h.Detail,
		})
	}
	return out
}

// Dim3 is a three-dimensional grid or block extent. Zero components default to 1.
type Dim3 struct {
	X, Y, Z int
}

// Launch configures a kernel launch for CheckHazards.
// Zero Grid, Block, or Cluster dimensions default to 1 (or Cluster for Grid.X
// when Cluster > 1). If Kernel is empty, CheckHazards launches the first
// __global__ kernel defined in src.
type Launch struct {
	Kernel      string   // __global__ function name, or raw C++ launch statement
	Grid        Dim3     // grid dimensions in blocks
	Block       Dim3     // block dimensions in threads
	Cluster     int      // cluster size in blocks along X
	SharedBytes int      // dynamic shared memory bytes per block
	Flags       []string // extra C++ compiler flags
	Mock        bool     // also include sgl_mock.h

	// PermissiveScopes makes a .release.cluster mbarrier arrive from
	// another CTA, observed by a .cta-scoped wait, synchronize. The PTX
	// memory model gives that pair no edge, and by default the checker
	// reports the accesses it would order; some cluster pipelines rely on
	// it all the same.
	PermissiveScopes bool

	// NoRawPointers checks only the shared memory accesses to the arrays
	// the checker can rewrite (declared __shared__ arrays and pointers
	// cast from eg_emu_dynamic_smem), as a compiler other than clang
	// always does.
	//
	// Otherwise, under clang, CheckHazards checks every shared memory
	// access the kernel source makes, through raw pointers too. It
	// compiles src with clang's address sanitizer instrumentation, which
	// calls the checker on each load and store, and leaves out every
	// function defined in the emulator's headers or in an include
	// directory (the C++ library's), so the emulator's own bookkeeping is
	// not checked. Device functions src includes from its own headers are
	// checked, unless they live under a directory named include. The
	// emulator's headers must be included as files, not pasted into src.
	// HazardCoverage.RawPointers reports which a run did.
	NoRawPointers bool
}

// rawPointerFlags instrument every load, store and memory intrinsic with
// a call into hazard.h, with no sanitizer runtime and no shadow memory.
// CheckHazards adds an ignore list from rawPointerIgnore.
var rawPointerFlags = []string{
	"-DEG_EMU_TRACK_RAW",
	"-fsanitize=address",
	"-fno-sanitize-link-runtime",
	"-mllvm", "-asan-instrumentation-with-call-threshold=0",
	"-mllvm", "-asan-globals=0",
	"-mllvm", "-asan-stack=0",
	"-mllvm", "-asan-use-after-return=never",
	"-mllvm", "-asan-constructor-kind=none",
}

// rawPointerIgnore returns the ignore list that leaves out of the
// instrumentation every function defined in a header in dir, where
// CheckHazards writes the emulator's headers and nothing else, or in an
// include directory, as the C++ library's and the compiler's are on Linux
// and macOS. The list matches a file's real path, not a #line name.
func rawPointerIgnore(dir string) string {
	return "src:" + filepath.Join(dir, "*.h") + "\nsrc:*/include/*\n"
}

// rawPointerTracking reports whether a launch into dir checks raw
// pointers, as Launch.NoRawPointers describes, and returns the compiler
// flags that do it.
func rawPointerTracking(dir string, launch Launch) (bool, []string, error) {
	if launch.NoRawPointers {
		return false, nil, nil
	}
	cxx, err := Compiler()
	if err != nil {
		return false, nil, err
	}
	fam, err := CompilerFamily(cxx)
	if err != nil {
		return false, nil, err
	}
	if fam != "clang" {
		return false, nil, nil
	}
	ignore := filepath.Join(dir, "rawignore.txt")
	if err := os.WriteFile(ignore, []byte(rawPointerIgnore(dir)), 0o644); err != nil {
		return false, nil, fmt.Errorf("write raw pointer ignore list: %w", err)
	}
	flags := append([]string{}, rawPointerFlags...)
	return true, append(flags, "-fsanitize-ignorelist="+ignore), nil
}

// Arg describes a kernel argument passed to CheckHazards.
// A buffer argument sets CType (and optionally Name, Data, or Size); a scalar
// argument sets Expr to a C++ literal expression.
type Arg struct {
	Name  string // optional variable name in main
	CType string // element C type for pointer buffers (e.g. "float", "uint32_t")
	Data  []byte // initial buffer contents; if nil, Size zero bytes are allocated
	Size  int    // buffer size in bytes when Data is nil (default 4096)
	Expr  string // C++ expression for scalar arguments (e.g. "64", "1.0f")
}

// BufferArg returns a pointer buffer Arg initialized with data.
func BufferArg(name, ctype string, data []byte) Arg {
	return Arg{Name: name, CType: ctype, Data: data}
}

// ZeroBufferArg returns a zero-initialized pointer buffer Arg of size bytes.
func ZeroBufferArg(name, ctype string, bytes int) Arg {
	return Arg{Name: name, CType: ctype, Size: bytes}
}

// ScalarArg returns a scalar C++ expression Arg.
func ScalarArg(expr string) Arg {
	return Arg{Expr: expr}
}

// IntArg returns a scalar integer Arg.
func IntArg(v int) Arg {
	return Arg{Expr: strconv.Itoa(v)}
}

// CheckHazards compiles and runs src on the host CPU with EG_EMU_HAZARD_CHECK
// enabled and returns all concurrency, barrier, DSMEM, and WGMMA uniformity
// hazards observed during the launch. If the emulator fails the run after
// recording hazards, as it does for a deadlock or a protocol error,
// CheckHazards returns those hazards together with the error.
func CheckHazards(ctx context.Context, src string, launch Launch, args ...Arg) (*HazardReport, error) {
	dir, err := os.MkdirTemp("", "cudahostemu-hazard-*")
	if err != nil {
		return nil, fmt.Errorf("check hazards temp dir: %w", err)
	}
	defer os.RemoveAll(dir)

	if err := os.WriteFile(filepath.Join(dir, HazardHeader), hazardHeaderBytes, 0o644); err != nil {
		return nil, fmt.Errorf("write %s: %w", HazardHeader, err)
	}

	hazardFile := filepath.Join(dir, "hazards.tsv")
	coverageFile := filepath.Join(dir, "coverage.tsv")
	launchStmt, bufs, err := buildHazardLaunch(src, launch, args)
	if err != nil {
		return nil, err
	}

	instrumented := instrumentSharedMemory(src)
	var fullSrc strings.Builder
	fullSrc.WriteString("#define EG_EMU_HAZARD_CHECK 1\n")
	fmt.Fprintf(&fullSrc, "#define EG_EMU_HAZARD_FILE %q\n", hazardFile)
	fmt.Fprintf(&fullSrc, "#define EG_EMU_COVERAGE_FILE %q\n", coverageFile)
	fullSrc.WriteString("#include \"" + HazardHeader + "\"\n")
	fullSrc.WriteString("#line 1 \"source\"\n")
	fullSrc.WriteString(instrumented)

	flags := append([]string{"-DEG_EMU_HAZARD_CHECK"}, launch.Flags...)
	if launch.PermissiveScopes {
		flags = append(flags, "-DEG_EMU_PERMISSIVE_SCOPES")
	}
	raw, rawFlags, err := rawPointerTracking(dir, launch)
	if err != nil {
		return nil, err
	}
	flags = append(flags, rawFlags...)
	_, runErr := Run(ctx, dir, Program{
		Source:  fullSrc.String(),
		Launch:  launchStmt,
		Buffers: bufs,
		Flags:   flags,
		Mock:    launch.Mock,
	})
	hazards, err := readHazardFile(hazardFile)
	if err != nil {
		return nil, err
	}
	if runErr != nil {
		if len(hazards) == 0 {
			return nil, runErr
		}
		return &HazardReport{Hazards: hazards}, runErr
	}
	cov, err := readCoverageFile(coverageFile)
	if err != nil {
		return nil, err
	}
	cov.RawPointers = raw
	return &HazardReport{Hazards: hazards, Coverage: cov}, nil
}

func readCoverageFile(path string) (HazardCoverage, error) {
	cov := HazardCoverage{Syncs: make(map[string]int64)}
	b, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return cov, nil
	}
	if err != nil {
		return cov, fmt.Errorf("read hazard coverage: %w", err)
	}
	for _, line := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		name, val, ok := strings.Cut(line, "\t")
		if !ok {
			continue
		}
		n, err := strconv.ParseInt(val, 10, 64)
		if err != nil {
			return cov, fmt.Errorf("read hazard coverage: %q: %w", line, err)
		}
		switch name {
		case "shared_read_bytes":
			cov.SharedReadBytes = n
		case "shared_write_bytes":
			cov.SharedWriteBytes = n
		case "copy_write_bytes":
			cov.CopyWriteBytes = n
		default:
			cov.Syncs[name] = n
		}
	}
	return cov, nil
}

var (
	reGlobalKernel = regexp.MustCompile(`__global__\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)`)
	reExternShared = regexp.MustCompile(`extern\s+__shared__\s+(?:__align__\s*\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_:<>]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*\]\s*;`)
	reStaticShared = regexp.MustCompile(`__shared__\s+(?:__align__\s*\([^)]*\)\s*)?((?:(?:unsigned|signed|long|short|const|volatile)\s+)*[A-Za-z_][A-Za-z0-9_:<>]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*((?:\[[^\];]+\]\s*)+);`)
	reDynSmemCast  = regexp.MustCompile(`([A-Za-z_][A-Za-z0-9_:<>]*)\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:\(\s*[A-Za-z_][A-Za-z0-9_:<>]*\s*\*\s*\)|(?:reinterpret|static)_cast<\s*[A-Za-z_][A-Za-z0-9_:<>]*\s*\*\s*>)\s*(?:\(\s*eg_emu_dynamic_smem\s*\(\s*\)\s*\)|eg_emu_dynamic_smem\s*\(\s*\))\s*;`)
)

func instrumentSharedMemory(src string) string {
	var names []string
	for _, re := range []*regexp.Regexp{reExternShared, reStaticShared, reDynSmemCast} {
		for _, m := range re.FindAllStringSubmatch(src, -1) {
			names = append(names, m[2])
		}
	}
	s := reExternShared.ReplaceAllString(src, `eg_emu_smem_ptr<$1> $2(reinterpret_cast<$1*>(eg_emu_dynamic_smem()));`)
	s = reStaticShared.ReplaceAllString(s, `EG_EMU_SHARED($1, $2, $3);`)
	s = reDynSmemCast.ReplaceAllString(s, `eg_emu_smem_ptr<$1> $2(reinterpret_cast<$1*>(eg_emu_dynamic_smem()));`)
	// A tracked array is a class, which reinterpret_cast cannot take; the
	// cast goes through void* instead, and the pointer it makes is not
	// tracked.
	for _, name := range names {
		re := regexp.MustCompile(`reinterpret_cast<([^<>;]*)>\(\s*` + regexp.QuoteMeta(name) + `\s*\)`)
		s = re.ReplaceAllString(s, `reinterpret_cast<$1>((void*)`+name+`)`)
	}
	return s
}

func buildHazardLaunch(src string, launch Launch, args []Arg) (string, []Buffer, error) {
	var bufs []Buffer
	var callArgs []string
	for i, a := range args {
		if a.Expr != "" && a.CType == "" && a.Data == nil && a.Size == 0 {
			callArgs = append(callArgs, a.Expr)
			continue
		}
		name := a.Name
		if name == "" {
			name = fmt.Sprintf("cudahostemu_arg_%d", i)
		}
		ctype := a.CType
		if ctype == "" {
			ctype = "uint8_t"
		}
		data := a.Data
		if len(data) == 0 {
			sz := a.Size
			if sz <= 0 {
				sz = 4096
			}
			data = make([]byte, sz)
		}
		bufs = append(bufs, Buffer{Name: name, CType: ctype, Data: data})
		callArgs = append(callArgs, name)
	}

	// If Kernel is already a raw C++ launch statement, use it directly.
	if strings.Contains(launch.Kernel, "(") {
		return launch.Kernel, bufs, nil
	}

	kernelName, params := findKernelSignature(src, launch.Kernel)
	if kernelName == "" {
		return "", nil, fmt.Errorf("cudahostemu: no __global__ kernel found in source")
	}

	// If the caller passed no explicit Args, synthesize default buffers/zeros
	// matching the kernel parameter list so kernels with parameters can be
	// checked without boilerplate buffer setup.
	if len(args) == 0 && len(params) > 0 {
		for i, p := range params {
			if strings.Contains(p, "*") {
				name := fmt.Sprintf("cudahostemu_auto_%d", i)
				ctype := extractBaseCType(p)
				bufs = append(bufs, Buffer{Name: name, CType: ctype, Data: make([]byte, 65536)})
				callArgs = append(callArgs, name)
			} else {
				callArgs = append(callArgs, "{}")
			}
		}
	}

	cluster := launch.Cluster
	if cluster <= 0 {
		cluster = 1
	}
	gx := launch.Grid.X
	if gx <= 0 {
		gx = cluster
	}
	gy := launch.Grid.Y
	if gy <= 0 {
		gy = 1
	}
	gz := launch.Grid.Z
	if gz <= 0 {
		gz = 1
	}
	bx := launch.Block.X
	if bx <= 0 {
		bx = 1
	}
	by := launch.Block.Y
	if by <= 0 {
		by = 1
	}
	bz := launch.Block.Z
	if bz <= 0 {
		bz = 1
	}
	smem := launch.SharedBytes
	if smem < 0 {
		smem = 0
	}

	argSuffix := ""
	if len(callArgs) > 0 {
		argSuffix = ", " + strings.Join(callArgs, ", ")
	}
	if cluster > 1 {
		return fmt.Sprintf("eg_emu_launch_cluster(dim3(%d, %d, %d), dim3(%d, %d, %d), %d, %d, %s%s)",
			gx, gy, gz, bx, by, bz, smem, cluster, kernelName, argSuffix), bufs, nil
	}
	return fmt.Sprintf("eg_emu_launch(dim3(%d, %d, %d), dim3(%d, %d, %d), %d, %s%s)",
		gx, gy, gz, bx, by, bz, smem, kernelName, argSuffix), bufs, nil
}

func findKernelSignature(src, wantName string) (string, []string) {
	matches := reGlobalKernel.FindAllStringSubmatch(src, -1)
	for _, m := range matches {
		name := m[1]
		if wantName != "" && name != wantName {
			continue
		}
		rawParams := strings.TrimSpace(m[2])
		if rawParams == "" || rawParams == "void" {
			return name, nil
		}
		parts := strings.Split(rawParams, ",")
		params := make([]string, 0, len(parts))
		for _, p := range parts {
			p = strings.TrimSpace(p)
			if p != "" {
				params = append(params, p)
			}
		}
		return name, params
	}
	return wantName, nil
}

func extractBaseCType(param string) string {
	// Strip default value if any.
	if idx := strings.IndexByte(param, '='); idx >= 0 {
		param = param[:idx]
	}
	// Take everything before the last '*'.
	if idx := strings.LastIndexByte(param, '*'); idx >= 0 {
		param = param[:idx]
	}
	fields := strings.Fields(param)
	var kept []string
	for _, f := range fields {
		switch f {
		case "const", "volatile", "__restrict__", "__restrict", "restrict", "__grid_constant__":
			continue
		default:
			kept = append(kept, f)
		}
	}
	if len(kept) == 0 {
		return "uint8_t"
	}
	return strings.Join(kept, " ")
}

func readHazardFile(path string) ([]Hazard, error) {
	b, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read hazard report: %w", err)
	}
	var hazards []Hazard
	for _, line := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		if line == "" {
			continue
		}
		parts := strings.SplitN(line, "\t", 7)
		if len(parts) < 7 {
			continue
		}
		cta, _ := strconv.Atoi(parts[1])
		tid, _ := strconv.Atoi(parts[2])
		peer, _ := strconv.Atoi(parts[3])
		off, _ := strconv.Atoi(parts[4])
		hazards = append(hazards, Hazard{
			Kind:    HazardKind(parts[0]),
			CTA:     cta,
			Thread:  tid,
			PeerTID: peer,
			Offset:  off,
			Detail:  parts[6],
			tags:    parts[5],
		})
	}
	return hazards, nil
}

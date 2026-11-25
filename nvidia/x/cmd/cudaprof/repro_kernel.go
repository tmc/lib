package main

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const (
	reproKernelUsage  = "usage: cudaprof repro-kernel (-kernel RE | -launch-idx N) -out DIR [-window NAME|START:END [-name-windows a,b] [-window-file FILE]] [-process PID | -rank NAME] [-rank-pattern RE] [-iters N] [-warmup N] [-max-records=N] [-journal-bytes=N] [--capture-file-bytes=N] [--capture-total-bytes=N] [-json] capture.pprof"
	reproKernelSchema = "cudaprof-repro-kernel/v1"

	reproKernelMissingCUBINInstructions = "Pass --cubin /path/to/kernel.cubin to repro.py or run_ncu.sh (capture did not embed a CUBIN containing this kernel; re-capture with module images enabled or extract from the binary with cuobjdump -xelf)."
	reproKernelMeasurementNote          = "Launch geometry and resource counts are measured from CUPTI/ELF. Scalar kernel arguments (e.g. MoE M, E, N, K, top_k) are not recorded by CUPTI and are never fabricated; synthetic zero-initialized device buffers are used for replay."
)

// ReproKernelParam records one kernel parameter's ELF ABI slot from EIATTR_KPARAM_INFO.
type ReproKernelParam struct {
	Ordinal int `json:"ordinal"`
	Offset  int `json:"offset"`
	Size    int `json:"size"`
}

// ReproKernelSource describes the capture provenance of the selected kernel launch.
type ReproKernelSource struct {
	LaunchIndex    *int   `json:"launch_idx,omitempty"`
	Capture        string `json:"capture,omitempty"`
	Window         string `json:"window,omitempty"`
	WindowNanos    int64  `json:"window_nanos,omitempty"`
	WindowCount    int    `json:"window_count,omitempty"`
	Rank           string `json:"rank,omitempty"`
	Process        uint64 `json:"process,omitempty"`
	Launches       int    `json:"launches"`
	TotalNS        int64  `json:"total_ns"`
	MeanNS         int64  `json:"mean_ns"`
	GraphCaptured  bool   `json:"graph_captured"`
	MatchedKernels int    `json:"matched_kernels"`
	MatchedShapes  int    `json:"matched_shapes"`
}

// ReproKernelConfig is written to launch_config.json in the generated harness directory.
//
// Only measured CUPTI launch geometry (grid, block, dynamic_shared_memory_bytes)
// and ELF/CUPTI resource metadata (registers_per_thread, static_shared_memory_bytes,
// frame_bytes, device_arch, params) are recorded. Scalar kernel arguments such as
// MoE dimensions are absent from CUPTI activity records and are never fabricated.
type ReproKernelConfig struct {
	Schema                   string             `json:"schema"`
	Kernel                   string             `json:"kernel"`
	Grid                     [3]int             `json:"grid"`
	Block                    [3]int             `json:"block"`
	DynamicSharedMemoryBytes uint32             `json:"dynamic_shared_memory_bytes"`
	StaticSharedMemoryBytes  *int               `json:"static_shared_memory_bytes,omitempty"`
	RegistersPerThread       *int               `json:"registers_per_thread,omitempty"`
	FrameBytes               *int               `json:"frame_bytes,omitempty"`
	DeviceArch               string             `json:"device_arch,omitempty"`
	DeviceArchBasis          string             `json:"device_arch_basis,omitempty"`
	CUBINMissing             bool               `json:"cubin_missing"`
	CUBINFile                string             `json:"cubin_file,omitempty"`
	CUBINBytes               int                `json:"cubin_bytes,omitempty"`
	CUBINSHA256              string             `json:"cubin_sha256,omitempty"`
	CUBINSourceMember        string             `json:"cubin_source_member,omitempty"`
	CUBINInstructions        string             `json:"cubin_instructions,omitempty"`
	ParamBytes               int                `json:"param_bytes,omitempty"`
	Params                   []ReproKernelParam `json:"params,omitempty"`
	Iters                    int                `json:"iters"`
	Warmup                   int                `json:"warmup"`
	Source                   ReproKernelSource  `json:"source"`
	Note                     string             `json:"note"`
}

// ReproKernelReport is the JSON output of "cudaprof repro-kernel -json".
type ReproKernelReport struct {
	ReproKernelConfig
	OutDir string   `json:"out_dir"`
	Files  []string `json:"files"`
}

type reproKernelOptions struct {
	launchIndex  *int
	kernelRE     string
	outDir       string
	iters        int
	warmup       int
	jsonOut      bool
	maxRecords   int64
	journalBytes int64
	limits       cudaprof.Limits
	window       windowFlags
	rank         rankSelector
}

// runReproKernelCommand implements "cudaprof repro-kernel".
func runReproKernelCommand(rawArgs []string, stdout io.Writer) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return fmt.Errorf("repro-kernel: %w", err)
	}
	opts := reproKernelOptions{
		iters:  20,
		warmup: 5,
		limits: limits,
	}
	fs := flag.NewFlagSet("repro-kernel", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&opts.kernelRE, "kernel", "", "regular expression matching the target kernel symbol")
	launchIndex := fs.Int("launch-idx", -1, "select the exact zero-based launch index of a serial eager capture")
	fs.StringVar(&opts.outDir, "out", "", "output directory for the standalone repro harness (required)")
	fs.IntVar(&opts.iters, "iters", 20, "number of timed replay iterations")
	fs.IntVar(&opts.warmup, "warmup", 5, "number of untimed warmup iterations")
	fs.BoolVar(&opts.jsonOut, "json", false, "write the generation summary as JSON")
	fs.Int64Var(&opts.maxRecords, "max-records", 0, "maximum journal records to decode (0 uses recorded bounds)")
	fs.Int64Var(&opts.journalBytes, "journal-bytes", 0, "maximum decompressed bytes per journal (0 uses recorded bounds)")
	opts.window.register(fs)
	opts.rank.register(fs)

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, reproKernelUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil
		}
		return fmt.Errorf("repro-kernel: %w\n%s", err, reproKernelUsage)
	}
	if fs.NArg() != 1 {
		return errors.New(reproKernelUsage)
	}
	if (opts.kernelRE == "") == (*launchIndex < 0) {
		return errors.New("repro-kernel: specify one of -kernel or -launch-idx")
	}
	if *launchIndex >= 0 {
		opts.launchIndex = launchIndex
		opts.kernelRE = ".*"
	}
	if opts.outDir == "" {
		return errors.New("repro-kernel: -out directory is required")
	}
	if opts.iters <= 0 {
		return fmt.Errorf("repro-kernel: -iters must be > 0, got %d", opts.iters)
	}
	if opts.warmup < 0 {
		return fmt.Errorf("repro-kernel: -warmup must be >= 0, got %d", opts.warmup)
	}
	if opts.maxRecords < 0 || opts.journalBytes < 0 {
		return errors.New("repro-kernel: negative decode limit")
	}

	re, err := regexp.Compile(opts.kernelRE)
	if err != nil {
		return fmt.Errorf("repro-kernel: -kernel %q: %w", opts.kernelRE, err)
	}

	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	opts.rank.noteSet(set, "")
	if err := opts.rank.validate(""); err != nil {
		return fmt.Errorf("repro-kernel: %w", err)
	}

	path, err := filepath.Abs(fs.Arg(0))
	if err != nil {
		return fmt.Errorf("repro-kernel: %w", err)
	}
	cap, err := readCapturePathLimits(path, opts.limits)
	if err != nil {
		return fmt.Errorf("repro-kernel: read capture %s: %w", path, err)
	}

	cfg, cubinBytes, err := buildReproKernelConfig(cap, path, re, opts)
	if err != nil {
		return fmt.Errorf("repro-kernel: %w", err)
	}

	outDir, err := filepath.Abs(opts.outDir)
	if err != nil {
		return fmt.Errorf("repro-kernel: %w", err)
	}
	files, err := writeReproKernelHarness(outDir, cfg, cubinBytes)
	if err != nil {
		return fmt.Errorf("repro-kernel: %w", err)
	}

	report := ReproKernelReport{
		ReproKernelConfig: *cfg,
		OutDir:            outDir,
		Files:             files,
	}
	if opts.jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}
	return writeReproKernelText(stdout, report)
}

type reproShapeKey struct {
	kernel      string
	grid        [3]int
	block       [3]int
	dynamicSmem uint32
}

type reproShapeAccum struct {
	key          reproShapeKey
	launches     int
	totalNS      int64
	graphCapture bool
	modules      map[uint32]bool
	actRegs      *int
	actStaticMem *int
}

func buildReproKernelConfig(cap *cudaprof.Capture, capturePath string, kernelRE *regexp.Regexp, opts reproKernelOptions) (*ReproKernelConfig, []byte, error) {
	maxRecords, maxBytes := decodeLimits(cap, opts.maxRecords, opts.journalBytes)

	// Resolve -window against the full capture before rank filtering so
	// cross-process windows select the same interval regardless of rank.
	var (
		keep        func(start, end int64) bool
		windowLabel string
		windowNanos int64
		windowCount int
	)
	if opts.window.spec != "" || opts.window.names != "" || opts.window.file != "" {
		var err error
		keep, windowLabel, windowNanos, windowCount, err = resolveLaunchWindow(cap, opts.window, maxRecords, maxBytes)
		if err != nil {
			return nil, nil, err
		}
	}

	// Keep the unfiltered capture around for module/provenance fallback if rank filtering drops modules.
	fullCap := cap
	var chosen selectedRank
	if opts.rank.active() {
		var err error
		cap, chosen, err = filterCaptureByRank(cap, opts.rank)
		if err != nil {
			return nil, nil, err
		}
	}

	journals, err := requireJournals(cap)
	if err != nil {
		return nil, nil, err
	}
	records, err := timeline.Decode(journals, maxRecords, maxBytes)
	if err != nil {
		return nil, nil, decodeRemedy(cap, err, maxRecords, maxBytes)
	}

	var exactLaunch *parityLaunch
	if opts.launchIndex != nil {
		launches, err := orderedParityLaunches(cap, false)
		if err != nil {
			return nil, nil, err
		}
		i := *opts.launchIndex
		if i < 0 || i >= len(launches) {
			return nil, nil, fmt.Errorf("launch index %d outside [0,%d)", i, len(launches))
		}
		exactLaunch = &launches[i]
		records.Activities = []timeline.Activity{exactLaunch.Activity}
	}

	byKey := make(map[reproShapeKey]*reproShapeAccum)
	matchedKernels := make(map[string]bool)
	for _, a := range records.Activities {
		if a.End <= a.Start {
			continue
		}
		if a.Subtype != "" && a.Subtype != "kernel" {
			continue
		}
		if keep != nil && !keep(a.Start, a.End) {
			continue
		}
		if !kernelRE.MatchString(a.Name) {
			continue
		}
		matchedKernels[a.Name] = true
		var dsmem uint32
		if a.SharedMemory != nil {
			dsmem = *a.SharedMemory
		}
		k := reproShapeKey{
			kernel:      a.Name,
			grid:        a.Grid,
			block:       a.Block,
			dynamicSmem: dsmem,
		}
		acc := byKey[k]
		if acc == nil {
			acc = &reproShapeAccum{
				key:     k,
				modules: make(map[uint32]bool),
			}
			byKey[k] = acc
		}
		acc.launches++
		acc.totalNS += a.End - a.Start
		if a.GraphID != 0 || a.GraphNodeID != 0 {
			acc.graphCapture = true
		}
		if a.Module != 0 {
			acc.modules[a.Module] = true
		}
		if acc.actRegs == nil && a.Registers != nil && *a.Registers > 0 {
			v := int(*a.Registers)
			acc.actRegs = &v
		}
		if acc.actStaticMem == nil && a.StaticSharedMemory != nil {
			v := int(*a.StaticSharedMemory)
			acc.actStaticMem = &v
		}
	}

	if len(byKey) == 0 {
		var scope []string
		if windowLabel != "" {
			scope = append(scope, fmt.Sprintf("window %q", windowLabel))
		}
		if chosen.Label != "" {
			scope = append(scope, fmt.Sprintf("rank %q", chosen.Label))
		} else if chosen.Process != 0 {
			scope = append(scope, fmt.Sprintf("process %d", chosen.Process))
		}
		if len(scope) > 0 {
			return nil, nil, fmt.Errorf("no kernel matching %q in %s", kernelRE.String(), strings.Join(scope, ", "))
		}
		return nil, nil, fmt.Errorf("no kernel matching %q in capture", kernelRE.String())
	}

	shapes := make([]*reproShapeAccum, 0, len(byKey))
	for _, acc := range byKey {
		shapes = append(shapes, acc)
	}
	slices.SortFunc(shapes, compareReproShapeAccum)
	best := shapes[0]

	var meanNS int64
	if best.launches > 0 {
		meanNS = best.totalNS / int64(best.launches)
	}

	// Normalize zero dimensions to 1 only if any axis was omitted? No: preserve
	// measured CUPTI grid/block faithfully (CUPTI always records >= 1 on active axes).
	cfg := &ReproKernelConfig{
		Schema:                   reproKernelSchema,
		Kernel:                   best.key.kernel,
		Grid:                     best.key.grid,
		Block:                    best.key.block,
		DynamicSharedMemoryBytes: best.key.dynamicSmem,
		StaticSharedMemoryBytes:  best.actStaticMem,
		RegistersPerThread:       best.actRegs,
		Iters:                    opts.iters,
		Warmup:                   opts.warmup,
		Source: ReproKernelSource{
			Capture:        capturePath,
			Window:         windowLabel,
			WindowNanos:    windowNanos,
			WindowCount:    windowCount,
			Rank:           chosen.Label,
			Process:        chosen.Process,
			Launches:       best.launches,
			TotalNS:        best.totalNS,
			MeanNS:         meanNS,
			GraphCaptured:  best.graphCapture,
			MatchedKernels: len(matchedKernels),
			MatchedShapes:  len(shapes),
		},
		Note: reproKernelMeasurementNote,
	}

	arch, archBasis, _ := resolveArch(cap, "")
	if arch == "" && fullCap != cap {
		arch, archBasis, _ = resolveArch(fullCap, "")
	}
	cfg.DeviceArch = arch
	cfg.DeviceArchBasis = archBasis

	var match cubinMatch
	var found bool
	if exactLaunch != nil {
		cfg.Source.LaunchIndex = opts.launchIndex
		cfg.Source.Process = exactLaunch.process
		for _, name := range slices.Sorted(maps.Keys(fullCap.Files)) {
			data := fullCap.Files[name]
			if !strings.HasSuffix(name, ".cubin") || sha256Hex(data) != exactLaunch.image {
				continue
			}
			if exact, _ := inspectCubinForKernel(name, data, best.key.kernel); exact != nil {
				match, found = *exact, true
				break
			}
		}
		if !found {
			return nil, nil, fmt.Errorf("launch %d: exact cubin %s is unavailable", *opts.launchIndex, exactLaunch.image)
		}
	} else {
		match, found = findCaptureCubin(cap, best.key.kernel, best.modules)
		if !found && fullCap != cap {
			match, found = findCaptureCubin(fullCap, best.key.kernel, best.modules)
		}
	}
	if found {
		sum := sha256.Sum256(match.data)
		cfg.CUBINMissing = false
		cfg.CUBINFile = "kernel.cubin"
		cfg.CUBINBytes = len(match.data)
		cfg.CUBINSHA256 = hex.EncodeToString(sum[:])
		cfg.CUBINSourceMember = match.member
		if match.elfKernel != nil {
			if match.elfKernel.Registers > 0 {
				v := match.elfKernel.Registers
				cfg.RegistersPerThread = &v
			}
			if match.elfKernel.SharedBytes > 0 || cfg.StaticSharedMemoryBytes == nil {
				v := match.elfKernel.SharedBytes
				cfg.StaticSharedMemoryBytes = &v
			}
			if match.elfKernel.FrameBytes >= 0 {
				v := match.elfKernel.FrameBytes
				cfg.FrameBytes = &v
			}
			if match.elfKernel.ParamBytes > 0 {
				cfg.ParamBytes = match.elfKernel.ParamBytes
			}
			if len(match.elfKernel.Params) > 0 {
				cfg.Params = make([]ReproKernelParam, len(match.elfKernel.Params))
				for i, p := range match.elfKernel.Params {
					cfg.Params[i] = ReproKernelParam{
						Ordinal: p.Ordinal,
						Offset:  p.Offset,
						Size:    p.Size,
					}
				}
			}
		}
		if cfg.DeviceArch == "" && match.arch != "" {
			cfg.DeviceArch = match.arch
			cfg.DeviceArchBasis = "cubin ELF header"
		}
		return cfg, match.data, nil
	}

	cfg.CUBINMissing = true
	cfg.CUBINInstructions = reproKernelMissingCUBINInstructions
	return cfg, nil, nil
}

func compareReproShapeAccum(a, b *reproShapeAccum) int {
	if c := cmp.Compare(b.totalNS, a.totalNS); c != 0 {
		return c
	}
	if c := cmp.Compare(b.launches, a.launches); c != 0 {
		return c
	}
	if c := cmp.Compare(a.key.kernel, b.key.kernel); c != 0 {
		return c
	}
	for i := 0; i < 3; i++ {
		if c := cmp.Compare(a.key.grid[i], b.key.grid[i]); c != 0 {
			return c
		}
	}
	for i := 0; i < 3; i++ {
		if c := cmp.Compare(a.key.block[i], b.key.block[i]); c != 0 {
			return c
		}
	}
	return cmp.Compare(a.key.dynamicSmem, b.key.dynamicSmem)
}

type cubinMatch struct {
	member    string
	data      []byte
	arch      string
	elfKernel *elfinspect.Kernel
}

// decodeCubinCandidates normalizes raw ELF, hex-encoded ELF, or fatbin data
// into one or more raw ELF CUBIN slices.
func decodeCubinCandidates(raw []byte) [][]byte {
	if len(raw) == 0 {
		return nil
	}
	data := raw
	if !bytes.HasPrefix(data, []byte("\x7fELF")) && !elfinspect.IsFatbin(data) {
		clean := strings.Join(strings.Fields(string(data)), "")
		if decoded, err := hex.DecodeString(clean); err == nil && len(decoded) > 0 {
			data = decoded
		}
	}
	if bytes.HasPrefix(data, []byte("\x7fELF")) {
		return [][]byte{data}
	}
	if elfinspect.IsFatbin(data) {
		entries, err := elfinspect.UnwrapCubins(data)
		if err != nil {
			return nil
		}
		out := make([][]byte, 0, len(entries))
		for _, e := range entries {
			if bytes.HasPrefix(e.Data, []byte("\x7fELF")) {
				out = append(out, e.Data)
			}
		}
		return out
	}
	return nil
}

func inspectCubinForKernel(member string, raw []byte, kernel string) (exact *cubinMatch, substr *cubinMatch) {
	needle := []byte(kernel)
	for _, cubin := range decodeCubinCandidates(raw) {
		var arch string
		if sm, err := elfinspect.Arch(bytes.NewReader(cubin)); err == nil && sm > 0 {
			arch = fmt.Sprintf("sm_%d", sm)
		}
		if ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin)); err == nil {
			kernels, kerr := elfinspect.Kernels(ef)
			_ = ef.Close()
			if kerr == nil {
				for i := range kernels {
					if kernels[i].Name == kernel {
						k := kernels[i]
						return &cubinMatch{
							member:    member,
							data:      cubin,
							arch:      arch,
							elfKernel: &k,
						}, nil
					}
				}
			}
		}
		if substr == nil && len(needle) > 0 && bytes.Contains(cubin, needle) {
			substr = &cubinMatch{
				member: member,
				data:   cubin,
				arch:   arch,
			}
		}
	}
	return nil, substr
}

func findCaptureCubin(cap *cudaprof.Capture, kernel string, modules map[uint32]bool) (cubinMatch, bool) {
	if cap == nil || len(cap.Files) == 0 {
		return cubinMatch{}, false
	}

	type candidate struct {
		member string
		data   []byte
	}
	seen := make(map[string]bool)
	var preferred []candidate
	var fallback []candidate

	addCandidate := func(dst *[]candidate, member string) {
		if member == "" || seen[member] {
			return
		}
		data := cap.Files[member]
		if len(data) == 0 {
			return
		}
		seen[member] = true
		*dst = append(*dst, candidate{member: member, data: data})
	}

	for _, mod := range cap.Modules {
		if mod.Code.CUBIN == "" {
			continue
		}
		if mod.DriverID != 0 && modules[mod.DriverID] {
			addCandidate(&preferred, mod.Code.CUBIN)
		}
	}
	for _, mod := range cap.Modules {
		if mod.Code.CUBIN != "" {
			addCandidate(&fallback, mod.Code.CUBIN)
		}
	}
	if cap.Code.CUBIN != "" {
		addCandidate(&fallback, cap.Code.CUBIN)
	}
	var extraNames []string
	for name := range cap.Files {
		if strings.HasSuffix(name, ".cubin") {
			extraNames = append(extraNames, name)
		}
	}
	sort.Strings(extraNames)
	for _, name := range extraNames {
		addCandidate(&fallback, name)
	}

	var bestSubstr *cubinMatch
	for _, list := range [][]candidate{preferred, fallback} {
		for _, c := range list {
			exact, sub := inspectCubinForKernel(c.member, c.data, kernel)
			if exact != nil {
				return *exact, true
			}
			if bestSubstr == nil && sub != nil {
				bestSubstr = sub
			}
		}
	}
	if bestSubstr != nil {
		return *bestSubstr, true
	}
	return cubinMatch{}, false
}

func writeReproKernelHarness(outDir string, cfg *ReproKernelConfig, cubinBytes []byte) ([]string, error) {
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return nil, fmt.Errorf("create output directory %s: %w", outDir, err)
	}

	var files []string

	if !cfg.CUBINMissing && len(cubinBytes) > 0 {
		cubinPath := filepath.Join(outDir, "kernel.cubin")
		if err := os.WriteFile(cubinPath, cubinBytes, 0o644); err != nil {
			return nil, fmt.Errorf("write %s: %w", cubinPath, err)
		}
		files = append(files, cubinPath)
	}

	cfgPath := filepath.Join(outDir, "launch_config.json")
	cfgJSON, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("marshal launch_config.json: %w", err)
	}
	cfgJSON = append(cfgJSON, '\n')
	if err := os.WriteFile(cfgPath, cfgJSON, 0o644); err != nil {
		return nil, fmt.Errorf("write %s: %w", cfgPath, err)
	}
	files = append(files, cfgPath)

	reproPyPath := filepath.Join(outDir, "repro.py")
	if err := os.WriteFile(reproPyPath, []byte(reproKernelPythonScript), 0o755); err != nil {
		return nil, fmt.Errorf("write %s: %w", reproPyPath, err)
	}
	files = append(files, reproPyPath)

	runNCUPath := filepath.Join(outDir, "run_ncu.sh")
	if err := os.WriteFile(runNCUPath, []byte(renderRunNCUScript(cfg)), 0o755); err != nil {
		return nil, fmt.Errorf("write %s: %w", runNCUPath, err)
	}
	files = append(files, runNCUPath)

	return files, nil
}

func shellSingleQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

func renderRunNCUScript(cfg *ReproKernelConfig) string {
	var b strings.Builder
	b.WriteString("#!/usr/bin/env bash\n")
	b.WriteString("set -euo pipefail\n\n")
	if cfg.CUBINMissing {
		b.WriteString("# NOTE: Capture did not embed a CUBIN for this kernel.\n")
		b.WriteString("# Run with: ./run_ncu.sh --cubin /path/to/kernel.cubin\n\n")
	}
	b.WriteString("SCRIPT_DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n")
	b.WriteString("NCU=\"${NCU:-ncu}\"\n")
	b.WriteString("PYTHON=\"${PYTHON:-python3}\"\n")
	fmt.Fprintf(&b, "KERNEL_NAME=%s\n\n", shellSingleQuote(cfg.Kernel))
	b.WriteString("exec \"$NCU\" \\\n")
	b.WriteString("  --set full \\\n")
	b.WriteString("  --kernel-name \"$KERNEL_NAME\" \\\n")
	fmt.Fprintf(&b, "  --launch-skip %d \\\n", cfg.Warmup)
	fmt.Fprintf(&b, "  --launch-count %d \\\n", cfg.Iters)
	b.WriteString("  \"$PYTHON\" \"$SCRIPT_DIR/repro.py\" \"$@\"\n")
	return b.String()
}

func writeReproKernelText(w io.Writer, r ReproKernelReport) error {
	fmt.Fprintf(w, "repro harness: %s\n", r.OutDir)
	fmt.Fprintf(w, "kernel:        %s\n", r.Kernel)
	fmt.Fprintf(w, "grid:          %s\n", formatDim3(r.Grid))
	fmt.Fprintf(w, "block:         %s\n", formatDim3(r.Block))
	fmt.Fprintf(w, "dynamic_smem:  %d bytes\n", r.DynamicSharedMemoryBytes)
	if r.StaticSharedMemoryBytes != nil {
		fmt.Fprintf(w, "static_smem:   %d bytes\n", *r.StaticSharedMemoryBytes)
	}
	if r.RegistersPerThread != nil {
		fmt.Fprintf(w, "registers:     %d / thread\n", *r.RegistersPerThread)
	}
	if r.DeviceArch != "" {
		if r.DeviceArchBasis != "" {
			fmt.Fprintf(w, "device_arch:   %s (%s)\n", r.DeviceArch, r.DeviceArchBasis)
		} else {
			fmt.Fprintf(w, "device_arch:   %s\n", r.DeviceArch)
		}
	}
	fmt.Fprintf(w, "replay:        warmup=%d iters=%d\n", r.Warmup, r.Iters)
	if r.CUBINMissing {
		fmt.Fprintf(w, "cubin:         MISSING (%s)\n", r.CUBINInstructions)
		fmt.Fprintf(w, "run:           python3 %s --cubin /path/to/kernel.cubin\n", filepath.Join(r.OutDir, "repro.py"))
		fmt.Fprintf(w, "ncu:           %s --cubin /path/to/kernel.cubin\n", filepath.Join(r.OutDir, "run_ncu.sh"))
	} else {
		fmt.Fprintf(w, "cubin:         %s (%d bytes, sha256 %s)\n", filepath.Join(r.OutDir, r.CUBINFile), r.CUBINBytes, r.CUBINSHA256[:min(16, len(r.CUBINSHA256))])
		fmt.Fprintf(w, "run:           python3 %s\n", filepath.Join(r.OutDir, "repro.py"))
		fmt.Fprintf(w, "ncu:           %s\n", filepath.Join(r.OutDir, "run_ncu.sh"))
	}
	return nil
}

const reproKernelPythonScript = `#!/usr/bin/env python3
"""Standalone CUDA Driver API kernel replay harness generated by cudaprof repro-kernel.

Uses only Python's standard library (ctypes + libcuda.so) so it runs with zero pip
dependencies. Launch geometry comes from measured CUPTI records in launch_config.json;
kernel parameters are backed by synthetic zero-initialized device buffers.
"""

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
CU_EVENT_DEFAULT = 0


def load_libcuda():
    for name in ("libcuda.so.1", "libcuda.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError(
        "could not load libcuda.so.1 or libcuda.so; run on a Linux host with the NVIDIA driver installed"
    )


def cu_check(lib, status, op):
    if status == 0:
        return
    name_ptr = ctypes.c_char_p()
    msg_ptr = ctypes.c_char_p()
    err_name = str(status)
    err_msg = ""
    try:
        if lib.cuGetErrorName(ctypes.c_int(status), ctypes.byref(name_ptr)) == 0 and name_ptr.value:
            err_name = name_ptr.value.decode("utf-8", errors="replace")
        if lib.cuGetErrorString(ctypes.c_int(status), ctypes.byref(msg_ptr)) == 0 and msg_ptr.value:
            err_msg = msg_ptr.value.decode("utf-8", errors="replace")
    except AttributeError:
        pass
    detail = f"{err_name}: {err_msg}" if err_msg else err_name
    raise RuntimeError(f"CUDA Driver API {op} failed ({detail})")


def bind_driver_api(lib):
    lib.cuInit.argtypes = [ctypes.c_uint]
    lib.cuInit.restype = ctypes.c_int

    lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.cuDeviceGet.restype = ctypes.c_int

    lib.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    lib.cuCtxCreate_v2.restype = ctypes.c_int

    lib.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
    lib.cuCtxDestroy_v2.restype = ctypes.c_int

    lib.cuCtxSynchronize.argtypes = []
    lib.cuCtxSynchronize.restype = ctypes.c_int

    lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    lib.cuModuleLoadData.restype = ctypes.c_int

    lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
    lib.cuModuleUnload.restype = ctypes.c_int

    lib.cuModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    lib.cuModuleGetFunction.restype = ctypes.c_int

    lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.cuFuncSetAttribute.restype = ctypes.c_int

    lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    lib.cuMemAlloc_v2.restype = ctypes.c_int

    lib.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
    lib.cuMemsetD8_v2.restype = ctypes.c_int

    lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
    lib.cuMemFree_v2.restype = ctypes.c_int

    lib.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.cuLaunchKernel.restype = ctypes.c_int

    lib.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    lib.cuEventCreate.restype = ctypes.c_int

    lib.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]
    lib.cuEventDestroy_v2.restype = ctypes.c_int

    lib.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.cuEventRecord.restype = ctypes.c_int

    lib.cuEventSynchronize.argtypes = [ctypes.c_void_p]
    lib.cuEventSynchronize.restype = ctypes.c_int

    lib.cuEventElapsedTime.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.cuEventElapsedTime.restype = ctypes.c_int


def build_synthetic_args(lib, params, num_args, buf_bytes):
    """Allocate zero-initialized device buffers and return (param_array, keepalive, dev_ptrs)."""
    dev_ptrs = []
    keepalive = []
    arg_ptrs = []

    def alloc_zero_dev_buf():
        dptr = ctypes.c_uint64(0)
        cu_check(lib, lib.cuMemAlloc_v2(ctypes.byref(dptr), ctypes.c_size_t(buf_bytes)), "cuMemAlloc_v2")
        cu_check(lib, lib.cuMemsetD8_v2(dptr, ctypes.c_ubyte(0), ctypes.c_size_t(buf_bytes)), "cuMemsetD8_v2")
        dev_ptrs.append(dptr)
        return dptr

    if params:
        for p in sorted(params, key=lambda item: item.get("ordinal", 0)):
            size = int(p.get("size", 8))
            if size == 8:
                dptr = alloc_zero_dev_buf()
                keepalive.append(dptr)
                arg_ptrs.append(ctypes.cast(ctypes.byref(dptr), ctypes.c_void_p))
            else:
                buf = ctypes.create_string_buffer(max(size, 1))
                keepalive.append(buf)
                arg_ptrs.append(ctypes.cast(buf, ctypes.c_void_p))
    else:
        for _ in range(num_args):
            dptr = alloc_zero_dev_buf()
            keepalive.append(dptr)
            arg_ptrs.append(ctypes.cast(ctypes.byref(dptr), ctypes.c_void_p))

    arr_type = ctypes.c_void_p * len(arg_ptrs)
    return arr_type(*arg_ptrs), keepalive, dev_ptrs


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Replay a captured CUDA kernel via libcuda.so Driver API."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=script_dir / "launch_config.json",
        help="Path to launch_config.json (default: beside repro.py)",
    )
    parser.add_argument(
        "--cubin",
        type=Path,
        default=None,
        help="Path to kernel CUBIN file (default: kernel.cubin beside repro.py)",
    )
    parser.add_argument("--kernel", default=None, help="Override kernel symbol name")
    parser.add_argument("--iters", type=int, default=None, help="Timed replay iterations")
    parser.add_argument("--warmup", type=int, default=None, help="Untimed warmup iterations")
    parser.add_argument("--device", type=int, default=0, help="CUDA device ordinal (default: 0)")
    parser.add_argument(
        "--buf-bytes",
        type=int,
        default=16 * 1024 * 1024,
        help="Size in bytes of each synthetic zero-initialized device buffer (default: 16 MiB)",
    )
    parser.add_argument(
        "--num-args",
        type=int,
        default=16,
        help="Number of synthetic device-pointer arguments when ELF param metadata is absent",
    )
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    kernel_name = args.kernel or cfg["kernel"]
    grid = cfg["grid"]
    block = cfg["block"]
    dsmem = int(cfg.get("dynamic_shared_memory_bytes", 0))
    iters = args.iters if args.iters is not None else int(cfg.get("iters", 20))
    warmup = args.warmup if args.warmup is not None else int(cfg.get("warmup", 5))
    params = cfg.get("params") or []

    cubin_path = args.cubin
    if cubin_path is None:
        if cfg.get("cubin_missing"):
            print(
                f"error: CUBIN was not embedded in the capture for {kernel_name}.\n"
                f"{cfg.get('cubin_instructions', 'Pass --cubin /path/to/kernel.cubin.')}",
                file=sys.stderr,
            )
            return 2
        cubin_path = args.config.parent / cfg.get("cubin_file", "kernel.cubin")

    if not cubin_path.is_file():
        print(
            f"error: CUBIN file not found: {cubin_path}\n"
            "Pass --cubin /path/to/kernel.cubin to replay this kernel.",
            file=sys.stderr,
        )
        return 2

    cubin_bytes = cubin_path.read_bytes()
    lib = load_libcuda()
    bind_driver_api(lib)

    cu_check(lib, lib.cuInit(0), "cuInit")
    dev = ctypes.c_int(0)
    cu_check(lib, lib.cuDeviceGet(ctypes.byref(dev), args.device), "cuDeviceGet")

    ctx = ctypes.c_void_p()
    cu_check(lib, lib.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate_v2")

    mod = ctypes.c_void_p()
    dev_ptrs = []
    ev_start = ctypes.c_void_p()
    ev_stop = ctypes.c_void_p()
    try:
        cubin_buf = ctypes.create_string_buffer(cubin_bytes, len(cubin_bytes))
        cu_check(lib, lib.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(cubin_buf, ctypes.c_void_p)), "cuModuleLoadData")

        func = ctypes.c_void_p()
        cu_check(
            lib,
            lib.cuModuleGetFunction(ctypes.byref(func), mod, kernel_name.encode("utf-8")),
            "cuModuleGetFunction",
        )
        if dsmem > 49152:
            cu_check(
                lib,
                lib.cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dsmem),
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )

        kernel_params, _keepalive, dev_ptrs = build_synthetic_args(lib, params, args.num_args, args.buf_bytes)

        gx, gy, gz = (max(int(v), 1) for v in grid)
        bx, by, bz = (max(int(v), 1) for v in block)

        for _ in range(warmup):
            cu_check(
                lib,
                lib.cuLaunchKernel(func, gx, gy, gz, bx, by, bz, dsmem, None, kernel_params, None),
                "cuLaunchKernel(warmup)",
            )
        cu_check(lib, lib.cuCtxSynchronize(), "cuCtxSynchronize(warmup)")

        cu_check(lib, lib.cuEventCreate(ctypes.byref(ev_start), CU_EVENT_DEFAULT), "cuEventCreate(start)")
        cu_check(lib, lib.cuEventCreate(ctypes.byref(ev_stop), CU_EVENT_DEFAULT), "cuEventCreate(stop)")

        samples_ms = []
        t0 = time.perf_counter()
        for _ in range(iters):
            cu_check(lib, lib.cuEventRecord(ev_start, None), "cuEventRecord(start)")
            cu_check(
                lib,
                lib.cuLaunchKernel(func, gx, gy, gz, bx, by, bz, dsmem, None, kernel_params, None),
                "cuLaunchKernel",
            )
            cu_check(lib, lib.cuEventRecord(ev_stop, None), "cuEventRecord(stop)")
            cu_check(lib, lib.cuEventSynchronize(ev_stop), "cuEventSynchronize")
            elapsed = ctypes.c_float(0.0)
            cu_check(lib, lib.cuEventElapsedTime(ctypes.byref(elapsed), ev_start, ev_stop), "cuEventElapsedTime")
            samples_ms.append(float(elapsed.value))
        wall_ms = (time.perf_counter() - t0) * 1000.0

        mean_ms = sum(samples_ms) / len(samples_ms)
        print(
            json.dumps(
                {
                    "kernel": kernel_name,
                    "grid": [gx, gy, gz],
                    "block": [bx, by, bz],
                    "dynamic_shared_memory_bytes": dsmem,
                    "warmup": warmup,
                    "iters": iters,
                    "mean_ms": round(mean_ms, 6),
                    "min_ms": round(min(samples_ms), 6),
                    "max_ms": round(max(samples_ms), 6),
                    "wall_ms": round(wall_ms, 6),
                },
                indent=2,
            )
        )
        return 0
    finally:
        if ev_start.value:
            lib.cuEventDestroy_v2(ev_start)
        if ev_stop.value:
            lib.cuEventDestroy_v2(ev_stop)
        for dptr in dev_ptrs:
            if dptr.value:
                lib.cuMemFree_v2(dptr)
        if mod.value:
            lib.cuModuleUnload(mod)
        if ctx.value:
            lib.cuCtxDestroy_v2(ctx)


if __name__ == "__main__":
    raise SystemExit(main())
`

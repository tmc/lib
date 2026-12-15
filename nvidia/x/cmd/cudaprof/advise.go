package main

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/iteration"
)

func runAdviseCommand(rawArgs []string) error {
	agentMode := hasAgentFormatArg(rawArgs)
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		if agentMode {
			return &exitCodeError{Code: diff.ExitUsage, Err: err}
		}
		return err
	}
	opts, err := parseAdviseArgs(args)
	if err != nil {
		if agentMode || opts.format == "agent" || opts.format == "facts" {
			return &exitCodeError{Code: diff.ExitUsage, Err: err}
		}
		return err
	}
	if opts.format == "agent" || opts.format == "facts" {
		return runAdviseAgent(opts, limits, os.Stdout)
	}
	opts.familyMap, err = advise.ReadFamilyMap(advise.ResolveFamilyMapPath(opts.familyMapPath))
	if err != nil {
		return fmt.Errorf("advise: %w", err)
	}
	if opts.codeSizeBytes > 0 && (isCodeFile(opts.capture) || len(opts.ranks) > 0 || opts.iterationMarker != "" || opts.base != "") {
		return errors.New("-code-size-bytes requires a single capture without iteration analysis or comparison")
	}
	inputs := append([]string{opts.capture}, opts.ranks...)
	if isCodeFile(opts.capture) {
		cap, err := readCodeCapture(inputs)
		if err != nil {
			return fmt.Errorf("advise: %w", err)
		}
		report, err := advise.AnalyzeWithOptions(cap, advise.Options{
			DeviceOverride:     opts.device,
			FamilyMap:          opts.familyMap,
			CalibrationLedger:  opts.calibrationLedger,
			DisableCalibration: opts.noCalibration,
		})
		if err != nil {
			return fmt.Errorf("analyze code: %w", err)
		}
		return printAdvice(report, opts)
	}
	if len(opts.ranks) > 0 {
		return adviseRanks(opts, limits)
	}
	if opts.perProcess {
		return adviseProcesses(opts, limits)
	}

	path, err := filepath.Abs(opts.capture)
	if err != nil {
		return err
	}
	cap, err := readCapturePathLimits(path, limits)
	if err != nil {
		return fmt.Errorf("read capture: %w", err)
	}

	if !opts.codeSizeSet && opts.iterationMarker == "" && opts.base == "" {
		arch, _, _ := resolveArch(cap, "")
		if cap.SystemInfo != nil && cap.SystemInfo.SMArch != "" {
			arch = cap.SystemInfo.SMArch
		}
		if arch == "" && opts.device != "" {
			if p, err := devicetable.LookupDeviceName(opts.device); err == nil {
				arch = p.Target
			} else if p, err := devicetable.LookupProfile(opts.device); err == nil {
				arch = p.Target
			}
		}
		opts.codeSizeBytes = adviseCodeSizeThreshold(arch)
	}
	if opts.selectsWindow() {
		report, err := analyzeAdviseWindow(cap, opts)
		if err != nil {
			return fmt.Errorf("advise: %w", err)
		}
		if opts.base != "" {
			if err := adviseAgainstBase(report, cap, path, opts, limits); err != nil {
				return fmt.Errorf("advise: %w", err)
			}
		}
		return printAdvice(report, opts)
	}

	report, err := advise.AnalyzeWithOptions(cap, advise.Options{
		MaxTextBytes:       opts.codeSizeBytes,
		DeviceOverride:     opts.device,
		FamilyMap:          opts.familyMap,
		CalibrationLedger:  opts.calibrationLedger,
		DisableCalibration: opts.noCalibration,
	})
	if err != nil {
		return fmt.Errorf("analyze capture: %w", err)
	}
	if opts.iterationMarker != "" {
		if err := adviseIterations(report, cap, opts); err != nil {
			return fmt.Errorf("advise: %w", err)
		}
	} else if opts.base == "" {
		adviseSteadyWindow(report, path, opts, limits)
	}
	if opts.base != "" {
		if err := adviseAgainstBase(report, cap, path, opts, limits); err != nil {
			return fmt.Errorf("advise: %w", err)
		}
	}
	// After the iteration and base findings, which hold idle rules too.
	report.AddCotenants(captureIsolation(cap).Cotenants)
	if opts.target != "" {
		if err := report.ProjectToWithOptions(cap, opts.target, advise.ProjectOptions{DeviceOverride: opts.device}); err != nil {
			return fmt.Errorf("advise: %w", err)
		}
	}
	return printAdvice(report, opts)
}

// isCodeFile reports whether name is compiled code rather than a capture:
// a cubin, SASS or PTX file, or a ptxas -v report.
func isCodeFile(name string) bool {
	base := strings.ToLower(filepath.Base(name))
	switch filepath.Ext(base) {
	case ".cubin", ".sass", ".ptx":
		return true
	}
	return strings.Contains(base, "ptxas")
}

// readCodeCapture assembles a compile-only capture from code files, which
// advise reads the way it reads the code tiers of a capture of a run. It is
// how a kernel compiled for a target with no device here -- sm_103a on a
// GB10 host -- gets register, shared memory, spill, instruction-class and
// occupancy findings.
func readCodeCapture(paths []string) (*cudaprof.Capture, error) {
	cap := &cudaprof.Capture{Files: map[string][]byte{}}
	for _, p := range paths {
		if !isCodeFile(p) {
			return nil, fmt.Errorf("%s: not a .cubin, .sass, .ptx or ptxas report; code files and captures cannot be mixed", p)
		}
		data, err := os.ReadFile(p)
		if err != nil {
			return nil, err
		}
		name := filepath.Base(p)
		if _, dup := cap.Files[name]; dup {
			return nil, fmt.Errorf("%s: two code files named %s", p, name)
		}
		cap.Files[name] = data
		var role *string
		switch strings.ToLower(filepath.Ext(name)) {
		case ".cubin":
			role = &cap.Code.CUBIN
		case ".sass":
			role = &cap.Code.SASS
		case ".ptx":
			role = &cap.Code.PTX
		}
		if role != nil {
			if *role != "" {
				return nil, fmt.Errorf("%s: more than one %s file", p, filepath.Ext(name))
			}
			*role = name
		}
	}
	return cap, nil
}

// adviseRanks analyzes the captures of several ranks of one job together.
func adviseRanks(opts adviseOptions, limits cudaprof.Limits) error {
	var epDist *advise.EPDistribution
	if opts.epDistribution != "" {
		var err error
		epDist, err = advise.ReadEPDistribution(opts.epDistribution)
		if err != nil {
			return fmt.Errorf("advise: %w", err)
		}
	}
	var ranks []advise.Rank
	for _, name := range append([]string{opts.capture}, opts.ranks...) {
		path, err := filepath.Abs(name)
		if err != nil {
			return err
		}
		cap, err := readCapturePathLimits(path, limits)
		if err != nil {
			return fmt.Errorf("read capture %s: %w", name, err)
		}
		ranks = append(ranks, advise.Rank{Name: strings.TrimSuffix(filepath.Base(name), filepath.Ext(name)), Capture: cap})
	}
	report, err := advise.AnalyzeRanksWithOptions(ranks, advise.RankOptions{
		Alignment:      opts.align,
		EPDistribution: epDist,
	})
	if err != nil {
		return fmt.Errorf("advise: %w", err)
	}
	return printAdvice(report, opts)
}

// adviseProcesses analyzes the process generations of one capture, such as
// the tensor-parallel workers of a server, as the ranks of one job.
func adviseProcesses(opts adviseOptions, limits cudaprof.Limits) error {
	var epDist *advise.EPDistribution
	if opts.epDistribution != "" {
		var err error
		epDist, err = advise.ReadEPDistribution(opts.epDistribution)
		if err != nil {
			return fmt.Errorf("advise: %w", err)
		}
	}
	path, err := filepath.Abs(opts.capture)
	if err != nil {
		return err
	}
	cap, err := readCapturePathLimits(path, limits)
	if err != nil {
		return fmt.Errorf("read capture: %w", err)
	}
	ranks, err := processRanks(cap, opts.rankPattern, os.Stderr)
	if err != nil {
		return fmt.Errorf("advise: %w", err)
	}
	if opts.window.spec != "" {
		keep, err := processWindow(cap, opts.window, os.Stderr)
		if err != nil {
			return fmt.Errorf("advise: %w", err)
		}
		for i := range ranks {
			ranks[i].Keep = keep
		}
	}
	report, err := advise.AnalyzeRanksWithOptions(ranks, advise.RankOptions{
		Alignment:      opts.align,
		EPDistribution: epDist,
	})
	if err != nil {
		return fmt.Errorf("advise: %w", err)
	}
	return printAdvice(report, opts)
}

func printAdvice(report *advise.Report, opts adviseOptions) error {
	if opts.format == "json" {
		// -limit governs how much the markdown report prints, not how much
		// the tool knows. The summary counts every finding, so one format has
		// to be able to reach every finding; JSON is it. Truncating here left
		// the counted remainder unreachable by any flag combination.
		out, err := report.JSON()
		if err != nil {
			return err
		}
		fmt.Println(out)
		return nil
	}

	fmt.Print(report.MarkdownWithLimit(opts.limit))
	return nil
}

const adviseUsage = "usage: cudaprof advise [-e] [-limit N] [--format=json|markdown|agent|facts] [-code-size-bytes N] [-device PRODUCT] [-target sm_103a|gb300] [-family-map families.tsv] [-calibration-ledger FILE] [-no-calibration] [-base|-baseline base.pprof [-prev prev.pprof] [-ops default|ds4|ops.txt] [-phase i]] [--parity-receipt FILE] [--mem-floor-gib N] [-iteration-marker RE [-nvtx] [-skip-iterations N] [-expect-markers N]] [-window NAME [-name-windows a,b] [-window-file FILE]] [-warmup-until RE | -warmup-ms N] capture.pprof\n       cudaprof advise [-e] [-limit N] [--format=json|markdown] [-align collective|clock] [-ep-distribution FILE] rank0.pprof rank1.pprof...\n       cudaprof advise [-e] [-limit N] [--format=json|markdown] [-align clock|collective] -per-process [-rank-pattern RE] [-ep-distribution FILE] capture.pprof\n       cudaprof advise [-e] [-limit N] [--format=json|markdown] [-device PRODUCT] [-calibration-ledger FILE] [-no-calibration] kernels.sass|.cubin|.ptx [kernels.ptxas.txt]"

type adviseOptions struct {
	codeSizeBytes uint64
	codeSizeSet   bool
	format        string
	limit         int
	capture       string

	// ranks are the captures after the first, which select a multi-rank
	// analysis aligned by align.
	ranks          []string
	align          advise.Alignment
	epDistribution string

	// perProcess analyzes each process generation of one capture as a
	// rank, named by rankPattern when it is set.
	perProcess  bool
	rankPattern *regexp.Regexp

	// target names a device to project the step onto, and device supplies an
	// explicit source device override/fallback when capture provenance is
	// missing or explicitly overridden.
	target string
	device string

	// base, prev, ops and phase select a comparison against a base capture.
	base              string
	prev              string
	parityReceipt     string
	memFloorGiB       *float64
	ops               string
	familyMapPath     string
	familyMap         *advise.FamilyMap
	calibrationLedger string
	noCalibration     bool
	phase             int
	window            windowFlags
	warmup            *gapOptions

	// iterationMarker, when set, adds the findings of cudaprof iterations
	// run with the same flags.
	iterationMarker string
	nvtx            bool
	skipIterations  int
	expectMarkers   int
}

func (opts adviseOptions) selectsWindow() bool {
	return opts.window.spec != "" || opts.warmup != nil || opts.phase >= 0
}

// parseAdviseArgs parses advise's flags, each spelled with one dash or two
// and taking its value as -flag=v or -flag v.
func parseAdviseArgs(args []string) (adviseOptions, error) {
	opts := adviseOptions{limit: advise.DefaultLimit, phase: -1, skipIterations: 1, align: advise.AlignCollective}
	var warmupMS, warmupUntil, alignSet bool
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if !strings.HasPrefix(arg, "-") {
			if opts.capture != "" {
				opts.ranks = append(opts.ranks, arg)
				continue
			}
			opts.capture = arg
			continue
		}
		name, val, hasVal := strings.Cut(strings.TrimPrefix(strings.TrimPrefix(arg, "-"), "-"), "=")
		value := func() (string, error) {
			if hasVal {
				return val, nil
			}
			if i+1 >= len(args) {
				return "", fmt.Errorf("flag -%s requires an argument", name)
			}
			i++
			return args[i], nil
		}
		intValue := func() (int, error) {
			v, err := value()
			if err != nil {
				return 0, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return 0, fmt.Errorf("invalid -%s value: %s", name, v)
			}
			return n, nil
		}
		var err error
		switch {
		case !hasVal && (name == "json" || name == "markdown"):
			opts.format = name
		case name == "format":
			var v string
			v, err = value()
			if err == nil {
				switch v {
				case "json", "markdown", "agent", "facts":
					opts.format = v
				default:
					err = fmt.Errorf("invalid -format %q: want json, markdown, agent, or facts", v)
				}
			}
		case !hasVal && (name == "e" || name == "all"):
			opts.limit = 0
		case name == "limit" || name == "n":
			opts.limit, err = intValue()
		case name == "base" || name == "baseline":
			opts.base, err = value()
		case name == "prev":
			opts.prev, err = value()
			if err == nil && strings.TrimSpace(opts.prev) == "" {
				err = errors.New("empty -prev path")
			}
		case name == "parity-receipt":
			opts.parityReceipt, err = value()
			if err == nil && strings.TrimSpace(opts.parityReceipt) == "" {
				err = errors.New("empty -parity-receipt path")
			}
		case name == "mem-floor-gib":
			var v string
			v, err = value()
			if err == nil {
				n, e := strconv.ParseFloat(v, 64)
				if e != nil || math.IsNaN(n) || math.IsInf(n, 0) || n < 0 {
					err = fmt.Errorf("invalid -mem-floor-gib %q", v)
				} else {
					opts.memFloorGiB = &n
				}
			}
		case name == "ops":
			opts.ops, err = value()
		case name == "family-map":
			opts.familyMapPath, err = value()
			if err == nil && strings.TrimSpace(opts.familyMapPath) == "" {
				err = errors.New("empty -family-map path")
			}
		case name == "calibration-ledger":
			opts.calibrationLedger, err = value()
			if err == nil && strings.TrimSpace(opts.calibrationLedger) == "" {
				err = errors.New("empty -calibration-ledger path")
			}
		case !hasVal && name == "no-calibration":
			opts.noCalibration = true
		case name == "phase":
			opts.phase, err = intValue()
			if err == nil && opts.phase < 0 {
				err = fmt.Errorf("invalid -phase %d", opts.phase)
			}
		case name == "code-size-bytes":
			opts.codeSizeSet = true
			var v string
			v, err = value()
			if err == nil {
				opts.codeSizeBytes, err = strconv.ParseUint(v, 10, 64)
				if err != nil {
					err = fmt.Errorf("invalid -code-size-bytes value %q", v)
				}
			}
		case name == "window":
			opts.window.spec, err = value()
			if err == nil && opts.window.spec == "" {
				err = errors.New("empty -window name")
			}
		case name == "name-windows":
			opts.window.names, err = value()
		case name == "window-file":
			opts.window.file, err = value()
		case name == "warmup-ms":
			warmupMS = true
			v, e := value()
			err = e
			if err == nil {
				n, e := strconv.ParseFloat(v, 64)
				if e != nil || math.IsNaN(n) || math.IsInf(n, 0) || n < 0 || n >= float64(math.MaxInt64)/1e6 {
					err = fmt.Errorf("invalid -warmup-ms %q", v)
				} else {
					opts.warmup = &gapOptions{warmupMS: n}
				}
			}
		case name == "warmup-until":
			warmupUntil = true
			v, e := value()
			err = e
			if err == nil {
				_, err = regexp.Compile(v)
				if v == "" {
					err = errors.New("empty -warmup-until pattern")
				}
				opts.warmup = &gapOptions{warmupUntil: v}
			}
		case name == "iteration-marker":
			opts.iterationMarker, err = value()
		case !hasVal && name == "nvtx":
			opts.nvtx = true
		case name == "skip-iterations":
			opts.skipIterations, err = intValue()
		case name == "expect-markers":
			opts.expectMarkers, err = intValue()
		case name == "target":
			opts.target, err = value()
		case name == "device":
			opts.device, err = value()
			if err == nil && strings.TrimSpace(opts.device) == "" {
				err = errors.New("empty -device value")
			}
		case name == "align":
			var v string
			v, err = value()
			opts.align = advise.Alignment(v)
			alignSet = true
		case name == "ep-distribution":
			opts.epDistribution, err = value()
			if err == nil && opts.epDistribution == "" {
				err = errors.New("empty -ep-distribution path")
			}
		case !hasVal && name == "per-process":
			opts.perProcess = true
		case name == "rank-pattern":
			var v string
			v, err = value()
			if err == nil {
				opts.rankPattern, err = regexp.Compile(v)
				if err == nil && v == "" {
					err = errors.New("empty -rank-pattern")
				}
			}
		default:
			return opts, fmt.Errorf("unknown flag: %s", arg)
		}
		if err != nil {
			return opts, err
		}
	}
	if opts.capture == "" {
		return opts, errors.New(adviseUsage)
	}
	if opts.iterationMarker == "" && (opts.nvtx || opts.skipIterations != 1 || opts.expectMarkers != 0) {
		return opts, errors.New("-nvtx, -skip-iterations and -expect-markers need -iteration-marker")
	}
	if opts.skipIterations < 0 {
		return opts, fmt.Errorf("invalid -skip-iterations %d", opts.skipIterations)
	}
	if len(opts.ranks) > 0 && (opts.base != "" || opts.iterationMarker != "" || opts.target != "") {
		return opts, errors.New("-base, -iteration-marker and -target take one capture, not several ranks")
	}
	if len(opts.ranks) > 0 && !isCodeFile(opts.capture) && opts.device != "" {
		return opts, errors.New("-device takes one capture, not several ranks")
	}
	if opts.rankPattern != nil && !opts.perProcess {
		return opts, errors.New("-rank-pattern needs -per-process")
	}
	if opts.epDistribution != "" && len(opts.ranks) == 0 && !opts.perProcess {
		return opts, errors.New("-ep-distribution requires multiple ranks or -per-process")
	}
	if opts.perProcess && (len(opts.ranks) > 0 || isCodeFile(opts.capture) || opts.base != "" || opts.iterationMarker != "" || opts.target != "" || opts.device != "" || opts.warmup != nil || opts.phase >= 0) {
		return opts, errors.New("-per-process takes one capture, without -base, -iteration-marker, -target, -device, -phase or warmup selection")
	}
	if opts.perProcess && !alignSet {
		// The processes of one capture share a host and its CUPTI clock.
		opts.align = advise.AlignClock
	}
	if opts.align != advise.AlignCollective && opts.align != advise.AlignClock {
		return opts, fmt.Errorf("invalid -align %q: want collective or clock", opts.align)
	}
	if warmupMS && warmupUntil {
		return opts, errors.New("-warmup-ms and -warmup-until are exclusive")
	}
	if opts.window.spec != "" && opts.phase >= 0 {
		return opts, errors.New("-window and -phase are exclusive")
	}
	if opts.window.spec == "" && (opts.window.names != "" || opts.window.file != "") {
		return opts, errors.New("-name-windows and -window-file require -window")
	}
	if opts.base != "" && opts.window.spec != "" {
		return opts, errors.New("-window requires one capture without -base")
	}
	if !opts.perProcess && opts.selectsWindow() && (len(opts.ranks) > 0 || isCodeFile(opts.capture) || opts.iterationMarker != "" || opts.target != "" || opts.device != "") {
		return opts, errors.New("window, phase and warmup selection do not support ranks, code files, -iteration-marker, -target or -device")
	}
	if opts.base == "" && opts.ops != "" {
		return opts, errors.New("-ops selects a comparison and needs -base")
	}
	isAgentFmt := opts.format == "agent" || opts.format == "facts"
	if !isAgentFmt && (opts.prev != "" || opts.parityReceipt != "" || opts.memFloorGiB != nil) {
		return opts, errors.New("-prev, -parity-receipt and -mem-floor-gib require --format=agent or --format=facts")
	}
	if isAgentFmt && (len(opts.ranks) > 0 || opts.perProcess || isCodeFile(opts.capture) || opts.iterationMarker != "" || opts.selectsWindow() || opts.target != "") {
		return opts, errors.New("--format=agent and --format=facts support capture comparisons without ranks, -per-process, code files, -iteration-marker, window selection or -target")
	}
	return opts, nil
}

func hasAgentFormatArg(args []string) bool {
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if !strings.HasPrefix(arg, "-") {
			continue
		}
		name, val, hasVal := strings.Cut(strings.TrimPrefix(strings.TrimPrefix(arg, "-"), "-"), "=")
		if name != "format" {
			continue
		}
		if !hasVal && i+1 < len(args) {
			val = args[i+1]
		}
		if val == "agent" || val == "facts" {
			return true
		}
	}
	return false
}

// adviseIterations adds the per-iteration findings of a complete capture
// to report.
func adviseIterations(report *advise.Report, cap *cudaprof.Capture, opts adviseOptions) error {
	marker, err := regexp.Compile(opts.iterationMarker)
	if err != nil {
		return fmt.Errorf("-iteration-marker: %w", err)
	}
	_, records, err := decodeCompleteCapture(cap, 0, 0)
	if err != nil {
		return fmt.Errorf("iterations: %w", err)
	}
	r, err := iteration.Analyze(records, iteration.Options{Marker: marker, NVTX: opts.nvtx, Skip: opts.skipIterations, Expect: opts.expectMarkers})
	if err != nil {
		return fmt.Errorf("iterations: %w", err)
	}
	report.AddIterations(r)
	return nil
}

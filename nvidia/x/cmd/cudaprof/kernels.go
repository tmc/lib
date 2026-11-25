package main

import (
	"cmp"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/internal/capturefiles"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const kernelsUsage = "usage: cudaprof kernels [-grep RE] [-process PID | -rank NAME [-rank-pattern RE]] [-window NAME | -phase i] [-windows] [-name-windows a,b] [-window-file FILE] [-warmup-until=RE | -warmup-ms=N] [-per-step N|replays[:ID]|nvtx:NAME|kernel:RE] [-sort time|launches] [-arch ARCH] [-census FILE] [-ledger] [-templates] [-include-sampled] [-max-records=N] [-journal-bytes=N] [--capture-file-bytes=N] [--capture-total-bytes=N] [-json] capture.pprof"

// KernelStat is one kernel's launches inside a capture's window.
//
// SummedNanos adds up the launch durations. MeanNanos is SummedNanos /
// Launches rounded toward zero; MedianNanos, P90Nanos, MinNanos and MaxNanos
// are durations some launch had.
type KernelStat struct {
	Kernel            string               `json:"kernel"`
	Launches          int                  `json:"launches"`
	SummedNanos       int64                `json:"summed_ns"`
	ExclusiveNanos    int64                `json:"exclusive_ns"`
	MeanNanos         int64                `json:"mean_ns"`
	MedianNanos       int64                `json:"median_ns"`
	P90Nanos          int64                `json:"p90_ns"`
	MinNanos          int64                `json:"min_ns"`
	MaxNanos          int64                `json:"max_ns"`
	PerStep           *cudaprof.PerStep    `json:"per_step,omitempty"`
	Resources         KernelResources      `json:"resources"`
	Code              KernelCode           `json:"code"`
	Configs           []KernelConfigTiming `json:"configs,omitempty"`
	UnrecordedConfigs int                  `json:"unrecorded_configs,omitempty"`

	UnrecordedConfigSummedNanos    int64 `json:"unrecorded_config_summed_ns,omitempty"`
	UnrecordedConfigExclusiveNanos int64 `json:"unrecorded_config_exclusive_ns,omitempty"`
}

// KernelConfigTiming is the time attributed to launches of one configuration.
// SummedNanos includes overlapping launches. ExclusiveNanos uses the same
// partition as the kernel total.
type KernelConfigTiming struct {
	LaunchConfigCount
	SummedNanos    int64 `json:"summed_ns"`
	ExclusiveNanos int64 `json:"exclusive_ns"`
}

// KernelReport is the output of "cudaprof kernels".
type KernelReport struct {
	Validity Validity `json:"validity"`
	Capture  string   `json:"capture"`
	// CaptureSHA256 is the SHA-256 of the capture file, or empty for a
	// capture read from a directory.
	CaptureSHA256 string       `json:"capture_sha256,omitempty"`
	Side          *CompareSide `json:"window"`
	Grep          string       `json:"grep,omitempty"`
	// Sort is the order of Kernels: "time", by summed time, or "launches".
	Sort string `json:"sort"`
	// Steps is the step count -per-step resolved, which each kernel's
	// PerStep divides by.
	Steps   *StepCount   `json:"steps,omitempty"`
	Kernels []KernelStat `json:"kernels"`
	// Graphs measures the window's CUDA graph replays; see
	// kernelstat.Replay for why the device span and the kernel sum differ.
	Graphs []cudaprof.KernelStatGraph `json:"graph_replays,omitempty"`
	// Edges measures the overlap between consecutive nodes of each graph,
	// over its replays; see kernelstat.Edge.
	Edges []cudaprof.KernelStatEdge `json:"graph_edges,omitempty"`
	// Code is the distinct code the window and its steps ran.
	Code *KernelCodeReport `json:"code,omitempty"`
	// ModuleCode records the capture's effective module code budget/filter and
	// exact stored vs skipped counts/bytes, when recorded in capture status.
	ModuleCode *capturefiles.ModuleCodeAccounting `json:"module_code,omitempty"`
	// Arch is the architecture blocks per SM are computed for, and
	// ArchBasis where it came from: "capture provenance", "module images"
	// (what the code was built for) or "-arch". Both are empty when
	// nothing names one.
	Arch      string `json:"arch,omitempty"`
	ArchBasis string `json:"arch_basis,omitempty"`
	// Coverage says what the table does not show.
	Coverage []string `json:"coverage,omitempty"`
	// Cudaprof is the build that wrote this report. The build that made
	// the capture, and its agent, are in Side.
	Cudaprof buildStamp `json:"cudaprof"`
}

// kernelOptions are the options of "cudaprof kernels" compare does not share.
type kernelOptions struct {
	perStep string
	sort    string
	arch    string
	census  kernelCensus
}

// runKernelsCommand implements "cudaprof kernels".
func runKernelsCommand(rawArgs []string, stdout io.Writer) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return fmt.Errorf("kernels: %w", err)
	}
	opts := compareOptions{limits: limits, allowUnresolved: true}
	var kopts kernelOptions
	var grep, censusPath string
	var list, ledger bool
	var warmup gapOptions
	var wf windowFlags
	fs := flag.NewFlagSet("kernels", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&grep, "grep", "", "list only kernels whose match key matches `RE`")
	fs.IntVar(&opts.phase, "phase", -1, "index of the capture-range phase, required when the capture has several and -window names none")
	fs.BoolVar(&opts.json, "json", false, "write the report as JSON")
	fs.BoolVar(&opts.templates, "templates", false, "keep template arguments in kernel names")
	fs.BoolVar(&opts.includeSampled, "include-sampled", false, "count the launches a capture sampled for hardware counters, the profiler's own kernels and the time around them as workload")
	fs.Int64Var(&opts.maxRecords, "max-records", 0, fmt.Sprintf("maximum journal records to decode (default: the larger of %d and what the capture records)", controllerMaxJournalRecords))
	fs.Int64Var(&opts.journalBytes, "journal-bytes", 0, fmt.Sprintf("maximum decompressed bytes per journal (default: the larger of %d and what the capture records)", cudaprof.MaxCaptureInputBytes))
	fs.Float64Var(&warmup.warmupMS, "warmup-ms", 0, "start the window `N` ms after its first device activity, as gaps does")
	fs.StringVar(&warmup.warmupUntil, "warmup-until", "", "start the window at its first kernel matching `RE`, as gaps does")
	wf.register(fs)
	fs.BoolVar(&list, "windows", false, "list the windows -window can name, and exit")
	fs.StringVar(&kopts.perStep, "per-step", "", "also divide each kernel by the window's step count: `N`, replays, replays:ID (graph replays), nvtx:NAME (NVTX ranges) or kernel:RE (launches of a marker kernel)")
	fs.StringVar(&kopts.sort, "sort", "time", "order kernels by summed `time` or by launches")
	fs.StringVar(&kopts.arch, "arch", "", "compute blocks per SM for `ARCH` (sm_121, gb10, ...) when the capture does not record its device")
	fs.StringVar(&censusPath, "census", "", "kernelbudget census `file` (census.jsonl) to read registers and source hashes from when the capture lacks them")
	fs.BoolVar(&ledger, "ledger", false, "write one key=value line per kernel, with capture and source hashes")
	opts.rank.register(fs)
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, kernelsUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil
		}
		return fmt.Errorf("kernels: %w\n%s", err, kernelsUsage)
	}
	if fs.NArg() != 1 {
		return errors.New(kernelsUsage)
	}
	re, err := regexp.Compile(grep)
	if err != nil {
		return fmt.Errorf("kernels: -grep: %w", err)
	}
	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	opts.rank.noteSet(set, "")
	if err := opts.rank.validate(""); err != nil {
		return fmt.Errorf("kernels: %w", err)
	}
	switch {
	case set["warmup-ms"] && set["warmup-until"]:
		return errors.New("kernels: -warmup-ms and -warmup-until are exclusive")
	case set["warmup-ms"] && warmup.warmupMS < 0:
		return fmt.Errorf("kernels: invalid -warmup-ms %g", warmup.warmupMS)
	case set["warmup-until"] && warmup.warmupUntil == "":
		return errors.New("kernels: empty -warmup-until pattern")
	case set["warmup-until"]:
		if _, err := regexp.Compile(warmup.warmupUntil); err != nil {
			return fmt.Errorf("kernels: -warmup-until: %w", err)
		}
	}
	if set["warmup-ms"] || set["warmup-until"] {
		opts.warmup = &warmup
	}
	if set["max-records"] && opts.maxRecords <= 0 {
		return fmt.Errorf("kernels: invalid -max-records %d", opts.maxRecords)
	}
	if set["journal-bytes"] && opts.journalBytes <= 0 {
		return fmt.Errorf("kernels: invalid -journal-bytes %d", opts.journalBytes)
	}
	if kopts.sort != "time" && kopts.sort != "launches" {
		return fmt.Errorf("kernels: -sort is time or launches, not %q", kopts.sort)
	}
	if ledger && opts.json {
		return errors.New("kernels: -ledger and -json are exclusive")
	}
	if opts.window, err = wf.request(!list); err != nil {
		return fmt.Errorf("kernels: %w", err)
	}
	if censusPath != "" {
		if kopts.census, err = readCensus(censusPath); err != nil {
			return fmt.Errorf("kernels: -census: %w", err)
		}
	}
	path, err := filepath.Abs(fs.Arg(0))
	if err != nil {
		return err
	}
	cap, err := readCapturePathLimits(path, opts.limits)
	if err != nil {
		return fmt.Errorf("kernels: read capture %s: %w", path, err)
	}
	if list {
		if opts.rank.active() {
			if cap, _, err = filterCaptureByRank(cap, opts.rank); err != nil {
				return fmt.Errorf("kernels: %w", err)
			}
		}
		l, err := listWindows(cap, opts)
		if err != nil {
			return fmt.Errorf("kernels: %w", err)
		}
		l.Capture = path
		if opts.json {
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			return enc.Encode(l)
		}
		return l.write(stdout)
	}
	r, err := kernelReport(cap, re, opts, kopts)
	if err != nil {
		return fmt.Errorf("kernels: %w", err)
	}
	r.Capture, r.Grep = path, grep
	if r.CaptureSHA256, err = captureSHA256(path); err != nil {
		return fmt.Errorf("kernels: %w", err)
	}
	switch {
	case opts.json:
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(r)
	case ledger:
		return r.writeLedger(stdout)
	}
	return r.write(stdout)
}

// captureSHA256 returns the SHA-256 of a capture file, or "" for a capture
// read from a directory.
func captureSHA256(path string) (string, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	if fi.IsDir() {
		return "", nil
	}
	return fileSHA256(path)
}

// kernelReport measures cap's window, as compare measures a side, and
// returns the kernels whose match key re matches.
//
// The per-launch statistics come from package kernelstat over the records
// inside the window; the exclusive time comes from the partition compare
// makes. The two count launches and sum durations independently, and a
// disagreement between them is an error rather than a row.
func kernelReport(cap *cudaprof.Capture, re *regexp.Regexp, opts compareOptions, kopts kernelOptions) (*KernelReport, error) {
	side, records, err := openCompareSide(cap, opts)
	if err != nil {
		return nil, err
	}
	if err := timeline.CheckSingleProcess(records, "kernels"); err != nil {
		return nil, err
	}
	if err := side.measure(records, nil, nil, opts); err != nil {
		return nil, err
	}
	sel := side.selection()
	inside, _, outside, err := sel.Activities(records.Activities)
	if err != nil {
		return nil, err
	}
	key := func(name string) string {
		op, _ := opRules(nil).kernelOp(opKey(name, opts.templates))
		return op
	}
	stats, err := cudaprof.Kernels(inside, key)
	if err != nil {
		return nil, err
	}
	if kopts.sort == "launches" {
		cudaprof.ByLaunches(stats)
	}
	r := &KernelReport{Validity: BuildValidity(cap), Side: side, Sort: cmp.Or(kopts.sort, "time"), Kernels: []KernelStat{}, Cudaprof: currentBuild()}
	if r.Arch, r.ArchBasis, err = resolveArch(cap, kopts.arch); err != nil {
		return nil, err
	}
	if kopts.perStep != "" {
		if r.Steps, err = countSteps(kopts.perStep, sel, inside, records); err != nil {
			return nil, err
		}
	}
	ids := identify(inside, key)
	resolver := newResourceResolver(cap, r.Arch, kopts.census)
	codeOf := resolver.codeSizes()
	reuse := cudaprof.ReuseDistances(inside, codeOf)
	uneven := 0
	for _, st := range stats {
		t, l := side.ops[st.Kernel], side.launches[st.Kernel]
		if t == nil || l == nil || t.launches != st.Launches || t.summed != st.SumNanos {
			return nil, fmt.Errorf("kernel %s: per-launch statistics count %d launches and %d ns, the window partition another", st.Kernel, st.Launches, st.SumNanos)
		}
		if !re.MatchString(st.Kernel) {
			continue
		}
		slices.Sort(l.durations)
		k := KernelStat{
			Kernel:            st.Kernel,
			Launches:          st.Launches,
			SummedNanos:       st.SumNanos,
			ExclusiveNanos:    t.exclusive,
			MeanNanos:         t.mean(),
			MedianNanos:       st.MedianNanos,
			P90Nanos:          cudaprof.NearestRank(l.durations, 90),
			MinNanos:          st.MinNanos,
			MaxNanos:          st.MaxNanos,
			Resources:         resolver.resolve(st.Resources, ids[st.Kernel]),
			Code:              resolver.code(ids[st.Kernel]),
			UnrecordedConfigs: l.unrecorded.launches,

			UnrecordedConfigSummedNanos:    l.unrecorded.summed,
			UnrecordedConfigExclusiveNanos: l.unrecorded.exclusive,
		}
		for _, count := range l.configCounts() {
			timing := l.configs[count.LaunchConfig]
			k.Configs = append(k.Configs, KernelConfigTiming{count, timing.summed, timing.exclusive})
		}
		if name, ok := only(ids[st.Kernel].names); ok {
			if module, ok := only(ids[st.Kernel].modules); ok {
				if ru, ok := reuse[codeOf(timeline.Activity{Name: name, Module: module}).ID]; ok && ru.Reuses > 0 {
					k.Code.Reuse = &ru
				}
			}
		}
		if r.Steps != nil {
			per, err := st.PerStep(r.Steps.Steps)
			if err != nil {
				return nil, err
			}
			if r.Steps.AcceptedTokens != nil && *r.Steps.AcceptedTokens > 0 {
				per = per.WithAcceptedTokens(st.SumNanos, *r.Steps.AcceptedTokens)
			}
			k.PerStep = &per
			if !per.Whole {
				uneven++
			}
		}
		r.Kernels = append(r.Kernels, k)
	}
	if len(stats) != len(side.ops) {
		return nil, fmt.Errorf("per-launch statistics hold %d kernels, the window partition %d", len(stats), len(side.ops))
	}
	var envelopes []timeline.Activity
	for _, g := range records.Graphs {
		if sel.Place(g.Start, g.End) == cudaprof.Inside {
			envelopes = append(envelopes, g)
		}
	}
	replays, err := cudaprof.Replays(inside, envelopes)
	switch {
	case errors.Is(err, cudaprof.ErrUnseparated):
		r.Coverage = append(r.Coverage, "graph replays are not listed: "+err.Error())
	case err != nil:
		return nil, err
	default:
		r.Graphs = cudaprof.Graphs(replays)
	}
	nodes, err := cudaprof.Nodes(inside)
	if err != nil && !errors.Is(err, cudaprof.ErrUnseparated) {
		return nil, err
	}
	switch r.Edges, err = cudaprof.Edges(nodes); {
	case errors.Is(err, cudaprof.ErrUnordered):
		r.Coverage = append(r.Coverage, "graph node overlap is given per replay only, not per edge: "+err.Error())
	case err != nil:
		return nil, err
	}
	r.Code = codeReport(inside, nodes, sel, records, kopts.perStep, codeOf)
	r.ModuleCode = capturefiles.ReadModuleCodeAccounting(cap)
	r.Coverage = append(r.Coverage, r.coverage(cap, stats, outside, uneven, records)...)
	return r, nil
}

// coverage says what the report's table does not show. stats is every
// kernel of the window, whatever -grep kept.
func (r *KernelReport) coverage(cap *cudaprof.Capture, stats []cudaprof.Stat, outside, uneven int, records timeline.Records) []string {
	var notes []string
	if mc := r.ModuleCode; mc != nil && (mc.SkippedByBudgetModules > 0 || mc.SkippedByFilterModules > 0) {
		notes = append(notes, "module code coverage: "+capturefiles.DescribeModuleCodeAccounting(mc))
	} else if missing := capturefiles.MissingModuleCode(cap); len(missing) > 0 {
		notes = append(notes, "code not captured for "+capturefiles.DescribeMissingCode(missing))
	}
	s := r.Side
	hidden, hiddenReplays := int64(0), 0
	for _, g := range r.Graphs {
		if n := g.Replays - g.Resolved; n > 0 {
			hiddenReplays += n
		}
	}
	hidden = s.UnresolvedNanos
	if hidden > 0 || hiddenReplays > 0 {
		notes = append(notes, fmt.Sprintf("%d graph replay(s) covering %d ns are known only by their envelope (graph trace mode %s): CUPTI reports such a replay as one record with no kernels, so every kernel inside it is missing from the table and from every total. Capture with --graph-trace=node to list them.",
			hiddenReplays, hidden, s.graphTraceModeString()))
	}
	notes = append(notes, s.SetAside.notes()...)
	if s.EdgeStraddlers > 0 {
		notes = append(notes, fmt.Sprintf("%d device record(s) cross a window edge and are counted in no window; synchronize before closing a window so its last kernels end inside it.", s.EdgeStraddlers))
	}
	if s.Selection != nil && outside > 0 {
		notes = append(notes, fmt.Sprintf("%d device record(s) lie outside the selected window and are not counted.", outside))
	}
	if r.ArchBasis == "module images" {
		notes = append(notes, fmt.Sprintf("blk/SM is computed for %s, the architecture the module images were built for; the capture does not record its device, and a later device of the family runs the same images. Name the device with -arch.", r.Arch))
	}
	if s.Memsets != nil && !*s.Memsets {
		notes = append(notes, "memset activity was not collected; a memset reads as idle.")
	}
	if records.UnpairedMarkers > 0 && s.Selection != nil {
		notes = append(notes, fmt.Sprintf("%d NVTX marker(s) found no partner; a range still open when the capture ended is not a window.", records.UnpairedMarkers))
	}
	if uneven > 0 {
		notes = append(notes, fmt.Sprintf("%d kernel(s), marked *, have a launch count that is not a multiple of the %d steps: they did not run the same number of times in every step.", uneven, r.Steps.Steps))
	}
	if len(stats) > 1 {
		byLaunches := slices.Clone(stats)
		cudaprof.ByLaunches(byLaunches)
		byTime := slices.Clone(stats)
		slices.SortStableFunc(byTime, func(a, b cudaprof.Stat) int { return cmp.Compare(b.SumNanos, a.SumNanos) })
		if top := byLaunches[0]; top.Kernel != byTime[0].Kernel {
			rank := slices.IndexFunc(byTime, func(st cudaprof.Stat) bool { return st.Kernel == top.Kernel }) + 1
			notes = append(notes, fmt.Sprintf("the most launched kernel, %s (%d launches), ranks %d of %d by summed time; -sort launches ranks by launch count.", top.Kernel, top.Launches, rank, len(stats)))
		}
	}
	return notes
}

func (r *KernelReport) write(w io.Writer) error {
	fmt.Fprintf(w, "capture %s\n        %s\n", r.Capture, r.Side.windowLine())
	fmt.Fprintf(w, "Validity:\n%s", r.Validity.FormatLines("  "))
	for _, note := range r.Coverage {
		fmt.Fprintf(w, "note: %s\n", note)
	}
	fmt.Fprintln(w, "ns. summed: raw launch durations added up; exclusive: each busy instant charged once, as compare does.")
	fmt.Fprintln(w, "mean, median, p90, min, max: duration of one launch. For a fast kernel read the median.")
	arch := "no architecture named"
	if r.Arch != "" {
		arch = fmt.Sprintf("%s, from %s", r.Arch, r.ArchBasis)
	}
	fmt.Fprintf(w, "regs: registers per thread; smem: static+dynamic shared memory bytes; blk/SM: resident blocks per SM (%s); unknown is never a default.\n", arch)
	fmt.Fprintln(w, "configs: distinct launch configurations, the most launched first; - when not recorded.")
	code := r.Code.known()
	if code {
		fmt.Fprintln(w, "code: bytes of the kernel's .text section in its module image; const: its constants, not part of code; reuse: other kernels' code launched between two launches (see code, below).")
	} else if r.Code != nil && r.Code.Window.Kernels > 0 {
		fmt.Fprintln(w, "code: unknown for every kernel of the window: the capture holds no module image with a .text section for any of them.")
	}
	head := "launches\tsummed\texclusive\tmean\tmedian\tp90\tmin\tmax\t"
	hasAccTok := r.Steps != nil && r.Steps.AcceptedTokens != nil && *r.Steps.AcceptedTokens > 0
	if r.Steps != nil {
		fmt.Fprintf(w, "steps: %d (%s); /step columns divide launches and summed ns by it.\n", r.Steps.Steps, r.Steps.Source)
		head += "launches/step\tns/step\t"
		if hasAccTok {
			head += "ns/acc_tok\t"
		}
	}
	order := "summed time; -sort launches ranks by launch count"
	if r.Sort == "launches" {
		order = "launch count"
	}
	fmt.Fprintf(w, "order: %s\n", order)
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	head += "regs\tsmem\tblk/SM\t"
	if code {
		head += "code\tconst\treuse median\treuse max\t"
	}
	fmt.Fprintln(tw, head+"configs\t  kernel")
	for _, k := range r.Kernels {
		configs := "-"
		if len(k.Configs) > 0 {
			configs = fmt.Sprintf("%d: %s", len(k.Configs), k.Configs[0].LaunchConfig)
		}
		fmt.Fprintf(tw, "%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t", k.Launches, k.SummedNanos, k.ExclusiveNanos,
			k.MeanNanos, k.MedianNanos, k.P90Nanos, k.MinNanos, k.MaxNanos)
		if p := k.PerStep; p != nil {
			mark := ""
			if !p.Whole {
				mark = "*"
			}
			fmt.Fprintf(tw, "%s%s\t%s\t", strconv.FormatFloat(p.Launches, 'g', 6, 64), mark, strconv.FormatFloat(p.SumNanos, 'f', 1, 64))
			if hasAccTok {
				if p.NSPerAcceptedToken != nil {
					fmt.Fprintf(tw, "%s\t", strconv.FormatFloat(*p.NSPerAcceptedToken, 'f', 1, 64))
				} else {
					fmt.Fprintf(tw, "-\t")
				}
			}
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t", k.Resources.RegistersPerThread, k.Resources.sharedCell(), k.Resources.blocksCell())
		if code {
			reuseMedian, reuseMax := k.Code.reuseCells()
			fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t", bytesCell(k.Code.TextBytes), bytesCell(k.Code.ConstantBytes), reuseMedian, reuseMax)
		}
		fmt.Fprintf(tw, "%s\t  %s\n", configs, k.Kernel)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	if err := r.writeGraphs(w); err != nil {
		return err
	}
	if err := r.writeEdges(w); err != nil {
		return err
	}
	return r.Code.write(w)
}

// writeGraphs prints the graph replay section.
func (r *KernelReport) writeGraphs(w io.Writer) error {
	if len(r.Graphs) == 0 {
		return nil
	}
	fmt.Fprintln(w, "\ngraph replays. device span: first node start to last node end of one replay (or its envelope).")
	fmt.Fprintln(w, "kernel sum: the node durations added up; busy: the time at least one node ran.")
	fmt.Fprintln(w, "overlap: kernel sum - busy, time the sum counts more than once because nodes ran together.")
	fmt.Fprintln(w, "idle: span - busy, time inside a replay with no node running. Over resolved replays,")
	fmt.Fprintln(w, "kernel sum = span + overlap - idle; the kernel columns cover resolved replays only.")
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "graph\treplays\tresolved\tnodes\tspan sum\tspan median\tkernel sum\tkernel sum median\tbusy\toverlap\tidle\t")
	for _, g := range r.Graphs {
		fmt.Fprintf(tw, "%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t\n", g.GraphID, g.Replays, g.Resolved, g.Nodes,
			g.SpanSumNanos, g.SpanMedianNanos, g.KernelSumNanos, g.KernelSumMedianNanos, g.KernelBusyNanos, g.KernelOverlapNanos, g.IdleNanos)
	}
	return tw.Flush()
}

// writeLedger writes one line for the capture and one per kernel, for a
// ledger that records what a kernel cost in which capture of which source,
// made by which cudaprof and agent. Every value is key=value with no spaces
// except the kernel name, which is quoted and last. The lines depend only
// on the capture and the flags, so two runs write the same bytes.
func (r *KernelReport) writeLedger(w io.Writer) error {
	unknown := func(s string) string {
		if s == "" {
			return "unknown"
		}
		return s
	}
	win := r.Side.Window
	switch {
	case r.Side.Selection != nil:
		win = r.Side.Selection.Spec
	case r.Side.PhaseIndex >= 0:
		win = fmt.Sprintf("phase%d", r.Side.PhaseIndex)
	}
	win = strings.ReplaceAll(win, " ", "_")
	// The first line is the capture: what made it, and the totals every
	// kernel line below is a part of. A -grep narrows the kernel lines and
	// not this one.
	s := r.Side
	coverage := "unknown"
	if s.WindowNanos > 0 {
		coverage = strconv.FormatFloat(float64(s.BusyNanos)/float64(s.WindowNanos), 'f', 4, 64)
	}
	made := fmt.Sprintf("capture_sha256=%s cudaprof_revision=%s agent_revision=%s", unknown(r.CaptureSHA256), unknown(s.CudaprofRevision), unknown(s.AgentRevision))
	if _, err := fmt.Fprintf(w, "cudaprof-ledger-capture window=%s window_ns=%d busy_ns=%d coverage=%s kernel_exclusive_ns=%d kernel_launches=%d unresolved_ns=%d %s report_revision=%s\n",
		win, s.WindowNanos, s.BusyNanos, coverage, s.KernelNanos, s.KernelCount, s.UnresolvedNanos, made, unknown(r.Cudaprof.Revision)); err != nil {
		return err
	}
	for _, k := range r.Kernels {
		var b strings.Builder
		fmt.Fprintf(&b, "cudaprof-ledger window=%s launches=%d sum_ns=%d exclusive_ns=%d mean_ns=%d median_ns=%d min_ns=%d max_ns=%d",
			win, k.Launches, k.SummedNanos, k.ExclusiveNanos, k.MeanNanos, k.MedianNanos, k.MinNanos, k.MaxNanos)
		if p := k.PerStep; p != nil {
			fmt.Fprintf(&b, " steps=%d launches_per_step=%s ns_per_step=%s", p.Steps,
				strconv.FormatFloat(p.Launches, 'g', 6, 64), strconv.FormatFloat(p.SumNanos, 'f', 1, 64))
			if p.NSPerAcceptedToken != nil {
				fmt.Fprintf(&b, " ns_per_accepted_token=%s", strconv.FormatFloat(*p.NSPerAcceptedToken, 'f', 1, 64))
			}
		}
		res := k.Resources
		field := func(r cudaprof.Resource) string {
			if r.Known && r.Varies {
				return "varies"
			}
			return r.String()
		}
		reuseMedian, reuseMax := k.Code.reuseCells()
		fmt.Fprintf(&b, " regs=%s smem_static=%s smem_dynamic=%s threads=%s blocks_per_sm=%s code_bytes=%s const_bytes=%s reuse_median_bytes=%s reuse_max_bytes=%s %s module_sha256=%s source_sha256=%s kernel=%q",
			field(res.RegistersPerThread), field(res.StaticSharedBytes), field(res.DynamicSharedBytes), field(res.ThreadsPerBlock),
			res.blocksCell(), bytesCell(k.Code.TextBytes), bytesCell(k.Code.ConstantBytes), reuseMedian, reuseMax, made, unknown(res.ModuleSHA256), unknown(res.SourceSHA256), k.Kernel)
		if _, err := fmt.Fprintln(w, b.String()); err != nil {
			return err
		}
	}
	return nil
}

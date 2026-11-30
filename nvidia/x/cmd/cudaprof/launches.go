package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"text/tabwriter"
	"unicode"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const launchesUsage = "usage: cudaprof launches [-window NAME|START:END [-name-windows a,b] [-window-file FILE]] [-per-process] [-process PID | -rank NAME] [-rank-pattern RE] [-top N] [-max-records=N] [-journal-bytes=N] [--capture-file-bytes=N] [--capture-total-bytes=N] [-json] capture.pprof"

// LaunchReport is the output of "cudaprof launches".
type LaunchReport struct {
	Capture     string                     `json:"capture"`
	Window      string                     `json:"window,omitempty"`
	WindowNanos int64                      `json:"window_nanos,omitempty"`
	WindowCount int                        `json:"window_count,omitempty"`
	Ranks       []timeline.LaunchBreakdown `json:"ranks"`
}

func runLaunchesCommand(rawArgs []string, stdout io.Writer) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return fmt.Errorf("launches: %w", err)
	}
	var (
		wf           windowFlags
		sel          rankSelector
		perProcess   bool
		top          int
		jsonOut      bool
		maxRecords   int64
		journalBytes int64
	)
	fs := flag.NewFlagSet("launches", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	wf.register(fs)
	sel.register(fs)
	fs.BoolVar(&perProcess, "per-process", false, "report each process generation with device activity as its own rank")
	fs.IntVar(&top, "top", 15, "maximum number of top eager (non-graphed) kernels to show per rank (0 for all)")
	fs.BoolVar(&jsonOut, "json", false, "write the report as JSON")
	fs.Int64Var(&maxRecords, "max-records", 0, fmt.Sprintf("maximum journal records to decode (default: the larger of %d and what the capture records)", controllerMaxJournalRecords))
	fs.Int64Var(&journalBytes, "journal-bytes", 0, fmt.Sprintf("maximum decompressed bytes per journal (default: the larger of %d and what the capture records)", cudaprof.MaxCaptureInputBytes))

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, launchesUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil
		}
		return fmt.Errorf("launches: %w\n%s", err, launchesUsage)
	}
	if fs.NArg() != 1 {
		return errors.New(launchesUsage)
	}
	if top < 0 {
		return fmt.Errorf("launches: invalid -top %d", top)
	}

	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	sel.noteSet(set, "")

	var rankPattern *regexp.Regexp
	if perProcess {
		if sel.processSet || sel.process != 0 || sel.rank != "" {
			return errors.New("launches: -per-process cannot be combined with -process or -rank")
		}
		if sel.rankPattern != "" {
			re, err := regexp.Compile(sel.rankPattern)
			if err != nil {
				return fmt.Errorf("launches: -rank-pattern: %w", err)
			}
			rankPattern = re
		}
	} else {
		if err := sel.validate(""); err != nil {
			return fmt.Errorf("launches: %w", err)
		}
	}

	path, err := filepath.Abs(fs.Arg(0))
	if err != nil {
		return err
	}
	cap, err := readCapturePathLimits(path, limits)
	if err != nil {
		return fmt.Errorf("launches: read capture: %w", err)
	}

	decMaxRecords, decJournalBytes := decodeLimits(cap, maxRecords, journalBytes)

	var (
		keep        func(start, end int64) bool
		windowLabel string
		windowNanos int64
		windowCount int
	)
	if wf.spec != "" || wf.names != "" || wf.file != "" {
		keep, windowLabel, windowNanos, windowCount, err = resolveLaunchWindow(cap, wf, decMaxRecords, decJournalBytes)
		if err != nil {
			return fmt.Errorf("launches: %w", err)
		}
	}

	opts := timeline.LaunchOptions{
		Keep:         keep,
		WindowNanos:  windowNanos,
		Top:          top,
		MaxRecords:   decMaxRecords,
		JournalBytes: decJournalBytes,
	}

	ranks, err := analyzeLaunchRanks(cap, perProcess, sel, rankPattern, opts)
	if err != nil {
		return fmt.Errorf("launches: %w", err)
	}

	report := LaunchReport{
		Capture:     fs.Arg(0),
		Window:      windowLabel,
		WindowNanos: windowNanos,
		WindowCount: windowCount,
		Ranks:       ranks,
	}

	if jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}
	return writeLaunchReport(stdout, report)
}

func parseStartEndWindow(spec string) (start, end int64, isRange bool, err error) {
	left, right, ok := strings.Cut(spec, ":")
	if !ok || left == "" || right == "" {
		return 0, 0, false, nil
	}
	s, err1 := strconv.ParseInt(left, 10, 64)
	e, err2 := strconv.ParseInt(right, 10, 64)
	if err1 != nil || err2 != nil {
		return 0, 0, false, nil
	}
	if s < 0 || e <= s {
		return 0, 0, true, fmt.Errorf("-window %q: want start:end with 0 <= start < end", spec)
	}
	return s, e, true, nil
}

func resolveLaunchWindow(cap *cudaprof.Capture, wf windowFlags, maxRecords, journalBytes int64) (keep func(start, end int64) bool, label string, nanos int64, count int, err error) {
	if wf.spec != "" {
		if start, end, isRange, rerr := parseStartEndWindow(wf.spec); isRange {
			if rerr != nil {
				return nil, "", 0, 0, rerr
			}
			if wf.file != "" || wf.names != "" {
				return nil, "", 0, 0, errors.New("-window start:end cannot be combined with -window-file or -name-windows")
			}
			return func(s, e int64) bool { return s >= start && e <= end }, wf.spec, end - start, 1, nil
		}
	}
	req, err := wf.request(true)
	if err != nil {
		return nil, "", 0, 0, err
	}
	journals, err := timeline.Journals(cap)
	if err != nil {
		return nil, "", 0, 0, err
	}
	records, err := timeline.Decode(journals, maxRecords, journalBytes)
	if err != nil {
		return nil, "", 0, 0, decodeRemedy(cap, err, maxRecords, journalBytes)
	}
	set, err := captureWindows(captureExportStatus(cap), records, *req)
	if err != nil {
		return nil, "", 0, 0, err
	}
	sel, err := set.Select(req.spec)
	if err != nil {
		return nil, "", 0, 0, fmt.Errorf("-window: %w", err)
	}
	windows := sel.Windows
	keepFn := func(start, end int64) bool {
		for _, w := range windows {
			if start >= w.Start && end <= w.End {
				return true
			}
		}
		return false
	}
	return keepFn, req.spec, sel.Nanos(), len(windows), nil
}

func captureGenerationCommands(cap *cudaprof.Capture) map[[2]uint64]string {
	commands := map[[2]uint64]string{}
	if _, ok := cap.Files["capture-status.json"]; !ok {
		return commands
	}
	status := captureExportStatus(cap)
	p := status.ProcessCompleteness
	if p == nil {
		p = deriveProcessCompleteness(status)
	}
	if p == nil {
		return commands
	}
	for _, g := range p.Generations {
		commands[[2]uint64{g.Process, g.Generation}] = g.Command
	}
	return commands
}

func isSetproctitleRankName(cmd string) bool {
	if cmd == "" {
		return false
	}
	for _, r := range cmd {
		if unicode.IsSpace(r) {
			return false
		}
	}
	return true
}

func fallbackPIDName(process, generation uint64) string {
	if generation > 1 {
		return fmt.Sprintf("pid%d.%d", process, generation)
	}
	return fmt.Sprintf("pid%d", process)
}

func nameProcessRanks(procs []timeline.ProcessCapture, commands map[[2]uint64]string, pattern *regexp.Regexp) ([]string, error) {
	names := make([]string, len(procs))
	if pattern != nil {
		seen := make(map[string]uint64, len(procs))
		for i, p := range procs {
			cmd := commands[[2]uint64{p.Process, p.Generation}]
			m := pattern.FindStringSubmatch(cmd)
			var name string
			switch {
			case m == nil && cmd == "":
				return nil, fmt.Errorf("process %d generation %d has no recorded command, so -rank-pattern cannot name it", p.Process, p.Generation)
			case m == nil:
				return nil, fmt.Errorf("process %d generation %d: command %q does not match -rank-pattern %q", p.Process, p.Generation, cmd, pattern)
			case len(m) > 1:
				name = m[1]
			default:
				name = m[0]
			}
			if other, dup := seen[name]; dup {
				return nil, fmt.Errorf("processes %d and %d are both named rank %q", other, p.Process, name)
			}
			seen[name] = p.Process
			names[i] = name
		}
		return names, nil
	}

	// Without -rank-pattern, use refreshed setproctitle names when they are
	// single-token and unique across the active process generations; otherwise
	// fall back to pidP.
	titleCounts := make(map[string]int, len(procs))
	for _, p := range procs {
		cmd := commands[[2]uint64{p.Process, p.Generation}]
		if isSetproctitleRankName(cmd) {
			titleCounts[cmd]++
		}
	}
	for i, p := range procs {
		cmd := commands[[2]uint64{p.Process, p.Generation}]
		if isSetproctitleRankName(cmd) && titleCounts[cmd] == 1 {
			names[i] = cmd
		} else {
			names[i] = fallbackPIDName(p.Process, p.Generation)
		}
	}
	return names, nil
}

func analyzeLaunchRanks(cap *cudaprof.Capture, perProcess bool, sel rankSelector, rankPattern *regexp.Regexp, opts timeline.LaunchOptions) ([]timeline.LaunchBreakdown, error) {
	if !perProcess && sel.active() {
		filtered, chosen, err := filterCaptureByRank(cap, sel)
		if err != nil {
			return nil, err
		}
		b, err := timeline.AnalyzeCaptureLaunches(filtered, opts)
		if err != nil {
			return nil, decodeRemedy(filtered, err, opts.MaxRecords, opts.JournalBytes)
		}
		name := chosen.Label
		if name == "" || !isSetproctitleRankName(name) {
			if sel.rank != "" {
				name = sel.rank
			} else if isSetproctitleRankName(chosen.Command) {
				name = chosen.Command
			} else if chosen.Process != 0 {
				name = fallbackPIDName(chosen.Process, chosen.Generation)
			}
		}
		b.Rank = name
		b.Process = chosen.Process
		b.Generation = chosen.Generation
		b.Command = chosen.Command
		return []timeline.LaunchBreakdown{b}, nil
	}

	procs, err := timeline.SplitProcesses(cap)
	if err != nil {
		if perProcess {
			return nil, err
		}
		b, aerr := timeline.AnalyzeCaptureLaunches(cap, opts)
		if aerr != nil {
			return nil, decodeRemedy(cap, aerr, opts.MaxRecords, opts.JournalBytes)
		}
		return []timeline.LaunchBreakdown{b}, nil
	}
	if len(procs) == 0 {
		return nil, errors.New("capture has no process generation with device activity")
	}
	commands := captureGenerationCommands(cap)
	names, err := nameProcessRanks(procs, commands, rankPattern)
	if err != nil {
		return nil, err
	}
	out := make([]timeline.LaunchBreakdown, 0, len(procs))
	for i, p := range procs {
		b, err := timeline.AnalyzeCaptureLaunches(p.Capture, opts)
		if err != nil {
			return nil, decodeRemedy(p.Capture, err, opts.MaxRecords, opts.JournalBytes)
		}
		b.Rank = names[i]
		b.Process = p.Process
		b.Generation = p.Generation
		b.Devices = p.Devices
		b.Command = commands[[2]uint64{p.Process, p.Generation}]
		out = append(out, b)
	}
	return out, nil
}

func formatNanosDuration(ns int64) string {
	switch {
	case ns >= 1_000_000_000:
		return fmt.Sprintf("%.3f s", float64(ns)/1e9)
	case ns >= 1_000_000:
		return fmt.Sprintf("%.3f ms", float64(ns)/1e6)
	case ns >= 1_000:
		return fmt.Sprintf("%.3f us", float64(ns)/1e3)
	default:
		return fmt.Sprintf("%d ns", ns)
	}
}

func writeLaunchReport(w io.Writer, r LaunchReport) error {
	fmt.Fprintf(w, "capture %s\n", r.Capture)
	if r.Window != "" {
		fmt.Fprintf(w, "window %s: %d occurrence(s) covering %s (%d ns)\n", r.Window, r.WindowCount, formatNanosDuration(r.WindowNanos), r.WindowNanos)
	}
	for _, rk := range r.Ranks {
		fmt.Fprintln(w)
		header := "rank"
		if rk.Rank != "" {
			header = fmt.Sprintf("rank %s", rk.Rank)
		}
		var meta []string
		if rk.Process != 0 {
			meta = append(meta, fmt.Sprintf("pid %d", rk.Process))
		}
		if len(rk.Devices) > 0 {
			meta = append(meta, fmt.Sprintf("devices %v", rk.Devices))
		}
		if rk.Command != "" {
			meta = append(meta, fmt.Sprintf("command %q", rk.Command))
		}
		if len(meta) > 0 {
			fmt.Fprintf(w, "%s (%s)\n", header, strings.Join(meta, ", "))
		} else {
			fmt.Fprintln(w, header)
		}
		fmt.Fprintf(w, "  span: %s (%d ns)\n", formatNanosDuration(rk.SpanNanos), rk.SpanNanos)
		fmt.Fprintf(w, "  launch API calls: %d (%.1f/s)\n", rk.TotalLaunchCalls, rk.LaunchCallsPerSec)
		if len(rk.APICalls) > 0 {
			tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
			for _, a := range rk.APICalls {
				fmt.Fprintf(tw, "    %s\t%d\n", a.API, a.Count)
			}
			_ = tw.Flush()
		}
		fmt.Fprintf(w, "  graph replays: %d (%.1f%% of launch calls)\n", rk.GraphReplays, rk.GraphReplayFraction*100)
		for _, sample := range rk.GraphNodeSampling {
			fmt.Fprintf(w, "  graph node sampling (full capture): %s, every %d, window %d, observed %d/%d replay correlations\n",
				sample.Mode, sample.SampleEvery, sample.SampleWindow, sample.ObservedSampledLaunches, sample.TotalLaunches)
			if sample.ScaleFactor != nil {
				fmt.Fprintf(w, "    estimated kernel work scale: %.4g\n", *sample.ScaleFactor)
			}
		}
		fmt.Fprintf(w, "  GPU kernels:\n")
		fmt.Fprintf(w, "    graphed: %d kernels, %s (%d ns)\n", rk.GraphKernels.Count, formatNanosDuration(rk.GraphKernels.TotalNanos), rk.GraphKernels.TotalNanos)
		fmt.Fprintf(w, "    eager:   %d kernels, %s (%d ns)\n", rk.EagerKernels.Count, formatNanosDuration(rk.EagerKernels.TotalNanos), rk.EagerKernels.TotalNanos)
		if len(rk.Phases) > 0 {
			fmt.Fprintf(w, "  phases:\n")
			tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
			fmt.Fprintln(tw, "    PHASE\tGRAPHED\tEAGER\tREPLAYS\t2SHOT_MEMCPY\tGPU_MS\t")
			for _, p := range rk.Phases {
				fmt.Fprintf(tw, "    %s\t%d\t%d\t%d\t%d\t%.3f\t\n", p.Phase, p.GraphedKernels, p.EagerKernels, p.GraphReplays, p.MemcpyAround2Shot, p.GPUMS)
			}
			_ = tw.Flush()
		}
		if len(rk.TopEagerKernels) > 0 {
			fmt.Fprintf(w, "  top eager kernels (showing %d):\n", len(rk.TopEagerKernels))
			tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
			fmt.Fprintln(tw, "    COUNT\tEAGER%\tTOTAL_NS\tMEAN_NS\t  KERNEL")
			for _, k := range rk.TopEagerKernels {
				fmt.Fprintf(tw, "    %d\t%.1f%%\t%d\t%d\t  %s\n", k.Count, k.EagerLaunchPct, k.TotalNanos, k.MeanNanos, k.Kernel)
			}
			_ = tw.Flush()
		}
	}
	return nil
}

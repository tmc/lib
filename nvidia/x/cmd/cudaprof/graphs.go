package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"path/filepath"
	"regexp"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const graphsUsage = "usage: cudaprof graphs [-window NAME|START:END [-name-windows a,b] [-window-file FILE]] [-per-process] [-process PID | -rank NAME] [-rank-pattern RE] [-top N] [-max-records=N] [-journal-bytes=N] [--capture-file-bytes=N] [--capture-total-bytes=N] [-json] capture.pprof"

// GraphReport is the output of "cudaprof graphs".
type GraphReport struct {
	Capture     string                    `json:"capture"`
	Window      string                    `json:"window,omitempty"`
	WindowNanos int64                     `json:"window_nanos,omitempty"`
	WindowCount int                       `json:"window_count,omitempty"`
	Ranks       []timeline.GraphBreakdown `json:"ranks"`
}

func runGraphsCommand(rawArgs []string, stdout io.Writer) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return fmt.Errorf("graphs: %w", err)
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
	fs := flag.NewFlagSet("graphs", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	wf.register(fs)
	sel.register(fs)
	fs.BoolVar(&perProcess, "per-process", false, "report each process generation with device activity as its own rank")
	fs.IntVar(&top, "top", 15, "maximum number of top interior kernels and NVTX/op groups to show per graph (0 for all)")
	fs.BoolVar(&jsonOut, "json", false, "write the report as JSON")
	fs.Int64Var(&maxRecords, "max-records", 0, fmt.Sprintf("maximum journal records to decode (default: the larger of %d and what the capture records)", controllerMaxJournalRecords))
	fs.Int64Var(&journalBytes, "journal-bytes", 0, fmt.Sprintf("maximum decompressed bytes per journal (default: the larger of %d and what the capture records)", cudaprof.MaxCaptureInputBytes))

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, graphsUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil
		}
		return fmt.Errorf("graphs: %w\n%s", err, graphsUsage)
	}
	if fs.NArg() != 1 {
		return errors.New(graphsUsage)
	}
	if top < 0 {
		return fmt.Errorf("graphs: invalid -top %d", top)
	}

	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	sel.noteSet(set, "")

	var rankPattern *regexp.Regexp
	if perProcess {
		if sel.processSet || sel.process != 0 || sel.rank != "" {
			return errors.New("graphs: -per-process cannot be combined with -process or -rank")
		}
		if sel.rankPattern != "" {
			re, err := regexp.Compile(sel.rankPattern)
			if err != nil {
				return fmt.Errorf("graphs: -rank-pattern: %w", err)
			}
			rankPattern = re
		}
	} else {
		if err := sel.validate(""); err != nil {
			return fmt.Errorf("graphs: %w", err)
		}
	}

	path, err := filepath.Abs(fs.Arg(0))
	if err != nil {
		return err
	}
	cap, err := readCapturePathLimits(path, limits)
	if err != nil {
		return fmt.Errorf("graphs: read capture: %w", err)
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
			return fmt.Errorf("graphs: %w", err)
		}
	}

	opts := timeline.GraphAnalysisOptions{
		Keep:         keep,
		WindowNanos:  windowNanos,
		Top:          top,
		MaxRecords:   decMaxRecords,
		JournalBytes: decJournalBytes,
	}

	ranks, err := analyzeGraphRanks(cap, perProcess, sel, rankPattern, opts)
	if err != nil {
		return fmt.Errorf("graphs: %w", err)
	}

	report := GraphReport{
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
	return writeGraphReport(stdout, report)
}

func analyzeGraphRanks(cap *cudaprof.Capture, perProcess bool, sel rankSelector, rankPattern *regexp.Regexp, opts timeline.GraphAnalysisOptions) ([]timeline.GraphBreakdown, error) {
	if !perProcess && sel.active() {
		filtered, chosen, err := filterCaptureByRank(cap, sel)
		if err != nil {
			return nil, err
		}
		b, err := timeline.AnalyzeGraphs(filtered, opts)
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
		return []timeline.GraphBreakdown{b}, nil
	}

	procs, err := timeline.SplitProcesses(cap)
	if err != nil {
		if perProcess {
			return nil, err
		}
		b, aerr := timeline.AnalyzeGraphs(cap, opts)
		if aerr != nil {
			return nil, decodeRemedy(cap, aerr, opts.MaxRecords, opts.JournalBytes)
		}
		return []timeline.GraphBreakdown{b}, nil
	}
	if len(procs) == 0 {
		return nil, errors.New("capture has no process generation with device activity")
	}
	commands := captureGenerationCommands(cap)
	names, err := nameProcessRanks(procs, commands, rankPattern)
	if err != nil {
		return nil, err
	}
	out := make([]timeline.GraphBreakdown, 0, len(procs))
	for i, p := range procs {
		b, err := timeline.AnalyzeGraphs(p.Capture, opts)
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

func writeGraphReport(w io.Writer, r GraphReport) error {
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
		fmt.Fprintf(w, "  graphs: %d (%d captured-in-window, %d replay-only), %d replays, %s (%d ns)\n",
			rk.TotalGraphs, rk.CapturedInWindowCount, rk.ReplayOnlyCount, rk.TotalReplays, formatNanosDuration(rk.TotalGPUNanos), rk.TotalGPUNanos)
		if len(rk.Graphs) == 0 {
			fmt.Fprintln(w, "  no CUDA graphs observed in window")
			continue
		}
		for _, g := range rk.Graphs {
			fmt.Fprintf(w, "\n  graph %d: %s, %d replay(s), total %s (%d ns), mean %s/replay, %d interior kernels (%d captured-in-window, %d replay-only, %d unattributed)\n",
				g.GraphID, g.AttributionStatus, g.ReplayCount,
				formatNanosDuration(g.TotalGPUNanos), g.TotalGPUNanos,
				formatNanosDuration(g.MeanReplayNanos),
				g.InteriorKernelCount, g.CapturedInWindowCount, g.ReplayOnlyCount, g.UnattributedCount)
			if g.ReplayNVTXPath != "" && g.AttributionStatus == timeline.GraphAttributionCaptureOutsideWindow {
				fmt.Fprintf(w, "    replay NVTX: %s\n", g.ReplayNVTXPath)
			}
			if len(g.TopNVTXGroups) > 0 {
				fmt.Fprintf(w, "    top NVTX/op groups (showing %d):\n", len(g.TopNVTXGroups))
				tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
				fmt.Fprintln(tw, "      KERNELS\tGPU%\tTOTAL_NS\tMEAN_NS\t  SOURCE\t  NVTX_PATH")
				for _, grp := range g.TopNVTXGroups {
					fmt.Fprintf(tw, "      %d\t%.1f%%\t%d\t%d\t  %s\t  %s\n",
						grp.KernelCount, grp.GraphPct, grp.TotalNanos, grp.MeanNanos, grp.Source, grp.NVTXPath)
				}
				_ = tw.Flush()
			}
			if len(g.TopKernels) > 0 {
				fmt.Fprintf(w, "    top interior kernels (showing %d):\n", len(g.TopKernels))
				tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
				fmt.Fprintln(tw, "      COUNT\tGPU%\tTOTAL_NS\tMEAN_NS\t  SOURCE\t  KERNEL\t  NVTX_PATH")
				for _, k := range g.TopKernels {
					nvtx := k.NVTXPath
					if nvtx == "" {
						nvtx = "<unattributed>"
					}
					fmt.Fprintf(tw, "      %d\t%.1f%%\t%d\t%d\t  %s\t  %s\t  %s\n",
						k.Count, k.GraphPct, k.TotalNanos, k.MeanNanos, k.Source, k.Kernel, nvtx)
				}
				_ = tw.Flush()
			}
		}
	}
	return nil
}

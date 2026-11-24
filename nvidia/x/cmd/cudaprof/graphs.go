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

const graphsUsage = "usage: cudaprof graphs [-capture-from PATH] [-window NAME|START:END [-name-windows a,b] [-window-file FILE]] [-per-process] [-process PID | -rank NAME] [-rank-pattern RE] [-visit-anchor RE [-loop-range START:END:PASSES]] [-top N] [-max-records=N] [-journal-bytes=N] [--capture-file-bytes=N] [--capture-total-bytes=N] [-json] capture.pprof"

// GraphReport is the output of "cudaprof graphs".
type GraphReport struct {
	Capture     string                    `json:"capture"`
	CaptureFrom string                    `json:"capture_from,omitempty"`
	Window      string                    `json:"window,omitempty"`
	WindowNanos int64                     `json:"window_nanos,omitempty"`
	WindowCount int                       `json:"window_count,omitempty"`
	VisitAnchor string                    `json:"visit_anchor,omitempty"`
	LoopRange   string                    `json:"loop_range,omitempty"`
	Ranks       []timeline.GraphBreakdown `json:"ranks"`
}

func runGraphsCommand(rawArgs []string, stdout io.Writer) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return fmt.Errorf("graphs: %w", err)
	}
	var (
		wf              windowFlags
		sel             rankSelector
		perProcess      bool
		top             int
		captureFromPath string
		visitAnchorSpec string
		loopRangeSpec   string
		jsonOut         bool
		maxRecords      int64
		journalBytes    int64
	)
	fs := flag.NewFlagSet("graphs", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	wf.register(fs)
	sel.register(fs)
	fs.BoolVar(&perProcess, "per-process", false, "report each process generation with device activity as its own rank")
	fs.IntVar(&top, "top", 15, "maximum number of top interior kernels and NVTX/op groups to show per graph (0 for all)")
	fs.StringVar(&captureFromPath, "capture-from", "", "path to a capture-only or startup .pprof whose CUDA graph capture origins are merged to attribute replays")
	fs.StringVar(&visitAnchorSpec, "visit-anchor", "", "regular expression (or comma-separated fallback regexes) matching the first kernel of each layer visit inside a graph replay")
	fs.StringVar(&loopRangeSpec, "loop-range", "", "looped layer range START:END:PASSES (e.g. 5:15:3 for layers [5,15) repeated 3 times; requires -visit-anchor)")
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

	var (
		visitAnchors []*regexp.Regexp
		loopRange    *timeline.LoopRange
	)
	if loopRangeSpec != "" && visitAnchorSpec == "" {
		return errors.New("graphs: -loop-range requires -visit-anchor")
	}
	if visitAnchorSpec != "" {
		res, err := timeline.ParseVisitAnchors(visitAnchorSpec)
		if err != nil {
			return fmt.Errorf("graphs: -visit-anchor: %w", err)
		}
		visitAnchors = res
	}
	if loopRangeSpec != "" {
		lr, err := timeline.ParseLoopRange(loopRangeSpec)
		if err != nil {
			return fmt.Errorf("graphs: -loop-range: %w", err)
		}
		loopRange = &lr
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

	var (
		captureFallback *timeline.GraphOriginMap
		captureByRank   map[string]*timeline.GraphOriginMap
	)
	if captureFromPath != "" {
		absCaptureFrom, err := filepath.Abs(captureFromPath)
		if err != nil {
			return fmt.Errorf("graphs: -capture-from: %w", err)
		}
		captureFallback, captureByRank, err = loadCaptureOriginMaps(absCaptureFrom, limits, maxRecords, journalBytes, rankPattern)
		if err != nil {
			return fmt.Errorf("graphs: -capture-from: %w", err)
		}
	}

	opts := timeline.GraphAnalysisOptions{
		Keep:          keep,
		WindowNanos:   windowNanos,
		Top:           top,
		VisitAnchors:  visitAnchors,
		LoopRange:     loopRange,
		CaptureOrigin: captureFallback,
		MaxRecords:    decMaxRecords,
		JournalBytes:  decJournalBytes,
	}

	ranks, err := analyzeGraphRanks(cap, perProcess, sel, rankPattern, opts, captureByRank)
	if err != nil {
		return fmt.Errorf("graphs: %w", err)
	}

	report := GraphReport{
		Capture:     fs.Arg(0),
		CaptureFrom: captureFromPath,
		Window:      windowLabel,
		WindowNanos: windowNanos,
		WindowCount: windowCount,
		VisitAnchor: visitAnchorSpec,
		LoopRange:   loopRangeSpec,
		Ranks:       ranks,
	}

	if jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}
	return writeGraphReport(stdout, report)
}

func loadCaptureOriginMaps(path string, limits cudaprof.Limits, maxRecords, journalBytes int64, rankPattern *regexp.Regexp) (*timeline.GraphOriginMap, map[string]*timeline.GraphOriginMap, error) {
	cap, err := readCapturePathLimits(path, limits)
	if err != nil {
		return nil, nil, fmt.Errorf("read capture: %w", err)
	}
	decMax, decBytes := decodeLimits(cap, maxRecords, journalBytes)
	fallback, err := timeline.BuildGraphOriginMapWithLimits(cap, decMax, decBytes)
	if err != nil {
		return nil, nil, decodeRemedy(cap, err, decMax, decBytes)
	}
	procs, err := timeline.SplitProcesses(cap)
	if err != nil || len(procs) == 0 {
		return fallback, nil, nil
	}
	commands := captureGenerationCommands(cap)
	names, err := nameProcessRanks(procs, commands, rankPattern)
	if err != nil {
		return fallback, nil, nil
	}
	byRank := make(map[string]*timeline.GraphOriginMap, len(procs))
	for i, p := range procs {
		om, err := timeline.BuildGraphOriginMapWithLimits(p.Capture, decMax, decBytes)
		if err != nil {
			continue
		}
		if names[i] != "" {
			byRank[names[i]] = om
		}
	}
	return fallback, byRank, nil
}

func analyzeGraphRanks(cap *cudaprof.Capture, perProcess bool, sel rankSelector, rankPattern *regexp.Regexp, opts timeline.GraphAnalysisOptions, captureByRank map[string]*timeline.GraphOriginMap) ([]timeline.GraphBreakdown, error) {
	if !perProcess && sel.active() {
		filtered, chosen, err := filterCaptureByRank(cap, sel)
		if err != nil {
			return nil, err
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
		rankOpts := opts
		if om := captureByRank[name]; om != nil {
			rankOpts.CaptureOrigin = om
		}
		b, err := timeline.AnalyzeGraphs(filtered, rankOpts)
		if err != nil {
			return nil, decodeRemedy(filtered, err, rankOpts.MaxRecords, rankOpts.JournalBytes)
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
		rankOpts := opts
		if om := captureByRank[names[i]]; om != nil {
			rankOpts.CaptureOrigin = om
		}
		b, err := timeline.AnalyzeGraphs(p.Capture, rankOpts)
		if err != nil {
			return nil, decodeRemedy(p.Capture, err, rankOpts.MaxRecords, rankOpts.JournalBytes)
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
	if r.CaptureFrom != "" {
		fmt.Fprintf(w, "capture-from %s\n", r.CaptureFrom)
	}
	if r.Window != "" {
		fmt.Fprintf(w, "window %s: %d occurrence(s) covering %s (%d ns)\n", r.Window, r.WindowCount, formatNanosDuration(r.WindowNanos), r.WindowNanos)
	}
	if r.VisitAnchor != "" {
		if r.LoopRange != "" {
			fmt.Fprintf(w, "loop slicing: anchor %q, range %s\n", r.VisitAnchor, r.LoopRange)
		} else {
			fmt.Fprintf(w, "visit slicing: anchor %q\n", r.VisitAnchor)
		}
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
			if g.LoopPasses != nil {
				writeGraphLoopPasses(w, g.LoopPasses)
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

func writeGraphLoopPasses(w io.Writer, lp *timeline.GraphLoopPassBreakdown) {
	visitsLabel := fmt.Sprintf("%d visits/replay", lp.MinVisits)
	if lp.MinVisits != lp.MaxVisits {
		visitsLabel = fmt.Sprintf("%d..%d visits/replay", lp.MinVisits, lp.MaxVisits)
	}
	anchorNote := ""
	if lp.MatchedAnchor != "" && lp.MatchedAnchor != lp.VisitAnchor {
		anchorNote = fmt.Sprintf("anchor %q, ", lp.MatchedAnchor)
	}
	if lp.LoopRange != nil {
		fmt.Fprintf(w, "    looped passes (%srange %s, %s, %d/%d complete replay(s)):\n",
			anchorNote, lp.LoopRange.String(), visitsLabel, lp.CompleteReplays, lp.MatchedReplays)
	} else {
		fmt.Fprintf(w, "    anchor visits (%s%s, %d matched replay(s)):\n", anchorNote, visitsLabel, lp.MatchedReplays)
	}
	if lp.PreAnchorLaunches > 0 {
		fmt.Fprintf(w, "    pre-anchor kernels: %d launch(es), %s (%d ns)\n",
			lp.PreAnchorLaunches, formatNanosDuration(lp.PreAnchorNanos), lp.PreAnchorNanos)
	}
	if len(lp.Sections) > 0 {
		tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
		fmt.Fprintln(tw, "      SECTION\tLAYERS\tVISITS\tLAUNCHES\tGPU%\tTOTAL_NS\tMEAN_REPLAY_NS\t  VS_PASS1")
		for _, s := range lp.Sections {
			layersStr := "-"
			if s.LayerEnd > s.LayerStart {
				layersStr = fmt.Sprintf("%d..%d", s.LayerStart, s.LayerEnd-1)
			}
			vsStr := "-"
			if s.Kind == "pass" && s.SpeedupVsPass1 > 0 {
				if s.Pass == 1 {
					vsStr = "1.00x (baseline)"
				} else {
					vsStr = fmt.Sprintf("%.2fx (%+.1f%%)", s.SpeedupVsPass1, s.DeltaPctVsPass1)
				}
			}
			fmt.Fprintf(tw, "      %s\t%s\t%d\t%d\t%.1f%%\t%d\t%d\t  %s\n",
				s.Name, layersStr, s.VisitCount, s.Launches, s.GraphPct, s.TotalNanos, s.MeanReplayNanos, vsStr)
		}
		_ = tw.Flush()
	}
	if len(lp.PassComparisons) > 0 {
		fmt.Fprintln(w, "    pass-over-pass speedup (L2 residency):")
		for _, c := range lp.PassComparisons {
			savedLabel := formatNanosDuration(c.SavedNanos)
			if c.SavedNanos < 0 {
				savedLabel = "-" + formatNanosDuration(-c.SavedNanos)
			}
			fmt.Fprintf(w, "      %s: %.2fx (%+.1f%%, saved %s/replay, mean %s vs %s)\n",
				c.Label, c.Speedup, c.DeltaPct, savedLabel,
				formatNanosDuration(c.PassMeanNanos), formatNanosDuration(c.BaseMeanNanos))
		}
	}
	// Per-layer breakdown across looped passes.
	if lp.LoopRange != nil {
		var passSecs []timeline.GraphLoopSectionStat
		for _, s := range lp.Sections {
			if s.Kind == "pass" {
				passSecs = append(passSecs, s)
			}
		}
		if len(passSecs) > 0 {
			byPassLayer := make(map[int]map[int]timeline.GraphLayerVisitStat, len(passSecs))
			for _, ps := range passSecs {
				m := make(map[int]timeline.GraphLayerVisitStat, len(ps.Layers))
				for _, lv := range ps.Layers {
					m[lv.Layer] = lv
				}
				byPassLayer[ps.Pass] = m
			}
			fmt.Fprintln(w, "    per-layer pass breakdown (mean ns/replay):")
			tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
			var hdr strings.Builder
			hdr.WriteString("      LAYER")
			for _, ps := range passSecs {
				if ps.Pass == 1 {
					fmt.Fprintf(&hdr, "\tPASS_%d", ps.Pass)
				} else {
					fmt.Fprintf(&hdr, "\tPASS_%d (VS_P1)", ps.Pass)
				}
			}
			fmt.Fprintln(tw, hdr.String())
			for layer := lp.LoopRange.Start; layer < lp.LoopRange.End; layer++ {
				var row strings.Builder
				fmt.Fprintf(&row, "      %d", layer)
				base := byPassLayer[1][layer]
				for _, ps := range passSecs {
					lv, ok := byPassLayer[ps.Pass][layer]
					if !ok {
						row.WriteString("\t-")
						continue
					}
					if ps.Pass == 1 || base.MeanReplayNanos <= 0 || lv.MeanReplayNanos <= 0 {
						fmt.Fprintf(&row, "\t%d", lv.MeanReplayNanos)
					} else {
						sp := float64(base.MeanReplayNanos) / float64(lv.MeanReplayNanos)
						fmt.Fprintf(&row, "\t%d (%.2fx)", lv.MeanReplayNanos, sp)
					}
				}
				fmt.Fprintln(tw, row.String())
			}
			_ = tw.Flush()
		}
	}
}

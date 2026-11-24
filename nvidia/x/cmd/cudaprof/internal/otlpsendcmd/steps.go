package otlpsendcmd

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"unicode"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

type stepsModeOptions struct {
	detail              string
	outlierTop          int
	loopRange           string
	align               string
	rankPattern         string
	windowSpec          string
	windowFile          string
	autoWarmup          bool
	journalBytes        int64
	maxRecords          int64
	outPath             string
	traceSalt           string
	deterministicTrace  bool
	rebase              bool
	rebaseNow           bool
}

const minWallClockNanos int64 = 1_577_836_800_000_000_000 // 2020-01-01T00:00:00Z

// readCaptureWallClockOffset returns unix_nanos - monotonic_nanos from
// capture-status.json's wall_clock anchor when present and valid.
func readCaptureWallClockOffset(cap *cudaprof.Capture) (int64, bool) {
	if cap == nil {
		return 0, false
	}
	data, ok := cap.Files["capture-status.json"]
	if !ok || len(data) == 0 {
		return 0, false
	}
	type wallClockAnchor struct {
		MonotonicNanos uint64 `json:"monotonic_nanos"`
		UnixNanos      int64  `json:"unix_nanos"`
	}
	var env struct {
		WallClock *wallClockAnchor `json:"wall_clock"`
		Status    *struct {
			WallClock *wallClockAnchor `json:"wall_clock"`
		} `json:"status"`
	}
	if err := json.Unmarshal(data, &env); err != nil {
		return 0, false
	}
	wc := env.WallClock
	if env.Status != nil && env.Status.WallClock != nil {
		wc = env.Status.WallClock
	}
	if wc == nil || wc.UnixNanos < minWallClockNanos {
		return 0, false
	}
	return wc.UnixNanos - int64(wc.MonotonicNanos), true
}

func resolveDecodeLimits(cap *cudaprof.Capture, maxRecords, journalBytes int64) (int64, int64) {
	var recMaxRecords, recJournalRecords, recJournalBytes int64
	if cap != nil {
		if data, ok := cap.Files["capture-status.json"]; ok && len(data) > 0 {
			var env struct {
				Status struct {
					Limits *struct {
						MaxRecords     int64 `json:"max_records"`
						JournalRecords int64 `json:"journal_records"`
						JournalBytes   int64 `json:"journal_bytes"`
					} `json:"limits"`
				} `json:"status"`
			}
			if json.Unmarshal(data, &env) == nil && env.Status.Limits != nil {
				recMaxRecords = env.Status.Limits.MaxRecords
				recJournalRecords = env.Status.Limits.JournalRecords
				recJournalBytes = env.Status.Limits.JournalBytes
			}
		}
	}
	switch {
	case maxRecords == 0:
		maxRecords = max(int64(timeline.MaxRecords), recMaxRecords, recJournalRecords)
	case maxRecords < 0:
		maxRecords = math.MaxUint32
	}
	switch {
	case journalBytes == 0:
		journalBytes = max(int64(cudaprof.MaxCaptureInputBytes), recJournalBytes)
	case journalBytes < 0:
		journalBytes = math.MaxInt64
	}
	return maxRecords, journalBytes
}

type captureRunIdentity struct {
	RunID         string `json:"run_id,omitempty"`
	HarnessCommit string `json:"harness_commit,omitempty"`
	PodUID        string `json:"pod_uid,omitempty"`
	ProfilerMode  string `json:"profiler_mode,omitempty"`
	GenerationID  string `json:"generation_id,omitempty"`
}

func readCaptureRunIdentity(cap *cudaprof.Capture, getenv func(string) string) captureRunIdentity {
	var id captureRunIdentity
	if cap != nil {
		if data, ok := cap.Files["capture-status.json"]; ok && len(data) > 0 {
			var env struct {
				Status struct {
					RunIdentity *captureRunIdentity `json:"run_identity"`
				} `json:"status"`
			}
			if json.Unmarshal(data, &env) == nil && env.Status.RunIdentity != nil {
				id = *env.Status.RunIdentity
			}
		}
	}
	id.RunID = strings.TrimSpace(id.RunID)
	id.HarnessCommit = strings.TrimSpace(id.HarnessCommit)
	id.PodUID = strings.TrimSpace(id.PodUID)
	id.ProfilerMode = strings.TrimSpace(id.ProfilerMode)
	id.GenerationID = strings.TrimSpace(id.GenerationID)
	if getenv != nil {
		if id.RunID == "" {
			id.RunID = strings.TrimSpace(getenv("CUDAPROF_RUN_ID"))
		}
		if id.HarnessCommit == "" {
			id.HarnessCommit = strings.TrimSpace(getenv("CUDAPROF_HARNESS_COMMIT"))
		}
		if id.PodUID == "" {
			id.PodUID = strings.TrimSpace(getenv("CUDAPROF_POD_UID"))
		}
		if id.PodUID == "" {
			id.PodUID = strings.TrimSpace(getenv("POD_UID"))
		}
		if id.ProfilerMode == "" {
			id.ProfilerMode = strings.TrimSpace(getenv("CUDAPROF_PROFILER_MODE"))
		}
		if id.GenerationID == "" {
			id.GenerationID = strings.TrimSpace(getenv("CUDAPROF_GENERATION_ID"))
		}
	}
	return id
}

func applyRunIdentityResourceAttrs(dst map[string]any, id captureRunIdentity) {
	if dst == nil {
		return
	}
	if id.RunID != "" {
		dst["run_id"] = id.RunID
	}
	if id.HarnessCommit != "" {
		dst["harness_commit"] = id.HarnessCommit
	}
	if id.PodUID != "" {
		dst["pod_uid"] = id.PodUID
	}
	if id.ProfilerMode != "" {
		dst["profiler_mode"] = id.ProfilerMode
	}
	if id.GenerationID != "" {
		dst["generation_id"] = id.GenerationID
	}
}

func buildMultiRankStepSpans(paths []string, opts stepsModeOptions) ([]cudaprof.Span, captureRunIdentity, error) {
	if len(paths) == 0 {
		return nil, captureRunIdentity{}, errors.New("otlpsend: -steps requires one multi-process capture or two or more rank captures")
	}

	detail := strings.ToLower(strings.TrimSpace(opts.detail))
	if detail == "" {
		detail = "summary"
	}
	if detail != "summary" && detail != "steps" {
		return nil, captureRunIdentity{}, fmt.Errorf("otlpsend: -detail must be summary or steps, not %q", opts.detail)
	}

	var parsedLoopRange *timeline.LoopRange
	if strings.TrimSpace(opts.loopRange) != "" {
		lr, err := timeline.ParseLoopRange(opts.loopRange)
		if err != nil {
			return nil, captureRunIdentity{}, fmt.Errorf("otlpsend: -loop-range: %w", err)
		}
		parsedLoopRange = &lr
	}

	var align advise.Alignment
	switch strings.ToLower(strings.TrimSpace(opts.align)) {
	case "", "collective":
		align = advise.AlignCollective
	case "clock":
		align = advise.AlignClock
	default:
		return nil, captureRunIdentity{}, fmt.Errorf("otlpsend: -align must be collective or clock, not %q", opts.align)
	}

	var rankRE *regexp.Regexp
	if opts.rankPattern != "" {
		var err error
		rankRE, err = regexp.Compile(opts.rankPattern)
		if err != nil {
			return nil, captureRunIdentity{}, fmt.Errorf("otlpsend: -rank-pattern: %w", err)
		}
	}

	openLimits := cudaprof.Limits{Recorded: true}
	var (
		ranks        []advise.Rank
		primaryCap   *cudaprof.Capture
		captureID    string
		maxRecords   int64
		journalBytes int64
	)
	if len(paths) == 1 {
		cap, err := cudaprof.OpenLimits(paths[0], openLimits)
		if err != nil {
			return nil, captureRunIdentity{}, fmt.Errorf("otlpsend: open %s: %w", paths[0], err)
		}
		primaryCap = cap
		maxRecords, journalBytes = resolveDecodeLimits(cap, opts.maxRecords, opts.journalBytes)
		captureID = strings.TrimSuffix(filepath.Base(paths[0]), filepath.Ext(paths[0]))
		ranks, err = splitCaptureRanks(cap, rankRE, maxRecords, journalBytes)
		if err != nil {
			return nil, captureRunIdentity{}, fmt.Errorf("otlpsend: %w", err)
		}
	} else {
		captureID = strings.TrimSuffix(filepath.Base(paths[0]), filepath.Ext(paths[0]))
		ranks = make([]advise.Rank, 0, len(paths))
		for _, p := range paths {
			cap, err := cudaprof.OpenLimits(p, openLimits)
			if err != nil {
				return nil, captureRunIdentity{}, fmt.Errorf("otlpsend: open %s: %w", p, err)
			}
			if primaryCap == nil {
				primaryCap = cap
			}
			rm, jb := resolveDecodeLimits(cap, opts.maxRecords, opts.journalBytes)
			maxRecords = max(maxRecords, rm)
			journalBytes = max(journalBytes, jb)
			name := strings.TrimSuffix(filepath.Base(p), filepath.Ext(p))
			ranks = append(ranks, advise.Rank{Name: name, Capture: cap})
		}
	}

	windowLabel := strings.TrimSpace(opts.windowSpec)
	var windows []cudaprof.LaunchWindow
	if windowLabel != "" {
		var err error
		windows, err = resolveStepWindows(primaryCap, windowLabel, opts.windowFile, maxRecords, journalBytes)
		if err != nil {
			return nil, captureRunIdentity{}, fmt.Errorf("otlpsend: %w", err)
		}
		// When ranks share one clock (a single multi-process capture or
		// clock-aligned captures), drop out-of-window records early during
		// per-rank decoding so huge journals do not retain them in memory.
		if len(windows) > 0 && (len(paths) == 1 || align == advise.AlignClock) {
			keep := func(start, end uint64) bool {
				for _, w := range windows {
					if int64(start) >= w.Start && int64(end) <= w.End {
						return true
					}
				}
				return false
			}
			for i := range ranks {
				ranks[i].Keep = keep
			}
		}
	} else if opts.autoWarmup {
		windowLabel = "steady"
	}

	stepOpts := advise.StepOptions{
		AutoWarmup:   opts.autoWarmup,
		MaxRecords:   maxRecords,
		JournalBytes: journalBytes,
	}
	report, err := advise.AnalyzeRankSteps(ranks, align, stepOpts)
	if err != nil {
		if windowLabel != "" && strings.Contains(err.Error(), "no CUDA graph replays") || (windowLabel != "" && strings.Contains(err.Error(), "no decode steps matched")) {
			return nil, captureRunIdentity{}, fmt.Errorf("otlpsend: -window %q matched no decode steps", windowLabel)
		}
		return nil, captureRunIdentity{}, fmt.Errorf("otlpsend: %w", err)
	}

	if len(windows) > 0 {
		report.Steps = filterStepsByWindows(report.Steps, windows)
		if len(report.Steps) == 0 {
			return nil, captureRunIdentity{}, fmt.Errorf("otlpsend: -window %q matched no decode steps", windowLabel)
		}
	}

	runID := readCaptureRunIdentity(primaryCap, os.Getenv)

	var traceID string
	switch {
	case opts.deterministicTrace:
		traceID = ""
	case opts.traceSalt != "":
		traceID = cudaprof.DeterministicTraceID("tp."+detail, captureID, windowLabel, opts.traceSalt)
	default:
		traceID, err = newRandomTraceID()
		if err != nil {
			return nil, captureRunIdentity{}, fmt.Errorf("otlpsend: mint trace id: %w", err)
		}
	}

	var wallOff int64
	hasWallAnchor := false
	if opts.rebase && !opts.rebaseNow {
		wallOff, hasWallAnchor = readCaptureWallClockOffset(primaryCap)
	}

	var spans []cudaprof.Span
	if detail == "steps" {
		spans, err = report.OTLPSpans(&advise.RankStepOTLPOptions{
			TraceID:      traceID,
			CaptureID:    captureID,
			Window:       windowLabel,
			WallClockOff: wallOff,
		})
	} else {
		var outliers *advise.OutlierReport
		if orep, oerr := advise.AnalyzeOutliers(ranks, align, advise.OutlierOptions{
			StepOptions: stepOpts,
			Top:         opts.outlierTop,
		}); oerr == nil && orep != nil {
			if len(windows) > 0 {
				kept := make(map[int]bool, len(report.Steps))
				for _, st := range report.Steps {
					kept[st.Index] = true
				}
				var filtered []advise.OutlierStep
				for _, o := range orep.Outliers {
					if kept[o.StepIndex] {
						filtered = append(filtered, o)
					}
				}
				orep.Outliers = filtered
			}
			outliers = orep
		}

		rankTel := collectRankPhaseTelemetry(ranks, align)
		loopPasses, passRoofline := collectLoopPasses(ranks, primaryCap, parsedLoopRange, maxRecords, journalBytes)

		spans, err = report.OTLPSummarySpans(&advise.RankSummaryOTLPOptions{
			TraceID:      traceID,
			CaptureID:    captureID,
			Window:       windowLabel,
			WallClockOff: wallOff,
			RunIdentity: advise.RankSummaryRunIdentity{
				RunID:         runID.RunID,
				GenerationID:  runID.GenerationID,
				ProfilerMode:  runID.ProfilerMode,
				PodUID:        runID.PodUID,
				HarnessCommit: runID.HarnessCommit,
			},
			Outliers:      outliers,
			OutlierTop:    opts.outlierTop,
			RankTelemetry: rankTel,
			LoopPasses:    loopPasses,
			PassRoofline:  passRoofline,
		})
	}
	if err != nil {
		return nil, captureRunIdentity{}, fmt.Errorf("otlpsend: build %s spans: %w", detail, err)
	}

	if opts.rebaseNow {
		rebaseSpansToNow(spans)
	} else if opts.rebase && !hasWallAnchor {
		rebaseMonotonicSpansToNow(spans)
	}
	return spans, runID, nil
}

func collectRankPhaseTelemetry(ranks []advise.Rank, align advise.Alignment) map[string]advise.RankPhaseTelemetry {
	rep, err := advise.AnalyzeRanks(ranks, align)
	if err != nil || rep == nil || rep.Ranks == nil {
		return nil
	}
	tel := make(map[string]advise.RankPhaseTelemetry, len(rep.Ranks.Ranks))
	for _, rs := range rep.Ranks.Ranks {
		tel[rs.Name] = advise.RankPhaseTelemetry{
			LaunchCadenceMeanNanos: rs.HostLaunchGapMeanNanos,
			LaunchCadenceP95Nanos:  rs.HostLaunchGapP95Nanos,
			LateArrivalLagNanos:    rs.MeanLateNanos,
		}
	}
	if hs := rep.Ranks.HostStraggler; hs != nil {
		var globalCause string
		if len(hs.Causes) > 0 {
			globalCause = string(hs.Causes[0].Kind)
		}
		for _, rc := range hs.ByRank {
			t := tel[rc.Name]
			if rc.TotalLagNanos > 0 {
				t.LateArrivalLagNanos = rc.TotalLagNanos
			}
			if t.TopHostCause == "" && globalCause != "" && rc.LateArrivals > 0 {
				t.TopHostCause = globalCause
			}
			tel[rc.Name] = t
		}
	}
	return tel
}

func collectLoopPasses(
	ranks []advise.Rank,
	primaryCap *cudaprof.Capture,
	loopRange *timeline.LoopRange,
	maxRecords, journalBytes int64,
) (*timeline.GraphLoopPassBreakdown, *timeline.PassRoofline) {
	if loopRange == nil {
		return nil, nil
	}
	cap := primaryCap
	if len(ranks) > 0 && ranks[0].Capture != nil {
		cap = ranks[0].Capture
	}
	if cap == nil {
		return nil, nil
	}
	anchors, _ := timeline.ParseVisitAnchors("flash|attn|attention|sdpa|mla,fused_moe|moe,rmsnorm|layernorm")
	bd, err := timeline.AnalyzeGraphs(cap, timeline.GraphAnalysisOptions{
		VisitAnchors: anchors,
		LoopRange:    loopRange,
		Roofline:     true,
		MaxRecords:   maxRecords,
		JournalBytes: journalBytes,
	})
	if err != nil {
		return nil, nil
	}
	for _, g := range bd.Graphs {
		if g.LoopPasses != nil {
			return g.LoopPasses, g.PassRoofline
		}
	}
	return nil, nil
}

func splitCaptureRanks(cap *cudaprof.Capture, pattern *regexp.Regexp, maxRecords, journalBytes int64) ([]advise.Rank, error) {
	procs, err := timeline.SplitProcessesLimits(cap, maxRecords, journalBytes)
	if err != nil {
		return nil, err
	}
	if len(procs) < 2 {
		return nil, fmt.Errorf("capture has %d process generation(s) with device activity; -steps needs at least two ranks", len(procs))
	}
	commands := readCaptureCommands(cap)

	ranks := make([]advise.Rank, 0, len(procs))
	seen := make(map[string]uint64, len(procs))

	titleCounts := make(map[string]int, len(procs))
	for _, p := range procs {
		cmd := commands[[2]uint64{p.Process, p.Generation}]
		if isSingleTokenName(cmd) {
			titleCounts[cmd]++
		}
	}

	for _, p := range procs {
		cmd := commands[[2]uint64{p.Process, p.Generation}]
		var name string
		if pattern != nil {
			m := pattern.FindStringSubmatch(cmd)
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
		} else if isSingleTokenName(cmd) && titleCounts[cmd] == 1 {
			name = cmd
		} else if p.Generation > 1 {
			name = fmt.Sprintf("pid%d.%d", p.Process, p.Generation)
		} else {
			name = fmt.Sprintf("pid%d", p.Process)
		}
		if other, dup := seen[name]; dup {
			return nil, fmt.Errorf("processes %d and %d are both named rank %q", other, p.Process, name)
		}
		seen[name] = p.Process
		ranks = append(ranks, advise.Rank{Name: name, Capture: p.Capture})
	}
	return ranks, nil
}

func readCaptureCommands(cap *cudaprof.Capture) map[[2]uint64]string {
	out := make(map[[2]uint64]string)
	if cap == nil {
		return out
	}
	data, ok := cap.Files["capture-status.json"]
	if !ok || len(data) == 0 {
		return out
	}
	var env struct {
		Status struct {
			ProcessCompleteness *struct {
				Generations []struct {
					Process    uint64 `json:"process"`
					Generation uint64 `json:"generation"`
					Command    string `json:"command"`
				} `json:"generations"`
			} `json:"process_completeness"`
			WorkerGenerations []struct {
				Process    uint64 `json:"process"`
				Generation uint64 `json:"generation"`
				Command    string `json:"command"`
			} `json:"worker_generations"`
		} `json:"status"`
	}
	if err := json.Unmarshal(data, &env); err != nil {
		return out
	}
	if pc := env.Status.ProcessCompleteness; pc != nil {
		for _, g := range pc.Generations {
			if g.Command != "" {
				out[[2]uint64{g.Process, g.Generation}] = g.Command
			}
		}
	}
	for _, g := range env.Status.WorkerGenerations {
		k := [2]uint64{g.Process, g.Generation}
		if g.Command != "" && out[k] == "" {
			out[k] = g.Command
		}
	}
	return out
}

func isSingleTokenName(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if unicode.IsSpace(r) {
			return false
		}
	}
	return true
}

func resolveStepWindows(cap *cudaprof.Capture, spec, windowFile string, maxRecords, journalBytes int64) ([]cudaprof.LaunchWindow, error) {
	if left, right, ok := strings.Cut(spec, ":"); ok && left != "" && right != "" {
		s, err1 := strconv.ParseInt(left, 10, 64)
		e, err2 := strconv.ParseInt(right, 10, 64)
		if err1 == nil && err2 == nil {
			if s < 0 || e <= s {
				return nil, fmt.Errorf("-window %q: want start:end with 0 <= start < end", spec)
			}
			return []cudaprof.LaunchWindow{{Start: s, End: e}}, nil
		}
	}

	var supplied cudaprof.Set
	if windowFile != "" {
		f, err := os.Open(windowFile)
		if err != nil {
			return nil, fmt.Errorf("-window-file: %w", err)
		}
		defer f.Close()
		supplied, err = cudaprof.ParseWindow(f)
		if err != nil {
			return nil, fmt.Errorf("-window-file %s: %w", windowFile, err)
		}
		if sel, err := supplied.Select(spec); err == nil {
			return sel.Windows, nil
		}
	}

	var nvtxSet cudaprof.Set
	if cap != nil {
		if journals, err := timeline.Journals(cap); err == nil {
			recs, err := timeline.Decode(journals, maxRecords, journalBytes)
			if err != nil {
				return nil, err
			}
			nvtxSet = cudaprof.FromRanges(recs.Ranges)
		}
	}

	set := cudaprof.Merge(nvtxSet, supplied)
	sel, err := set.Select(spec)
	if err != nil {
		return nil, fmt.Errorf("-window: %w", err)
	}
	return sel.Windows, nil
}

func filterStepsByWindows(steps []advise.StepBreakdown, windows []cudaprof.LaunchWindow) []advise.StepBreakdown {
	var out []advise.StepBreakdown
	for _, step := range steps {
		if len(step.Ranks) == 0 {
			continue
		}
		lo, hi := step.Ranks[0].StartNanos, step.Ranks[0].EndNanos
		for _, rm := range step.Ranks[1:] {
			lo = min(lo, rm.StartNanos)
			hi = max(hi, rm.EndNanos)
		}
		for _, w := range windows {
			if lo >= w.Start && hi <= w.End {
				out = append(out, step)
				break
			}
		}
	}
	return out
}

func writeSpansJSONLFile(path string, spans []cudaprof.Span) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("otlpsend: create %s: %w", path, err)
	}
	err = cudaprof.WriteSpansJSONL(f, spans)
	closeErr := f.Close()
	if err != nil {
		return fmt.Errorf("otlpsend: write %s: %w", path, err)
	}
	if closeErr != nil {
		return fmt.Errorf("otlpsend: close %s: %w", path, closeErr)
	}
	return nil
}

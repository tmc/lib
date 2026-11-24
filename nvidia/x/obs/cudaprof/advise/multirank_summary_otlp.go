package advise

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/otlp"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// Span kinds emitted by [RankStepReport.OTLPSummarySpans].
const (
	SpanKindWindow      = "window"
	SpanKindPhaseBurst  = "phase_burst"
	SpanKindRankPhase   = "rank_phase"
	SpanKindOutlierStep = "outlier_step"
	SpanKindLoopPass    = "loop_pass"
)

// maxSkewPeakEventsPerBurst caps notable skew-peak span events attached to one
// phase burst span so event payloads remain compact.
const maxSkewPeakEventsPerBurst = 5

// RankSummaryRunIdentity carries capture run_identity join fields attached to
// the root window.<name> span in summary mode.
type RankSummaryRunIdentity struct {
	RunID         string
	GenerationID  string
	ProfilerMode  string
	PodUID        string
	HarnessCommit string
}

// RankPhaseTelemetry carries optional per-rank host launch cadence and
// straggler cause metrics attached to rank.<name> child spans.
type RankPhaseTelemetry struct {
	LaunchCadenceMeanNanos int64
	LaunchCadenceP95Nanos  int64
	LateArrivalLagNanos    int64
	TopHostCause           string
}

// RankSummaryOTLPOptions configures [RankStepReport.OTLPSummarySpans].
type RankSummaryOTLPOptions struct {
	// TraceID overrides the 32-hex-character OTLP trace_id. When empty, a
	// deterministic trace_id is derived from CaptureID and Window.
	TraceID string

	// ParentID optionally sets the 16-hex-character parent span_id for the
	// root window.<name> span.
	ParentID string

	// CaptureID identifies the capture or run attached as capture_id and used
	// when deriving deterministic trace IDs.
	CaptureID string

	// Window names the measurement window (for example "C1", "C32", "rps", or
	// "steady") used to name the root span "window.<name>".
	Window string

	// WallClockOff is added to every aligned timestamp before encoding.
	WallClockOff int64

	// RunIdentity attaches run_id, generation_id, profiler_mode, pod_uid, and
	// harness_commit attributes to the root window span when non-empty.
	RunIdentity RankSummaryRunIdentity

	// StepPhases optionally supplies a per-step phase ("prefill" or "decode")
	// aligned with r.Steps. When absent or empty for a step, phase is inferred
	// from StepBreakdown.StepID (defaulting to "decode").
	StepPhases []string

	// Outliers supplies outlier steps from [AnalyzeOutliers] emitted as
	// outlier.step.<N> child spans. When nil, outliers are derived directly
	// from r.Steps (p99+ / top OutlierTop slowest steps).
	Outliers *OutlierReport

	// OutlierTop caps the number of outlier.step.<N> child spans emitted.
	// When <= 0, [DefaultOutlierTop] (10) is used.
	OutlierTop int

	// RankTelemetry supplies optional per-rank host cadence and straggler
	// cause metrics keyed by rank name.
	RankTelemetry map[string]RankPhaseTelemetry

	// LoopPasses supplies an optional looped-3x pass breakdown emitted as
	// prefix / pass.1..pass.N / suffix child spans under the primary decode
	// phase burst.
	LoopPasses *timeline.GraphLoopPassBreakdown

	// PassRoofline supplies optional PM counter metrics (sm_active_pct,
	// tensor_pipe_pct, l2_hit_pct) joined onto LoopPasses child spans.
	PassRoofline *timeline.PassRoofline
}

type phaseBurst struct {
	phase      string // "prefill" or "decode"
	phaseIndex int    // 0-based index within phase
	steps      []StepBreakdown
	stepSet    map[int]bool
	startNanos int64
	endNanos   int64
	spanID     string
}

// OTLPSummarySpans converts r's multi-rank breakdown into a compact waterfall
// hierarchy sized for OTLP trace UIs (~50-300 spans per capture window):
//
//   - window.<name>: 1 root span per capture window carrying run_identity.
//   - phase.prefill.<idx> / phase.decode.<idx>: consecutive phase bursts with
//     aggregate step/token/busy/allreduce-wait stats and span events for
//     notable collective skew peaks.
//   - rank.<name>: per-rank child spans under each phase burst carrying host
//     launch cadence, late-arrival lag, and top host straggler cause.
//   - outlier.step.<N>: slowest outlier steps only (p99+ / top-N) annotated
//     with cause, graph_id, median_diff_ns, ratio, and straggler_rank.
//   - prefix / pass.1..pass.N / suffix: looped-pass child spans under decode
//     when LoopPasses is provided, annotated with PM counters when present.
func (r *RankStepReport) OTLPSummarySpans(opts *RankSummaryOTLPOptions) ([]otlp.Span, error) {
	if r == nil || len(r.Steps) == 0 {
		return nil, otlp.ErrEmptyOTLPBatch
	}
	var cfg RankSummaryOTLPOptions
	if opts != nil {
		cfg = *opts
	}

	// Validate intervals and compute global window bounds and negative-timestamp rebase.
	var (
		minStart    int64
		maxEnd      int64
		minShifted  int64
		haveBounds  bool
		rankNames   []string
		seenRanks   = make(map[string]bool)
	)
	for _, step := range r.Steps {
		if len(step.Ranks) == 0 {
			return nil, fmt.Errorf("advise: step %d has no rank metrics", step.Index)
		}
		for _, rm := range step.Ranks {
			if rm.EndNanos < rm.StartNanos {
				return nil, fmt.Errorf("%w: step %d rank %s end %d < start %d",
					otlp.ErrInvertedStageSpan, step.Index, rm.Name, rm.EndNanos, rm.StartNanos)
			}
			if !haveBounds {
				minStart = rm.StartNanos
				maxEnd = rm.EndNanos
				minShifted = rm.StartNanos + cfg.WallClockOff
				haveBounds = true
			} else {
				minStart = min(minStart, rm.StartNanos)
				maxEnd = max(maxEnd, rm.EndNanos)
				minShifted = min(minShifted, rm.StartNanos+cfg.WallClockOff)
			}
			if !seenRanks[rm.Name] {
				seenRanks[rm.Name] = true
				rankNames = append(rankNames, rm.Name)
			}
		}
	}
	shift := cfg.WallClockOff
	if haveBounds && minShifted < 0 {
		shift -= minShifted
	}

	windowName := strings.TrimSpace(cfg.Window)
	if windowName == "" {
		windowName = strings.TrimSpace(cfg.CaptureID)
	}
	if windowName == "" {
		windowName = "all"
	}

	traceID := cfg.TraceID
	if traceID == "" {
		traceID = otlp.DeterministicTraceID("tp.summary", cfg.CaptureID, windowName)
	}

	// 1. Root window span.
	rootSpanID := otlp.DeterministicSpanID(traceID, "window", windowName)
	rootAttrs := map[string]any{
		"span_kind":      SpanKindWindow,
		"window":         windowName,
		"step_count":     len(r.Steps),
		"rank_count":     len(rankNames),
		"step.alignment": string(r.Alignment),
		"step.boundary":  string(r.Boundary),
		"skew_p50_ns":    r.SkewP50Nanos,
		"skew_p95_ns":    r.SkewP95Nanos,
		"skew_p99_ns":    r.SkewP99Nanos,
		"skew_max_ns":    r.SkewMaxNanos,
	}
	if cfg.CaptureID != "" {
		rootAttrs["capture_id"] = cfg.CaptureID
	}
	if r.Straggler != "" {
		rootAttrs["straggler_rank"] = r.Straggler
	}
	if r.SteadyStartNanos > 0 {
		rootAttrs["steady_start_ns"] = r.SteadyStartNanos
	}
	applySummaryRunIdentityAttrs(rootAttrs, cfg.RunIdentity)

	// 2. Partition steps into consecutive prefill vs decode phase bursts.
	bursts := buildPhaseBursts(r.Steps, cfg.StepPhases, traceID)

	// Index rank dominant causes from Outliers as a fallback when RankTelemetry
	// does not already supply TopHostCause.
	outlierRankCauses := rankTopCausesFromOutliers(cfg.Outliers)

	// Estimate capacity: 1 root + bursts*(1 + ranks) + outliers + loop sections.
	outlierTop := cfg.OutlierTop
	if outlierTop <= 0 {
		outlierTop = DefaultOutlierTop
	}
	spans := make([]otlp.Span, 0, 1+len(bursts)*(1+len(rankNames))+outlierTop+8)
	spans = append(spans, otlp.Span{
		TraceID:  traceID,
		SpanID:   rootSpanID,
		ParentID: cfg.ParentID,
		Name:     "window." + windowName,
		Start:    uint64(minStart + shift),
		End:      uint64(maxEnd + shift),
		Attrs:    rootAttrs,
	})

	// Map step index -> enclosing phase burst span ID for outlier parenting.
	stepBurstSpan := make(map[int]string, len(r.Steps))
	primaryDecodeIdx := -1
	primaryDecodeSteps := -1

	for bi := range bursts {
		b := &bursts[bi]
		if b.phase == "decode" && len(b.steps) > primaryDecodeSteps {
			primaryDecodeIdx = bi
			primaryDecodeSteps = len(b.steps)
		}
		for _, st := range b.steps {
			stepBurstSpan[st.Index] = b.spanID
		}

		var (
			tokens           int64
			hasExplicitToks  bool
			totalBusy        int64
			totalSpan        int64
			allreduceWaits   []int64
			burstSkews       []int64
		)
		for _, st := range b.steps {
			if st.AcceptedTokens != nil && *st.AcceptedTokens > 0 {
				tokens += int64(*st.AcceptedTokens)
				hasExplicitToks = true
			} else if st.DraftTokens != nil && *st.DraftTokens > 0 {
				tokens += int64(*st.DraftTokens)
				hasExplicitToks = true
			}
			burstSkews = append(burstSkews, st.SkewNanos)
			for _, rm := range st.Ranks {
				totalBusy += rm.BusyNanos
				totalSpan += rm.SpanNanos
				allreduceWaits = append(allreduceWaits, rm.CollectiveWaitNanos)
			}
		}
		if !hasExplicitToks && b.phase == "decode" {
			tokens = int64(len(b.steps))
		}
		var busyPct float64
		if totalSpan > 0 {
			busyPct = roundSummaryPct(float64(totalBusy) * 100.0 / float64(totalSpan))
		}

		burstAttrs := map[string]any{
			"span_kind":             SpanKindPhaseBurst,
			"phase":                 b.phase,
			"phase.index":           b.phaseIndex,
			"window":                windowName,
			"step_count":            len(b.steps),
			"tokens":                tokens,
			"busy_pct":              busyPct,
			"allreduce_wait_p50_ns": nearestRankPercentile(allreduceWaits, 0.50),
			"allreduce_wait_p99_ns": nearestRankPercentile(allreduceWaits, 0.99),
			"skew_p50_ns":           nearestRankPercentile(burstSkews, 0.50),
			"skew_p99_ns":           nearestRankPercentile(burstSkews, 0.99),
		}
		if cfg.CaptureID != "" {
			burstAttrs["capture_id"] = cfg.CaptureID
		}

		events := buildBurstSkewEvents(b.steps, shift)

		spans = append(spans, otlp.Span{
			TraceID:  traceID,
			SpanID:   b.spanID,
			ParentID: rootSpanID,
			Name:     fmt.Sprintf("phase.%s.%d", b.phase, b.phaseIndex),
			Start:    uint64(b.startNanos + shift),
			End:      uint64(b.endNanos + shift),
			Attrs:    burstAttrs,
			Events:   events,
		})

		// 3. Per-rank child spans under this phase burst.
		spans = append(spans, buildRankPhaseSpans(b, rankNames, traceID, windowName, cfg.CaptureID, shift, cfg.RankTelemetry, outlierRankCauses)...)
	}

	// 4. Outlier step spans ONLY (from AnalyzeOutliers or derived fallback).
	outliers := selectSummaryOutliers(r, cfg.Outliers, outlierTop)
	for _, o := range outliers {
		parentID := stepBurstSpan[o.StepIndex]
		if parentID == "" {
			parentID = rootSpanID
		}
		cause := string(o.DominantCause)
		if cause == "" {
			cause = "unattributed"
		}
		oStart := o.StartNanos + shift
		oEnd := o.EndNanos + shift
		if oStart < 0 {
			oStart = 0
		}
		if oEnd < oStart {
			oEnd = oStart
		}
		oAttrs := map[string]any{
			"span_kind":      SpanKindOutlierStep,
			"window":         windowName,
			"step.index":     o.StepIndex,
			"cause":          cause,
			"graph_id":       int64(o.GraphID),
			"median_diff_ns": o.ExcessNanos,
			"ratio":          roundRatio(o.Ratio),
			"step_ns":        o.StepNanos,
			"median_ns":      o.MedianNanos,
			"skew_ns":        o.SkewNanos,
			"above_p95":      o.AboveP95,
			"above_p99":      o.AboveP99,
		}
		if o.Straggler != "" {
			oAttrs["straggler_rank"] = o.Straggler
		}
		if cfg.CaptureID != "" {
			oAttrs["capture_id"] = cfg.CaptureID
		}
		spans = append(spans, otlp.Span{
			TraceID:  traceID,
			SpanID:   otlp.DeterministicSpanID(traceID, "outlier.step", strconv.Itoa(o.StepIndex)),
			ParentID: parentID,
			Name:     fmt.Sprintf("outlier.step.%d", o.StepIndex),
			Start:    uint64(oStart),
			End:      uint64(oEnd),
			Attrs:    oAttrs,
		})
	}

	// 5. Looped 3x passes (prefix, pass.1..pass.N, suffix) under primary decode burst.
	if cfg.LoopPasses != nil {
		parentID := rootSpanID
		pStart := minStart + shift
		pEnd := maxEnd + shift
		if primaryDecodeIdx >= 0 {
			parentID = bursts[primaryDecodeIdx].spanID
			pStart = bursts[primaryDecodeIdx].startNanos + shift
			pEnd = bursts[primaryDecodeIdx].endNanos + shift
		}
		spans = append(spans, buildLoopPassSpans(cfg.LoopPasses, cfg.PassRoofline, traceID, parentID, windowName, cfg.CaptureID, pStart, pEnd)...)
	}

	return spans, nil
}

func applySummaryRunIdentityAttrs(dst map[string]any, id RankSummaryRunIdentity) {
	if id.RunID != "" {
		dst["run_id"] = id.RunID
	}
	if id.GenerationID != "" {
		dst["generation_id"] = id.GenerationID
	}
	if id.ProfilerMode != "" {
		dst["profiler_mode"] = id.ProfilerMode
	}
	if id.PodUID != "" {
		dst["pod_uid"] = id.PodUID
	}
	if id.HarnessCommit != "" {
		dst["harness_commit"] = id.HarnessCommit
	}
}

func classifyStepPhase(step StepBreakdown, override string) string {
	switch strings.ToLower(strings.TrimSpace(override)) {
	case "prefill", "extend", "prompt":
		return "prefill"
	case "decode":
		return "decode"
	}
	low := strings.ToLower(step.StepID)
	if strings.Contains(low, "prefill") || strings.Contains(low, "extend") || strings.Contains(low, "prompt") {
		return "prefill"
	}
	return "decode"
}

func buildPhaseBursts(steps []StepBreakdown, stepPhases []string, traceID string) []phaseBurst {
	var bursts []phaseBurst
	phaseCounts := map[string]int{}
	for i, st := range steps {
		var override string
		if i < len(stepPhases) {
			override = stepPhases[i]
		}
		phase := classifyStepPhase(st, override)
		stStart, stEnd, _ := stepWallSpan(st)

		if len(bursts) == 0 || bursts[len(bursts)-1].phase != phase {
			idx := phaseCounts[phase]
			phaseCounts[phase] = idx + 1
			bursts = append(bursts, phaseBurst{
				phase:      phase,
				phaseIndex: idx,
				steps:      []StepBreakdown{st},
				stepSet:    map[int]bool{st.Index: true},
				startNanos: stStart,
				endNanos:   stEnd,
				spanID:     otlp.DeterministicSpanID(traceID, "phase", phase, strconv.Itoa(idx)),
			})
			continue
		}
		cur := &bursts[len(bursts)-1]
		cur.steps = append(cur.steps, st)
		cur.stepSet[st.Index] = true
		cur.startNanos = min(cur.startNanos, stStart)
		cur.endNanos = max(cur.endNanos, stEnd)
	}
	return bursts
}

func buildBurstSkewEvents(steps []StepBreakdown, shift int64) []otlp.Event {
	type candidate struct {
		step  StepBreakdown
		start int64
	}
	var cands []candidate
	for _, st := range steps {
		if st.SkewNanos <= 0 {
			continue
		}
		stStart, _, _ := stepWallSpan(st)
		cands = append(cands, candidate{step: st, start: stStart})
	}
	if len(cands) == 0 {
		return nil
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].step.SkewNanos != cands[j].step.SkewNanos {
			return cands[i].step.SkewNanos > cands[j].step.SkewNanos
		}
		return cands[i].step.Index < cands[j].step.Index
	})
	if len(cands) > maxSkewPeakEventsPerBurst {
		cands = cands[:maxSkewPeakEventsPerBurst]
	}
	sort.Slice(cands, func(i, j int) bool {
		return cands[i].start < cands[j].start
	})
	events := make([]otlp.Event, 0, len(cands))
	for _, c := range cands {
		evTime := c.start + shift
		if evTime < 0 {
			evTime = 0
		}
		attrs := map[string]any{
			"step.index":       c.step.Index,
			"skew_ns":          c.step.SkewNanos,
			"step.collectives": c.step.Collectives,
		}
		if c.step.SkewBasis != "" {
			attrs["skew_basis"] = c.step.SkewBasis
		}
		if c.step.Straggler != "" {
			attrs["straggler_rank"] = c.step.Straggler
		}
		events = append(events, otlp.Event{
			Time:  uint64(evTime),
			Name:  "collective_skew_peak",
			Attrs: attrs,
		})
	}
	return events
}

func buildRankPhaseSpans(
	b *phaseBurst,
	rankNames []string,
	traceID string,
	windowName string,
	captureID string,
	shift int64,
	rankTel map[string]RankPhaseTelemetry,
	outlierCauses map[string]string,
) []otlp.Span {
	type rankAcc struct {
		count     int
		start     int64
		end       int64
		busySum   int64
		spanSum   int64
		waits     []int64
		lateLagNs int64
	}
	byRank := make(map[string]*rankAcc, len(rankNames))
	for _, st := range b.steps {
		for _, rm := range st.Ranks {
			acc := byRank[rm.Name]
			if acc == nil {
				acc = &rankAcc{start: rm.StartNanos, end: rm.EndNanos}
				byRank[rm.Name] = acc
			} else {
				acc.start = min(acc.start, rm.StartNanos)
				acc.end = max(acc.end, rm.EndNanos)
			}
			acc.count++
			acc.busySum += rm.BusyNanos
			acc.spanSum += rm.SpanNanos
			acc.waits = append(acc.waits, rm.CollectiveWaitNanos)
			if rm.ArrivedLast && st.SkewNanos > 0 {
				acc.lateLagNs += st.SkewNanos
			}
		}
	}

	out := make([]otlp.Span, 0, len(rankNames))
	for _, name := range rankNames {
		acc := byRank[name]
		if acc == nil || acc.count == 0 {
			continue
		}
		tel := rankTel[name]
		lateLag := acc.lateLagNs
		if tel.LateArrivalLagNanos > 0 {
			lateLag = tel.LateArrivalLagNanos
		}
		topCause := tel.TopHostCause
		if topCause == "" {
			topCause = outlierCauses[name]
		}
		var busyPct float64
		if acc.spanSum > 0 {
			busyPct = roundSummaryPct(float64(acc.busySum) * 100.0 / float64(acc.spanSum))
		}
		attrs := map[string]any{
			"span_kind":              SpanKindRankPhase,
			"window":                 windowName,
			"phase":                  b.phase,
			"phase.index":            b.phaseIndex,
			"rank":                   name,
			"step_count":             acc.count,
			"busy_pct":               busyPct,
			"allreduce_wait_p50_ns":  nearestRankPercentile(acc.waits, 0.50),
			"allreduce_wait_p99_ns":  nearestRankPercentile(acc.waits, 0.99),
			"launch_cadence_mean_ns": tel.LaunchCadenceMeanNanos,
			"launch_cadence_p95_ns":  tel.LaunchCadenceP95Nanos,
			"late_arrival_lag_ns":    lateLag,
		}
		if topCause != "" {
			attrs["top_host_cause"] = topCause
		}
		if captureID != "" {
			attrs["capture_id"] = captureID
		}
		out = append(out, otlp.Span{
			TraceID:  traceID,
			SpanID:   otlp.DeterministicSpanID(traceID, "rank", b.phase, strconv.Itoa(b.phaseIndex), name),
			ParentID: b.spanID,
			Name:     "rank." + name,
			Start:    uint64(acc.start + shift),
			End:      uint64(acc.end + shift),
			Attrs:    attrs,
		})
	}
	return out
}

func rankTopCausesFromOutliers(rep *OutlierReport) map[string]string {
	if rep == nil || len(rep.Outliers) == 0 {
		return nil
	}
	// Tally attributed lag per (rank, cause).
	lagByRank := make(map[string]map[HostStragglerCauseKind]int64)
	for _, o := range rep.Outliers {
		for _, rd := range o.Ranks {
			if rd.DominantCause == "" {
				continue
			}
			m := lagByRank[rd.Name]
			if m == nil {
				m = make(map[HostStragglerCauseKind]int64)
				lagByRank[rd.Name] = m
			}
			lag := rd.AttributedLagNanos
			if lag <= 0 {
				lag = 1
			}
			m[rd.DominantCause] += lag
		}
	}
	out := make(map[string]string, len(lagByRank))
	for name, causes := range lagByRank {
		var best HostStragglerCauseKind
		var bestLag int64
		for k, v := range causes {
			if v > bestLag || (v == bestLag && k < best) {
				best = k
				bestLag = v
			}
		}
		if best != "" {
			out[name] = string(best)
		}
	}
	return out
}

func selectSummaryOutliers(r *RankStepReport, rep *OutlierReport, top int) []OutlierStep {
	if rep != nil && len(rep.Outliers) > 0 {
		if len(rep.Outliers) <= top {
			return rep.Outliers
		}
		return rep.Outliers[:top]
	}
	// Fallback: derive outlier steps directly from r.Steps by GraphID group.
	type entry struct {
		sb    StepBreakdown
		start int64
		end   int64
		dur   int64
		gid   uint32
	}
	byGroup := make(map[string][]entry)
	for _, sb := range r.Steps {
		s, e, d := stepWallSpan(sb)
		key, gid := outlierGroupKey(sb)
		byGroup[key] = append(byGroup[key], entry{sb: sb, start: s, end: e, dur: d, gid: gid})
	}
	var out []OutlierStep
	for key, entries := range byGroup {
		if len(entries) < 2 {
			continue
		}
		durs := make([]int64, len(entries))
		for i, e := range entries {
			durs[i] = e.dur
		}
		med := nearestRankPercentile(durs, 0.50)
		p95 := nearestRankPercentile(durs, 0.95)
		p99 := nearestRankPercentile(durs, 0.99)
		for _, e := range entries {
			excess := e.dur - med
			if excess <= 0 {
				continue
			}
			var ratio float64
			if med > 0 {
				ratio = float64(e.dur) / float64(med)
			}
			out = append(out, OutlierStep{
				StepIndex:   e.sb.Index,
				StepID:      e.sb.StepID,
				GroupKey:    key,
				GraphID:     e.gid,
				StartNanos:  e.start,
				EndNanos:    e.end,
				StepNanos:   e.dur,
				MedianNanos: med,
				ExcessNanos: excess,
				Ratio:       ratio,
				AboveP95:    e.dur >= p95,
				AboveP99:    e.dur >= p99,
				SkewNanos:   e.sb.SkewNanos,
				SkewBasis:   e.sb.SkewBasis,
				Straggler:   e.sb.Straggler,
			})
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].ExcessNanos != out[j].ExcessNanos {
			return out[i].ExcessNanos > out[j].ExcessNanos
		}
		return out[i].StepIndex < out[j].StepIndex
	})
	if len(out) > top {
		out = out[:top]
	}
	return out
}

func buildLoopPassSpans(
	lp *timeline.GraphLoopPassBreakdown,
	roofline *timeline.PassRoofline,
	traceID string,
	parentID string,
	windowName string,
	captureID string,
	parentStart int64,
	parentEnd int64,
) []otlp.Span {
	if lp == nil || len(lp.Sections) == 0 {
		return nil
	}
	type secKey struct {
		kind string
		pass int
	}
	pmBySection := make(map[secKey]timeline.PassRooflineSection)
	if roofline != nil {
		for _, ps := range roofline.Sections {
			pmBySection[secKey{kind: ps.Kind, pass: ps.Pass}] = ps
		}
	}

	var sections []timeline.GraphLoopSectionStat
	var totalWeight int64
	for _, sec := range lp.Sections {
		if sec.Kind != "prefix" && sec.Kind != "pass" && sec.Kind != "suffix" {
			continue
		}
		sections = append(sections, sec)
		w := sec.TotalNanos
		if w <= 0 {
			w = sec.MeanReplayNanos
		}
		if w <= 0 {
			w = 1
		}
		totalWeight += w
	}
	if len(sections) == 0 {
		return nil
	}

	parentDur := max(int64(0), parentEnd-parentStart)
	cursor := parentStart
	out := make([]otlp.Span, 0, len(sections))

	for i, sec := range sections {
		name := loopPassSpanName(sec)
		w := sec.TotalNanos
		if w <= 0 {
			w = sec.MeanReplayNanos
		}
		if w <= 0 {
			w = 1
		}
		var end int64
		if i == len(sections)-1 {
			end = parentEnd
		} else if totalWeight > 0 && parentDur > 0 {
			sliceDur := int64(math.Round(float64(parentDur) * float64(w) / float64(totalWeight)))
			end = min(parentEnd, cursor+max(int64(0), sliceDur))
		} else {
			end = cursor
		}

		attrs := map[string]any{
			"span_kind":      SpanKindLoopPass,
			"window":         windowName,
			"section.kind":   sec.Kind,
			"section.name":   sec.Name,
			"layer_start":    sec.LayerStart,
			"layer_end":      sec.LayerEnd,
			"visit_count":    sec.VisitCount,
			"replay_count":   sec.ReplayCount,
			"mean_replay_ns": sec.MeanReplayNanos,
			"graph_pct":      roundSummaryPct(sec.GraphPct),
		}
		if sec.Pass > 0 {
			attrs["pass"] = sec.Pass
		}
		if captureID != "" {
			attrs["capture_id"] = captureID
		}
		if ps, ok := pmBySection[secKey{kind: sec.Kind, pass: sec.Pass}]; ok {
			if ps.SMActivePct != nil {
				attrs["sm_active_pct"] = roundSummaryPct(ps.SMActivePct.Mean)
			}
			if ps.TensorPipePct != nil {
				attrs["tensor_pipe_pct"] = roundSummaryPct(ps.TensorPipePct.Mean)
			}
			if ps.L2HitPct != nil {
				attrs["l2_hit_pct"] = roundSummaryPct(ps.L2HitPct.Mean)
			}
			if ps.DRAMActivePct != nil {
				attrs["dram_active_pct"] = roundSummaryPct(ps.DRAMActivePct.Mean)
			}
			if ps.Bottleneck != "" {
				attrs["bottleneck"] = ps.Bottleneck
			}
		}

		out = append(out, otlp.Span{
			TraceID:  traceID,
			SpanID:   otlp.DeterministicSpanID(traceID, "loop_pass", name),
			ParentID: parentID,
			Name:     name,
			Start:    uint64(max(int64(0), cursor)),
			End:      uint64(max(int64(0), end)),
			Attrs:    attrs,
		})
		cursor = end
	}
	return out
}

func loopPassSpanName(sec timeline.GraphLoopSectionStat) string {
	switch sec.Kind {
	case "prefix":
		return "prefix"
	case "suffix":
		return "suffix"
	case "pass":
		if sec.Pass > 0 {
			return fmt.Sprintf("pass.%d", sec.Pass)
		}
		return "pass"
	default:
		return strings.ToLower(strings.ReplaceAll(sec.Name, " ", "."))
	}
}

func nearestRankPercentile(vals []int64, p float64) int64 {
	if len(vals) == 0 {
		return 0
	}
	cp := append([]int64(nil), vals...)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	idx := int(math.Ceil(p*float64(len(cp)))) - 1
	idx = max(0, min(len(cp)-1, idx))
	return cp[idx]
}

func roundSummaryPct(v float64) float64 {
	return math.Round(v*100) / 100
}

func roundRatio(v float64) float64 {
	return math.Round(v*1000) / 1000
}

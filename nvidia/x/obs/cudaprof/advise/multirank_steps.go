package advise

import (
	"errors"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// StepBoundary names how decode steps were segmented on each rank.
type StepBoundary string

const (
	// StepBoundaryGraphReplay segments one decode step per CUDA Graph replay.
	StepBoundaryGraphReplay StepBoundary = "graph_replay"

	// StepBoundaryNVTX segments one decode step per matching NVTX range.
	StepBoundaryNVTX StepBoundary = "nvtx"
)

var defaultNVTXStepPattern = regexp.MustCompile(`(?i)^(decode[_-]?)?step([_:\s#-]*\d+)?$`)

// StepOptions configures [AnalyzeRankSteps]. Zero values select defaults.
type StepOptions struct {
	// SteadyStartNanos, when positive, discards steps whose aligned start
	// precedes this timestamp (for example a unified warm-up cut from
	// [timeline.DetectWarmup]).
	SteadyStartNanos int64

	// AutoWarmup, when true and SteadyStartNanos == 0, runs
	// [timeline.DetectWarmup] on each rank's journal and applies the unified
	// cross-rank cut max(SteadyStart_r). It returns an error if any rank
	// fails to establish a steady phase rather than guessing silently.
	AutoWarmup bool

	// WarmupOptions configures [timeline.DetectWarmup] when AutoWarmup is true.
	WarmupOptions timeline.WarmupOptions

	// NVTXStepPattern matches NVTX range names used as step boundaries.
	// When nil, a default pattern matching "step", "step_0", "decode_step_1",
	// etc. is used.
	NVTXStepPattern *regexp.Regexp

	// PreferNVTX uses matching NVTX step ranges even when graph replay
	// envelopes are also present.
	PreferNVTX bool

	// MaxRecords, when positive, overrides [timeline.MaxRecords] when decoding
	// each rank's journal. A negative value removes the record limit.
	MaxRecords int64

	// JournalBytes, when positive, overrides the default decompressed journal
	// byte limit when decoding each rank's journal. A negative value removes
	// the byte limit.
	JournalBytes int64
}

// RankStepMetrics is one rank's breakdown for a single decode step.
type RankStepMetrics struct {
	Name                string `json:"name"`
	StartNanos          int64  `json:"start_nanos"`
	EndNanos            int64  `json:"end_nanos"`
	SpanNanos           int64  `json:"span_nanos"`
	BusyNanos           int64  `json:"busy_nanos"`
	IdleNanos           int64  `json:"idle_nanos"`
	CollectiveWaitNanos int64  `json:"collective_wait_nanos"`
	ArrivedLast         bool   `json:"arrived_last"`
	GraphID             uint32 `json:"graph_id,omitempty"`
}

// StepBreakdown is the cross-rank breakdown for one matched decode step.
type StepBreakdown struct {
	Index          int               `json:"index"`
	StepID         string            `json:"step_id,omitempty"`
	Boundary       StepBoundary      `json:"boundary"`
	SkewNanos      int64             `json:"skew_nanos"`
	SkewBasis      string            `json:"skew_basis"`
	Collectives    int               `json:"collectives"`
	Straggler      string            `json:"straggler,omitempty"`
	DraftTokens    *int              `json:"draft_tokens,omitempty"`
	AcceptedTokens *int              `json:"accepted_tokens,omitempty"`
	SpecAlgo       string            `json:"spec_algo,omitempty"`
	SpecStage      string            `json:"spec_stage,omitempty"`
	Ranks          []RankStepMetrics `json:"ranks"`
}

// RankStepSummary aggregates one rank's metrics across all matched steps.
type RankStepSummary struct {
	Name                     string  `json:"name"`
	OffsetNanos              int64   `json:"offset_nanos"`
	Steps                    int     `json:"steps"`
	ArrivedLastCount         int     `json:"arrived_last_count"`
	ArrivedLastRate          float64 `json:"arrived_last_rate"`
	MeanSpanNanos            int64   `json:"mean_span_nanos"`
	P50SpanNanos             int64   `json:"p50_span_nanos"`
	P95SpanNanos             int64   `json:"p95_span_nanos"`
	P99SpanNanos             int64   `json:"p99_span_nanos"`
	MeanBusyNanos            int64   `json:"mean_busy_nanos"`
	MeanIdleNanos            int64   `json:"mean_idle_nanos"`
	TotalCollectiveWaitNanos int64   `json:"total_collective_wait_nanos"`
	MeanCollectiveWaitNanos  int64   `json:"mean_collective_wait_nanos"`
}

// RankStepReport is the per-decode-step multi-rank analysis report.
// Percentiles use the nearest-rank method (ceil(p*N)-1 over sorted samples).
type RankStepReport struct {
	Alignment        Alignment           `json:"alignment"`
	Boundary         StepBoundary        `json:"boundary"`
	OpaqueGraphs     bool                `json:"opaque_graphs,omitempty"`
	SteadyStartNanos int64               `json:"steady_start_nanos,omitempty"`
	Warmup           *timeline.WarmupCut `json:"warmup,omitempty"`
	Steps            []StepBreakdown     `json:"steps"`
	UnmatchedSteps   int                 `json:"unmatched_steps,omitempty"`
	Ranks            []RankStepSummary   `json:"ranks"`
	SkewMeanNanos    int64               `json:"skew_mean_nanos"`
	SkewP50Nanos     int64               `json:"skew_p50_nanos"`
	SkewP95Nanos     int64               `json:"skew_p95_nanos"`
	SkewP99Nanos     int64               `json:"skew_p99_nanos"`
	SkewMaxNanos     int64               `json:"skew_max_nanos"`
	Straggler        string              `json:"straggler,omitempty"`
}

type rawStep struct {
	origIdx  int
	stepID   string
	start    int64
	end      int64
	graphID  uint32
	boundary StepBoundary
	opaque   bool
	events   []timeline.Event
}

type loadedRank struct {
	steps      []rawStep
	allComm    map[string][]timeline.Event
	hasRecords bool
	records    timeline.Records
	opaque     bool
}

type analyzedRankSteps struct {
	report  *RankStepReport
	loaded  []loadedRank
	offsets []int64
	perRank [][]rawStep
	matched [][]int
}

// AnalyzeRankSteps breaks a multi-rank capture down by decode step (one CUDA
// Graph replay per step, or NVTX step ranges when graphs allow). For each step
// it computes per-rank span, busy, idle, collective wait, and arrived-last
// straggler, then aggregates across steps to report p50/p95/p99 cross-rank
// skew and per-rank straggler frequency.
func AnalyzeRankSteps(ranks []Rank, align Alignment, opts StepOptions) (*RankStepReport, error) {
	res, err := analyzeRankStepsInternal(ranks, align, opts)
	if err != nil {
		return nil, err
	}
	return res.report, nil
}

func analyzeRankStepsInternal(ranks []Rank, align Alignment, opts StepOptions) (*analyzedRankSteps, error) {
	if len(ranks) < 2 {
		return nil, errors.New("analyze rank steps: need at least two ranks")
	}
	if align != AlignCollective && align != AlignClock {
		return nil, fmt.Errorf("analyze rank steps: unknown alignment %q", align)
	}
	pattern := opts.NVTXStepPattern
	if pattern == nil {
		pattern = defaultNVTXStepPattern
	}

	loaded := make([]loadedRank, len(ranks))
	for i, r := range ranks {
		if r.Capture == nil {
			return nil, fmt.Errorf("analyze rank steps: rank %s: nil capture", r.Name)
		}
		lr, err := loadRankSteps(r.Capture, pattern, opts.PreferNVTX, r.Keep, opts.MaxRecords, opts.JournalBytes)
		if err != nil {
			return nil, fmt.Errorf("analyze rank steps: rank %s: %w", r.Name, err)
		}
		loaded[i] = lr
	}

	// Determine per-rank clock offsets.
	offsets := make([]int64, len(ranks))
	switch align {
	case AlignClock:
		for i, r := range ranks {
			offsets[i] = r.OffsetNanos
		}
	case AlignCollective:
		var err error
		offsets, err = computeCollectiveOffsets(loaded)
		if err != nil {
			return nil, err
		}
	}

	// Optional automatic per-process warm-up cut.
	steadyStart := opts.SteadyStartNanos
	var warmupCut *timeline.WarmupCut
	if opts.AutoWarmup && steadyStart == 0 {
		procs := make([]timeline.ProcessWarmup, 0, len(ranks))
		for i, r := range ranks {
			if !loaded[i].hasRecords {
				return nil, fmt.Errorf("analyze rank steps: auto warmup requires journal records on rank %s", r.Name)
			}
			cut := timeline.DetectWarmup(loaded[i].records, opts.WarmupOptions)
			if !cut.Ready {
				return nil, fmt.Errorf("analyze rank steps: auto warmup on rank %s: %s", r.Name, cut.Reason)
			}
			procs = append(procs, timeline.ProcessWarmup{
				Name:        r.Name,
				Detected:    true,
				SteadyStart: cut.UnifiedSteadyStart + offsets[i],
				Reason:      cut.Reason,
			})
		}
		unified := timeline.UnifyWarmup(procs)
		warmupCut = &unified
		if !unified.Ready {
			return nil, fmt.Errorf("analyze rank steps: %s", unified.Reason)
		}
		steadyStart = unified.UnifiedSteadyStart
	}

	// Filter each rank's steps by Keep window (raw coordinates) and
	// SteadyStartNanos (aligned clock coordinates).
	perRank := make([][]rawStep, len(ranks))
	opaqueAny := false
	for i := range ranks {
		if loaded[i].opaque {
			opaqueAny = true
		}
		for rawIdx, s := range loaded[i].steps {
			s.origIdx = rawIdx
			if ranks[i].Keep != nil && (s.start < 0 || s.end < 0 || !ranks[i].Keep(uint64(s.start), uint64(s.end))) {
				continue
			}
			if steadyStart > 0 && s.start+offsets[i] < steadyStart {
				continue
			}
			perRank[i] = append(perRank[i], s)
		}
	}

	// Match steps across ranks. When every rank has non-empty StepIDs on all
	// its steps (e.g. NVTX step IDs), match by StepID in rank 0's order;
	// otherwise match by ordinal position 0..minLen-1.
	matchedIndices, unmatched := matchRankSteps(perRank)
	if len(matchedIndices) == 0 {
		return nil, errors.New("analyze rank steps: no decode steps matched across all ranks")
	}

	boundary := perRank[0][matchedIndices[0][0]].boundary
	report := &RankStepReport{
		Alignment:        align,
		Boundary:         boundary,
		OpaqueGraphs:     opaqueAny,
		SteadyStartNanos: steadyStart,
		Warmup:           warmupCut,
		UnmatchedSteps:   unmatched,
		Steps:            make([]StepBreakdown, 0, len(matchedIndices)),
		Ranks:            make([]RankStepSummary, len(ranks)),
	}

	spanSamples := make([][]int64, len(ranks))
	busyTotals := make([]int64, len(ranks))
	idleTotals := make([]int64, len(ranks))
	waitTotals := make([]int64, len(ranks))
	lastCounts := make([]int, len(ranks))
	skews := make([]int64, 0, len(matchedIndices))
	var skewTotal int64

	for stepIdx, rankStepIdxs := range matchedIndices {
		stepRaw := make([]rawStep, len(ranks))
		for i := range ranks {
			stepRaw[i] = perRank[i][rankStepIdxs[i]]
		}
		stepNum := stepIdx
		if ranks[0].Keep != nil && steadyStart == 0 {
			stepNum = stepRaw[0].origIdx
		}
		sb := buildStepBreakdown(stepNum, ranks, stepRaw, offsets)
		report.Steps = append(report.Steps, sb)
		skews = append(skews, sb.SkewNanos)
		skewTotal += sb.SkewNanos
		report.SkewMaxNanos = max(report.SkewMaxNanos, sb.SkewNanos)

		for i, rm := range sb.Ranks {
			spanSamples[i] = append(spanSamples[i], rm.SpanNanos)
			busyTotals[i] += rm.BusyNanos
			idleTotals[i] += rm.IdleNanos
			waitTotals[i] += rm.CollectiveWaitNanos
			if rm.ArrivedLast {
				lastCounts[i]++
			}
		}
	}

	nSteps := len(report.Steps)
	report.SkewMeanNanos = skewTotal / int64(nSteps)
	report.SkewP50Nanos = percentileInt64(skews, 0.50)
	report.SkewP95Nanos = percentileInt64(skews, 0.95)
	report.SkewP99Nanos = percentileInt64(skews, 0.99)

	bestRank := 0
	for i, r := range ranks {
		var spanSum int64
		for _, sp := range spanSamples[i] {
			spanSum += sp
		}
		report.Ranks[i] = RankStepSummary{
			Name:                     r.Name,
			OffsetNanos:              offsets[i],
			Steps:                    nSteps,
			ArrivedLastCount:         lastCounts[i],
			ArrivedLastRate:          float64(lastCounts[i]) / float64(nSteps),
			MeanSpanNanos:            spanSum / int64(nSteps),
			P50SpanNanos:             percentileInt64(spanSamples[i], 0.50),
			P95SpanNanos:             percentileInt64(spanSamples[i], 0.95),
			P99SpanNanos:             percentileInt64(spanSamples[i], 0.99),
			MeanBusyNanos:            busyTotals[i] / int64(nSteps),
			MeanIdleNanos:            idleTotals[i] / int64(nSteps),
			TotalCollectiveWaitNanos: waitTotals[i],
			MeanCollectiveWaitNanos:  waitTotals[i] / int64(nSteps),
		}
		if lastCounts[i] > lastCounts[bestRank] {
			bestRank = i
		}
	}
	if lastCounts[bestRank]*2 > nSteps {
		report.Straggler = ranks[bestRank].Name
	}

	return &analyzedRankSteps{
		report:  report,
		loaded:  loaded,
		offsets: offsets,
		perRank: perRank,
		matched: matchedIndices,
	}, nil
}

// Markdown renders the per-step skew percentiles and per-rank straggler
// frequency table.
func (r *RankStepReport) Markdown() string {
	if r == nil {
		return ""
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "## Per-Step Rank Breakdown\n\n")
	fmt.Fprintf(&sb, "%d ranks, %d steps (%s, aligned by %s); skew p50 %.1f us, p95 %.1f us, p99 %.1f us, max %.1f us",
		len(r.Ranks), len(r.Steps), r.Boundary, r.Alignment,
		float64(r.SkewP50Nanos)/1e3, float64(r.SkewP95Nanos)/1e3, float64(r.SkewP99Nanos)/1e3, float64(r.SkewMaxNanos)/1e3)
	if r.Straggler != "" {
		fmt.Fprintf(&sb, "; dominant straggler %s", r.Straggler)
	}
	if r.SteadyStartNanos > 0 {
		fmt.Fprintf(&sb, "; steady cut %d ns", r.SteadyStartNanos)
	}
	sb.WriteString(".\n\n")
	sb.WriteString("| rank | steps | arrived last | straggler % | mean span ms | p95 span ms | mean busy ms | mean idle ms | mean coll wait us |\n")
	sb.WriteString("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
	for _, rk := range r.Ranks {
		fmt.Fprintf(&sb, "| %s | %d | %d | %.1f%% | %.3f | %.3f | %.3f | %.3f | %.1f |\n",
			rk.Name, rk.Steps, rk.ArrivedLastCount, rk.ArrivedLastRate*100,
			float64(rk.MeanSpanNanos)/1e6, float64(rk.P95SpanNanos)/1e6,
			float64(rk.MeanBusyNanos)/1e6, float64(rk.MeanIdleNanos)/1e6,
			float64(rk.MeanCollectiveWaitNanos)/1e3)
	}
	sb.WriteString("\n")
	return sb.String()
}

func loadRankSteps(cap *obsprofcore.Capture, nvtxPattern *regexp.Regexp, preferNVTX bool, keep func(start, end uint64) bool, maxRecords, journalBytes int64) (loadedRank, error) {
	out := loadedRank{
		allComm: make(map[string][]timeline.Event),
	}

	// Try journal decode first: it preserves Graphs, Activities, Ranges, and APIs.
	if journals, err := timeline.Journals(cap); err == nil {
		recs, err := timeline.DecodeWithOptions(journals, timeline.DecodeOptions{
			MaxRecords:   maxRecords,
			MaxBytes:     journalBytes,
			KeepActivity: keep,
		})
		if err == nil {
			out.hasRecords = true
			out.records = recs
			out.opaque = len(recs.Graphs) > 0 && recs.GraphNodes == 0

			allEvents := make([]timeline.Event, 0, len(recs.Activities))
			for _, a := range recs.Activities {
				if a.End <= a.Start {
					continue
				}
				sub := a.Subtype
				if sub == "" {
					sub = "kernel"
				}
				ev := timeline.Event{
					Subtype:     sub,
					Name:        a.Name,
					Stream:      a.Stream,
					DurationNs:  uint64(a.End - a.Start),
					Start:       uint64(a.Start),
					End:         uint64(a.End),
					Correlation: a.Correlation,
					GraphID:     a.GraphID,
					Grid:        a.Grid,
					Block:       a.Block,
					CopyKind:    a.CopyKind,
				}
				allEvents = append(allEvents, ev)
				if commKind(ev) != "" && (keep == nil || keep(ev.Start, ev.End)) {
					out.allComm[ev.Name] = append(out.allComm[ev.Name], ev)
				}
			}
			for _, evs := range out.allComm {
				sort.Slice(evs, func(i, j int) bool { return evs[i].Start < evs[j].Start })
			}

			if preferNVTX {
				if steps := stepsFromNVTX(recs.Ranges, recs.APIs, allEvents, nvtxPattern); len(steps) > 0 {
					out.steps = steps
					return out, nil
				}
			}
			if len(recs.Graphs) > 0 {
				out.steps = stepsFromGraphs(recs.Graphs, allEvents, recs.Ranges, recs.APIs, nvtxPattern, out.opaque)
				return out, nil
			}
			if steps := stepsFromGraphNodes(allEvents); len(steps) > 0 {
				out.steps = steps
				return out, nil
			}
			if steps := stepsFromNVTX(recs.Ranges, recs.APIs, allEvents, nvtxPattern); len(steps) > 0 {
				out.steps = steps
				return out, nil
			}
			return out, errors.New("no CUDA graph replays or matching NVTX step ranges found in journal")
		}
		if errors.Is(err, timeline.ErrJournalBytes) || errors.Is(err, wire.ErrRecordLimit) {
			return out, err
		}
	}

	// Fallback to timeline.Events(cap) for pprof/JSON captures with timestamps.
	streams, opaque := timeline.Events(cap)
	out.opaque = opaque
	var graphTraces []timeline.Activity
	var allEvents []timeline.Event
	for _, evs := range streams {
		for _, ev := range evs {
			if ev.End <= ev.Start {
				continue
			}
			if keep != nil && !keep(ev.Start, ev.End) {
				continue
			}
			if ev.Subtype == "graph_trace" {
				graphTraces = append(graphTraces, timeline.Activity{
					Start:       int64(ev.Start),
					End:         int64(ev.End),
					GraphID:     ev.GraphID,
					Correlation: ev.Correlation,
					Name:        ev.Name,
					Subtype:     ev.Subtype,
				})
				continue
			}
			allEvents = append(allEvents, ev)
			if commKind(ev) != "" && (keep == nil || keep(ev.Start, ev.End)) {
				out.allComm[ev.Name] = append(out.allComm[ev.Name], ev)
			}
		}
	}
	for _, evs := range out.allComm {
		sort.Slice(evs, func(i, j int) bool { return evs[i].Start < evs[j].Start })
	}

	if len(graphTraces) > 0 {
		out.opaque = len(allEvents) == 0
		out.steps = stepsFromGraphs(graphTraces, allEvents, nil, nil, nvtxPattern, out.opaque)
		return out, nil
	}
	if steps := stepsFromGraphNodes(allEvents); len(steps) > 0 {
		out.steps = steps
		return out, nil
	}
	return out, errors.New("no CUDA graph replays or matching NVTX step ranges found")
}

func stepsFromGraphs(
	graphs []timeline.Activity,
	events []timeline.Event,
	ranges []timeline.Range,
	apis map[uint32]timeline.Span,
	nvtxPattern *regexp.Regexp,
	opaque bool,
) []rawStep {
	sortedGraphs := make([]timeline.Activity, 0, len(graphs))
	for _, g := range graphs {
		if g.End > g.Start {
			sortedGraphs = append(sortedGraphs, g)
		}
	}
	sort.Slice(sortedGraphs, func(i, j int) bool {
		if sortedGraphs[i].Start != sortedGraphs[j].Start {
			return sortedGraphs[i].Start < sortedGraphs[j].Start
		}
		return sortedGraphs[i].End < sortedGraphs[j].End
	})

	var stepRanges []timeline.Range
	for _, r := range ranges {
		if r.End >= r.Start && nvtxPattern.MatchString(r.Name) {
			stepRanges = append(stepRanges, r)
		}
	}

	steps := make([]rawStep, 0, len(sortedGraphs))
	for _, g := range sortedGraphs {
		var stepEvs []timeline.Event
		if !opaque {
			for _, ev := range events {
				evStart, evEnd := int64(ev.Start), int64(ev.End)
				if evEnd <= g.Start || evStart >= g.End {
					continue
				}
				if g.GraphID != 0 && ev.GraphID != 0 && ev.GraphID != g.GraphID {
					continue
				}
				stepEvs = append(stepEvs, ev)
			}
		}
		stepID := ""
		if len(stepRanges) > 0 && g.Correlation != 0 {
			if api, ok := apis[g.Correlation]; ok {
				for _, r := range stepRanges {
					if api.Start >= r.Start && api.Start <= r.End {
						stepID = r.Name
						break
					}
				}
			}
		}
		steps = append(steps, rawStep{
			stepID:   stepID,
			start:    g.Start,
			end:      g.End,
			graphID:  g.GraphID,
			boundary: StepBoundaryGraphReplay,
			opaque:   opaque,
			events:   stepEvs,
		})
	}
	return steps
}

// stepsFromGraphNodes groups device events carrying GraphID != 0 by
// (GraphID, Correlation) when replay envelopes are absent.
func stepsFromGraphNodes(events []timeline.Event) []rawStep {
	type key struct {
		graphID     uint32
		correlation uint32
	}
	groups := make(map[key][]timeline.Event)
	for _, ev := range events {
		if ev.GraphID == 0 || ev.Correlation == 0 || ev.End <= ev.Start {
			continue
		}
		k := key{ev.GraphID, ev.Correlation}
		groups[k] = append(groups[k], ev)
	}
	if len(groups) == 0 {
		return nil
	}
	steps := make([]rawStep, 0, len(groups))
	for k, evs := range groups {
		lo, hi := int64(evs[0].Start), int64(evs[0].End)
		for _, ev := range evs[1:] {
			lo = min(lo, int64(ev.Start))
			hi = max(hi, int64(ev.End))
		}
		steps = append(steps, rawStep{
			start:    lo,
			end:      hi,
			graphID:  k.graphID,
			boundary: StepBoundaryGraphReplay,
			events:   evs,
		})
	}
	sort.Slice(steps, func(i, j int) bool {
		if steps[i].start != steps[j].start {
			return steps[i].start < steps[j].start
		}
		return steps[i].end < steps[j].end
	})
	return steps
}

func stepsFromNVTX(
	ranges []timeline.Range,
	apis map[uint32]timeline.Span,
	events []timeline.Event,
	pattern *regexp.Regexp,
) []rawStep {
	var matched []timeline.Range
	for _, r := range ranges {
		if r.End > r.Start && pattern.MatchString(r.Name) {
			matched = append(matched, r)
		}
	}
	if len(matched) == 0 {
		return nil
	}
	sort.Slice(matched, func(i, j int) bool {
		if matched[i].Start != matched[j].Start {
			return matched[i].Start < matched[j].Start
		}
		return matched[i].End < matched[j].End
	})

	steps := make([]rawStep, 0, len(matched))
	for _, r := range matched {
		var stepEvs []timeline.Event
		for _, ev := range events {
			if ev.Correlation != 0 {
				if api, ok := apis[ev.Correlation]; ok {
					if api.Start >= r.Start && api.Start <= r.End {
						stepEvs = append(stepEvs, ev)
					}
					continue
				}
			}
			// Fallback when API correlation is absent: overlap with range window.
			if int64(ev.End) > r.Start && int64(ev.Start) < r.End {
				stepEvs = append(stepEvs, ev)
			}
		}
		start, end := r.Start, r.End
		if len(stepEvs) > 0 {
			lo, hi := int64(stepEvs[0].Start), int64(stepEvs[0].End)
			for _, ev := range stepEvs[1:] {
				lo = min(lo, int64(ev.Start))
				hi = max(hi, int64(ev.End))
			}
			start, end = lo, hi
		}
		steps = append(steps, rawStep{
			stepID:   r.Name,
			start:    start,
			end:      end,
			boundary: StepBoundaryNVTX,
			events:   stepEvs,
		})
	}
	return steps
}

func computeCollectiveOffsets(loaded []loadedRank) ([]int64, error) {
	names := make(map[string]bool)
	for _, d := range loaded {
		for n := range d.allComm {
			names[n] = true
		}
	}
	sorted := make([]string, 0, len(names))
	for n := range names {
		sorted = append(sorted, n)
	}
	sort.Strings(sorted)

	type match struct{ evs []timeline.Event }
	var matches []match
	for _, n := range sorted {
		lo := -1
		for _, d := range loaded {
			c := len(d.allComm[n])
			if lo < 0 || c < lo {
				lo = c
			}
		}
		for k := 0; k < lo; k++ {
			m := match{evs: make([]timeline.Event, len(loaded))}
			for i, d := range loaded {
				m.evs[i] = d.allComm[n][k]
			}
			matches = append(matches, m)
		}
	}
	if len(matches) == 0 {
		return nil, errors.New("analyze rank steps: no collective appears on every rank, so there is nothing to align on; use clock alignment")
	}
	offsets := make([]int64, len(loaded))
	for i := range loaded {
		d := make([]int64, len(matches))
		for k, m := range matches {
			d[k] = int64(m.evs[0].End) - int64(m.evs[i].End)
		}
		sort.Slice(d, func(a, b int) bool { return d[a] < d[b] })
		offsets[i] = d[len(d)/2]
	}
	return offsets, nil
}

func matchRankSteps(perRank [][]rawStep) (matched [][]int, unmatched int) {
	allHaveIDs := true
	for _, steps := range perRank {
		if len(steps) == 0 {
			return nil, 0
		}
		for _, s := range steps {
			if s.stepID == "" {
				allHaveIDs = false
				break
			}
		}
		if !allHaveIDs {
			break
		}
	}

	if allHaveIDs {
		// Match by StepID (occurrence-numbered if a StepID repeats).
		type idOcc struct {
			id  string
			occ int
		}
		rankMaps := make([]map[idOcc]int, len(perRank))
		order := make([]idOcc, 0, len(perRank[0]))
		for r, steps := range perRank {
			counts := make(map[string]int)
			m := make(map[idOcc]int, len(steps))
			for idx, s := range steps {
				k := idOcc{s.stepID, counts[s.stepID]}
				counts[s.stepID]++
				m[k] = idx
				if r == 0 {
					order = append(order, k)
				}
			}
			rankMaps[r] = m
		}
		for _, k := range order {
			idxs := make([]int, len(perRank))
			ok := true
			for r := range perRank {
				idx, found := rankMaps[r][k]
				if !found {
					ok = false
					break
				}
				idxs[r] = idx
			}
			if ok {
				matched = append(matched, idxs)
			}
		}
		maxSteps := 0
		for _, steps := range perRank {
			maxSteps = max(maxSteps, len(steps))
		}
		return matched, max(0, maxSteps-len(matched))
	}

	lo, hi := len(perRank[0]), len(perRank[0])
	for _, steps := range perRank[1:] {
		lo = min(lo, len(steps))
		hi = max(hi, len(steps))
	}
	matched = make([][]int, lo)
	for k := 0; k < lo; k++ {
		idxs := make([]int, len(perRank))
		for r := range perRank {
			idxs[r] = k
		}
		matched[k] = idxs
	}
	return matched, hi - lo
}

func buildStepBreakdown(stepIdx int, ranks []Rank, stepRaw []rawStep, offsets []int64) StepBreakdown {
	sb := StepBreakdown{
		Index:    stepIdx,
		StepID:   stepRaw[0].stepID,
		Boundary: stepRaw[0].boundary,
		Ranks:    make([]RankStepMetrics, len(ranks)),
	}

	// Per-rank span, busy, idle, and per-rank collectives inside this step.
	rankComms := make([]map[string][]timeline.Event, len(ranks))
	for i, r := range ranks {
		s := stepRaw[i]
		start := s.start + offsets[i]
		end := s.end + offsets[i]
		span := max(int64(0), end-start)

		var busy int64
		if s.opaque {
			busy = span
		} else {
			var ivs []interval
			for _, ev := range s.events {
				if !deviceWorkSubtype(ev.Subtype, true) || ev.End <= ev.Start {
					continue
				}
				lo := max(s.start, int64(ev.Start))
				hi := min(s.end, int64(ev.End))
				if hi > lo {
					ivs = append(ivs, interval{uint64(lo), uint64(hi)})
				}
			}
			busy = int64(total(union(ivs)))
		}
		idle := max(int64(0), span-busy)

		sb.Ranks[i] = RankStepMetrics{
			Name:       r.Name,
			StartNanos: start,
			EndNanos:   end,
			SpanNanos:  span,
			BusyNanos:  busy,
			IdleNanos:  idle,
			GraphID:    s.graphID,
		}

		cm := make(map[string][]timeline.Event)
		for _, ev := range s.events {
			if ev.End > ev.Start && commKind(ev) != "" {
				cm[ev.Name] = append(cm[ev.Name], ev)
			}
		}
		for _, evs := range cm {
			sort.Slice(evs, func(a, b int) bool { return evs[a].Start < evs[b].Start })
		}
		rankComms[i] = cm
	}

	// Match collectives within this step by kernel name and occurrence order.
	commNames := make(map[string]bool)
	for _, cm := range rankComms {
		for n := range cm {
			commNames[n] = true
		}
	}
	sortedNames := make([]string, 0, len(commNames))
	for n := range commNames {
		sortedNames = append(sortedNames, n)
	}
	sort.Strings(sortedNames)

	lastVotes := make([]int, len(ranks))
	lateSum := make([]int64, len(ranks))
	var maxCollSkew int64
	matchedColls := 0

	for _, n := range sortedNames {
		lo := -1
		for _, cm := range rankComms {
			c := len(cm[n])
			if lo < 0 || c < lo {
				lo = c
			}
		}
		for k := 0; k < lo; k++ {
			matchedColls++
			first, last, lastRank := int64(0), int64(0), 0
			for i := range ranks {
				ev := rankComms[i][n][k]
				st := int64(ev.Start) + offsets[i]
				if i == 0 || st < first {
					first = st
				}
				if i == 0 || st > last {
					last, lastRank = st, i
				}
			}
			skew := last - first
			maxCollSkew = max(maxCollSkew, skew)
			if skew > 0 {
				lastVotes[lastRank]++
			}
			for i := range ranks {
				ev := rankComms[i][n][k]
				st := int64(ev.Start) + offsets[i]
				lateSum[i] += st - first
				sb.Ranks[i].CollectiveWaitNanos += min(last-st, int64(ev.End-ev.Start))
			}
		}
	}

	sb.Collectives = matchedColls
	if matchedColls > 0 {
		sb.SkewBasis = "collective_arrival"
		sb.SkewNanos = maxCollSkew
		if maxCollSkew > 0 {
			best := 0
			for i := 1; i < len(ranks); i++ {
				if lastVotes[i] > lastVotes[best] || (lastVotes[i] == lastVotes[best] && lateSum[i] > lateSum[best]) {
					best = i
				}
			}
			sb.Ranks[best].ArrivedLast = true
			sb.Straggler = ranks[best].Name
		}
		return sb
	}

	// No matched collectives in this step (e.g. opaque graph replays): use
	// step completion time skew across ranks.
	sb.SkewBasis = "step_completion"
	firstEnd, lastEnd, lastRank := sb.Ranks[0].EndNanos, sb.Ranks[0].EndNanos, 0
	for i := 1; i < len(ranks); i++ {
		e := sb.Ranks[i].EndNanos
		if e < firstEnd {
			firstEnd = e
		}
		if e > lastEnd {
			lastEnd, lastRank = e, i
		}
	}
	sb.SkewNanos = lastEnd - firstEnd
	if sb.SkewNanos > 0 {
		sb.Ranks[lastRank].ArrivedLast = true
		sb.Straggler = ranks[lastRank].Name
	}
	return sb
}

// percentileInt64 returns the nearest-rank percentile p in [0, 1] of vals.
func percentileInt64(vals []int64, p float64) int64 {
	n := len(vals)
	if n == 0 {
		return 0
	}
	cp := append([]int64(nil), vals...)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	if p <= 0 {
		return cp[0]
	}
	if p >= 1 {
		return cp[n-1]
	}
	idx := int(math.Ceil(p*float64(n))) - 1
	idx = max(0, min(n-1, idx))
	return cp[idx]
}

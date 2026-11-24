package advise

import (
	"fmt"
	"math"
	"regexp"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// DefaultOutlierTop is the default maximum number of slowest outlier steps
// reported by [AnalyzeOutliers].
const DefaultOutlierTop = 10

var trailingStepDigitsRe = regexp.MustCompile(`[_:\s#-]*\d+$`)

// OutlierOptions configures [AnalyzeOutliers]. Zero values select defaults.
type OutlierOptions struct {
	StepOptions

	// Top is the maximum number of slowest outlier steps to report across all
	// GraphID groups. When <= 0, [DefaultOutlierTop] (10) is used.
	Top int

	// MinPercentile, when in (0, 1], restricts reported outliers to steps at or
	// above this duration percentile within their GraphID group (for example
	// 0.95 or 0.99). When 0, all steps strictly slower than their group's
	// median are eligible, ranked by excess duration up to Top.
	MinPercentile float64

	// KVTelemetry, when non-nil, joins each reported outlier step against
	// overlapping or preceding KV cache occupancy, eviction, preemption, and
	// retraction telemetry samples. When nil, [AnalyzeOutliers] auto-discovers
	// an embedded sglang-metrics.jsonl or kv-telemetry.jsonl sidecar if present.
	KVTelemetry *KVTelemetry
}

// OutlierCause records one host-side cause attributed to a rank during an
// outlier step.
type OutlierCause struct {
	Kind               HostStragglerCauseKind `json:"kind"`
	AttributedLagNanos int64                  `json:"attributed_lag_nanos"`
	AttributedLagMs    float64                `json:"attributed_lag_ms"`
	SharePct           float64                `json:"share_pct"`
	TopNames           []string               `json:"top_names,omitempty"`
}

// OutlierRankDiff compares one rank's breakdown in an outlier step against the
// median step of the same GraphID group, joined with per-rank host straggler
// cause attribution inside the outlier step's time interval.
type OutlierRankDiff struct {
	Name                     string                 `json:"name"`
	ArrivedLast              bool                   `json:"arrived_last,omitempty"`
	SpanNanos                int64                  `json:"span_nanos"`
	SpanDeltaNanos           int64                  `json:"span_delta_nanos"`
	ComputeDeltaNanos        int64                  `json:"compute_delta_nanos"`
	ComputeDeltaMs           float64                `json:"compute_delta_ms"`
	CollectiveWaitDeltaNanos int64                  `json:"collective_wait_delta_nanos"`
	CollectiveWaitDeltaMs    float64                `json:"collective_wait_delta_ms"`
	IdleDeltaNanos           int64                  `json:"idle_delta_nanos"`
	IdleDeltaMs              float64                `json:"idle_delta_ms"`
	DominantCause            HostStragglerCauseKind `json:"dominant_cause,omitempty"`
	AttributedLagNanos       int64                  `json:"attributed_lag_nanos,omitempty"`
	Causes                   []OutlierCause         `json:"causes,omitempty"`
}

// OutlierGroupSummary summarizes step duration statistics for one GraphID (or
// ungraphed) step group.
type OutlierGroupSummary struct {
	GroupKey        string  `json:"group_key"`
	GraphID         uint32  `json:"graph_id,omitempty"`
	StepCount       int     `json:"step_count"`
	MedianStepIndex int     `json:"median_step_index"`
	MedianNanos     int64   `json:"median_nanos"`
	MedianMs        float64 `json:"median_ms"`
	P95Nanos        int64   `json:"p95_nanos"`
	P95Ms           float64 `json:"p95_ms"`
	P99Nanos        int64   `json:"p99_nanos"`
	P99Ms           float64 `json:"p99_ms"`
	MaxNanos        int64   `json:"max_nanos"`
	MaxMs           float64 `json:"max_ms"`
	OutlierCount    int     `json:"outlier_count"`
}

// OutlierStep is the autopsy of one slow outlier step diffed against the
// median step of the same GraphID group.
type OutlierStep struct {
	Rank          int                    `json:"rank"`
	StepIndex     int                    `json:"step_index"`
	StepID        string                 `json:"step_id,omitempty"`
	GroupKey      string                 `json:"group_key"`
	GraphID       uint32                 `json:"graph_id,omitempty"`
	StartNanos    int64                  `json:"start_nanos"`
	EndNanos      int64                  `json:"end_nanos"`
	StepNanos     int64                  `json:"step_nanos"`
	StepMs        float64                `json:"step_ms"`
	MedianNanos   int64                  `json:"median_nanos"`
	MedianMs      float64                `json:"median_ms"`
	ExcessNanos   int64                  `json:"excess_nanos"`
	ExcessMs      float64                `json:"excess_ms"`
	Ratio         float64                `json:"ratio"`
	AboveP95      bool                   `json:"above_p95,omitempty"`
	AboveP99      bool                   `json:"above_p99,omitempty"`
	SkewNanos     int64                  `json:"skew_nanos"`
	SkewBasis     string                 `json:"skew_basis"`
	Straggler     string                 `json:"straggler,omitempty"`
	DominantCause HostStragglerCauseKind `json:"dominant_cause,omitempty"`
	TopCauseNames []string               `json:"top_cause_names,omitempty"`
	KVPressure    *OutlierKVPressure     `json:"kv_pressure,omitempty"`
	Ranks         []OutlierRankDiff      `json:"ranks"`
}

// OutlierReport is the output of [AnalyzeOutliers].
type OutlierReport struct {
	Alignment         Alignment             `json:"alignment"`
	Boundary          StepBoundary          `json:"boundary"`
	OpaqueGraphs      bool                  `json:"opaque_graphs,omitempty"`
	SteadyStartNanos  int64                 `json:"steady_start_nanos,omitempty"`
	Warmup            *timeline.WarmupCut   `json:"warmup,omitempty"`
	RankCount         int                   `json:"rank_count"`
	TotalSteps        int                   `json:"total_steps"`
	UnmatchedSteps    int                   `json:"unmatched_steps,omitempty"`
	Top               int                   `json:"top"`
	MinPercentile     float64               `json:"min_percentile,omitempty"`
	KVTelemetrySource string                `json:"kv_telemetry_source,omitempty"`
	KVCapacity        *KVCapacityBreakdown  `json:"kv_capacity,omitempty"`
	Groups            []OutlierGroupSummary `json:"groups"`
	Outliers          []OutlierStep         `json:"outliers"`
}

// AnalyzeOutliers groups multi-rank decode steps by GraphID (falling back to
// normalized step signature or "ungraphed" when GraphID == 0), computes each
// group's median/p95/p99 step duration, selects the top-K slowest outlier
// steps, diffs each outlier against the median step of the same GraphID, and
// joins with per-arrival host straggler cause attribution inside the outlier
// step's time interval.
func AnalyzeOutliers(ranks []Rank, align Alignment, opts OutlierOptions) (*OutlierReport, error) {
	if opts.MinPercentile < 0 || opts.MinPercentile > 1 || math.IsNaN(opts.MinPercentile) {
		return nil, fmt.Errorf("analyze outliers: invalid min_percentile %v (want [0, 1])", opts.MinPercentile)
	}
	topK := opts.Top
	if topK <= 0 {
		topK = DefaultOutlierTop
	}

	analyzed, err := analyzeRankStepsInternal(ranks, align, opts.StepOptions)
	if err != nil {
		return nil, err
	}
	stepRep := analyzed.report

	type stepEntry struct {
		idx      int
		sb       StepBreakdown
		start    int64
		end      int64
		dur      int64
		groupKey string
		graphID  uint32
	}

	type groupBucket struct {
		key     string
		graphID uint32
		entries []stepEntry
	}

	groupMap := make(map[string]*groupBucket)
	var groupOrder []string

	for idx, sb := range stepRep.Steps {
		start, end, dur := stepWallSpan(sb)
		key, gid := outlierGroupKey(sb)
		gb := groupMap[key]
		if gb == nil {
			gb = &groupBucket{key: key, graphID: gid}
			groupMap[key] = gb
			groupOrder = append(groupOrder, key)
		}
		gb.entries = append(gb.entries, stepEntry{
			idx:      idx,
			sb:       sb,
			start:    start,
			end:      end,
			dur:      dur,
			groupKey: key,
			graphID:  gid,
		})
	}
	sort.Slice(groupOrder, func(i, j int) bool {
		gi, gj := groupMap[groupOrder[i]], groupMap[groupOrder[j]]
		if gi.graphID != gj.graphID {
			if gi.graphID == 0 {
				return false
			}
			if gj.graphID == 0 {
				return true
			}
			return gi.graphID < gj.graphID
		}
		return gi.key < gj.key
	})

	type outlierCandidate struct {
		entry       stepEntry
		medianEntry stepEntry
		medianNanos int64
		p95Nanos    int64
		p99Nanos    int64
		excessNanos int64
		ratio       float64
	}

	groups := make([]OutlierGroupSummary, 0, len(groupOrder))
	var candidates []outlierCandidate

	for _, key := range groupOrder {
		gb := groupMap[key]
		sorted := append([]stepEntry(nil), gb.entries...)
		sort.Slice(sorted, func(i, j int) bool {
			if sorted[i].dur != sorted[j].dur {
				return sorted[i].dur < sorted[j].dur
			}
			return sorted[i].idx < sorted[j].idx
		})

		durs := make([]int64, len(sorted))
		for i, e := range sorted {
			durs[i] = e.dur
		}

		medIdx := nearestRankIndex(len(sorted), 0.50)
		medEntry := sorted[medIdx]
		medNs := medEntry.dur
		p95Ns := percentileInt64(durs, 0.95)
		p99Ns := percentileInt64(durs, 0.99)
		maxNs := sorted[len(sorted)-1].dur

		var threshNs int64
		if opts.MinPercentile > 0 {
			threshNs = percentileInt64(durs, opts.MinPercentile)
		}

		outlierCount := 0
		for _, e := range gb.entries {
			excess := e.dur - medNs
			if excess <= 0 {
				continue
			}
			if opts.MinPercentile > 0 && e.dur < threshNs {
				continue
			}
			ratio := 1.0
			if medNs > 0 {
				ratio = float64(e.dur) / float64(medNs)
			}
			outlierCount++
			candidates = append(candidates, outlierCandidate{
				entry:       e,
				medianEntry: medEntry,
				medianNanos: medNs,
				p95Nanos:    p95Ns,
				p99Nanos:    p99Ns,
				excessNanos: excess,
				ratio:       ratio,
			})
		}

		groups = append(groups, OutlierGroupSummary{
			GroupKey:        gb.key,
			GraphID:         gb.graphID,
			StepCount:       len(gb.entries),
			MedianStepIndex: medEntry.idx,
			MedianNanos:     medNs,
			MedianMs:        nsToMs(medNs),
			P95Nanos:        p95Ns,
			P95Ms:           nsToMs(p95Ns),
			P99Nanos:        p99Ns,
			P99Ms:           nsToMs(p99Ns),
			MaxNanos:        maxNs,
			MaxMs:           nsToMs(maxNs),
			OutlierCount:    outlierCount,
		})
	}

	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].excessNanos != candidates[j].excessNanos {
			return candidates[i].excessNanos > candidates[j].excessNanos
		}
		if candidates[i].ratio != candidates[j].ratio {
			return candidates[i].ratio > candidates[j].ratio
		}
		return candidates[i].entry.idx < candidates[j].entry.idx
	})
	if len(candidates) > topK {
		candidates = candidates[:topK]
	}

	var acts []rankHostActivity
	var runqueueBudgets []int64
	if len(candidates) > 0 {
		acts = make([]rankHostActivity, len(ranks))
		runqueueBudgets = make([]int64, len(ranks))
		for i, r := range ranks {
			streams := rankStreamsFromLoaded(r, analyzed.loaded[i])
			acts[i] = loadRankHostActivity(r, streams)
			runqueueBudgets[i] = acts[i].runqueueWaitNs
		}
	}

	kvTel := opts.KVTelemetry
	if kvTel == nil {
		discovered, err := discoverEmbeddedKVTelemetry(ranks)
		if err != nil {
			return nil, fmt.Errorf("analyze outliers: %w", err)
		}
		kvTel = discovered
	}
	var kvSamples []KVTelemetrySample
	var kvCap *KVCapacityBreakdown
	var kvSrc string
	if kvTel != nil {
		kvCap = kvTel.Capacity
		kvSrc = kvTel.Source
		if len(kvTel.Samples) > 0 {
			kvSamples = append([]KVTelemetrySample(nil), kvTel.Samples...)
			sortKVTelemetrySamples(kvSamples)
		}
	}

	outliers := make([]OutlierStep, 0, len(candidates))
	for rankPos, c := range candidates {
		e := c.entry
		med := c.medianEntry
		rankStepIdxs := analyzed.matched[e.idx]
		stepRaw := make([]rawStep, len(ranks))
		for i := range ranks {
			stepRaw[i] = analyzed.perRank[i][rankStepIdxs[i]]
		}

		rankDiffs := make([]OutlierRankDiff, len(e.sb.Ranks))
		for i, rm := range e.sb.Ranks {
			medRM := med.sb.Ranks[i]
			compDelta := rankComputeNanos(rm) - rankComputeNanos(medRM)
			waitDelta := rm.CollectiveWaitNanos - medRM.CollectiveWaitNanos
			idleDelta := rm.IdleNanos - medRM.IdleNanos
			spanDelta := rm.SpanNanos - medRM.SpanNanos
			rankDiffs[i] = OutlierRankDiff{
				Name:                     rm.Name,
				ArrivedLast:              rm.ArrivedLast,
				SpanNanos:                rm.SpanNanos,
				SpanDeltaNanos:           spanDelta,
				ComputeDeltaNanos:        compDelta,
				ComputeDeltaMs:           nsToMs(compDelta),
				CollectiveWaitDeltaNanos: waitDelta,
				CollectiveWaitDeltaMs:    nsToMs(waitDelta),
				IdleDeltaNanos:           idleDelta,
				IdleDeltaMs:              nsToMs(idleDelta),
			}
		}

		attributeOutlierStep(stepRaw, analyzed.offsets, acts, runqueueBudgets, rankDiffs)

		var domCause HostStragglerCauseKind
		var topNames []string
		// Prefer the step straggler's dominant cause; fall back to the rank
		// with the largest attributed lag.
		bestIdx := -1
		if e.sb.Straggler != "" {
			for i, rd := range rankDiffs {
				if rd.Name == e.sb.Straggler && rd.DominantCause != "" {
					bestIdx = i
					break
				}
			}
		}
		if bestIdx < 0 {
			var bestLag int64
			for i, rd := range rankDiffs {
				if rd.DominantCause != "" && rd.AttributedLagNanos > bestLag {
					bestLag = rd.AttributedLagNanos
					bestIdx = i
				}
			}
		}
		if bestIdx >= 0 {
			domCause = rankDiffs[bestIdx].DominantCause
			if len(rankDiffs[bestIdx].Causes) > 0 {
				topNames = rankDiffs[bestIdx].Causes[0].TopNames
			}
		}

		outliers = append(outliers, OutlierStep{
			Rank:          rankPos + 1,
			StepIndex:     e.idx,
			StepID:        e.sb.StepID,
			GroupKey:      e.groupKey,
			GraphID:       e.graphID,
			StartNanos:    e.start,
			EndNanos:      e.end,
			StepNanos:     e.dur,
			StepMs:        nsToMs(e.dur),
			MedianNanos:   c.medianNanos,
			MedianMs:      nsToMs(c.medianNanos),
			ExcessNanos:   c.excessNanos,
			ExcessMs:      nsToMs(c.excessNanos),
			Ratio:         c.ratio,
			AboveP95:      e.dur >= c.p95Nanos,
			AboveP99:      e.dur >= c.p99Nanos,
			SkewNanos:     e.sb.SkewNanos,
			SkewBasis:     e.sb.SkewBasis,
			Straggler:     e.sb.Straggler,
			DominantCause: domCause,
			TopCauseNames: topNames,
			KVPressure:    joinOutlierKVPressure(kvSamples, e.start, e.end),
			Ranks:         rankDiffs,
		})
	}

	return &OutlierReport{
		Alignment:         stepRep.Alignment,
		Boundary:          stepRep.Boundary,
		OpaqueGraphs:      stepRep.OpaqueGraphs,
		SteadyStartNanos:  stepRep.SteadyStartNanos,
		Warmup:            stepRep.Warmup,
		RankCount:         len(ranks),
		TotalSteps:        len(stepRep.Steps),
		UnmatchedSteps:    stepRep.UnmatchedSteps,
		Top:               topK,
		MinPercentile:     opts.MinPercentile,
		KVTelemetrySource: kvSrc,
		KVCapacity:        kvCap,
		Groups:            groups,
		Outliers:          outliers,
	}, nil
}

// Table renders an aligned human-readable autopsy of the top outlier steps and
// their per-rank diffs against same-GraphID medians.
func (r *OutlierReport) Table() string {
	if r == nil {
		return ""
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "Step outlier autopsy (%d ranks, %d steps, boundary=%s, align=%s, top=%d",
		r.RankCount, r.TotalSteps, r.Boundary, r.Alignment, r.Top)
	if r.MinPercentile > 0 {
		fmt.Fprintf(&sb, ", min-p=%.0f", r.MinPercentile*100)
	}
	if r.SteadyStartNanos > 0 {
		fmt.Fprintf(&sb, ", steady>=%dns", r.SteadyStartNanos)
	}
	sb.WriteString(")\n")

	if r.KVCapacity != nil {
		if capStr := r.KVCapacity.String(); capStr != "" {
			fmt.Fprintf(&sb, "KV capacity: %s\n", capStr)
		}
	}

	if len(r.Groups) > 0 {
		sb.WriteString("\nGraphID groups:\n")
		sb.WriteString("  GROUP            STEPS  MEDIAN MS    P95 MS    P99 MS    MAX MS  OUTLIERS\n")
		for _, g := range r.Groups {
			fmt.Fprintf(&sb, "  %-15s  %5d  %9.3f  %8.3f  %8.3f  %8.3f  %8d\n",
				g.GroupKey, g.StepCount, g.MedianMs, g.P95Ms, g.P99Ms, g.MaxMs, g.OutlierCount)
		}
	}

	if len(r.Outliers) == 0 {
		sb.WriteString("\nNo outlier steps above same-GraphID median.\n")
		return sb.String()
	}

	sb.WriteString("\nTop outlier steps (diffed against same-GraphID median):\n")
	sb.WriteString("   #  STEP  GROUP            STEP MS   MED MS  EXCESS MS  RATIO  TAIL  STRAGGLER     CAUSE\n")
	for _, o := range r.Outliers {
		tail := "-"
		switch {
		case o.AboveP99:
			tail = "p99"
		case o.AboveP95:
			tail = "p95"
		}
		straggler := o.Straggler
		if straggler == "" {
			straggler = "-"
		}
		cause := string(o.DominantCause)
		if cause == "" {
			cause = "-"
		}
		fmt.Fprintf(&sb, "  %2d  %4d  %-15s  %7.3f  %7.3f  %+9.3f  %5.2fx  %-4s  %-12s  %s\n",
			o.Rank, o.StepIndex, o.GroupKey, o.StepMs, o.MedianMs, o.ExcessMs, o.Ratio, tail, straggler, cause)
	}

	sb.WriteString("\nPer-rank autopsy:\n")
	for _, o := range r.Outliers {
		label := fmt.Sprintf("step %d", o.StepIndex)
		if o.StepID != "" {
			label += fmt.Sprintf(" (%s)", o.StepID)
		}
		fmt.Fprintf(&sb, "\n#%d %s [%s]: %.3f ms vs %.3f ms median (%+.3f ms, %.2fx)",
			o.Rank, label, o.GroupKey, o.StepMs, o.MedianMs, o.ExcessMs, o.Ratio)
		if o.Straggler != "" {
			fmt.Fprintf(&sb, ", straggler=%s", o.Straggler)
		}
		if o.DominantCause != "" {
			fmt.Fprintf(&sb, ", cause=%s", o.DominantCause)
		}
		sb.WriteString("\n")
		if o.KVPressure != nil {
			fmt.Fprintf(&sb, "  %s\n", o.KVPressure.String())
		}
		sb.WriteString("  RANK          COMPUTE dMS  WAIT dMS  IDLE dMS  CAUSE                    TOP NAMES\n")
		for _, rd := range o.Ranks {
			name := rd.Name
			if rd.ArrivedLast {
				name += "*"
			}
			cause := string(rd.DominantCause)
			if cause == "" {
				cause = "-"
			}
			topNames := "-"
			if len(rd.Causes) > 0 && len(rd.Causes[0].TopNames) > 0 {
				topNames = strings.Join(rd.Causes[0].TopNames, ", ")
			}
			fmt.Fprintf(&sb, "  %-12s  %+11.3f  %+8.3f  %+8.3f  %-23s  %s\n",
				name, rd.ComputeDeltaMs, rd.CollectiveWaitDeltaMs, rd.IdleDeltaMs, cause, topNames)
		}
	}
	return sb.String()
}

func outlierGroupKey(sb StepBreakdown) (string, uint32) {
	for _, rm := range sb.Ranks {
		if rm.GraphID != 0 {
			return fmt.Sprintf("graph:%d", rm.GraphID), rm.GraphID
		}
	}
	if sb.StepID != "" {
		norm := strings.TrimSpace(trailingStepDigitsRe.ReplaceAllString(sb.StepID, ""))
		lower := strings.ToLower(norm)
		if norm != "" && lower != "step" {
			return "nvtx:" + norm, 0
		}
	}
	return "ungraphed", 0
}

func stepWallSpan(sb StepBreakdown) (start, end, dur int64) {
	if len(sb.Ranks) == 0 {
		return 0, 0, 0
	}
	start, end = sb.Ranks[0].StartNanos, sb.Ranks[0].EndNanos
	for _, rm := range sb.Ranks[1:] {
		if rm.StartNanos < start {
			start = rm.StartNanos
		}
		if rm.EndNanos > end {
			end = rm.EndNanos
		}
	}
	return start, end, max(int64(0), end-start)
}

func rankComputeNanos(rm RankStepMetrics) int64 {
	return max(int64(0), rm.BusyNanos-rm.CollectiveWaitNanos)
}

func nearestRankIndex(n int, p float64) int {
	if n <= 1 || p <= 0 {
		return 0
	}
	if p >= 1 {
		return n - 1
	}
	idx := int(math.Ceil(p*float64(n))) - 1
	return max(0, min(n-1, idx))
}

func nsToMs(ns int64) float64 {
	return float64(ns) / 1e6
}

func rankStreamsFromLoaded(r Rank, lr loadedRank) map[uint32][]timeline.Event {
	if lr.hasRecords {
		streams := make(map[uint32][]timeline.Event)
		for _, a := range lr.records.Activities {
			if a.End <= a.Start {
				continue
			}
			if r.Keep != nil && !r.Keep(uint64(a.Start), uint64(a.End)) {
				continue
			}
			sub := a.Subtype
			if sub == "" {
				sub = "kernel"
			}
			streams[a.Stream] = append(streams[a.Stream], timeline.Event{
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
			})
		}
		return streams
	}
	streams, _ := timeline.Events(r.Capture)
	return streams
}

func attributeOutlierStep(
	stepRaw []rawStep,
	offsets []int64,
	acts []rankHostActivity,
	runqueueBudgets []int64,
	rankDiffs []OutlierRankDiff,
) {
	nRanks := len(stepRaw)
	if nRanks == 0 || len(acts) != nRanks {
		return
	}

	type rankCauseAcc struct {
		byCause map[HostStragglerCauseKind]int64
		names   map[HostStragglerCauseKind]map[string]int64
	}
	accs := make([]rankCauseAcc, nRanks)
	for i := range accs {
		accs[i] = rankCauseAcc{
			byCause: make(map[HostStragglerCauseKind]int64),
			names:   make(map[HostStragglerCauseKind]map[string]int64),
		}
	}
	mergeAttr := func(r int, attr arrivalAttribution) {
		for k, ns := range attr.byCause {
			if ns <= 0 {
				continue
			}
			accs[r].byCause[k] += ns
			if len(attr.nameNanos[k]) > 0 {
				dst := accs[r].names[k]
				if dst == nil {
					dst = make(map[string]int64)
					accs[r].names[k] = dst
				}
				for name, nns := range attr.nameNanos[k] {
					dst[name] += nns
				}
			}
		}
	}

	// Match collectives inside this outlier step and attribute each rank's
	// late pre-collective arrival window using host_straggler.go.
	rankComms := make([]map[string][]timeline.Event, nRanks)
	commNames := make(map[string]bool)
	for i, s := range stepRaw {
		cm := make(map[string][]timeline.Event)
		for _, ev := range s.events {
			if ev.End > ev.Start && commKind(ev) != "" {
				cm[ev.Name] = append(cm[ev.Name], ev)
				commNames[ev.Name] = true
			}
		}
		for _, evs := range cm {
			sort.Slice(evs, func(a, b int) bool { return evs[a].Start < evs[b].Start })
		}
		rankComms[i] = cm
	}
	sortedNames := make([]string, 0, len(commNames))
	for n := range commNames {
		sortedNames = append(sortedNames, n)
	}
	sort.Strings(sortedNames)

	for _, n := range sortedNames {
		lo := -1
		for _, cm := range rankComms {
			c := len(cm[n])
			if lo < 0 || c < lo {
				lo = c
			}
		}
		for k := 0; k < lo; k++ {
			firstAligned := int64(rankComms[0][n][k].Start) + offsets[0]
			for i := 1; i < nRanks; i++ {
				if st := int64(rankComms[i][n][k].Start) + offsets[i]; st < firstAligned {
					firstAligned = st
				}
			}
			for i := 0; i < nRanks; i++ {
				collStart := int64(rankComms[i][n][k].Start)
				peerArrivalRaw := firstAligned - offsets[i]
				if collStart-peerArrivalRaw < hostStragglerMinLagNanos {
					continue
				}
				if attr, ok := attributeLateArrival(acts[i], peerArrivalRaw, collStart, &runqueueBudgets[i]); ok {
					mergeAttr(i, attr)
				}
			}
		}
	}

	// Fallback: if a rank slowed down (arrived last or had excess idle/span)
	// without an attributed pre-collective lag (for example opaque graphs or
	// host stalls outside collectives), attribute over its step interval.
	for i := 0; i < nRanks; i++ {
		if len(accs[i].byCause) > 0 {
			continue
		}
		rd := rankDiffs[i]
		if !rd.ArrivedLast && rd.IdleDeltaNanos < hostStragglerMinLagNanos && rd.SpanDeltaNanos < hostStragglerMinLagNanos {
			continue
		}
		if stepRaw[i].end > stepRaw[i].start {
			if attr, ok := attributeLateArrival(acts[i], stepRaw[i].start, stepRaw[i].end, &runqueueBudgets[i]); ok {
				mergeAttr(i, attr)
			}
		}
	}

	for i := 0; i < nRanks; i++ {
		var total int64
		for _, ns := range accs[i].byCause {
			total += ns
		}
		if total <= 0 {
			continue
		}
		causes := make([]OutlierCause, 0, len(accs[i].byCause))
		for k, ns := range accs[i].byCause {
			if ns <= 0 {
				continue
			}
			causes = append(causes, OutlierCause{
				Kind:               k,
				AttributedLagNanos: ns,
				AttributedLagMs:    nsToMs(ns),
				SharePct:           float64(ns) * 100.0 / float64(total),
				TopNames:           topAttributedNames(accs[i].names[k], 3),
			})
		}
		sort.Slice(causes, func(a, b int) bool {
			if causes[a].AttributedLagNanos != causes[b].AttributedLagNanos {
				return causes[a].AttributedLagNanos > causes[b].AttributedLagNanos
			}
			return causes[a].Kind < causes[b].Kind
		})
		rankDiffs[i].AttributedLagNanos = total
		rankDiffs[i].DominantCause = causes[0].Kind
		rankDiffs[i].Causes = causes
	}
}

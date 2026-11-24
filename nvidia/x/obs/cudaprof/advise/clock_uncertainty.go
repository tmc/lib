package advise

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// RankPairClockUncertainty bounds the clock-alignment uncertainty between two
// ranks (RankA, RankB) in a multi-rank analysis.
type RankPairClockUncertainty struct {
	RankA           string  `json:"rank_a"`
	RankB           string  `json:"rank_b"`
	UncertaintyUs   float64 `json:"uncertainty_us"`
	ResidualUs      float64 `json:"residual_us"`
	DriftUs         float64 `json:"drift_us,omitempty"`
	DriftPPM        float64 `json:"drift_ppm,omitempty"`
	AnchorSpanNanos int64   `json:"anchor_span_nanos,omitempty"`
	AnchorCount     int     `json:"anchor_count,omitempty"`
	Source          string  `json:"source"`
}

// ClockUncertaintySummary aggregates per-rank-pair clock-alignment uncertainty
// bounds across all rank pairs and compares the worst pair bound against the
// measured collective arrival skew.
type ClockUncertaintySummary struct {
	MaxUncertaintyUs     float64                    `json:"max_uncertainty_us"`
	MaxPair              string                     `json:"max_pair,omitempty"`
	MeasuredMeanSkewUs   float64                    `json:"measured_mean_skew_us"`
	MeasuredMaxSkewUs    float64                    `json:"measured_max_skew_us"`
	MeanSkewExceedsBound bool                       `json:"mean_skew_exceeds_bound"`
	MaxSkewExceedsBound  bool                       `json:"max_skew_exceeds_bound"`
	Pairs                []RankPairClockUncertainty `json:"pairs"`
}

type rankClockMeta struct {
	clocksUnified   bool
	hasExplicitSync bool
	residualNs      float64
	driftPPM        float64
	anchorSpanNs    int64
	anchorCount     int
	timelineSpanNs  int64
}

type clockSyncAnchor struct {
	LocalNanos  int64 `json:"local_ns"`
	RefNanos    int64 `json:"ref_ns"`
	OffsetNanos int64 `json:"offset_ns"`
}

func loadRankClockMeta(cap *obsprofcore.Capture, streams map[uint32][]timeline.Event) rankClockMeta {
	var meta rankClockMeta
	var minStart, maxEnd uint64
	for _, evs := range streams {
		for _, ev := range evs {
			if ev.End <= ev.Start {
				continue
			}
			if minStart == 0 || ev.Start < minStart {
				minStart = ev.Start
			}
			if ev.End > maxEnd {
				maxEnd = ev.End
			}
		}
	}
	if maxEnd > minStart {
		meta.timelineSpanNs = int64(maxEnd - minStart)
	}
	if cap == nil {
		return meta
	}
	raw, ok := cap.Files["capture-status.json"]
	if !ok || len(raw) == 0 {
		return meta
	}

	type clockSyncSpec struct {
		UncertaintyNs *float64          `json:"uncertainty_ns"`
		ResidualNs    *float64          `json:"residual_ns"`
		DriftPPM      *float64          `json:"drift_ppm"`
		AnchorSpanNs  int64             `json:"anchor_span_ns"`
		Anchors       []clockSyncAnchor `json:"anchors"`
	}
	type statusBody struct {
		ClocksUnified      bool           `json:"clocks_unified"`
		ClockUncertaintyNs *float64       `json:"clock_uncertainty_ns"`
		ClockSyncResidual  *float64       `json:"clock_sync_residual_ns"`
		ClockDriftPPM      *float64       `json:"clock_drift_ppm"`
		ClockAnchorSpanNs  int64          `json:"clock_anchor_span_ns"`
		ClockSync          *clockSyncSpec `json:"clock_sync"`
		Capability         *struct {
			ClocksUnified bool `json:"clocks_unified"`
		} `json:"capability"`
	}
	var env struct {
		statusBody
		Status *statusBody `json:"status"`
	}
	if json.Unmarshal(raw, &env) != nil {
		return meta
	}
	body := &env.statusBody
	if env.Status != nil && (env.Status.ClocksUnified || env.Status.Capability != nil ||
		env.Status.ClockSync != nil || env.Status.ClockUncertaintyNs != nil ||
		env.Status.ClockSyncResidual != nil || env.Status.ClockDriftPPM != nil) {
		body = env.Status
	}
	if body.ClocksUnified || (body.Capability != nil && body.Capability.ClocksUnified) {
		meta.clocksUnified = true
	}
	if body.ClockUncertaintyNs != nil && *body.ClockUncertaintyNs >= 0 {
		meta.hasExplicitSync = true
		meta.residualNs = max(meta.residualNs, *body.ClockUncertaintyNs)
	}
	if body.ClockSyncResidual != nil && *body.ClockSyncResidual >= 0 {
		meta.hasExplicitSync = true
		meta.residualNs = max(meta.residualNs, *body.ClockSyncResidual)
	}
	if body.ClockDriftPPM != nil {
		meta.hasExplicitSync = true
		meta.driftPPM = math.Abs(*body.ClockDriftPPM)
	}
	if body.ClockAnchorSpanNs > 0 {
		meta.anchorSpanNs = body.ClockAnchorSpanNs
	}
	if cs := body.ClockSync; cs != nil {
		if cs.UncertaintyNs != nil && *cs.UncertaintyNs >= 0 {
			meta.hasExplicitSync = true
			meta.residualNs = max(meta.residualNs, *cs.UncertaintyNs)
		}
		if cs.ResidualNs != nil && *cs.ResidualNs >= 0 {
			meta.hasExplicitSync = true
			meta.residualNs = max(meta.residualNs, *cs.ResidualNs)
		}
		if cs.DriftPPM != nil {
			meta.hasExplicitSync = true
			meta.driftPPM = max(meta.driftPPM, math.Abs(*cs.DriftPPM))
		}
		if cs.AnchorSpanNs > 0 {
			meta.anchorSpanNs = max(meta.anchorSpanNs, cs.AnchorSpanNs)
		}
		if len(cs.Anchors) > 0 {
			meta.hasExplicitSync = true
			meta.anchorCount = len(cs.Anchors)
			ts := make([]int64, len(cs.Anchors))
			vals := make([]int64, len(cs.Anchors))
			for i, a := range cs.Anchors {
				ts[i] = a.LocalNanos
				if a.RefNanos != 0 {
					vals[i] = a.RefNanos - a.LocalNanos
				} else {
					vals[i] = a.OffsetNanos
				}
			}
			resNs, driftNs, driftPPM, spanNs := residualAndDriftFromSeries(ts, vals, true)
			meta.residualNs = max(meta.residualNs, resNs)
			meta.driftPPM = max(meta.driftPPM, math.Abs(driftPPM))
			if spanNs > meta.anchorSpanNs {
				meta.anchorSpanNs = spanNs
			}
			_ = driftNs
		}
	}
	return meta
}

// residualAndDriftFromSeries computes the p95 absolute residual (in ns),
// half-span linear drift bound (in ns), drift slope (in ppm), and time span
// from paired (t, val) anchor observations. When centerByMedian is true, the
// median value is subtracted before computing residuals (as when aligning a
// static offset); otherwise raw values are treated as residuals.
func residualAndDriftFromSeries(ts, vals []int64, centerByMedian bool) (residualNs, driftNs, driftPPM float64, spanNs int64) {
	n := len(ts)
	if n == 0 || len(vals) != n {
		return 0, 0, 0, 0
	}
	var base int64
	if centerByMedian {
		cp := append([]int64(nil), vals...)
		sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
		base = cp[len(cp)/2]
	}

	absRes := make([]int64, n)
	minT, maxT := ts[0], ts[0]
	var sumT, sumV float64
	for i := 0; i < n; i++ {
		r := vals[i] - base
		if r < 0 {
			absRes[i] = -r
		} else {
			absRes[i] = r
		}
		if ts[i] < minT {
			minT = ts[i]
		}
		if ts[i] > maxT {
			maxT = ts[i]
		}
		sumT += float64(ts[i])
		sumV += float64(r)
	}
	spanNs = maxT - minT
	residualNs = float64(p95Int64(absRes))

	if n >= 2 && spanNs > 0 {
		meanT := sumT / float64(n)
		meanV := sumV / float64(n)
		var num, den float64
		for i := 0; i < n; i++ {
			dt := float64(ts[i]) - meanT
			dv := float64(vals[i]-base) - meanV
			num += dt * dv
			den += dt * dt
		}
		if den > 0 {
			slope := num / den // ns per ns
			driftPPM = slope * 1e6
			driftNs = math.Abs(slope) * float64(spanNs) / 2.0
		}
	}
	return residualNs, driftNs, driftPPM, spanNs
}

func p95Int64(vals []int64) int64 {
	if len(vals) == 0 {
		return 0
	}
	cp := append([]int64(nil), vals...)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	idx := int(math.Ceil(0.95*float64(len(cp)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(cp) {
		idx = len(cp) - 1
	}
	return cp[idx]
}

func metaDriftNanos(m rankClockMeta) float64 {
	if m.driftPPM <= 0 {
		return 0
	}
	span := m.anchorSpanNs
	if span <= 0 {
		span = m.timelineSpanNs
	}
	if span <= 0 {
		return 0
	}
	// Half-span drift bound: |drift_ppm| * 1e-6 * span / 2.
	return m.driftPPM * 1e-6 * float64(span) / 2.0
}

// analyzeClockUncertainty computes per-rank-pair clock-alignment uncertainty
// bounds (in microseconds) across all rank pairs (R_i, R_j) and compares the
// maximum pair bound against the measured collective arrival skew.
func analyzeClockUncertainty(
	ranks []Rank,
	allStreams []map[uint32][]timeline.Event,
	matches []matchedCollective,
	offsets []int64,
	align Alignment,
	meanSkewNanos, maxSkewNanos int64,
) *ClockUncertaintySummary {
	if len(ranks) < 2 {
		return nil
	}
	metas := make([]rankClockMeta, len(ranks))
	for i, r := range ranks {
		metas[i] = loadRankClockMeta(r.Capture, allStreams[i])
	}

	var pairs []RankPairClockUncertainty
	for i := 0; i < len(ranks); i++ {
		for j := i + 1; j < len(ranks); j++ {
			mi, mj := metas[i], metas[j]
			pair := RankPairClockUncertainty{
				RankA: ranks[i].Name,
				RankB: ranks[j].Name,
			}

			// Compute matched collective end-time residuals & drift when available.
			var empResNs, empDriftNs, empDriftPPM float64
			var empSpanNs int64
			if len(matches) > 0 {
				ts := make([]int64, len(matches))
				res := make([]int64, len(matches))
				for k, m := range matches {
					endI := int64(m.evs[i].End) + offsets[i]
					endJ := int64(m.evs[j].End) + offsets[j]
					ts[k] = endI
					res[k] = endJ - endI
				}
				empResNs, empDriftNs, empDriftPPM, empSpanNs = residualAndDriftFromSeries(ts, res, false)
			}

			metaResNs := mi.residualNs + mj.residualNs
			metaDriftNs := metaDriftNanos(mi) + metaDriftNanos(mj)
			metaDriftPPM := mi.driftPPM + mj.driftPPM
			metaSpanNs := max(mi.anchorSpanNs, mj.anchorSpanNs)
			if metaSpanNs == 0 {
				metaSpanNs = max(mi.timelineSpanNs, mj.timelineSpanNs)
			}

			switch align {
			case AlignCollective:
				pair.Source = "collective-end-residuals"
				if mi.hasExplicitSync || mj.hasExplicitSync {
					pair.Source = "collective-end-residuals+clock-sync"
				}
				resNs := empResNs + metaResNs
				driftNs := empDriftNs + metaDriftNs
				pair.ResidualUs = resNs / 1e3
				pair.DriftUs = driftNs / 1e3
				pair.UncertaintyUs = (resNs + driftNs) / 1e3
				pair.DriftPPM = math.Abs(empDriftPPM) + metaDriftPPM
				pair.AnchorSpanNanos = max(empSpanNs, metaSpanNs)
				pair.AnchorCount = len(matches)
			case AlignClock:
				switch {
				case mi.hasExplicitSync || mj.hasExplicitSync:
					pair.Source = "clock-sync-metadata"
					pair.ResidualUs = metaResNs / 1e3
					pair.DriftUs = metaDriftNs / 1e3
					pair.UncertaintyUs = (metaResNs + metaDriftNs) / 1e3
					pair.DriftPPM = metaDriftPPM
					pair.AnchorSpanNanos = metaSpanNs
					pair.AnchorCount = mi.anchorCount + mj.anchorCount
				case mi.clocksUnified && mj.clocksUnified:
					pair.Source = "unified-clock"
					pair.AnchorSpanNanos = max(mi.timelineSpanNs, mj.timelineSpanNs)
				case len(matches) > 0:
					pair.Source = "collective-end-residuals"
					pair.ResidualUs = empResNs / 1e3
					pair.DriftUs = empDriftNs / 1e3
					pair.UncertaintyUs = (empResNs + empDriftNs) / 1e3
					pair.DriftPPM = math.Abs(empDriftPPM)
					pair.AnchorSpanNanos = empSpanNs
					pair.AnchorCount = len(matches)
				default:
					pair.Source = "unassessed"
				}
			}

			pairs = append(pairs, pair)
		}
	}

	summary := &ClockUncertaintySummary{
		MeasuredMeanSkewUs: float64(meanSkewNanos) / 1e3,
		MeasuredMaxSkewUs:  float64(maxSkewNanos) / 1e3,
		Pairs:              pairs,
	}
	for _, p := range pairs {
		if summary.MaxPair == "" || p.UncertaintyUs > summary.MaxUncertaintyUs {
			summary.MaxUncertaintyUs = p.UncertaintyUs
			summary.MaxPair = p.RankA + "-" + p.RankB
		}
	}
	summary.MeanSkewExceedsBound = summary.MeasuredMeanSkewUs > summary.MaxUncertaintyUs
	summary.MaxSkewExceedsBound = summary.MeasuredMaxSkewUs > summary.MaxUncertaintyUs
	return summary
}

func formatClockUncertaintySentence(cu *ClockUncertaintySummary, metricLabel string, metricUs float64) string {
	if cu == nil || len(cu.Pairs) == 0 {
		return ""
	}
	if cu.MaxUncertaintyUs <= 0 {
		if metricUs > 0 {
			return fmt.Sprintf(" Max rank-pair clock uncertainty is %.1f us (%s); %s (%.1f us) exceeds clock uncertainty.",
				cu.MaxUncertaintyUs, cu.MaxPair, metricLabel, metricUs)
		}
		return fmt.Sprintf(" Max rank-pair clock uncertainty is %.1f us (%s).", cu.MaxUncertaintyUs, cu.MaxPair)
	}
	if metricUs > cu.MaxUncertaintyUs {
		return fmt.Sprintf(" Max rank-pair clock uncertainty is %.1f us (%s); %s (%.1f us) exceeds clock uncertainty.",
			cu.MaxUncertaintyUs, cu.MaxPair, metricLabel, metricUs)
	}
	return fmt.Sprintf(" Max rank-pair clock uncertainty is %.1f us (%s); %s (%.1f us) is within clock uncertainty.",
		cu.MaxUncertaintyUs, cu.MaxPair, metricLabel, metricUs)
}

func (cu *ClockUncertaintySummary) writeMarkdown(sb *strings.Builder) {
	if cu == nil || len(cu.Pairs) == 0 {
		return
	}
	verdict := "measured mean skew exceeds max clock uncertainty"
	if !cu.MeanSkewExceedsBound {
		if cu.MaxSkewExceedsBound {
			verdict = "measured mean skew is within clock uncertainty, but max skew exceeds it"
		} else {
			verdict = "measured skew is within clock uncertainty"
		}
	}
	fmt.Fprintf(sb, "### Clock alignment uncertainty\n\nMax rank-pair uncertainty %.1f us (%s) vs measured mean skew %.1f us (max %.1f us): %s.\n\n",
		cu.MaxUncertaintyUs, cu.MaxPair, cu.MeasuredMeanSkewUs, cu.MeasuredMaxSkewUs, verdict)
	sb.WriteString("| pair | uncertainty us | residual us | drift us | drift ppm | anchors | source |\n|---|---:|---:|---:|---:|---:|---|\n")
	for _, p := range cu.Pairs {
		fmt.Fprintf(sb, "| %s-%s | %.1f | %.1f | %.1f | %.1f | %d | %s |\n",
			p.RankA, p.RankB, p.UncertaintyUs, p.ResidualUs, p.DriftUs, p.DriftPPM, p.AnchorCount, p.Source)
	}
	sb.WriteString("\n")
}

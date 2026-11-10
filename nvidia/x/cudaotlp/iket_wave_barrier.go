package cudaotlp

import (
	"cmp"
	"slices"
)

// iketCTAKey identifies one CTA of a launch on the SM that ran it.
type iketCTAKey struct {
	sm      int
	x, y, z int
}

func iketCTAKeyOf(loc IKETLocation) iketCTAKey {
	return iketCTAKey{sm: loc.SM, x: loc.Block, y: loc.BlockY, z: loc.BlockZ}
}

// iketSpanCTAKey returns the CTA of an iket_stage span from its sm_id and
// cta_x, cta_y, cta_z attributes.
func iketSpanCTAKey(s Span) (iketCTAKey, bool) {
	if kind, _ := s.Attrs["span_kind"].(string); kind != SpanKindIKETStage {
		return iketCTAKey{}, false
	}
	sm, ok := attrInt(s.Attrs, "sm_id")
	if !ok {
		return iketCTAKey{}, false
	}
	k := iketCTAKey{sm: sm}
	k.x, _ = attrInt(s.Attrs, "cta_x")
	k.y, _ = attrInt(s.Attrs, "cta_y")
	k.z, _ = attrInt(s.Attrs, "cta_z")
	return k, true
}

// iketWaves is the CTA wave partition of one kernel launch.
type iketWaves struct {
	ctas        map[iketCTAKey]iketCTA
	activeSMs   int
	ctasPerSM   [2]int // min, max
	waveCount   int
	tailWaveNs  uint64
	imbalance   float64 // percent by which the busiest SM exceeds the mean
	kernelStart uint64
}

// iketCTA is the lifetime of one CTA and the wave it ran in on its SM.
type iketCTA struct {
	start, end uint64
	wave       int
}

// analyzeIKETWaves partitions the CTAs of the iket_stage spans of one
// kernel launch into scheduling waves per SM. A CTA's lifetime is the
// earliest start and latest end of its spans.
//
// The partition is the one the iket-sm-wave-imbalance rule of
// nvidia/x/cudaprof/advise uses: on each SM, CTAs sorted by start time open
// a new wave when they start at or after the current wave's end, or past
// its midpoint. The tail wave is the last wave of the SMs that ran the most
// waves, or, when every SM ran the same number of waves, the time from the
// first SM to finish to the kernel end.
func analyzeIKETWaves(spans []Span) (iketWaves, bool) {
	ctas := make(map[iketCTAKey]iketCTA)
	for _, s := range spans {
		k, ok := iketSpanCTAKey(s)
		if !ok || s.End < s.Start {
			continue
		}
		c, seen := ctas[k]
		if !seen {
			c = iketCTA{start: s.Start, end: s.End}
		}
		c.start = min(c.start, s.Start)
		c.end = max(c.end, s.End)
		ctas[k] = c
	}
	if len(ctas) == 0 {
		return iketWaves{}, false
	}

	bySM := make(map[int][]iketCTAKey)
	var kernelStart, kernelEnd uint64
	first := true
	for k, c := range ctas {
		bySM[k.sm] = append(bySM[k.sm], k)
		if first {
			kernelStart, kernelEnd = c.start, c.end
			first = false
		}
		kernelStart = min(kernelStart, c.start)
		kernelEnd = max(kernelEnd, c.end)
	}

	w := iketWaves{ctas: ctas, activeSMs: len(bySM), kernelStart: kernelStart}
	smIDs := make([]int, 0, len(bySM))
	for sm := range bySM {
		smIDs = append(smIDs, sm)
	}
	slices.Sort(smIDs)

	type wave struct{ start, end uint64 }
	wavesBySM := make(map[int][]wave, len(smIDs))
	busy := make([]uint64, 0, len(smIDs))
	minWaves := 0
	for i, sm := range smIDs {
		keys := bySM[sm]
		slices.SortFunc(keys, func(a, b iketCTAKey) int {
			ca, cb := ctas[a], ctas[b]
			if c := cmp.Compare(ca.start, cb.start); c != 0 {
				return c
			}
			if c := cmp.Compare(ca.end, cb.end); c != 0 {
				return c
			}
			return cmp.Or(cmp.Compare(a.x, b.x), cmp.Compare(a.y, b.y), cmp.Compare(a.z, b.z))
		})
		var waves []wave
		ivs := make([]timeInterval, 0, len(keys))
		for _, k := range keys {
			c := ctas[k]
			ivs = append(ivs, timeInterval{s: c.start, e: c.end})
			if n := len(waves); n == 0 || c.start >= waves[n-1].end || c.start > waves[n-1].start+(waves[n-1].end-waves[n-1].start)/2 {
				waves = append(waves, wave{c.start, c.end})
			} else {
				waves[n-1].end = max(waves[n-1].end, c.end)
			}
			c.wave = len(waves) - 1
			ctas[k] = c
		}
		wavesBySM[sm] = waves
		busy = append(busy, unionDurationNs(ivs))
		n := len(keys)
		if i == 0 || n < w.ctasPerSM[0] {
			w.ctasPerSM[0] = n
		}
		w.ctasPerSM[1] = max(w.ctasPerSM[1], n)
		if i == 0 || len(waves) < minWaves {
			minWaves = len(waves)
		}
		w.waveCount = max(w.waveCount, len(waves))
	}

	var sum, most uint64
	for _, b := range busy {
		sum += b
		most = max(most, b)
	}
	if sum > 0 {
		mean := float64(sum) / float64(len(busy))
		w.imbalance = (float64(most)/mean - 1) * 100
	}

	if w.waveCount > 1 {
		if minWaves < w.waveCount {
			var earlyEnd uint64
			for _, sm := range smIDs {
				waves := wavesBySM[sm]
				last := waves[len(waves)-1]
				if len(waves) == w.waveCount {
					w.tailWaveNs = max(w.tailWaveNs, last.end-last.start)
				} else {
					earlyEnd = max(earlyEnd, last.end)
				}
			}
			if w.tailWaveNs == 0 && kernelEnd > earlyEnd {
				w.tailWaveNs = kernelEnd - earlyEnd
			}
		} else {
			minEnd := kernelEnd
			for _, sm := range smIDs {
				waves := wavesBySM[sm]
				minEnd = min(minEnd, waves[len(waves)-1].end)
			}
			w.tailWaveNs = kernelEnd - minEnd
		}
	}
	return w, true
}

// addIKETWaveStageAttrs records on each iket_stage span the wave its CTA
// ran in on its SM (wave_index) and how long after the launch's first CTA
// its CTA started (cta_start_delay_ns).
func addIKETWaveStageAttrs(spans []Span) {
	w, ok := analyzeIKETWaves(spans)
	if !ok {
		return
	}
	for i := range spans {
		k, ok := iketSpanCTAKey(spans[i])
		if !ok {
			continue
		}
		c := w.ctas[k]
		spans[i].Attrs["wave_index"] = c.wave
		spans[i].Attrs["cta_start_delay_ns"] = int64(c.start - w.kernelStart)
	}
}

// IKETWaveAttrs returns the CTA wave and SM load-balance attributes of the
// iket_stage spans of one kernel launch, for its kernel span:
// iket.active_sms, iket.total_ctas, iket.ctas_per_sm_min,
// iket.ctas_per_sm_max, iket.wave_count, iket.tail_wave_ns,
// iket.sm_busy_imbalance_pct, and iket.total_barrier_wait_ns.
//
// A CTA's lifetime is the earliest start and latest end of its spans, so
// the attributes see only traced warps. iket.sm_busy_imbalance_pct is the
// percentage by which the busiest SM's busy time (the union of its CTA
// lifetimes) exceeds the mean over active SMs. iket.total_barrier_wait_ns
// sums the cta_barrier_slack_ns of the spans. IKETWaveAttrs returns nil if
// spans hold no iket_stage span with an sm_id.
func IKETWaveAttrs(spans []Span) map[string]any {
	w, ok := analyzeIKETWaves(spans)
	if !ok {
		return nil
	}
	var wait int64
	for _, s := range spans {
		if v, ok := s.Attrs["cta_barrier_slack_ns"].(int64); ok {
			wait += v
		}
	}
	return map[string]any{
		"iket.active_sms":            w.activeSMs,
		"iket.total_ctas":            len(w.ctas),
		"iket.ctas_per_sm_min":       w.ctasPerSM[0],
		"iket.ctas_per_sm_max":       w.ctasPerSM[1],
		"iket.wave_count":            w.waveCount,
		"iket.tail_wave_ns":          int64(w.tailWaveNs),
		"iket.sm_busy_imbalance_pct": w.imbalance,
		"iket.total_barrier_wait_ns": wait,
	}
}

// addIKETBarrierAttrs records the wait between consecutive sibling stages
// A and B of each warp on B's span: prev_stage_gap_ns is B's start minus
// A's end on that warp, and cta_barrier_slack_ns is the latest end of A
// across the warps of the CTA minus A's end on this warp, the time the warp
// waits at a CTA barrier between A and B for the CTA's last warp to finish
// A. Siblings share a warp and a parent stage. The same occurrence of A on
// each warp is matched by its ordinal among A's ranges on that warp under
// the same parent stage.
//
// A gap of at least twice tickRes also adds an iket_barrier event at A's
// end to B's span.
//
// spans[i] must be the span of launch.Ranges[i].
func addIKETBarrierAttrs(t *IKETTrace, launch IKETLaunch, parentIdx []int, stageNames []string, spans []Span, tickRes uint64) {
	type sibKey struct {
		loc    int
		parent int
	}
	siblings := make(map[sibKey][]int)
	for i, r := range launch.Ranges {
		k := sibKey{r.LocationID, parentIdx[i]}
		siblings[k] = append(siblings[k], i)
	}

	// occKey names one occurrence of a stage in a CTA.
	type occKey struct {
		cta    iketCTAKey
		parent string
		region int
		n      int
	}
	occ := make([]occKey, len(launch.Ranges))
	ctaEnd := make(map[occKey]uint64)
	byWarp := make(map[sibKey][]int, len(siblings))
	for k, idxs := range siblings {
		slices.SortFunc(idxs, func(a, b int) int {
			return cmp.Or(cmp.Compare(spans[a].Start, spans[b].Start), cmp.Compare(spans[a].End, spans[b].End), cmp.Compare(a, b))
		})
		byWarp[k] = idxs
		parent := ""
		if k.parent >= 0 {
			parent = stageNames[k.parent]
		}
		seen := make(map[int]int)
		for _, i := range idxs {
			r := launch.Ranges[i]
			ok := occKey{iketCTAKeyOf(t.LocationTable[r.LocationID]), parent, r.RegionID, seen[r.RegionID]}
			seen[r.RegionID]++
			occ[i] = ok
			ctaEnd[ok] = max(ctaEnd[ok], spans[i].End)
		}
	}

	for _, idxs := range byWarp {
		for j := 1; j < len(idxs); j++ {
			a, b := idxs[j-1], idxs[j]
			var gap uint64
			if spans[b].Start > spans[a].End {
				gap = spans[b].Start - spans[a].End
			}
			slack := ctaEnd[occ[a]] - spans[a].End
			attrs := spans[b].Attrs
			attrs["prev_stage"] = stageNames[a]
			attrs["prev_stage_gap_ns"] = int64(gap)
			attrs["cta_barrier_slack_ns"] = int64(slack)
			if gap >= 2*tickRes {
				spans[b].Events = append(spans[b].Events, Event{
					Name: "iket_barrier",
					Time: spans[a].End,
					Attrs: map[string]any{
						"event_kind":           "iket_barrier",
						"prev_stage":           stageNames[a],
						"prev_stage_gap_ns":    int64(gap),
						"cta_barrier_slack_ns": int64(slack),
					},
				})
			}
		}
	}
}

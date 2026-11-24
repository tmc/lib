package timeline

import (
	"cmp"
	"fmt"
	"math"
	"regexp"
	"slices"
	"strings"
)

// Bottleneck classification tags for per-graph-node and per-pass PM roofline.
const (
	RooflineTensorBound          = "tensor-bound"
	RooflineSMActive             = "sm-active"
	RooflineNVLinkBound          = "nvlink-bound"
	RooflineMemoryOrLatencyBound = "memory-or-latency-bound"
	RooflineUndersampled         = "undersampled"
)

// Confidence levels for statistically joined PM roofline estimates.
const (
	RooflineConfidenceNone   = "none"
	RooflineConfidenceLow    = "low"
	RooflineConfidenceMedium = "medium"
	RooflineConfidenceHigh   = "high"
)

// PMRooflineMetric holds weighted mean and p50 statistics for one PM sampling
// metric joined onto a graph node or looped-pass section.
type PMRooflineMetric struct {
	Mean float64 `json:"mean"`
	P50  float64 `json:"p50"`
}

// NodeRoofline summarizes statistically joined PM sampling metrics for one
// CUDA graph node across all replays of its GraphID.
type NodeRoofline struct {
	GraphNodeID    uint64            `json:"graph_node_id,omitempty"`
	NodeIndex      int               `json:"node_index"`
	Kernel         string            `json:"kernel"`
	NVTXPath       string            `json:"nvtx_path,omitempty"`
	Source         string            `json:"source,omitempty"`
	Section        string            `json:"section,omitempty"`
	Pass           int               `json:"pass,omitempty"`
	Layer          int               `json:"layer,omitempty"`
	Count          int               `json:"count"`
	TotalNanos     int64             `json:"total_nanos"`
	MeanNanos      int64             `json:"mean_nanos"`
	GraphPct       float64           `json:"graph_pct"`
	SampleHits     int               `json:"sample_hits"`
	MatchedReplays int               `json:"matched_replays"`
	Coverage       float64           `json:"coverage"`
	Confidence     string            `json:"confidence"`
	SMActivePct    *PMRooflineMetric `json:"sm_active_pct,omitempty"`
	TensorPipePct  *PMRooflineMetric `json:"tensor_pipe_pct,omitempty"`
	NVLinkGBps     *PMRooflineMetric `json:"nvlink_gbps,omitempty"`
	DRAMActivePct  *PMRooflineMetric `json:"dram_active_pct,omitempty"`
	L2HitPct       *PMRooflineMetric `json:"l2_hit_pct,omitempty"`
	Bottleneck     string            `json:"bottleneck"`
}

// PassRooflineSection summarizes PM sampling metrics for one looped-pass
// section (Prefix, Pass 1..N, Suffix, or Visits).
type PassRooflineSection struct {
	Name            string            `json:"name"`
	Kind            string            `json:"kind"`
	Pass            int               `json:"pass,omitempty"`
	LayerStart      int               `json:"layer_start"`
	LayerEnd        int               `json:"layer_end"`
	TotalNanos      int64             `json:"total_nanos"`
	MeanReplayNanos int64             `json:"mean_replay_nanos"`
	SampleHits      int               `json:"sample_hits"`
	Coverage        float64           `json:"coverage"`
	Confidence      string            `json:"confidence"`
	SMActivePct     *PMRooflineMetric `json:"sm_active_pct,omitempty"`
	TensorPipePct   *PMRooflineMetric `json:"tensor_pipe_pct,omitempty"`
	NVLinkGBps      *PMRooflineMetric `json:"nvlink_gbps,omitempty"`
	DRAMActivePct   *PMRooflineMetric `json:"dram_active_pct,omitempty"`
	L2HitPct        *PMRooflineMetric `json:"l2_hit_pct,omitempty"`
	Bottleneck      string            `json:"bottleneck"`
}

// PassRooflineDelta quantifies the PM metric shift between a later looped pass
// and Pass 1 (for example, "Pass 2 vs Pass 1") to reveal L2 residency effects.
type PassRooflineDelta struct {
	Label              string   `json:"label"`
	Pass               int      `json:"pass"`
	BaselinePass       int      `json:"baseline_pass"`
	SMActivePctDelta   *float64 `json:"sm_active_pct_delta,omitempty"`
	TensorPipePctDelta *float64 `json:"tensor_pipe_pct_delta,omitempty"`
	NVLinkGBpsDelta    *float64 `json:"nvlink_gbps_delta,omitempty"`
	DRAMActivePctDelta *float64 `json:"dram_active_pct_delta,omitempty"`
	L2HitPctDelta      *float64 `json:"l2_hit_pct_delta,omitempty"`
	PassBottleneck     string   `json:"pass_bottleneck"`
	BaselineBottleneck string   `json:"baseline_bottleneck"`
}

// PassRoofline aggregates per-pass PM roofline sections and pass-over-pass
// deltas relative to Pass 1 for a looped CUDA graph.
type PassRoofline struct {
	Sections []PassRooflineSection `json:"sections"`
	Deltas   []PassRooflineDelta   `json:"deltas,omitempty"`
}

type parsedPMSample struct {
	journal       string
	device        uint32
	start         int64
	end           int64
	prefixMaxEnd  int64
	hasSM         bool
	smActivePct   float64
	hasTensor     bool
	tensorPipePct float64
	hasNVLink     bool
	nvlinkGBps    float64
	hasDRAM       bool
	dramActivePct float64
	hasL2         bool
	l2HitPct      float64
}

type pmSampleIndex struct {
	byDevice map[uint32][]parsedPMSample
	total    int
}

func newPMSampleIndex(samples []PMSample) *pmSampleIndex {
	idx := &pmSampleIndex{
		byDevice: make(map[uint32][]parsedPMSample),
		total:    len(samples),
	}
	if len(samples) == 0 {
		return idx
	}
	for _, s := range samples {
		if s.Start <= 0 && s.End <= 0 {
			continue
		}
		ps := parsePMSample(s)
		idx.byDevice[s.Device] = append(idx.byDevice[s.Device], ps)
	}
	for dev, list := range idx.byDevice {
		slices.SortFunc(list, func(a, b parsedPMSample) int {
			return cmp.Or(
				cmp.Compare(a.start, b.start),
				cmp.Compare(a.end, b.end),
			)
		})
		var maxEnd int64
		for i := range list {
			e := list[i].end
			if e < list[i].start {
				e = list[i].start
			}
			if i == 0 || e > maxEnd {
				maxEnd = e
			}
			list[i].prefixMaxEnd = maxEnd
		}
		idx.byDevice[dev] = list
	}
	return idx
}

func parsePMSample(s PMSample) parsedPMSample {
	ps := parsedPMSample{
		journal: s.Journal,
		device:  s.Device,
		start:   s.Start,
		end:     s.End,
	}
	var nvRx, nvTx float64
	var hasRx, hasTx bool
	for name, val := range s.Metrics {
		if math.IsNaN(val) || math.IsInf(val, 0) {
			continue
		}
		switch classifyRooflineMetric(name) {
		case "sm_active":
			if !ps.hasSM {
				ps.hasSM = true
				ps.smActivePct = val
			}
		case "tensor_pipe":
			if !ps.hasTensor {
				ps.hasTensor = true
				ps.tensorPipePct = val
			}
		case "nvlink_rx":
			if !hasRx {
				hasRx = true
				nvRx = val
			}
		case "nvlink_tx":
			if !hasTx {
				hasTx = true
				nvTx = val
			}
		case "dram_active":
			if !ps.hasDRAM {
				ps.hasDRAM = true
				ps.dramActivePct = val
			}
		case "l2_hit":
			if !ps.hasL2 {
				ps.hasL2 = true
				ps.l2HitPct = val
			}
		}
	}
	if hasRx || hasTx {
		ps.hasNVLink = true
		ps.nvlinkGBps = (nvRx + nvTx) / 1e9
	}
	return ps
}

func classifyRooflineMetric(name string) string {
	if c := classifyPMMetric(name); c != "" {
		return c
	}
	lower := strings.ToLower(name)
	switch {
	case strings.HasPrefix(lower, "dram__throughput") ||
		(strings.HasPrefix(lower, "dram__") && strings.Contains(lower, "pct")):
		return "dram_active"
	case strings.Contains(lower, "lts__t_sector_hit_rate") ||
		(strings.HasPrefix(lower, "lts__") && strings.Contains(lower, "hit_rate")) ||
		(strings.HasPrefix(lower, "l2__") && strings.Contains(lower, "hit")):
		return "l2_hit"
	default:
		return ""
	}
}

type weightedVal struct {
	val    float64
	weight float64
}

type pmRooflineAccum struct {
	sampleHits     int
	hitInstances   int
	totalInstances int
	totalNanos     int64
	coveredNanos   int64
	smVals         []weightedVal
	tensorVals     []weightedVal
	nvlinkVals     []weightedVal
	dramVals       []weightedVal
	l2Vals         []weightedVal
}

func (acc *pmRooflineAccum) addActivity(a Activity, idx *pmSampleIndex) (hits int) {
	if a.End <= a.Start {
		return 0
	}
	dur := a.End - a.Start
	acc.totalInstances++
	acc.totalNanos += dur
	if idx == nil {
		return 0
	}
	samples := idx.byDevice[a.Device]
	if len(samples) == 0 {
		return 0
	}

	// Binary search for the first sample whose prefixMaxEnd >= a.Start.
	lo, hi := 0, len(samples)
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if samples[mid].prefixMaxEnd < a.Start {
			lo = mid + 1
		} else {
			hi = mid
		}
	}

	var instCovered int64
	for i := lo; i < len(samples); i++ {
		s := samples[i]
		if s.start > a.End {
			break
		}
		if s.journal != "" && a.Journal != "" && s.journal != a.Journal {
			continue
		}
		var weight float64
		if s.end > s.start {
			ovStart := max(a.Start, s.start)
			ovEnd := min(a.End, s.end)
			if ovEnd <= ovStart {
				continue
			}
			ov := ovEnd - ovStart
			instCovered += ov
			weight = float64(ov) / float64(s.end-s.start)
		} else {
			// Point sample containment.
			if s.start < a.Start || s.start > a.End {
				continue
			}
			weight = 1.0
		}
		hits++
		acc.sampleHits++
		if s.hasSM {
			acc.smVals = append(acc.smVals, weightedVal{val: s.smActivePct, weight: weight})
		}
		if s.hasTensor {
			acc.tensorVals = append(acc.tensorVals, weightedVal{val: s.tensorPipePct, weight: weight})
		}
		if s.hasNVLink {
			acc.nvlinkVals = append(acc.nvlinkVals, weightedVal{val: s.nvlinkGBps, weight: weight})
		}
		if s.hasDRAM {
			acc.dramVals = append(acc.dramVals, weightedVal{val: s.dramActivePct, weight: weight})
		}
		if s.hasL2 {
			acc.l2Vals = append(acc.l2Vals, weightedVal{val: s.l2HitPct, weight: weight})
		}
	}

	if hits > 0 {
		acc.hitInstances++
		if instCovered > dur {
			instCovered = dur
		}
		acc.coveredNanos += instCovered
	}
	return hits
}

func (acc *pmRooflineAccum) finalize() (
	coverage float64,
	confidence string,
	sm, tensor, nvlink, dram, l2 *PMRooflineMetric,
	bottleneck string,
) {
	if acc.sampleHits == 0 {
		return 0, RooflineConfidenceNone, nil, nil, nil, nil, nil, RooflineUndersampled
	}
	if acc.coveredNanos > 0 && acc.totalNanos > 0 {
		coverage = float64(acc.coveredNanos) / float64(acc.totalNanos)
	} else if acc.totalInstances > 0 {
		coverage = float64(acc.hitInstances) / float64(acc.totalInstances)
	}
	if coverage > 1.0 {
		coverage = 1.0
	}
	confidence = classifyRooflineConfidence(acc.sampleHits, coverage)
	sm = computeWeightedMetric(acc.smVals)
	tensor = computeWeightedMetric(acc.tensorVals)
	nvlink = computeWeightedMetric(acc.nvlinkVals)
	dram = computeWeightedMetric(acc.dramVals)
	l2 = computeWeightedMetric(acc.l2Vals)
	bottleneck = classifyRooflineBottleneck(acc.sampleHits, sm, tensor, nvlink)
	return
}

func classifyRooflineConfidence(hits int, coverage float64) string {
	switch {
	case hits <= 0:
		return RooflineConfidenceNone
	case hits >= 10 && coverage >= 0.50:
		return RooflineConfidenceHigh
	case hits >= 3 && coverage >= 0.20:
		return RooflineConfidenceMedium
	default:
		return RooflineConfidenceLow
	}
}

func classifyRooflineBottleneck(hits int, sm, tensor, nvlink *PMRooflineMetric) string {
	if hits <= 0 || (sm == nil && tensor == nil && nvlink == nil) {
		return RooflineUndersampled
	}
	var smMean, tensorMean, nvlinkMean float64
	if sm != nil {
		smMean = sm.Mean
	}
	if tensor != nil {
		tensorMean = tensor.Mean
	}
	if nvlink != nil {
		nvlinkMean = nvlink.Mean
	}
	if nvlink != nil && nvlinkMean >= 20.0 && (tensorMean < 35.0 || (nvlinkMean >= 50.0 && tensorMean < 50.0)) {
		return RooflineNVLinkBound
	}
	if tensor != nil && tensorMean >= 35.0 {
		return RooflineTensorBound
	}
	if sm != nil && smMean >= 50.0 {
		return RooflineSMActive
	}
	return RooflineMemoryOrLatencyBound
}

func computeWeightedMetric(vals []weightedVal) *PMRooflineMetric {
	if len(vals) == 0 {
		return nil
	}
	var wSum, vSum float64
	for _, wv := range vals {
		if wv.weight <= 0 {
			continue
		}
		wSum += wv.weight
		vSum += wv.val * wv.weight
	}
	if wSum <= 0 {
		return nil
	}
	cp := make([]weightedVal, 0, len(vals))
	for _, wv := range vals {
		if wv.weight > 0 {
			cp = append(cp, wv)
		}
	}
	slices.SortFunc(cp, func(a, b weightedVal) int {
		return cmp.Compare(a.val, b.val)
	})
	half := wSum * 0.5
	var cum float64
	p50 := cp[len(cp)-1].val
	for i, wv := range cp {
		cum += wv.weight
		if cum >= half {
			p50 = wv.val
			if math.Abs(cum-half) < 1e-12 && i+1 < len(cp) {
				p50 = 0.5 * (wv.val + cp[i+1].val)
			}
			break
		}
	}
	return &PMRooflineMetric{
		Mean: vSum / wSum,
		P50:  p50,
	}
}

// AnalyzeGraphPMRoofline statistically joins samples against ordered per-replay
// graph-node kernel executions for one CUDA graph. When loopPasses is non-nil,
// it also computes per-pass PM roofline sections and Pass k vs Pass 1 deltas.
func AnalyzeGraphPMRoofline(replays [][]Activity, samples []PMSample, originMap *GraphOriginMap, loopPasses *GraphLoopPassBreakdown, top int) ([]NodeRoofline, *PassRoofline) {
	pmIdx := newPMSampleIndex(samples)
	var totalGPU int64
	ordered := make([][]Activity, 0, len(replays))
	for _, replay := range replays {
		if len(replay) == 0 {
			continue
		}
		acts := slices.Clone(replay)
		slices.SortFunc(acts, func(a, b Activity) int {
			return cmp.Or(
				cmp.Compare(a.Start, b.Start),
				cmp.Compare(a.Sequence, b.Sequence),
			)
		})
		for _, a := range acts {
			if a.End > a.Start {
				totalGPU += a.End - a.Start
			}
		}
		ordered = append(ordered, acts)
	}
	return buildGraphPMRoofline(pmIdx, ordered, originMap, loopPasses, totalGPU, top)
}

func buildGraphPMRoofline(pmIdx *pmSampleIndex, replays [][]Activity, originMap *GraphOriginMap, loopPasses *GraphLoopPassBreakdown, totalGPU int64, top int) ([]NodeRoofline, *PassRoofline) {
	if len(replays) == 0 {
		return nil, nil
	}

	var anchorRe *regexp.Regexp
	var loopRange *LoopRange
	if loopPasses != nil {
		pat := loopPasses.MatchedAnchor
		if pat == "" {
			pat = loopPasses.VisitAnchor
		}
		if pat != "" {
			if re, err := regexp.Compile(pat); err == nil {
				anchorRe = re
			}
		}
		loopRange = loopPasses.LoopRange
	}

	type nodeKey struct {
		graphNodeID uint64
		nodeIndex   int
		kernel      string
		nvtxPath    string
		source      string
	}
	type nodeAgg struct {
		key            nodeKey
		section        string
		pass           int
		layer          int
		count          int
		totalNanos     int64
		matchedReplays int
		pm             pmRooflineAccum
	}
	nodes := make(map[nodeKey]*nodeAgg)

	type secAgg struct {
		pm pmRooflineAccum
	}
	secByKey := make(map[loopSectionKey]*secAgg)

	for _, acts := range replays {
		if len(acts) == 0 {
			continue
		}
		seenNodeHit := make(map[nodeKey]bool)
		visitIdx := -1
		for idx, a := range acts {
			if a.End <= a.Start {
				continue
			}
			var secKey loopSectionKey
			var secName string
			var layer int
			inVisit := false
			if anchorRe != nil {
				if anchorRe.MatchString(a.Name) {
					visitIdx++
				}
				if visitIdx >= 0 {
					inVisit = true
					secKey, layer = classifyLoopVisit(loopRange, visitIdx)
					secName = loopSectionDisplayName(secKey)
				}
			}

			_, nvtxPath, source := originMap.AttributeActivity(a, idx)
			kName := a.Name
			if kName == "" {
				kName = "<unnamed>"
			}
			nk := nodeKey{
				graphNodeID: a.GraphNodeID,
				kernel:      kName,
				nvtxPath:    nvtxPath,
				source:      source,
			}
			if a.GraphNodeID == 0 {
				nk.nodeIndex = idx
			}
			na := nodes[nk]
			if na == nil {
				na = &nodeAgg{
					key:     nk,
					section: secName,
					pass:    secKey.pass,
					layer:   layer,
				}
				if a.GraphNodeID != 0 {
					na.key.nodeIndex = idx
				}
				nodes[nk] = na
			}
			na.count++
			na.totalNanos += a.End - a.Start
			hits := na.pm.addActivity(a, pmIdx)
			if hits > 0 && !seenNodeHit[nk] {
				seenNodeHit[nk] = true
				na.matchedReplays++
			}

			if inVisit {
				sa := secByKey[secKey]
				if sa == nil {
					sa = &secAgg{}
					secByKey[secKey] = sa
				}
				sa.pm.addActivity(a, pmIdx)
			}
		}
	}

	nodeOut := make([]NodeRoofline, 0, len(nodes))
	for _, na := range nodes {
		cov, conf, sm, tensor, nvlink, dram, l2, bottleneck := na.pm.finalize()
		var graphPct float64
		if totalGPU > 0 {
			graphPct = float64(na.totalNanos) * 100 / float64(totalGPU)
		}
		var meanNanos int64
		if na.count > 0 {
			meanNanos = na.totalNanos / int64(na.count)
		}
		nodeOut = append(nodeOut, NodeRoofline{
			GraphNodeID:    na.key.graphNodeID,
			NodeIndex:      na.key.nodeIndex,
			Kernel:         na.key.kernel,
			NVTXPath:       na.key.nvtxPath,
			Source:         na.key.source,
			Section:        na.section,
			Pass:           na.pass,
			Layer:          na.layer,
			Count:          na.count,
			TotalNanos:     na.totalNanos,
			MeanNanos:      meanNanos,
			GraphPct:       graphPct,
			SampleHits:     na.pm.sampleHits,
			MatchedReplays: na.matchedReplays,
			Coverage:       cov,
			Confidence:     conf,
			SMActivePct:    sm,
			TensorPipePct:  tensor,
			NVLinkGBps:     nvlink,
			DRAMActivePct:  dram,
			L2HitPct:       l2,
			Bottleneck:     bottleneck,
		})
	}
	slices.SortFunc(nodeOut, func(a, b NodeRoofline) int {
		return cmp.Or(
			cmp.Compare(b.TotalNanos, a.TotalNanos),
			cmp.Compare(b.Count, a.Count),
			cmp.Compare(a.NodeIndex, b.NodeIndex),
			cmp.Compare(a.GraphNodeID, b.GraphNodeID),
			cmp.Compare(a.Kernel, b.Kernel),
		)
	})
	if top > 0 && len(nodeOut) > top {
		nodeOut = nodeOut[:top]
	}

	var passOut *PassRoofline
	if loopPasses != nil && len(loopPasses.Sections) > 0 {
		secs := make([]PassRooflineSection, 0, len(loopPasses.Sections))
		for _, ls := range loopPasses.Sections {
			sk := loopSectionKey{kind: ls.Kind, pass: ls.Pass}
			sa := secByKey[sk]
			var cov float64
			conf := RooflineConfidenceNone
			bottleneck := RooflineUndersampled
			var sm, tensor, nvlink, dram, l2 *PMRooflineMetric
			var hits int
			if sa != nil {
				hits = sa.pm.sampleHits
				cov, conf, sm, tensor, nvlink, dram, l2, bottleneck = sa.pm.finalize()
			}
			secs = append(secs, PassRooflineSection{
				Name:            ls.Name,
				Kind:            ls.Kind,
				Pass:            ls.Pass,
				LayerStart:      ls.LayerStart,
				LayerEnd:        ls.LayerEnd,
				TotalNanos:      ls.TotalNanos,
				MeanReplayNanos: ls.MeanReplayNanos,
				SampleHits:      hits,
				Coverage:        cov,
				Confidence:      conf,
				SMActivePct:     sm,
				TensorPipePct:   tensor,
				NVLinkGBps:      nvlink,
				DRAMActivePct:   dram,
				L2HitPct:        l2,
				Bottleneck:      bottleneck,
			})
		}

		var deltas []PassRooflineDelta
		pass1Idx := -1
		for i := range secs {
			if secs[i].Kind == "pass" && secs[i].Pass == 1 {
				pass1Idx = i
				break
			}
		}
		if pass1Idx >= 0 {
			base := secs[pass1Idx]
			for _, sec := range secs {
				if sec.Kind != "pass" || sec.Pass <= 1 {
					continue
				}
				d := PassRooflineDelta{
					Label:              fmt.Sprintf("Pass %d vs Pass 1", sec.Pass),
					Pass:               sec.Pass,
					BaselinePass:       1,
					SMActivePctDelta:   metricMeanDelta(sec.SMActivePct, base.SMActivePct),
					TensorPipePctDelta: metricMeanDelta(sec.TensorPipePct, base.TensorPipePct),
					NVLinkGBpsDelta:    metricMeanDelta(sec.NVLinkGBps, base.NVLinkGBps),
					DRAMActivePctDelta: metricMeanDelta(sec.DRAMActivePct, base.DRAMActivePct),
					L2HitPctDelta:      metricMeanDelta(sec.L2HitPct, base.L2HitPct),
					PassBottleneck:     sec.Bottleneck,
					BaselineBottleneck: base.Bottleneck,
				}
				deltas = append(deltas, d)
			}
		}

		passOut = &PassRoofline{
			Sections: secs,
			Deltas:   deltas,
		}
	}

	return nodeOut, passOut
}

func metricMeanDelta(cur, base *PMRooflineMetric) *float64 {
	if cur == nil || base == nil {
		return nil
	}
	v := cur.Mean - base.Mean
	return &v
}

func loopSectionDisplayName(k loopSectionKey) string {
	switch k.kind {
	case "prefix":
		return "Prefix"
	case "pass":
		return fmt.Sprintf("Pass %d", k.pass)
	case "suffix":
		return "Suffix"
	default:
		return "Visits"
	}
}

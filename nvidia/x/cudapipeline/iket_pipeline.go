package cudapipeline

import (
	"errors"
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// IKET event IDs for asynchronous TMA + mbarrier producer/consumer pipelines.
const (
	iketPipelineProducerCopy  uint16 = 300
	iketPipelineConsumerWait  uint16 = 301
	iketPipelineConsumerMMA   uint16 = 302
	iketPipelineStageRelease  uint16 = 303
	iketPipelineStageComplete uint16 = 399
)

// PipelineIKETAnalysis summarizes producer/consumer stage utilization and
// mbarrier wait overhead from an [iket.Trace] of an asynchronous
// copy-compute pipeline.
type PipelineIKETAnalysis struct {
	NumStages            int
	TotalProducerCopyNs  uint64
	TotalConsumerWaitNs  uint64
	TotalConsumerMMANs   uint64
	ProducerStarvedRatio float64
	ConsumerBoundRatio   float64
	Bottleneck           string
	Violations           int
}

func pipelineEventNames() map[uint16]string {
	return map[uint16]string{
		iketPipelineProducerCopy:  "tma_producer_copy",
		iketPipelineConsumerWait:  "mbarrier_consumer_wait",
		iketPipelineConsumerMMA:   "mma_consumer_compute",
		iketPipelineStageRelease:  "mbarrier_stage_release",
		iketPipelineStageComplete: "pipeline_stage_done",
	}
}

// PipelineIKETDAG constructs and validates the compile-time region dependency
// graph ("async_tma_pipeline") for a multi-stage asynchronous TMA + mbarrier
// pipeline with numStages stages.
func PipelineIKETDAG(numStages int) (*iket.DAG, error) {
	if numStages < 1 || numStages > 16 {
		return nil, fmt.Errorf("cudapipeline: invalid numStages %d (want 1..16)", numStages)
	}
	dag, err := iket.NewDAG("async_tma_pipeline")
	if err != nil {
		return nil, err
	}
	stageTensor := fmt.Sprintf("smem_ring_%d", numStages)
	edges := []struct {
		src, dst, label, via string
	}{
		{"tma_producer_copy", "mbarrier_consumer_wait", stageTensor, "mbarrier_expect_tx"},
		{"mbarrier_consumer_wait", "mma_consumer_compute", stageTensor, "mbarrier_try_wait"},
		{"mma_consumer_compute", "mbarrier_stage_release", stageTensor, "mbarrier_arrive"},
	}
	for _, e := range edges {
		if err := dag.AddEdge(e.src, e.dst, e.label, e.via); err != nil {
			return nil, err
		}
	}
	if err := dag.Validate(); err != nil {
		return nil, err
	}
	return dag, nil
}

// SimulatePipelineIKETTrace synthesizes a deterministic [iket.Trace]
// across numCTAs and numTiles for a numStages-deep asynchronous TMA pipeline
// satisfying [PipelineIKETDAG].
func SimulatePipelineIKETTrace(numCTAs, numStages, numTiles int, copyNs, waitNs, computeNs uint64) (*iket.Trace, error) {
	if numCTAs < 1 || numCTAs > 256 {
		return nil, fmt.Errorf("cudapipeline: invalid numCTAs %d (want 1..256)", numCTAs)
	}
	if numStages < 1 || numStages > 16 {
		return nil, fmt.Errorf("cudapipeline: invalid numStages %d (want 1..16)", numStages)
	}
	if numTiles < 1 || numTiles > 1024 {
		return nil, fmt.Errorf("cudapipeline: invalid numTiles %d (want 1..1024)", numTiles)
	}
	if copyNs == 0 || waitNs == 0 || computeNs == 0 {
		return nil, fmt.Errorf("cudapipeline: stage durations must be positive (copy=%d wait=%d compute=%d)", copyNs, waitNs, computeNs)
	}

	events := make([]cudaprofile.Event, 0, numCTAs*numTiles*5)
	for cta := 0; cta < numCTAs; cta++ {
		cursor := uint64(1000 + cta*200)
		block := uint32(cta)
		for tile := 0; tile < numTiles; tile++ {
			stage := tile % numStages
			_ = stage
			stages := []struct {
				id  uint16
				dur uint64
			}{
				{iketPipelineProducerCopy, copyNs},
				{iketPipelineConsumerWait, waitNs},
				{iketPipelineConsumerMMA, computeNs},
				{iketPipelineStageRelease, 20},
			}
			for _, st := range stages {
				start := cursor
				end := start + st.dur
				events = append(events, cudaprofile.Event{
					Start: start,
					End:   end,
					SM:    uint32(cta),
					Block: block,
					Warp:  0,
					ID:    st.id,
				})
				cursor = end + 10
			}
			events = append(events, cudaprofile.Event{
				Start: cursor,
				End:   cursor,
				SM:    uint32(cta),
				Block: block,
				Warp:  0,
				ID:    iketPipelineStageComplete,
			})
			cursor += 15
		}
	}

	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{
			Rings:    numCTAs,
			Capacity: numTiles * 5,
		},
		Events: events,
	}
	grid := [3]int{numCTAs, 1, 1}
	block := [3]int{128, 1, 1}
	it, err := iket.FromSpanTrace(tr, "async_tma_pipeline_kernel", grid, block, pipelineEventNames())
	if err != nil {
		return nil, err
	}
	for cta := 0; cta < numCTAs; cta++ {
		for tile := 0; tile < numTiles; tile++ {
			step := int64(tile)
			baseRange := (cta*numTiles + tile) * 4
			for s := 0; s < 4; s++ {
				if err := it.SetRangePayload(0, baseRange+s, iket.PayloadInt64, step); err != nil {
					return nil, err
				}
			}
			markerIdx := cta*numTiles + tile
			if err := it.SetMarkerPayload(0, markerIdx, iket.PayloadInt64, step); err != nil {
				return nil, err
			}
		}
	}
	return it, nil
}

// CheckPipelineRingIKET verifies an N-stage circular ring pipeline across
// payload-keyed stages (ordered from producer at stages[0] to consumer release
// at stages[len(stages)-1]). Ranges are paired by step payload
// (Range.PayloadVal with PayloadType != PayloadNone) within each CTA,
// never by slice position. For every step, each stage[i+1][step] must start at
// or after stage[i][step] ends, and for every step >= numStages reusing slot
// step % numStages, stages[0][step] must start at or after
// stages[len(stages)-1][step-numStages] ends. Missing payloads, duplicate step
// payloads on the same stage, or unpaired steps fail closed by incrementing the
// returned violation count.
func CheckPipelineRingIKET(trace *iket.Trace, numStages int, stages ...string) (int, error) {
	if trace == nil {
		return 0, errors.New("cudapipeline: nil IKET trace")
	}
	if numStages < 1 || numStages > 16 {
		return 0, fmt.Errorf("cudapipeline: invalid numStages %d (want 1..16)", numStages)
	}
	if len(stages) < 2 {
		return 0, fmt.Errorf("cudapipeline: need at least 2 pipeline stages, got %d", len(stages))
	}
	stageSet := make(map[string]bool, len(stages))
	for _, st := range stages {
		if st == "" {
			return 0, errors.New("cudapipeline: empty stage region name")
		}
		if stageSet[st] {
			return 0, fmt.Errorf("cudapipeline: duplicate stage region %q", st)
		}
		stageSet[st] = true
	}
	if err := trace.Validate(); err != nil {
		return 0, err
	}

	var allLaunches []iket.Launch
	allLaunches = append(allLaunches, trace.Launches...)
	if len(trace.GraphLaunches) > 0 {
		keys := make([]string, 0, len(trace.GraphLaunches))
		for k := range trace.GraphLaunches {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		for _, k := range keys {
			allLaunches = append(allLaunches, trace.GraphLaunches[k]...)
		}
	}

	type ctaKey struct {
		rank    int
		x, y, z int
	}

	violations := 0
	matchedRanges := 0
	for _, l := range allLaunches {
		byCTA := make(map[ctaKey][]iket.Range)
		var ctaOrder []ctaKey
		for _, r := range l.Ranges {
			name := trace.StringTable[r.RangeNameIdx]
			if !stageSet[name] {
				continue
			}
			matchedRanges++
			loc := trace.LocationTable[r.PrimaryLocIdx()]
			ck := ctaKey{rank: loc.Rank, x: loc.CTAID[0], y: loc.CTAID[1], z: loc.CTAID[2]}
			if _, ok := byCTA[ck]; !ok {
				ctaOrder = append(ctaOrder, ck)
			}
			byCTA[ck] = append(byCTA[ck], r)
		}

		for _, ck := range ctaOrder {
			rs := byCTA[ck]
			byStageStep := make(map[string]map[int64]iket.Range, len(stages))
			for _, st := range stages {
				byStageStep[st] = make(map[int64]iket.Range)
			}
			stepSet := make(map[int64]bool)
			for _, r := range rs {
				step, err := r.PayloadVal.Int()
				if r.PayloadType == iket.PayloadNone || err != nil || step < 0 {
					violations++
					continue
				}
				name := trace.StringTable[r.RangeNameIdx]
				stepSet[step] = true
				if _, dup := byStageStep[name][step]; dup {
					violations++
					continue
				}
				byStageStep[name][step] = r
			}

			steps := make([]int64, 0, len(stepSet))
			for step := range stepSet {
				steps = append(steps, step)
			}
			slices.Sort(steps)

			producerStage := stages[0]
			releaseStage := stages[len(stages)-1]
			for _, step := range steps {
				for _, st := range stages {
					if _, ok := byStageStep[st][step]; !ok {
						violations++
					}
				}
				for i := 0; i+1 < len(stages); i++ {
					src, okSrc := byStageStep[stages[i]][step]
					dst, okDst := byStageStep[stages[i+1]][step]
					if okSrc && okDst && dst.StartTs < src.EndTs {
						violations++
					}
				}
				if step >= int64(numStages) {
					prevStep := step - int64(numStages)
					prod, okProd := byStageStep[producerStage][step]
					prevRel, okPrev := byStageStep[releaseStage][prevStep]
					if !okPrev {
						violations++
					} else if okProd && prod.StartTs < prevRel.EndTs {
						violations++
					}
				}
			}
		}
	}

	if matchedRanges == 0 {
		violations++
	}
	return violations, nil
}

// AnalyzePipelineIKET verifies trace against [PipelineIKETDAG] and the circular
// step % numStages ring overwrite invariant using payload-keyed step pairing,
// and classifies whether the asynchronous pipeline is producer-starved,
// MMA-compute-bound, or balanced.
func AnalyzePipelineIKET(trace *iket.Trace, numStages int) (*PipelineIKETAnalysis, error) {
	if trace == nil {
		return nil, errors.New("cudapipeline: nil IKET trace")
	}
	if err := trace.Validate(); err != nil {
		return nil, err
	}
	if _, err := PipelineIKETDAG(numStages); err != nil {
		return nil, err
	}
	violations, err := CheckPipelineRingIKET(
		trace,
		numStages,
		"tma_producer_copy",
		"mbarrier_consumer_wait",
		"mma_consumer_compute",
		"mbarrier_stage_release",
	)
	if err != nil {
		return nil, err
	}
	summaries, err := trace.SummarizeRegions()
	if err != nil {
		return nil, err
	}

	out := &PipelineIKETAnalysis{
		NumStages:  numStages,
		Violations: violations,
	}
	for _, s := range summaries {
		switch s.Name {
		case "tma_producer_copy":
			out.TotalProducerCopyNs += s.TotalDurNs
		case "mbarrier_consumer_wait":
			out.TotalConsumerWaitNs += s.TotalDurNs
		case "mma_consumer_compute":
			out.TotalConsumerMMANs += s.TotalDurNs
		}
	}

	if consumerTotal := out.TotalConsumerWaitNs + out.TotalConsumerMMANs; consumerTotal > 0 {
		out.ProducerStarvedRatio = float64(out.TotalConsumerWaitNs) / float64(consumerTotal)
		out.ConsumerBoundRatio = float64(out.TotalConsumerMMANs) / float64(consumerTotal)
	}
	switch {
	case out.TotalConsumerWaitNs > out.TotalConsumerMMANs:
		out.Bottleneck = "tma_producer_starved"
	case out.TotalConsumerMMANs >= out.TotalProducerCopyNs:
		out.Bottleneck = "mma_compute_bound"
	default:
		out.Bottleneck = "balanced"
	}
	return out, nil
}

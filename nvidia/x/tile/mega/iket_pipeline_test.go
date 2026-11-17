package mega

import (
	"fmt"
	"math"
	"testing"

	obs_iket "github.com/tmc/lib/nvidia/x/obs/iket"
)

func TestAnalyzePipelineIKET(t *testing.T) {
	if _, err := PipelineIKETDAG(0); err == nil {
		t.Error("PipelineIKETDAG(0) accepted")
	}
	if _, err := PipelineIKETDAG(17); err == nil {
		t.Error("PipelineIKETDAG(17) accepted")
	}
	dag, err := PipelineIKETDAG(4)
	if err != nil {
		t.Fatalf("PipelineIKETDAG(4): %v", err)
	}
	if dag.Name != "async_tma_pipeline" || len(dag.Regions) != 4 || len(dag.Edges) != 3 {
		t.Fatalf("dag = %+v", dag)
	}

	if _, err := AnalyzePipelineIKET(nil, 4); err == nil {
		t.Error("AnalyzePipelineIKET(nil, 4) accepted")
	}
	if _, err := SimulatePipelineIKETTrace(0, 4, 4, 100, 50, 200); err == nil {
		t.Error("SimulatePipelineIKETTrace(0 CTAs) accepted")
	}
	if _, err := SimulatePipelineIKETTrace(2, 0, 4, 100, 50, 200); err == nil {
		t.Error("SimulatePipelineIKETTrace(0 stages) accepted")
	}
	if _, err := SimulatePipelineIKETTrace(2, 4, 0, 100, 50, 200); err == nil {
		t.Error("SimulatePipelineIKETTrace(0 tiles) accepted")
	}
	if _, err := SimulatePipelineIKETTrace(2, 4, 4, 0, 50, 200); err == nil {
		t.Error("SimulatePipelineIKETTrace(0 copyNs) accepted")
	}

	for _, tt := range []struct {
		name              string
		numCTAs           int
		numStages         int
		numTiles          int
		copyNs            uint64
		waitNs            uint64
		computeNs         uint64
		wantBottleneck    string
		wantStarvedRatio  float64
		wantConsumerRatio float64
	}{
		{
			name:              "tma_producer_starved",
			numCTAs:           2,
			numStages:         2,
			numTiles:          4,
			copyNs:            500,
			waitNs:            400,
			computeNs:         100,
			wantBottleneck:    "tma_producer_starved",
			wantStarvedRatio:  0.80,
			wantConsumerRatio: 0.20,
		},
		{
			name:              "mma_compute_bound",
			numCTAs:           2,
			numStages:         4,
			numTiles:          4,
			copyNs:            200,
			waitNs:            50,
			computeNs:         450,
			wantBottleneck:    "mma_compute_bound",
			wantStarvedRatio:  0.10,
			wantConsumerRatio: 0.90,
		},
		{
			name:              "balanced",
			numCTAs:           2,
			numStages:         3,
			numTiles:          4,
			copyNs:            300,
			waitNs:            100,
			computeNs:         200,
			wantBottleneck:    "balanced",
			wantStarvedRatio:  1.0 / 3.0,
			wantConsumerRatio: 2.0 / 3.0,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			trace, err := SimulatePipelineIKETTrace(tt.numCTAs, tt.numStages, tt.numTiles, tt.copyNs, tt.waitNs, tt.computeNs)
			if err != nil {
				t.Fatalf("SimulatePipelineIKETTrace: %v", err)
			}
			got, err := AnalyzePipelineIKET(trace, tt.numStages)
			if err != nil {
				t.Fatalf("AnalyzePipelineIKET: %v", err)
			}
			if got.Violations != 0 {
				t.Errorf("Violations = %d, want 0", got.Violations)
			}
			if got.Bottleneck != tt.wantBottleneck {
				t.Errorf("Bottleneck = %q, want %q", got.Bottleneck, tt.wantBottleneck)
			}
			if math.Abs(got.ProducerStarvedRatio-tt.wantStarvedRatio) > 1e-6 {
				t.Errorf("ProducerStarvedRatio = %.4f, want %.4f", got.ProducerStarvedRatio, tt.wantStarvedRatio)
			}
			if math.Abs(got.ConsumerBoundRatio-tt.wantConsumerRatio) > 1e-6 {
				t.Errorf("ConsumerBoundRatio = %.4f, want %.4f", got.ConsumerBoundRatio, tt.wantConsumerRatio)
			}
		})
	}
}

func ExampleAnalyzePipelineIKET() {
	trace, err := SimulatePipelineIKETTrace(2, 4, 4, 200, 50, 450)
	if err != nil {
		panic(err)
	}
	report, err := AnalyzePipelineIKET(trace, 4)
	if err != nil {
		panic(err)
	}
	fmt.Printf("stages=%d bottleneck=%s starved=%.2f violations=%d\n",
		report.NumStages, report.Bottleneck, report.ProducerStarvedRatio, report.Violations)
	// Output:
	// stages=4 bottleneck=mma_compute_bound starved=0.10 violations=0
}

func makeStepRanges(step int64, prodStart, prodEnd, waitStart, waitEnd, mmaStart, mmaEnd, relStart, relEnd uint64) []obs_iket.Range {
	pv := obs_iket.Int64Payload(step)
	return []obs_iket.Range{
		{WarpLocIdxs: []int{0}, StartTs: prodStart, EndTs: prodEnd, RangeNameIdx: 0, PayloadType: obs_iket.PayloadInt64, PayloadVal: pv},
		{WarpLocIdxs: []int{0}, StartTs: waitStart, EndTs: waitEnd, RangeNameIdx: 1, PayloadType: obs_iket.PayloadInt64, PayloadVal: pv},
		{WarpLocIdxs: []int{0}, StartTs: mmaStart, EndTs: mmaEnd, RangeNameIdx: 2, PayloadType: obs_iket.PayloadInt64, PayloadVal: pv},
		{WarpLocIdxs: []int{0}, StartTs: relStart, EndTs: relEnd, RangeNameIdx: 3, PayloadType: obs_iket.PayloadInt64, PayloadVal: pv},
	}
}

func makePipelineTrace(ranges []obs_iket.Range) *obs_iket.Trace {
	return &obs_iket.Trace{
		StringTable: []string{
			"tma_producer_copy",
			"mbarrier_consumer_wait",
			"mma_consumer_compute",
			"mbarrier_stage_release",
		},
		LocationTable: []obs_iket.Location{
			{CTAID: [3]int{0, 0, 0}, WarpID: 0},
		},
		Launches: []obs_iket.Launch{
			{
				KernelName: "async_tma_pipeline_kernel",
				GridDimX:   1, GridDimY: 1, GridDimZ: 1,
				BlockDimX: 128, BlockDimY: 1, BlockDimZ: 1,
				Ranges:        ranges,
				WarpLifetimes: []obs_iket.WarpLifetime{{LocIdx: 0, StartTs: 100, EndTs: 1000}},
			},
		},
	}
}

func TestPipelinePayloadPairingNotPositional(t *testing.T) {
	// 1. Valid 2-stage pipeline whose Ranges slice is shuffled out of positional
	// step order (step 3 finishes slot 1 early and runs before step 2 on slot 0).
	var validShuffled []obs_iket.Range
	validShuffled = append(validShuffled, makeStepRanges(3, 260, 280, 290, 300, 310, 340, 350, 360)...)
	validShuffled = append(validShuffled, makeStepRanges(0, 100, 120, 130, 150, 160, 580, 590, 600)...)
	validShuffled = append(validShuffled, makeStepRanges(2, 650, 670, 680, 700, 710, 750, 760, 770)...)
	validShuffled = append(validShuffled, makeStepRanges(1, 130, 150, 160, 180, 190, 230, 240, 250)...)
	gotValid, err := AnalyzePipelineIKET(makePipelineTrace(validShuffled), 2)
	if err != nil {
		t.Fatalf("AnalyzePipelineIKET(validShuffled): %v", err)
	}
	if gotValid.Violations != 0 {
		t.Errorf("validShuffled Violations = %d, want 0", gotValid.Violations)
	}

	// 2. Circular step%N buffer overwrite hidden from positional k-th pairing:
	// step 0 (slot 0) releases at 600; step 1 (slot 1) releases at 250.
	// step 3 (placed at k=2) starts at 650 >= 600, while step 2 (placed at k=3,
	// reusing slot 2%2=0) starts at 300 < 600 (overwriting slot 0 while step 0
	// is still in flight, even though 300 >= 250 passes k-N positional check).
	var overwriteRanges []obs_iket.Range
	overwriteRanges = append(overwriteRanges, makeStepRanges(0, 100, 120, 130, 150, 160, 220, 230, 600)...)
	overwriteRanges = append(overwriteRanges, makeStepRanges(1, 130, 150, 160, 180, 190, 230, 240, 250)...)
	overwriteRanges = append(overwriteRanges, makeStepRanges(3, 650, 670, 680, 700, 710, 750, 760, 770)...)
	overwriteRanges = append(overwriteRanges, makeStepRanges(2, 300, 320, 330, 350, 360, 400, 410, 420)...)
	gotOverwrite, err := AnalyzePipelineIKET(makePipelineTrace(overwriteRanges), 2)
	if err != nil {
		t.Fatalf("AnalyzePipelineIKET(overwriteRanges): %v", err)
	}
	if gotOverwrite.Violations == 0 {
		t.Errorf("circular slot overwrite (step 2 startTs=300 < step 0 endTs=600): Violations = 0, want > 0")
	}

	// 3. Same-step producer->consumer inversion hidden from timestamp-sorted
	// positional pairing: step 1 producer runs at 100..150 and step 0 producer
	// runs at 300..350, while step 0 consumer wait starts at 200 (< 350!).
	var intraInversion []obs_iket.Range
	intraInversion = append(intraInversion,
		obs_iket.Range{WarpLocIdxs: []int{0}, StartTs: 100, EndTs: 150, RangeNameIdx: 0, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(1)},
		obs_iket.Range{WarpLocIdxs: []int{0}, StartTs: 300, EndTs: 350, RangeNameIdx: 0, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(0)},
		obs_iket.Range{WarpLocIdxs: []int{0}, StartTs: 200, EndTs: 220, RangeNameIdx: 1, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(0)},
		obs_iket.Range{WarpLocIdxs: []int{0}, StartTs: 230, EndTs: 250, RangeNameIdx: 2, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(0)},
		obs_iket.Range{WarpLocIdxs: []int{0}, StartTs: 260, EndTs: 270, RangeNameIdx: 3, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(0)},
		obs_iket.Range{WarpLocIdxs: []int{0}, StartTs: 400, EndTs: 420, RangeNameIdx: 1, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(1)},
		obs_iket.Range{WarpLocIdxs: []int{0}, StartTs: 430, EndTs: 450, RangeNameIdx: 2, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(1)},
		obs_iket.Range{WarpLocIdxs: []int{0}, StartTs: 460, EndTs: 470, RangeNameIdx: 3, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(1)},
	)
	gotIntra, err := AnalyzePipelineIKET(makePipelineTrace(intraInversion), 2)
	if err != nil {
		t.Fatalf("AnalyzePipelineIKET(intraInversion): %v", err)
	}
	if gotIntra.Violations == 0 {
		t.Errorf("intra-step payload inversion (step 0 wait startTs=200 < producer endTs=350): Violations = 0, want > 0")
	}

	// 4. Unpaired payload step (producer has steps {0, 1}, consumer has steps {0, 2})
	// and missing payload (PayloadType == PayloadNone) must fail closed.
	unpaired := makeStepRanges(0, 100, 120, 130, 150, 160, 180, 190, 200)
	unpaired = append(unpaired, makeStepRanges(2, 210, 230, 240, 260, 270, 290, 300, 310)...)
	unpaired[4].PayloadVal = obs_iket.Int64Payload(1) // producer has step 1 while wait/mma/release have step 2
	gotUnpaired, err := AnalyzePipelineIKET(makePipelineTrace(unpaired), 2)
	if err != nil {
		t.Fatalf("AnalyzePipelineIKET(unpaired): %v", err)
	}
	if gotUnpaired.Violations == 0 {
		t.Errorf("unpaired payload step: Violations = 0, want > 0")
	}

	noPayload := makeStepRanges(0, 100, 120, 130, 150, 160, 180, 190, 200)
	noPayload[0].PayloadType = obs_iket.PayloadNone
	noPayload[0].PayloadVal = ""
	gotNoPayload, err := AnalyzePipelineIKET(makePipelineTrace(noPayload), 2)
	if err != nil {
		t.Fatalf("AnalyzePipelineIKET(noPayload): %v", err)
	}
	if gotNoPayload.Violations == 0 {
		t.Errorf("missing payload on pipeline range: Violations = 0, want > 0")
	}

	// 5. Generic 2-stage producer/consumer CheckPipelineRingIKET on custom
	// payload-keyed region names (paired by step payload, not slice position).
	customTrace := &obs_iket.Trace{
		StringTable:   []string{"ring_produce", "ring_consume"},
		LocationTable: []obs_iket.Location{{CTAID: [3]int{0, 0, 0}, WarpID: 0}},
		Launches: []obs_iket.Launch{
			{
				KernelName: "custom_ring_kernel",
				GridDimX:   1, GridDimY: 1, GridDimZ: 1,
				BlockDimX: 128, BlockDimY: 1, BlockDimZ: 1,
				Ranges: []obs_iket.Range{
					{WarpLocIdxs: []int{0}, StartTs: 100, EndTs: 120, RangeNameIdx: 0, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(0)},
					{WarpLocIdxs: []int{0}, StartTs: 130, EndTs: 500, RangeNameIdx: 1, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(0)},
					{WarpLocIdxs: []int{0}, StartTs: 110, EndTs: 130, RangeNameIdx: 0, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(1)},
					{WarpLocIdxs: []int{0}, StartTs: 140, EndTs: 200, RangeNameIdx: 1, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(1)},
					// step 3 placed at k=2 starts at 550 >= 500; step 2 placed at k=3 starts at 250 < 500 (overwrites slot 2%2=0).
					{WarpLocIdxs: []int{0}, StartTs: 550, EndTs: 570, RangeNameIdx: 0, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(3)},
					{WarpLocIdxs: []int{0}, StartTs: 580, EndTs: 600, RangeNameIdx: 1, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(3)},
					{WarpLocIdxs: []int{0}, StartTs: 250, EndTs: 270, RangeNameIdx: 0, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(2)},
					{WarpLocIdxs: []int{0}, StartTs: 280, EndTs: 300, RangeNameIdx: 1, PayloadType: obs_iket.PayloadInt64, PayloadVal: obs_iket.Int64Payload(2)},
				},
				WarpLifetimes: []obs_iket.WarpLifetime{{LocIdx: 0, StartTs: 100, EndTs: 700}},
			},
		},
	}
	v, err := CheckPipelineRingIKET(customTrace, 2, "ring_produce", "ring_consume")
	if err != nil {
		t.Fatalf("CheckPipelineRingIKET(customTrace): %v", err)
	}
	if v == 0 {
		t.Errorf("CheckPipelineRingIKET custom circular overwrite: violations = 0, want > 0")
	}
}

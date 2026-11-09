package cudaotlp_test

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cuptiactivity"
)

func TestIKETTraceIntegration(t *testing.T) {
	traceID := "0102030405060708090a0b0c0d0e0f10"
	parentID := "1112131415161718"

	rawTrace := &iket.Trace{
		TimerResolutionNs: 32,
		StringTable: []string{
			"producer_dma",
			"mma_compute",
			"short_barrier",
		},
		LocationTable: []iket.Location{
			{SMID: 4, CTAID: [3]int{0, 0, 0}, WarpID: 0, Rank: 0},
			{SMID: 8, CTAID: [3]int{1, 0, 0}, WarpID: 2, Rank: 0},
		},
		Launches: []iket.Launch{
			{
				KernelName: "megakernel_decode",
				Ranges: []iket.Range{
					{RangeID: 0, RangeNameIdx: 0, StartTs: 10_000, EndTs: 10_800, WarpLocIdxs: []int{0}},
					{RangeID: 1, RangeNameIdx: 0, StartTs: 10_000, EndTs: 11_200, WarpLocIdxs: []int{1}},
					{RangeID: 2, RangeNameIdx: 1, StartTs: 10_800, EndTs: 12_400, WarpLocIdxs: []int{0}},
					{RangeID: 3, RangeNameIdx: 2, StartTs: 12_400, EndTs: 12_464, WarpLocIdxs: []int{0}},
				},
			},
		},
	}

	cal := iket.ClockCalibration{
		Rank:           0,
		HostBaseNs:     1_700_000_000_010_000,
		DeviceBaseNs:   10_000,
		OffsetNs:       1_700_000_000_000_000,
		UncertaintyNs:  650,
		TimerTickNs:    1,
		MinRoundTripNs: 1298,
		Samples:        32,
		Scale:          1.0,
	}

	spans, summaries, err := cudaotlp.IKETChildSpans(traceID, parentID, rawTrace, cal, &cudaotlp.IKETOptions{
		Engine:      "cu",
		Concurrency: 1,
		CaptureID:   "cap_iket_int",
	})
	if err != nil {
		t.Fatalf("IKETChildSpans(*iket.Trace): %v", err)
	}
	if len(spans) != 4 {
		t.Fatalf("len(spans) = %d, want 4", len(spans))
	}
	if len(summaries) != 3 {
		t.Fatalf("len(summaries) = %d, want 3", len(summaries))
	}

	// Verify calibration mapped 10_000 -> 1_700_000_000_010_000.
	if spans[0].Start != 1_700_000_000_010_000 {
		t.Errorf("spans[0].Start = %d, want 1700000000010000", spans[0].Start)
	}
	if spans[0].ParentID != parentID {
		t.Errorf("spans[0].ParentID = %q, want %q", spans[0].ParentID, parentID)
	}
	if spans[0].Attrs["sm_id"] != 4 || spans[0].Attrs["warp_id"] != 0 || spans[0].Attrs["block_id"] != 0 {
		t.Errorf("spans[0] location attrs = %+v", spans[0].Attrs)
	}
	if spans[1].Attrs["sm_id"] != 8 || spans[1].Attrs["warp_id"] != 2 || spans[1].Attrs["block_id"] != 1 {
		t.Errorf("spans[1] location attrs = %+v", spans[1].Attrs)
	}
	if spans[3].Attrs["unresolved"] != true {
		t.Errorf("spans[3] (64ns < 4*32ns) unresolved = %v, want true", spans[3].Attrs["unresolved"])
	}

	// Verify inverted range on *iket.Trace fails closed with ErrInvertedStageSpan.
	inverted := &iket.Trace{
		StringTable:   []string{"inverted_stage"},
		LocationTable: []iket.Location{{SMID: 0, WarpID: 0}},
		Launches: []iket.Launch{
			{
				KernelName: "megakernel_decode",
				Ranges: []iket.Range{
					{RangeID: 0, RangeNameIdx: 0, StartTs: 20_000, EndTs: 19_900, WarpLocIdxs: []int{0}},
				},
			},
		},
	}
	if _, _, err := cudaotlp.IKETChildSpans(traceID, parentID, inverted, cal, nil); !errors.Is(err, cudaotlp.ErrInvertedStageSpan) {
		t.Fatalf("IKETChildSpans(inverted *iket.Trace) err = %v, want ErrInvertedStageSpan", err)
	}

	// Verify *cudaotlp.StepSummary converts cleanly in StepSummarySpans.
	summary := &cudaotlp.StepSummary{
		Records: []cudaotlp.StepDeviceRecord{
			{
				Record: cuptiactivity.Record{
					Kind:          cupti.ActivityKindConcurrentKernel,
					Name:          "_Z16flash_attn_decodePf",
					DisplayName:   "flash_attn_decode(float*)",
					CorrelationID: 102,
					Start:         2_000_000,
					End:           2_400_000,
					GraphID:       9,
					GraphNodeID:   42,
				},
				ExternalID: 102,
				Step:       "decode_0",
				Op:         "attention_decode",
				Labels:     map[string]string{"step": "decode_0", "op": "attention_decode"},
				DurationNs: 400_000,
			},
		},
		KernelSpanNs:         400_000,
		StepSpanNs:           400_000,
		UnionSpanNs:          400_000,
		WallSpanNs:           400_000,
		AttributedDurationNs: 400_000,
		AttributedLaunches:   1,
	}
	stepSpans, err := cudaotlp.StepSummarySpans(summary, cudaotlp.CaptureOptions{
		TraceID:     traceID,
		CaptureID:   "cap_step_summary",
		Engine:      "cu",
		Calibration: cal,
	})
	if err != nil {
		t.Fatalf("StepSummarySpans(*cudaprof.StepSummary): %v", err)
	}
	if len(stepSpans) < 3 {
		t.Fatalf("len(stepSpans) = %d, want >= 3", len(stepSpans))
	}
	captureSpan := stepSpans[0]
	if captureSpan.Attrs["clock.offset_ns"] != int64(1_700_000_000_000_000) || captureSpan.Attrs["offset_ns"] != int64(1_700_000_000_000_000) {
		t.Errorf("captureSpan offset_ns attrs = %v / %v, want 1700000000000000", captureSpan.Attrs["clock.offset_ns"], captureSpan.Attrs["offset_ns"])
	}
	if captureSpan.Attrs["clock.uncertainty_ns"] != int64(650) || captureSpan.Attrs["uncertainty_ns"] != int64(650) {
		t.Errorf("captureSpan uncertainty_ns attrs = %v / %v, want 650", captureSpan.Attrs["clock.uncertainty_ns"], captureSpan.Attrs["uncertainty_ns"])
	}
	stepSpan := stepSpans[1]
	if stepSpan.Attrs["external_correlation_coverage"] != 1.0 {
		t.Errorf("stepSpan external_correlation_coverage = %v, want 1.0", stepSpan.Attrs["external_correlation_coverage"])
	}
}

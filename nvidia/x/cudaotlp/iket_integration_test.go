package cudaotlp_test

import (
	"errors"
	"fmt"
	"reflect"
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

// TestIKETMarkerPayloads checks that register payloads recorded with
// iket_mark inside a stage reach the stage's OTLP events as numbers and
// its StageSummary, and that range payloads (serve.cu's hardware grid ID)
// and non-numeric payloads stay out of the summary.
func TestIKETMarkerPayloads(t *testing.T) {
	tr := &iket.Trace{
		TimerResolutionNs: 1,
		StringTable:       []string{"rmsnorm.block_reduce", "argmax.warp_block_reduce", "bits"},
		LocationTable:     []iket.Location{{WarpID: 0}, {WarpID: 1}, {WarpID: 2}},
		Launches: []iket.Launch{{
			KernelName: "k",
			Ranges: []iket.Range{
				{RangeNameIdx: 0, StartTs: 1000, EndTs: 2000, WarpLocIdxs: []int{0}, PayloadType: iket.PayloadI64, PayloadVal: iket.Int64Payload(77)},
				{RangeNameIdx: 0, StartTs: 1000, EndTs: 2000, WarpLocIdxs: []int{1}, PayloadType: iket.PayloadI64, PayloadVal: iket.Int64Payload(77)},
				{RangeNameIdx: 0, StartTs: 1000, EndTs: 2000, WarpLocIdxs: []int{2}, PayloadType: iket.PayloadI64, PayloadVal: iket.Int64Payload(77)},
				{RangeNameIdx: 1, StartTs: 3000, EndTs: 4000, WarpLocIdxs: []int{0}},
				{RangeNameIdx: 2, StartTs: 5000, EndTs: 6000, WarpLocIdxs: []int{0}},
			},
			Markers: []iket.Marker{
				{MarkerNameIdx: 0, Timestamp: 1900, LocIdx: 0, PayloadType: iket.PayloadFP32, PayloadVal: iket.Float64Payload(0.5)},
				{MarkerNameIdx: 0, Timestamp: 1900, LocIdx: 1, PayloadType: iket.PayloadFP32, PayloadVal: iket.Float64Payload(0.125)},
				{MarkerNameIdx: 0, Timestamp: 1900, LocIdx: 2, PayloadType: iket.PayloadFP32, PayloadVal: iket.Float64Payload(0.25)},
				{MarkerNameIdx: 1, Timestamp: 3900, LocIdx: 0, PayloadType: iket.PayloadI32, PayloadVal: iket.Int64Payload(128000)},
				{MarkerNameIdx: 2, Timestamp: 5500, LocIdx: 0, PayloadType: iket.PayloadPTR, PayloadVal: "0xdeadbeef"},
				{MarkerNameIdx: 2, Timestamp: 5600, LocIdx: 0, PayloadType: iket.PayloadFP8, PayloadVal: iket.Uint64Payload(56)},
			},
		}},
	}
	spans, summaries, err := cudaotlp.IKETChildSpans("0102030405060708090a0b0c0d0e0f10", "1112131415161718", tr, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	type payloads struct {
		count         int
		min, p50, max float64
	}
	got := make(map[string]payloads)
	for _, s := range summaries {
		got[s.StageName] = payloads{s.PayloadCount, s.PayloadMin, s.PayloadP50, s.PayloadMax}
	}
	want := map[string]payloads{
		"rmsnorm.block_reduce":     {3, 0.125, 0.25, 0.5},
		"argmax.warp_block_reduce": {1, 128000, 128000, 128000},
		"bits":                     {},
	}
	for name, w := range want {
		if got[name] != w {
			t.Errorf("summary %s payloads = %+v, want %+v", name, got[name], w)
		}
	}

	values := make(map[string][]any)
	for _, s := range spans {
		for _, ev := range s.Events {
			if ev.Attrs["event_kind"] == "iket_mark" {
				values[s.Name] = append(values[s.Name], ev.Attrs["payload_value"])
			}
		}
	}
	wantValues := map[string][]any{
		"rmsnorm.block_reduce":     {0.5, 0.125, 0.25},
		"argmax.warp_block_reduce": {float64(128000)},
		"bits":                     {nil, nil},
	}
	for name, w := range wantValues {
		if !reflect.DeepEqual(values[name], w) {
			t.Errorf("%s marker payload_value = %v, want %v", name, values[name], w)
		}
	}
	if _, err := cudaotlp.InspectExport(spans); err != nil {
		t.Fatalf("InspectExport: %v", err)
	}
}

// TestIKETMarkerPayloadBits checks that CUTLASS run-iket's integer FP32
// and FP64 bit patterns decode to their float values, while a small
// integer-formatted float stays a value.
func TestIKETMarkerPayloadBits(t *testing.T) {
	for _, tc := range []struct {
		name    string
		typ     int
		val     string
		want    float64
		numeric bool
	}{
		{"fp32 bits", 13, "1080033280", 3.5, true},
		{"fp32 value", 13, "3", 3, true},
		{"fp32 fraction", 13, "0.25", 0.25, true},
		{"fp64 bits", 14, "4618722892845154304", 6.25, true},
		{"bf16", 12, "-1.5", -1.5, true},
		{"i32", 5, "-7", -7, true},
		{"ui32", 6, "4000000000", 4000000000, true},
		{"cycles", 8, "2400", 2400, true},
		{"none", 0, "1", 0, false},
		{"fp8 bits", 10, "56", 0, false},
		{"pointer", 15, "0xdeadbeef", 0, false},
		{"fp32 nan bits", 13, "2143289344", 0, false},
		{"garbage", 13, "x", 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := fmt.Sprintf(`{"stringTable":["s"],"locationTable":[{"smId":0,"warpId":0}],"launches":[{"kernelName":"k",
"ranges":[{"rangeNameIdx":0,"startTs":0,"endTs":10,"warpLocIdxs":[0]}],
"markers":[{"markerNameIdx":0,"timestamp":5,"locIdx":0,"payloadType":%d,"payloadVal":%q}]}]}`, tc.typ, tc.val)
			sums, err := cudaotlp.SummarizeIKETStages([]byte(raw), nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(sums) != 1 {
				t.Fatalf("got %d summaries, want 1", len(sums))
			}
			s := sums[0]
			if numeric := s.PayloadCount == 1; numeric != tc.numeric || s.PayloadP50 != tc.want {
				t.Fatalf("payload count %d p50 %v, want numeric %v value %v", s.PayloadCount, s.PayloadP50, tc.numeric, tc.want)
			}
		})
	}
}

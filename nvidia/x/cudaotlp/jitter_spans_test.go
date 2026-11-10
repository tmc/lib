package cudaotlp_test

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func buildTestJitterTrace(t *testing.T, graphMode bool, spans map[string][]uint64) *iket.Trace {
	t.Helper()
	names := []string{"qkv_gemm", "rope"}
	var ranges []iket.Range
	var curTs uint64 = 1_000
	for idx, name := range names {
		for _, dur := range spans[name] {
			ranges = append(ranges, iket.Range{
				RangeID:        len(ranges),
				RangeNameIdx:   idx,
				RangeType:      iket.RangeStartEnd,
				StartTs:        curTs,
				EndTs:          curTs + dur,
				InternalEvents: []iket.InternalEvent{},
				WarpLocIdxs:    []int{0},
			})
			curTs += dur + 100
		}
	}
	launch := iket.Launch{
		ContextID:     1,
		GridID:        77,
		KernelName:    "decode_step",
		GridDimX:      1,
		GridDimY:      1,
		GridDimZ:      1,
		BlockDimX:     128,
		BlockDimY:     1,
		BlockDimZ:     1,
		Ranges:        ranges,
		Markers:       []iket.Marker{},
		WarpLifetimes: []iket.WarpLifetime{},
	}
	tr := &iket.Trace{
		StringTable:   names,
		LocationTable: []iket.Location{{SMID: 2, CTAID: [3]int{0, 0, 0}, WarpID: 0}},
	}
	if graphMode {
		tr.GraphLaunches = map[string][]iket.Launch{"graph_exec_1:0": {launch}}
	} else {
		tr.Launches = []iket.Launch{launch}
	}
	return tr
}

func numAttr(t *testing.T, attrs map[string]any, key string) float64 {
	t.Helper()
	v, ok := attrs[key]
	if !ok {
		t.Fatalf("missing attribute %q in %+v", key, attrs)
	}
	switch n := v.(type) {
	case float64:
		return n
	case float32:
		return float64(n)
	case int:
		return float64(n)
	case int64:
		return float64(n)
	case json.Number:
		f, err := n.Float64()
		if err != nil {
			t.Fatalf("attribute %q json.Number(%q): %v", key, n, err)
		}
		return f
	default:
		t.Fatalf("attribute %q has unexpected type %T (%v)", key, v, v)
		return 0
	}
}

func intAttr(t *testing.T, attrs map[string]any, key string) int {
	t.Helper()
	v, ok := attrs[key]
	if !ok {
		t.Fatalf("missing attribute %q in %+v", key, attrs)
	}
	switch n := v.(type) {
	case int:
		return n
	case int64:
		return int(n)
	case json.Number:
		i, err := n.Int64()
		if err != nil {
			t.Fatalf("attribute %q json.Number(%q): %v", key, n, err)
		}
		return int(i)
	default:
		t.Fatalf("attribute %q has unexpected type %T (%v)", key, v, v)
		return 0
	}
}

func TestReplayJitterSpansRoundTrip(t *testing.T) {
	dursA := []uint64{100, 98, 101, 100, 99, 102, 100, 100}
	dursB := []uint64{120, 170, 110, 180, 140, 150, 130, 160}
	sched := cudagraph.ABBASchedule(4)
	steps := make([]cudagraph.ABBAStep, len(sched))
	var ia, ib int
	for i, arm := range sched {
		if arm == "A" {
			steps[i] = cudagraph.ABBAStep{
				Trial: i,
				Arm:   "A",
				Trace: buildTestJitterTrace(t, true, map[string][]uint64{
					"qkv_gemm": {dursA[ia]},
					"rope":     {50},
				}),
			}
			ia++
		} else {
			steps[i] = cudagraph.ABBAStep{
				Trial: i,
				Arm:   "B",
				Trace: buildTestJitterTrace(t, false, map[string][]uint64{
					"qkv_gemm": {dursB[ib]},
					"rope":     {50},
				}),
			}
			ib++
		}
	}

	rep, err := cudagraph.CompareReplayJitterABBA(steps)
	if err != nil {
		t.Fatalf("CompareReplayJitterABBA: %v", err)
	}

	traceID := cudaotlp.DeterministicTraceID("lane38-abba-jitter")
	parentID := cudaotlp.DeterministicSpanID("lane38-abba-jitter", "session")

	spans, err := cudaotlp.BuildReplayJitterSpans(traceID, parentID, rep, &cudaotlp.ReplayJitterOptions{
		LabelA:      "graph",
		LabelB:      "eager",
		StartNs:     1_000_000,
		EndNs:       1_002_000,
		Engine:      "llama-infer",
		Concurrency: 1,
	})
	if err != nil {
		t.Fatalf("BuildReplayJitterSpans: %v", err)
	}
	if len(spans) != 3 {
		t.Fatalf("len(spans) = %d, want 3 (1 root + 2 regions)", len(spans))
	}

	var buf bytes.Buffer
	if err := cudaotlp.WriteSpansJSONL(&buf, spans); err != nil {
		t.Fatalf("WriteSpansJSONL: %v", err)
	}
	roundTrip, err := cudaotlp.ReadSpansJSONL(&buf)
	if err != nil {
		t.Fatalf("ReadSpansJSONL: %v", err)
	}
	if len(roundTrip) != 3 {
		t.Fatalf("len(roundTrip) = %d, want 3", len(roundTrip))
	}

	// Verify wire protobuf encoding also succeeds.
	wireBytes, err := cudaotlp.MarshalTraces(roundTrip, nil)
	if err != nil {
		t.Fatalf("MarshalTraces: %v", err)
	}
	if len(wireBytes) == 0 {
		t.Fatal("MarshalTraces produced empty protobuf payload")
	}

	root := roundTrip[0]
	if root.TraceID != traceID || root.ParentID != parentID {
		t.Fatalf("root trace/parent = (%q, %q), want (%q, %q)", root.TraceID, root.ParentID, traceID, parentID)
	}
	if got := root.Attrs["span_kind"]; got != cudaotlp.SpanKindABBAJitterComparison {
		t.Fatalf("root span_kind = %v, want %q", got, cudaotlp.SpanKindABBAJitterComparison)
	}
	if got := intAttr(t, root.Attrs, "trials"); got != 8 {
		t.Fatalf("root trials = %d, want 8", got)
	}
	if root.Attrs["label_a"] != "graph" || root.Attrs["label_b"] != "eager" {
		t.Fatalf("root labels = (%v, %v), want (graph, eager)", root.Attrs["label_a"], root.Attrs["label_b"])
	}
	if got := numAttr(t, root.Attrs, "total_median_a_ns"); math.Abs(got-150.0) > 1e-9 {
		t.Fatalf("root total_median_a_ns = %v, want 150", got)
	}
	if got := numAttr(t, root.Attrs, "total_median_b_ns"); math.Abs(got-195.0) > 1e-9 {
		t.Fatalf("root total_median_b_ns = %v, want 195", got)
	}
	if got := numAttr(t, root.Attrs, "total_delta_ns"); math.Abs(got-(-45.0)) > 1e-9 {
		t.Fatalf("root total_delta_ns = %v, want -45", got)
	}
	wantP := 2.0 / 256.0
	if got := numAttr(t, root.Attrs, "sign_test_p_value"); math.Abs(got-wantP) > 1e-12 {
		t.Fatalf("root sign_test_p_value = %v, want %v", got, wantP)
	}

	qkv := roundTrip[1]
	if qkv.ParentID != root.SpanID {
		t.Fatalf("qkv ParentID = %q, want root.SpanID %q", qkv.ParentID, root.SpanID)
	}
	if got := qkv.Attrs["span_kind"]; got != cudaotlp.SpanKindABBARegionJitter {
		t.Fatalf("qkv span_kind = %v, want %q", got, cudaotlp.SpanKindABBARegionJitter)
	}
	if got := intAttr(t, qkv.Attrs, "region_id"); got != 0 {
		t.Fatalf("qkv region_id = %d, want 0", got)
	}
	if got := qkv.Attrs["region_name"]; got != "qkv_gemm" {
		t.Fatalf("qkv region_name = %v, want qkv_gemm", got)
	}
	if got := numAttr(t, qkv.Attrs, "median_a_ns"); math.Abs(got-100.0) > 1e-9 {
		t.Fatalf("qkv median_a_ns = %v, want 100", got)
	}
	if got := numAttr(t, qkv.Attrs, "iqr_a_ns"); math.Abs(got-0.5) > 1e-9 {
		t.Fatalf("qkv iqr_a_ns = %v, want 0.5", got)
	}
	if got := numAttr(t, qkv.Attrs, "median_b_ns"); math.Abs(got-145.0) > 1e-9 {
		t.Fatalf("qkv median_b_ns = %v, want 145", got)
	}
	if got := numAttr(t, qkv.Attrs, "iqr_b_ns"); math.Abs(got-35.0) > 1e-9 {
		t.Fatalf("qkv iqr_b_ns = %v, want 35", got)
	}
	if got := numAttr(t, qkv.Attrs, "median_delta_ns"); math.Abs(got-(-45.0)) > 1e-9 {
		t.Fatalf("qkv median_delta_ns = %v, want -45", got)
	}
	if got := numAttr(t, qkv.Attrs, "iqr_ratio"); math.Abs(got-(0.5/35.0)) > 1e-9 {
		t.Fatalf("qkv iqr_ratio = %v, want %v", got, 0.5/35.0)
	}
	if got := intAttr(t, qkv.Attrs, "sign_wins_a"); got != 8 {
		t.Fatalf("qkv sign_wins_a = %d, want 8", got)
	}
	if got := intAttr(t, qkv.Attrs, "sign_wins_b"); got != 0 {
		t.Fatalf("qkv sign_wins_b = %d, want 0", got)
	}
	if got := numAttr(t, qkv.Attrs, "sign_test_p_value"); math.Abs(got-wantP) > 1e-12 {
		t.Fatalf("qkv sign_test_p_value = %v, want %v", got, wantP)
	}
	if got := qkv.Attrs["statistically_significant"]; got != true {
		t.Fatalf("qkv statistically_significant = %v, want true", got)
	}

	rope := roundTrip[2]
	if got := intAttr(t, rope.Attrs, "region_id"); got != 1 {
		t.Fatalf("rope region_id = %d, want 1", got)
	}
	if got := rope.Attrs["region_name"]; got != "rope" {
		t.Fatalf("rope region_name = %v, want rope", got)
	}
	if got := numAttr(t, rope.Attrs, "sign_test_p_value"); math.Abs(got-1.0) > 1e-12 {
		t.Fatalf("rope sign_test_p_value = %v, want 1.0", got)
	}
	if got := rope.Attrs["statistically_significant"]; got != false {
		t.Fatalf("rope statistically_significant = %v, want false", got)
	}
}

func TestOverheadReportSpansRoundTrip(t *testing.T) {
	abba := make([]iket.ABBASpanBlock, 8)
	control := make([]iket.ABBASpanBlock, 8)
	for i := range 8 {
		abba[i] = iket.ABBASpanBlock{
			Untraced1: 10_000,
			Traced1:   10_180,
			Traced2:   10_220,
			Untraced2: 10_000,
		}
		control[i] = iket.ABBASpanBlock{
			Untraced1: 10_000,
			Traced1:   10_010,
			Traced2:   9_990,
			Untraced2: 10_000,
		}
	}

	rep, err := iket.MeasureIKETInstrumentationOverhead(abba, control)
	if err != nil {
		t.Fatalf("MeasureIKETInstrumentationOverhead: %v", err)
	}

	traceID := cudaotlp.DeterministicTraceID("lane38-iket-overhead")
	parentID := cudaotlp.DeterministicSpanID("lane38-iket-overhead", "session")

	spans, err := cudaotlp.BuildOverheadReportSpans(traceID, parentID, rep, &cudaotlp.OverheadOptions{
		LabelA:  "CUDAPROFILE_DISABLE",
		LabelB:  "IKET_COARSE",
		StartNs: 5_000,
		EndNs:   15_200,
		Engine:  "llama-infer",
	})
	if err != nil {
		t.Fatalf("BuildOverheadReportSpans: %v", err)
	}
	if len(spans) != 1 {
		t.Fatalf("len(spans) = %d, want 1", len(spans))
	}

	var buf bytes.Buffer
	if err := cudaotlp.WriteSpansJSONL(&buf, spans); err != nil {
		t.Fatalf("WriteSpansJSONL: %v", err)
	}
	roundTrip, err := cudaotlp.ReadSpansJSONL(&buf)
	if err != nil {
		t.Fatalf("ReadSpansJSONL: %v", err)
	}
	if len(roundTrip) != 1 {
		t.Fatalf("len(roundTrip) = %d, want 1", len(roundTrip))
	}

	sp := roundTrip[0]
	if got := sp.Attrs["span_kind"]; got != cudaotlp.SpanKindIKETOverheadABBA {
		t.Fatalf("span_kind = %v, want %q", got, cudaotlp.SpanKindIKETOverheadABBA)
	}
	if got := intAttr(t, sp.Attrs, "trials"); got != 8 {
		t.Fatalf("trials = %d, want 8", got)
	}
	if sp.Attrs["label_a"] != "CUDAPROFILE_DISABLE" || sp.Attrs["label_b"] != "IKET_COARSE" {
		t.Fatalf("labels = (%v, %v), want (CUDAPROFILE_DISABLE, IKET_COARSE)", sp.Attrs["label_a"], sp.Attrs["label_b"])
	}
	if got := numAttr(t, sp.Attrs, "median_untraced_ns"); math.Abs(got-10_000.0) > 1e-9 {
		t.Fatalf("median_untraced_ns = %v, want 10000", got)
	}
	if got := numAttr(t, sp.Attrs, "median_traced_ns"); math.Abs(got-10_200.0) > 1e-9 {
		t.Fatalf("median_traced_ns = %v, want 10200", got)
	}
	if got := numAttr(t, sp.Attrs, "median_delta_ns"); math.Abs(got-200.0) > 1e-9 {
		t.Fatalf("median_delta_ns = %v, want 200", got)
	}
	if got := numAttr(t, sp.Attrs, "overhead_pct"); math.Abs(got-2.0) > 1e-9 {
		t.Fatalf("overhead_pct = %v, want 2.0", got)
	}
	if got := intAttr(t, sp.Attrs, "traced_slower"); got != 8 {
		t.Fatalf("traced_slower = %d, want 8", got)
	}
	if got := intAttr(t, sp.Attrs, "traced_faster"); got != 0 {
		t.Fatalf("traced_faster = %d, want 0", got)
	}
	if got := numAttr(t, sp.Attrs, "sign_test_p_value"); math.Abs(got-(2.0/256.0)) > 1e-12 {
		t.Fatalf("sign_test_p_value = %v, want %v", got, 2.0/256.0)
	}
	if got := sp.Attrs["statistically_significant"]; got != true {
		t.Fatalf("statistically_significant = %v, want true", got)
	}
	if got := intAttr(t, sp.Attrs, "control_pairs"); got != 8 {
		t.Fatalf("control_pairs = %d, want 8", got)
	}
	if got := numAttr(t, sp.Attrs, "noise_floor_delta_ns"); math.Abs(got) > 1e-9 {
		t.Fatalf("noise_floor_delta_ns = %v, want 0", got)
	}
}

func TestReplayJitterSpansCoerceStructAndJSON(t *testing.T) {
	traceID := cudaotlp.DeterministicTraceID("lane38-coerce")
	parentID := cudaotlp.DeterministicSpanID("lane38-coerce", "root")

	localRep := cudaotlp.ReplayJitterReport{
		Pairs: 6,
		Regions: []cudaotlp.RegionJitterStats{
			{
				Region:               "decode_attention",
				RegionID:             4,
				CountA:               6,
				CountB:               6,
				MedianANs:            1200,
				IQRANs:               40,
				MedianBNs:            1500,
				IQRBNs:               160,
				SignWinsA:            6,
				SignWinsB:            0,
				DriftSlopeNsPerTrial: 0.25,
			},
		},
	}
	rawJSON, err := json.Marshal(localRep)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}

	var appended []cudaotlp.Span
	appended, err = cudaotlp.AppendReplayJitterSpans(appended, traceID, parentID, rawJSON, nil)
	if err != nil {
		t.Fatalf("AppendReplayJitterSpans(JSON): %v", err)
	}
	if len(appended) != 2 {
		t.Fatalf("len(appended) = %d, want 2", len(appended))
	}
	child := appended[1]
	if got := numAttr(t, child.Attrs, "median_delta_ns"); math.Abs(got-(-300.0)) > 1e-9 {
		t.Fatalf("derived median_delta_ns = %v, want -300", got)
	}
	if got := numAttr(t, child.Attrs, "iqr_ratio"); math.Abs(got-0.25) > 1e-9 {
		t.Fatalf("derived iqr_ratio = %v, want 0.25", got)
	}
	if got := numAttr(t, child.Attrs, "sign_test_p_value"); math.Abs(got-0.03125) > 1e-12 {
		t.Fatalf("derived sign_test_p_value = %v, want 0.03125", got)
	}
	if got := child.Attrs["statistically_significant"]; got != true {
		t.Fatalf("derived statistically_significant = %v, want true", got)
	}
	if got := numAttr(t, child.Attrs, "drift_slope_ns_per_trial"); math.Abs(got-0.25) > 1e-9 {
		t.Fatalf("drift_slope_ns_per_trial = %v, want 0.25", got)
	}
}

func TestJitterAndOverheadControls(t *testing.T) {
	traceID := cudaotlp.DeterministicTraceID("lane38-controls")
	parentID := cudaotlp.DeterministicSpanID("lane38-controls", "root")

	validJitter := &cudaotlp.ReplayJitterReport{
		Pairs: 4,
		Regions: []cudaotlp.RegionJitterStats{
			{Region: "rmsnorm", MedianANs: 100, IQRANs: 5, MedianBNs: 110, IQRBNs: 10, SignWinsA: 4},
		},
	}

	// Control 1: inverted option timestamps fail closed with ErrInvertedStageSpan.
	if _, err := cudaotlp.ReplayJitterSpans(traceID, parentID, validJitter, &cudaotlp.ReplayJitterOptions{
		StartNs: 2000,
		EndNs:   1999,
	}); !errors.Is(err, cudaotlp.ErrInvertedStageSpan) {
		t.Fatalf("ReplayJitterSpans(EndNs < StartNs) err = %v, want ErrInvertedStageSpan", err)
	}

	// Control 2: negative duration or IQR fails closed with ErrInvertedStageSpan.
	negJitter := &cudaotlp.ReplayJitterReport{
		Pairs: 4,
		Regions: []cudaotlp.RegionJitterStats{
			{Region: "rmsnorm", MedianANs: -10, IQRANs: 5, MedianBNs: 110, IQRBNs: 10},
		},
	}
	if _, err := cudaotlp.ReplayJitterSpans(traceID, parentID, negJitter, nil); !errors.Is(err, cudaotlp.ErrInvertedStageSpan) {
		t.Fatalf("ReplayJitterSpans(negative MedianANs) err = %v, want ErrInvertedStageSpan", err)
	}

	// Control 3: empty report fails closed with ErrEmptyOTLPBatch.
	if _, err := cudaotlp.ReplayJitterSpans(traceID, parentID, &cudaotlp.ReplayJitterReport{Pairs: 4}, nil); !errors.Is(err, cudaotlp.ErrEmptyOTLPBatch) {
		t.Fatalf("ReplayJitterSpans(empty regions) err = %v, want ErrEmptyOTLPBatch", err)
	}

	// Control 4: overhead report with inverted timestamps or non-positive makespan fails closed with ErrInvertedStageSpan.
	validOverhead := &cudaotlp.OverheadReport{
		OverheadSummary: cudaotlp.OverheadSummary{
			Pairs:            4,
			MedianUntracedNs: 1000,
			MedianTracedNs:   1050,
			TracedSlower:     4,
		},
	}
	if _, err := cudaotlp.OverheadReportSpans(traceID, parentID, validOverhead, &cudaotlp.OverheadOptions{
		StartNs: 500,
		EndNs:   400,
	}); !errors.Is(err, cudaotlp.ErrInvertedStageSpan) {
		t.Fatalf("OverheadReportSpans(EndNs < StartNs) err = %v, want ErrInvertedStageSpan", err)
	}
	if _, err := cudaotlp.OverheadReportSpans(traceID, parentID, &cudaotlp.OverheadReport{
		OverheadSummary: cudaotlp.OverheadSummary{Pairs: 4, MedianUntracedNs: 0, MedianTracedNs: 1000},
	}, nil); !errors.Is(err, cudaotlp.ErrInvertedStageSpan) {
		t.Fatalf("OverheadReportSpans(zero makespan) err = %v, want ErrInvertedStageSpan", err)
	}

	// Control 5: out-of-range sign_test_p_value rejected.
	badP := &cudaotlp.ReplayJitterReport{
		Pairs: 4,
		Regions: []cudaotlp.RegionJitterStats{
			{Region: "rmsnorm", MedianANs: 100, IQRANs: 5, MedianBNs: 110, IQRBNs: 10, SignTestPValue: 1.5},
		},
	}
	if _, err := cudaotlp.ReplayJitterSpans(traceID, parentID, badP, nil); err == nil || !strings.Contains(err.Error(), "sign_test_p_value") {
		t.Fatalf("ReplayJitterSpans(p=1.5) err = %v, want sign_test_p_value range error", err)
	}
}

func ExampleReplayJitterSpans() {
	traceID := cudaotlp.DeterministicTraceID("example-abba-jitter")
	parentID := cudaotlp.DeterministicSpanID("example-abba-jitter", "root")

	spans, err := cudaotlp.ReplayJitterSpans(traceID, parentID, &cudaotlp.ReplayJitterReport{
		Pairs: 8,
		Regions: []cudaotlp.RegionJitterStats{
			{
				Region:         "qkv_gemm",
				RegionID:       0,
				CountA:         8,
				CountB:         8,
				MedianANs:      100,
				IQRANs:         0.5,
				MedianBNs:      145,
				IQRBNs:         35,
				MedianDeltaNs:  -45,
				IQRRatio:       0.5 / 35.0,
				SignWinsA:      8,
				SignWinsB:      0,
				SignTestPValue: 2.0 / 256.0,
			},
		},
	}, &cudaotlp.ReplayJitterOptions{
		LabelA: "graph",
		LabelB: "eager",
	})
	fmt.Printf("spans=%d root_kind=%v child_kind=%v sig=%v err=%v\n",
		len(spans),
		spans[0].Attrs["span_kind"],
		spans[1].Attrs["span_kind"],
		spans[1].Attrs["statistically_significant"],
		err)
	// Output:
	// spans=2 root_kind=abba_jitter_comparison child_kind=abba_region_jitter sig=true err=<nil>
}

func ExampleOverheadReportSpans() {
	traceID := cudaotlp.DeterministicTraceID("example-iket-overhead")
	parentID := cudaotlp.DeterministicSpanID("example-iket-overhead", "root")

	spans, err := cudaotlp.OverheadReportSpans(traceID, parentID, &cudaotlp.OverheadReport{
		OverheadSummary: cudaotlp.OverheadSummary{
			Pairs:            8,
			MedianUntracedNs: 10000,
			MedianTracedNs:   10150,
			MedianDeltaNs:    150,
			OverheadPct:      1.5,
			TracedSlower:     8,
			TracedFaster:     0,
			SignPValue:       2.0 / 256.0,
		},
		ControlPairs:      8,
		NoiseFloorDeltaNs: 5,
		NoiseFloorPct:     0.05,
		ControlSignPValue: 1.0,
	}, nil)
	fmt.Printf("spans=%d kind=%v pct=%v sig=%v err=%v\n",
		len(spans),
		spans[0].Attrs["span_kind"],
		spans[0].Attrs["overhead_pct"],
		spans[0].Attrs["statistically_significant"],
		err)
	// Output:
	// spans=1 kind=iket_overhead_abba pct=1.5 sig=true err=<nil>
}

// TestOverheadReportSpansDerivesTwoSidedSignP checks that a report with no
// sign p-value gets the two-sided one from its slower and faster counts:
// 7 of 8 is p = 18/256, not significant, where a one-sided test would give
// 9/256.
func TestOverheadReportSpansDerivesTwoSidedSignP(t *testing.T) {
	traceID := cudaotlp.DeterministicTraceID("derived-sign-p")
	parentID := cudaotlp.DeterministicSpanID("derived-sign-p", "root")
	spans, err := cudaotlp.OverheadReportSpans(traceID, parentID, &cudaotlp.OverheadReport{
		OverheadSummary: cudaotlp.OverheadSummary{
			Pairs:            8,
			MedianUntracedNs: 10000,
			MedianTracedNs:   10100,
			TracedSlower:     7,
			TracedFaster:     1,
		},
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got, ok := spans[0].Attrs["sign_p_value"].(float64); !ok || math.Abs(got-18.0/256) > 1e-12 {
		t.Errorf("sign_p_value = %v, want %v", spans[0].Attrs["sign_p_value"], 18.0/256)
	}
	if got := spans[0].Attrs["statistically_significant"]; got != false {
		t.Errorf("statistically_significant = %v, want false", got)
	}
}

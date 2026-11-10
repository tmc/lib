package iket_test

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func ExampleTraceToOTLPSpans() {
	tr := &iket.Trace{
		TimerResolutionNs: 32,
		StringTable:       []string{"decode_attention"},
		LocationTable:     []iket.Location{{SMID: 3, CTAID: [3]int{0, 0, 0}, WarpID: 0}},
		Launches: []iket.Launch{
			{
				KernelName: "ServeAttention",
				GridDimX:   1,
				GridDimY:   1,
				GridDimZ:   1,
				BlockDimX:  128,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges: []iket.Range{
					{RangeID: 0, RangeNameIdx: 0, StartTs: 1_000, EndTs: 2_600, WarpLocIdxs: []int{0}},
				},
			},
		},
	}
	cal := &iket.ClockCalibration{
		HostBaseNs:   1_700_000_000_000_000,
		DeviceBaseNs: 1_000,
		Scale:        1.0,
	}
	traceID := cudaotlp.DeterministicTraceID("example-iket-otlp")
	parentID := cudaotlp.DeterministicSpanID("example-iket-otlp", "kernel")
	spans, summaries, err := iket.TraceToOTLPSpans(traceID, parentID, tr, cal, nil)
	if err != nil {
		panic(err)
	}
	fmt.Printf("stage=%s dur_ns=%d p50_ns=%d unresolved=%v\n",
		spans[0].Name, spans[0].End-spans[0].Start, summaries[0].P50DurNs, spans[0].Attrs["unresolved"])
	// Output:
	// stage=decode_attention dur_ns=1600 p50_ns=1600 unresolved=false
}

func TestStageSpansAndTraceToOTLPSpans(t *testing.T) {
	names, err := iket.NewNames("decode_attention", "rmsnorm", "rope_kv_store", "short_probe")
	if err != nil {
		t.Fatalf("NewNames: %v", err)
	}
	attnID, ok := names.ID("decode_attention")
	if !ok {
		t.Fatal("missing decode_attention ID")
	}
	normID, ok := names.ID("rmsnorm")
	if !ok {
		t.Fatal("missing rmsnorm ID")
	}
	ropeID, ok := names.ID("rope_kv_store")
	if !ok {
		t.Fatal("missing rope_kv_store ID")
	}
	shortID, ok := names.ID("short_probe")
	if !ok {
		t.Fatal("missing short_probe ID")
	}

	cfg := iket.Config{
		Grid:             [3]int{2, 1, 1},
		Block:            [3]int{64, 1, 1}, // 2 warps per block = 4 segments
		MaxEventsPerWarp: 8,
	}
	buf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}

	writeSegAndRange := func(segIdx int, smID, ctaX, warpID uint32, eventID uint16, startTs, endTs uint64) {
		le := binary.LittleEndian
		segOff := 64 + segIdx*72
		seg := buf[segOff : segOff+72]
		le.PutUint32(seg[0:], 2)          // used = 2 (push + pop)
		le.PutUint32(seg[8:], smID+1)     // sm_id + 1
		le.PutUint32(seg[20:], ctaX)      // cta_x
		le.PutUint32(seg[44:], warpID)    // warp_id
		le.PutUint64(seg[48:], 42)        // grid_id
		le.PutUint64(seg[56:], startTs)   // warp_start_ts
		le.PutUint64(seg[64:], endTs+100) // warp_end_ts

		eventsBase := 64 + 4*72
		writeEv := func(slot int, ts uint64, id uint16, pos uint8) {
			evOff := eventsBase + (segIdx*8+slot)*24
			ev := buf[evOff : evOff+24]
			le.PutUint64(ev[0:], ts)
			le.PutUint16(ev[8:], id)
			ev[10] = pos
			ev[11] = 0
			le.PutUint32(ev[12:], 0x4c414500|uint32(iket.RangePushPop))
			le.PutUint64(ev[16:], 0)
		}
		writeEv(0, startTs, eventID, uint8(iket.EventPosStart))
		writeEv(1, endTs, iket.EventPop, uint8(iket.EventPosEnd))
	}

	// Segment 0: decode_attention [10_000, 12_000] = 2,000 ns on SM 3, block 0, warp 0
	writeSegAndRange(0, 3, 0, 0, attnID, 10_000, 12_000)
	// Segment 1: decode_attention [10_000, 12_400] = 2,400 ns on SM 3, block 0, warp 1
	writeSegAndRange(1, 3, 0, 1, attnID, 10_000, 12_400)
	// Segment 2: rmsnorm [12_500, 12_628] = 128 ns (exact 4 * 32 ns threshold -> resolved) on SM 7, block 1, warp 0
	writeSegAndRange(2, 7, 1, 0, normID, 12_500, 12_628)
	// Segment 3: short_probe [12_700, 12_796] = 96 ns (3 * 32 ns < 4 * 32 ns -> unresolved) on SM 7, block 1, warp 1
	writeSegAndRange(3, 7, 1, 1, shortID, 12_700, 12_796)

	tr, err := iket.Decode(buf, iket.LaunchInfo{
		KernelName: "ServeAttention",
		Grid:       cfg.Grid,
		Block:      cfg.Block,
		Names:      names.Map(),
	})
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	tr.TimerResolutionNs = 32

	// Also append a graph launch with rope_kv_store [13_000, 13_640] = 640 ns
	tr.StringTable = append(tr.StringTable, "rope_kv_store")
	ropeNameIdx := len(tr.StringTable) - 1
	_ = ropeID
	tr.GraphLaunches = map[string][]iket.Launch{
		"graph_exec_0:0": {
			{
				KernelName: "ServeRoPEStore",
				GridDimX:   1,
				GridDimY:   1,
				GridDimZ:   1,
				BlockDimX:  256,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges: []iket.Range{
					{
						RangeID:      0,
						RangeNameIdx: ropeNameIdx,
						RangeScope:   iket.ScopeIntraWarp,
						RangeType:    iket.RangePushPop,
						StartTs:      13_000,
						EndTs:        13_640,
						WarpLocIdxs:  []int{0},
					},
				},
			},
		},
	}

	cal := &iket.ClockCalibration{
		Rank:         0,
		HostBaseNs:   1_700_000_000_000_000,
		DeviceBaseNs: 10_000,
		Scale:        1.0,
	}

	stageSpans, err := iket.StageSpans(tr, cal, 32)
	if err != nil {
		t.Fatalf("StageSpans: %v", err)
	}
	if len(stageSpans) != 5 {
		t.Fatalf("len(stageSpans) = %d, want 5", len(stageSpans))
	}

	// Verify StageSpan 0 (decode_attention, SM 3, block 0, warp 0, calibrated start/end)
	s0 := stageSpans[0]
	if s0.StageName != "decode_attention" || s0.SMID != 3 || s0.BlockID != 0 || s0.WarpID != 0 {
		t.Errorf("stageSpans[0] = %+v, want decode_attention SM=3 Block=0 Warp=0", s0)
	}
	if s0.StartNs != 1_700_000_000_000_000 || s0.EndNs != 1_700_000_000_002_000 || s0.DurationNs != 2_000 {
		t.Errorf("stageSpans[0] timing = (%d, %d, %d), want (1700000000000000, 1700000000002000, 2000)",
			s0.StartNs, s0.EndNs, s0.DurationNs)
	}
	if s0.TickResolutionNs != 32 || s0.Unresolved {
		t.Errorf("stageSpans[0] tickRes=%d unresolved=%v, want 32, false", s0.TickResolutionNs, s0.Unresolved)
	}

	// Verify StageSpan 2 (128 ns = 4 * 32 ns -> resolved) and StageSpan 3 (96 ns = 3 * 32 ns -> unresolved)
	if stageSpans[2].DurationNs != 128 || stageSpans[2].Unresolved {
		t.Errorf("stageSpans[2] (128 ns = 4 ticks) unresolved = %v, want false", stageSpans[2].Unresolved)
	}
	if stageSpans[3].DurationNs != 96 || !stageSpans[3].Unresolved {
		t.Errorf("stageSpans[3] (96 ns = 3 ticks) unresolved = %v, want true", stageSpans[3].Unresolved)
	}

	// Verify OTLP span synthesis via TraceToOTLPSpans -> nvidia/x/cudaotlp
	traceID := cudaotlp.DeterministicTraceID("test-iket-otlp")
	parentSpanID := cudaotlp.DeterministicSpanID("test-iket-otlp", "kernel", "0")
	otlpSpans, summaries, err := iket.TraceToOTLPSpans(traceID, parentSpanID, tr, cal, &iket.OTLPOptions{
		Engine:      "ours",
		Concurrency: 1,
		CaptureID:   "cap_llama_serve",
	})
	if err != nil {
		t.Fatalf("TraceToOTLPSpans: %v", err)
	}
	if len(otlpSpans) != 5 {
		t.Fatalf("len(otlpSpans) = %d, want 5", len(otlpSpans))
	}
	if len(summaries) != 4 {
		t.Fatalf("len(summaries) = %d, want 4", len(summaries))
	}

	for i, sp := range otlpSpans {
		if sp.TraceID != traceID {
			t.Errorf("otlpSpans[%d].TraceID = %q, want %q", i, sp.TraceID, traceID)
		}
		if sp.ParentID != parentSpanID {
			t.Errorf("otlpSpans[%d].ParentID = %q, want %q", i, sp.ParentID, parentSpanID)
		}
		if sp.Attrs["span_kind"] != cudaotlp.SpanKindIKETStage {
			t.Errorf("otlpSpans[%d].Attrs[span_kind] = %v, want %q", i, sp.Attrs["span_kind"], cudaotlp.SpanKindIKETStage)
		}
		for _, reqKey := range []string{
			"stage_name", "sm_id", "warp_id", "block_id",
			"duration_ns", "tick_resolution_ns", "unresolved",
			"stage_p50_ns", "stage_p99_ns", "critical_path_share",
		} {
			if _, ok := sp.Attrs[reqKey]; !ok {
				t.Errorf("otlpSpans[%d] (%q) missing attribute %q", i, sp.Name, reqKey)
			}
		}
	}

	// Verify stage summary values for decode_attention (2000 ns and 2400 ns)
	var foundAttn bool
	var shareSum float64
	for _, sum := range summaries {
		shareSum += sum.CriticalPathShare
		if sum.StageName == "decode_attention" {
			foundAttn = true
			if sum.Ranges != 2 || sum.P50DurNs != 2000 || sum.P99DurNs != 2000 || sum.MaxDurNs != 2400 || sum.WarpSkewNs != 400 {
				t.Errorf("decode_attention summary = %+v", sum)
			}
		}
	}
	if !foundAttn {
		t.Error("decode_attention missing from OTLPStageSummary slice")
	}
	if math.Abs(shareSum-1.0) > 1e-6 {
		t.Errorf("sum of CriticalPathShare = %v, want 1.0", shareSum)
	}

	// Verify single-encoder protobuf/JSON serialization through cudaotlp
	pbBytes, err := cudaotlp.MarshalTraces(otlpSpans, nil)
	if err != nil || len(pbBytes) == 0 {
		t.Fatalf("cudaotlp.MarshalTraces: len=%d, err=%v", len(pbBytes), err)
	}
	var jsonlBuf bytes.Buffer
	if err := cudaotlp.WriteSpansJSONL(&jsonlBuf, otlpSpans); err != nil {
		t.Fatalf("cudaotlp.WriteSpansJSONL: %v", err)
	}
	readBack, err := cudaotlp.ReadSpansJSONL(&jsonlBuf)
	if err != nil || len(readBack) != len(otlpSpans) {
		t.Fatalf("cudaotlp.ReadSpansJSONL: len=%d (want %d), err=%v", len(readBack), len(otlpSpans), err)
	}
}

func TestAppendOTLPSpansUnderKernelParent(t *testing.T) {
	traceID := cudaotlp.DeterministicTraceID("trace-parent-child")
	stepID := cudaotlp.DeterministicSpanID("trace-parent-child", "step", "0")
	kernelID := cudaotlp.DeterministicSpanID("trace-parent-child", "kernel", "0")

	baseSpans := []iket.OTLPSpan{
		{
			TraceID:  traceID,
			SpanID:   stepID,
			ParentID: "",
			Name:     "decode_step",
			Start:    1_700_000_000_000_000,
			End:      1_700_000_000_010_000,
			Attrs: map[string]any{
				"span_kind":   cudaotlp.SpanKindStep,
				"engine":      "ours",
				"concurrency": 4,
				"capture_id":  "cap_parent_inherit",
			},
		},
		{
			TraceID:  traceID,
			SpanID:   kernelID,
			ParentID: stepID,
			Name:     "ServeAttention",
			Start:    1_700_000_000_001_000,
			End:      1_700_000_000_005_000,
			Attrs: map[string]any{
				"span_kind":   cudaotlp.SpanKindKernel,
				"kernel_name": "ServeAttention",
				"engine":      "ours",
				"concurrency": 4,
				"capture_id":  "cap_parent_inherit",
			},
		},
	}

	tr := &iket.Trace{
		TimerResolutionNs: 32,
		StringTable:       []string{"decode_attention"},
		LocationTable:     []iket.Location{{SMID: 2, CTAID: [3]int{0, 0, 0}, WarpID: 1}},
		Launches: []iket.Launch{
			{
				KernelName: "ServeAttention",
				GridDimX:   8,
				GridDimY:   1,
				GridDimZ:   1,
				BlockDimX:  128,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges: []iket.Range{
					{RangeID: 0, RangeNameIdx: 0, StartTs: 1_000, EndTs: 3_500, WarpLocIdxs: []int{0}},
				},
			},
		},
	}
	cal := &iket.ClockCalibration{
		HostBaseNs:   1_700_000_000_001_000,
		DeviceBaseNs: 1_000,
		Scale:        1.0,
	}

	allSpans, summaries, err := iket.AppendOTLPSpans(baseSpans, kernelID, tr, cal, nil)
	if err != nil {
		t.Fatalf("AppendOTLPSpans: %v", err)
	}
	if len(allSpans) != 3 {
		t.Fatalf("len(allSpans) = %d, want 3", len(allSpans))
	}
	if len(summaries) != 1 || summaries[0].P50DurNs != 2_500 {
		t.Fatalf("summaries = %+v, want 1 summary with P50=2500", summaries)
	}
	child := allSpans[2]
	if child.ParentID != kernelID || child.TraceID != traceID {
		t.Errorf("child parent/trace = (%q, %q), want (%q, %q)", child.ParentID, child.TraceID, kernelID, traceID)
	}
	if child.Attrs["engine"] != "ours" || child.Attrs["concurrency"] != 4 || child.Attrs["capture_id"] != "cap_parent_inherit" {
		t.Errorf("child inherited attrs = %+v", child.Attrs)
	}

	sumOnly, err := iket.SummarizeOTLPStages(tr, nil)
	if err != nil || len(sumOnly) != 1 || sumOnly[0].P50DurNs != 2_500 {
		t.Fatalf("SummarizeOTLPStages = %+v, err=%v", sumOnly, err)
	}
}

func TestRejectsInvertedStageSpan(t *testing.T) {
	traceID := cudaotlp.DeterministicTraceID("inverted-control")
	parentID := cudaotlp.DeterministicSpanID("inverted-control", "kernel")

	inverted := &iket.Trace{
		TimerResolutionNs: 32,
		StringTable:       []string{"decode_attention"},
		LocationTable:     []iket.Location{{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0}},
		Launches: []iket.Launch{
			{
				KernelName: "ServeAttention",
				GridDimX:   1,
				GridDimY:   1,
				GridDimZ:   1,
				BlockDimX:  128,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges: []iket.Range{
					{
						RangeID:      0,
						RangeNameIdx: 0,
						StartTs:      50_000,
						EndTs:        49_900, // end < start!
						WarpLocIdxs:  []int{0},
					},
				},
			},
		},
	}

	if _, err := iket.StageSpans(inverted, nil, 32); !errors.Is(err, iket.ErrInvertedStageSpan) || !errors.Is(err, cudaotlp.ErrInvertedStageSpan) {
		t.Fatalf("StageSpans(inverted) err = %v, want ErrInvertedStageSpan", err)
	}
	if _, _, err := iket.TraceToOTLPSpans(traceID, parentID, inverted, nil, nil); !errors.Is(err, iket.ErrInvertedStageSpan) {
		t.Fatalf("TraceToOTLPSpans(inverted) err = %v, want ErrInvertedStageSpan", err)
	}
	if _, err := iket.SummarizeOTLPStages(inverted, nil); !errors.Is(err, iket.ErrInvertedStageSpan) {
		t.Fatalf("SummarizeOTLPStages(inverted) err = %v, want ErrInvertedStageSpan", err)
	}

	// Also verify out-of-bounds table indices are rejected cleanly.
	badIdx := &iket.Trace{
		StringTable:   []string{"only_one"},
		LocationTable: []iket.Location{{SMID: 0}},
		Launches: []iket.Launch{
			{
				KernelName: "ServeAttention",
				Ranges: []iket.Range{
					{RangeID: 0, RangeNameIdx: 5, StartTs: 100, EndTs: 200, WarpLocIdxs: []int{0}},
				},
			},
		},
	}
	if _, err := iket.StageSpans(badIdx, nil, 32); err == nil {
		t.Fatal("StageSpans(out-of-bounds rangeNameIdx) succeeded, want error")
	}
	if _, _, err := iket.TraceToOTLPSpans(traceID, parentID, badIdx, nil, nil); err == nil {
		t.Fatal("TraceToOTLPSpans(out-of-bounds rangeNameIdx) succeeded, want error")
	}
}

// TestTraceToOTLPSpansDAGEdges checks that block-scope DAG edges pair stages
// within one CTA, using all three CTA coordinates.
func TestTraceToOTLPSpansDAGEdges(t *testing.T) {
	dag, err := iket.NewDAG("rmsnorm")
	if err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("load", "reduce", "", ""); err != nil {
		t.Fatal(err)
	}
	tr := &iket.Trace{
		TimerResolutionNs: 1,
		StringTable:       []string{"load", "reduce"},
		LocationTable: []iket.Location{
			{CTAID: [3]int{0, 0, 0}, WarpID: 1},
			{CTAID: [3]int{0, 0, 0}, WarpID: 0},
			{CTAID: [3]int{0, 1, 0}, WarpID: 0},
		},
		Launches: []iket.Launch{{
			KernelName: "rmsnorm",
			GridDimX:   1, GridDimY: 2, GridDimZ: 1,
			BlockDimX: 64, BlockDimY: 1, BlockDimZ: 1,
			Ranges: []iket.Range{
				{RangeNameIdx: 0, StartTs: 100, EndTs: 200, WarpLocIdxs: []int{0}},
				{RangeNameIdx: 1, StartTs: 230, EndTs: 300, WarpLocIdxs: []int{1}},
				{RangeNameIdx: 0, StartTs: 50, EndTs: 60, WarpLocIdxs: []int{2}},
				{RangeNameIdx: 1, StartTs: 400, EndTs: 500, WarpLocIdxs: []int{2}},
			},
		}},
	}
	traceID := cudaotlp.DeterministicTraceID("dag-edges")
	parentID := cudaotlp.DeterministicSpanID("dag-edges", "kernel")
	spans, _, err := iket.TraceToOTLPSpans(traceID, parentID, tr, nil, &iket.OTLPOptions{Edges: dag.OTLPEdges(iket.ScopeBlock)})
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, s := range spans {
		if s.Name != "reduce" {
			continue
		}
		got = append(got, fmt.Sprintf("y=%v warp=%v producer_warp=%v latency=%v links=%d",
			s.Attrs["cta_y"], s.Attrs["warp_id"], s.Attrs["dag.producer_warp_id"], s.Attrs["dag.handoff_latency_ns"], len(s.Links)))
	}
	want := []string{
		"y=0 warp=0 producer_warp=1 latency=30 links=1",
		"y=1 warp=0 producer_warp=0 latency=340 links=1",
	}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("reduce spans:\n got %q\nwant %q", got, want)
	}
}

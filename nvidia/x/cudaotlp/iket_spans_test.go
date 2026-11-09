package cudaotlp_test

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func TestAppendIKETChildSpansMultiLaunchParenting(t *testing.T) {
	traceID := "0102030405060708090a0b0c0d0e0f10"
	kernelSpans := []cudaotlp.Span{
		{
			TraceID: traceID,
			SpanID:  "1000000000000001",
			Name:    "rmsnorm_qkv_proj",
			Start:   1_000_000,
			End:     1_010_000,
			Attrs: map[string]any{
				"span_kind":   cudaotlp.SpanKindKernel,
				"kernel_name": "rmsnorm_qkv_proj",
				"engine":      "cu",
				"concurrency": 1,
				"capture_id":  "cap_multilaunch",
			},
		},
		{
			TraceID: traceID,
			SpanID:  "1000000000000002",
			Name:    "flash_attn_decode",
			Start:   2_000_000,
			End:     2_020_000,
			Attrs: map[string]any{
				"span_kind":   cudaotlp.SpanKindKernel,
				"kernel_name": "flash_attn_decode",
				"engine":      "cu",
				"concurrency": 1,
				"capture_id":  "cap_multilaunch",
			},
		},
		{
			TraceID: traceID,
			SpanID:  "1000000000000003",
			Name:    "mlp_swiglu_down",
			Start:   3_000_000,
			End:     3_015_000,
			Attrs: map[string]any{
				"span_kind":   cudaotlp.SpanKindKernel,
				"kernel_name": "mlp_swiglu_down",
				"engine":      "cu",
				"concurrency": 1,
				"capture_id":  "cap_multilaunch",
			},
		},
	}

	iketTrace := &cudaotlp.IKETTrace{
		SchemaVersion:     "1.0.0",
		TimerResolutionNs: 32,
		RegionTable: map[int]string{
			0: "rmsnorm_stage",
			1: "attn_qk_stage",
			2: "mlp_gate_stage",
		},
		LocationTable: map[int]cudaotlp.IKETLocation{
			0: {SM: 2, Warp: 0, Block: 0},
			1: {SM: 4, Warp: 1, Block: 0},
			2: {SM: 6, Warp: 2, Block: 1},
		},
		Launches: map[string]cudaotlp.IKETLaunch{
			"0": {
				LaunchID:   0,
				KernelName: "rmsnorm_qkv_proj",
				Ranges: []cudaotlp.IKETRange{
					{LocationID: 0, StartTs: 10_000, EndTs: 12_000, DurNs: 2_000, RegionID: 0},
				},
			},
			"1": {
				LaunchID:   1,
				KernelName: "flash_attn_decode",
				Ranges: []cudaotlp.IKETRange{
					{LocationID: 1, StartTs: 50_000, EndTs: 55_000, DurNs: 5_000, RegionID: 1},
				},
			},
			"2": {
				LaunchID:   2,
				KernelName: "mlp_swiglu_down",
				Ranges: []cudaotlp.IKETRange{
					{LocationID: 2, StartTs: 90_000, EndTs: 94_000, DurNs: 4_000, RegionID: 2},
				},
			},
		},
	}

	cal := iket.ClockCalibration{
		Rank:         0,
		HostBaseNs:   kernelSpans[0].Start,
		DeviceBaseNs: 10_000,
		Scale:        1.0,
	}

	allSpans, summaries, err := cudaotlp.AppendIKETChildSpans(kernelSpans, kernelSpans[0].SpanID, iketTrace, cal, nil)
	if err != nil {
		t.Fatalf("AppendIKETChildSpans: %v", err)
	}
	if len(summaries) != 3 {
		t.Fatalf("len(summaries) = %d, want 3", len(summaries))
	}

	wantStageParent := map[string]cudaotlp.Span{
		"rmsnorm_stage":  kernelSpans[0],
		"attn_qk_stage":  kernelSpans[1],
		"mlp_gate_stage": kernelSpans[2],
	}
	seenStages := make(map[string]bool)
	for _, s := range allSpans {
		if s.Attrs["span_kind"] != cudaotlp.SpanKindIKETStage {
			continue
		}
		parentKernel, ok := wantStageParent[s.Name]
		if !ok {
			t.Fatalf("unexpected iket_stage span %q", s.Name)
		}
		seenStages[s.Name] = true
		if s.ParentID != parentKernel.SpanID {
			t.Errorf("stage %q ParentID = %q, want %q (multi-launch parenting regression)", s.Name, s.ParentID, parentKernel.SpanID)
		}
		if s.Start < parentKernel.Start || s.End > parentKernel.End {
			t.Errorf("stage %q window [%d, %d] outside parent kernel %q [%d, %d]",
				s.Name, s.Start, s.End, parentKernel.Name, parentKernel.Start, parentKernel.End)
		}
	}
	if len(seenStages) != 3 {
		t.Fatalf("seenStages = %v, want all 3 stages", seenStages)
	}
}

func TestIKETChildSpansPreservesInternalEventsAndMarkers(t *testing.T) {
	traceID := "0102030405060708090a0b0c0d0e0f10"
	parentID := "1112131415161718"

	rawTrace := &iket.Trace{
		TimerResolutionNs: 32,
		StringTable: []string{
			"producer_dma",
			"iket_mark",
		},
		LocationTable: []iket.Location{
			{SMID: 3, CTAID: [3]int{0, 0, 0}, WarpID: 1, Rank: 0},
		},
		Launches: []iket.Launch{
			{
				KernelName: "megakernel_decode",
				Ranges: []iket.Range{
					{
						RangeID:      0,
						RangeNameIdx: 0,
						StartTs:      10_000,
						EndTs:        12_000,
						WarpLocIdxs:  []int{0},
						InternalEvents: []iket.InternalEvent{
							{Timestamp: 10_400, EventID: iket.InternalFlushStart},
							{Timestamp: 10_900, EventID: iket.InternalFlushEnd},
						},
					},
				},
				Markers: []iket.Marker{
					{
						MarkerNameIdx: 1,
						Timestamp:     11_200,
						LocIdx:        0,
						PayloadType:   iket.PayloadI64,
						PayloadVal:    "42",
					},
				},
			},
		},
	}

	cal := iket.ClockCalibration{
		Rank:         0,
		HostBaseNs:   1_000_000,
		DeviceBaseNs: 10_000,
		Scale:        1.0,
	}

	checkEvents := func(t *testing.T, spans []cudaotlp.Span) {
		t.Helper()
		if len(spans) != 1 {
			t.Fatalf("len(spans) = %d, want 1", len(spans))
		}
		evs := spans[0].Events
		if len(evs) != 3 {
			t.Fatalf("len(spans[0].Events) = %d (%+v), want 3 (2 internal events + 1 marker)", len(evs), evs)
		}
		want := []struct {
			name   string
			timeNs uint64
			kind   string
		}{
			{name: "smem_flush_start", timeNs: 1_000_400, kind: "iket_internal"},
			{name: "smem_flush_end", timeNs: 1_000_900, kind: "iket_internal"},
			{name: "iket_mark", timeNs: 1_001_200, kind: "iket_mark"},
		}
		for i, w := range want {
			if evs[i].Name != w.name {
				t.Errorf("events[%d].Name = %q, want %q", i, evs[i].Name, w.name)
			}
			if evs[i].Time != w.timeNs {
				t.Errorf("events[%d].Time = %d, want %d", i, evs[i].Time, w.timeNs)
			}
			if gotKind, _ := evs[i].Attrs["event_kind"].(string); gotKind != w.kind {
				t.Errorf("events[%d].Attrs[event_kind] = %q, want %q", i, gotKind, w.kind)
			}
		}
	}

	t.Run("CoercedCUTLASSTraceStruct", func(t *testing.T) {
		spans, _, err := cudaotlp.IKETChildSpans(traceID, parentID, rawTrace, cal, nil)
		if err != nil {
			t.Fatalf("IKETChildSpans(*iket.Trace): %v", err)
		}
		checkEvents(t, spans)
	})

	t.Run("DecodedJSONTrace", func(t *testing.T) {
		data, err := json.Marshal(rawTrace)
		if err != nil {
			t.Fatalf("json.Marshal: %v", err)
		}
		spans, _, err := cudaotlp.IKETChildSpans(traceID, parentID, data, cal, nil)
		if err != nil {
			t.Fatalf("IKETChildSpans(JSON): %v", err)
		}
		checkEvents(t, spans)
	})
}

func TestIKETChildSpansPrologueCalibration(t *testing.T) {
	traceID := "0102030405060708090a0b0c0d0e0f10"
	parentID := "1112131415161718"

	t.Run("EmitsPrologueAndShiftsStageStart", func(t *testing.T) {
		tr := &cudaotlp.IKETTrace{
			SchemaVersion:     "1.0.0",
			TimerResolutionNs: 32,
			RegionTable:       map[int]string{0: "producer_dma"},
			LocationTable:     map[int]cudaotlp.IKETLocation{0: {SM: 1, Warp: 0, Block: 0}},
			Launches: map[string]cudaotlp.IKETLaunch{
				"0": {
					LaunchID:   0,
					KernelName: "megakernel_decode",
					WarpLifetimes: []cudaotlp.IKETWarpLifetime{
						{LocationID: 0, StartTs: 7_500, EndTs: 12_000},
					},
					Ranges: []cudaotlp.IKETRange{
						{LocationID: 0, StartTs: 10_000, EndTs: 11_500, DurNs: 1_500, RegionID: 0},
					},
				},
			},
		}
		cal := iket.ClockCalibration{
			Rank:         0,
			HostBaseNs:   1_000_000,
			DeviceBaseNs: 10_000,
			Scale:        1.0,
		}
		spans, _, err := cudaotlp.IKETChildSpans(traceID, parentID, tr, cal, &cudaotlp.IKETOptions{
			TickResolutionNs: 32,
		})
		if err != nil {
			t.Fatalf("IKETChildSpans: %v", err)
		}
		if len(spans) != 2 {
			t.Fatalf("len(spans) = %d, want 2 (iket_prologue + producer_dma)", len(spans))
		}
		pro := spans[0]
		if pro.Name != "iket_prologue" {
			t.Fatalf("spans[0].Name = %q, want iket_prologue", pro.Name)
		}
		if pro.Start != 1_000_000 || pro.End != 1_002_500 {
			t.Errorf("iket_prologue [%d, %d], want [1000000, 1002500]", pro.Start, pro.End)
		}
		if pro.Attrs["prologue_ns"] != int64(2_500) {
			t.Errorf("iket_prologue prologue_ns = %v, want 2500", pro.Attrs["prologue_ns"])
		}
		stage := spans[1]
		if stage.Name != "producer_dma" {
			t.Fatalf("spans[1].Name = %q, want producer_dma", stage.Name)
		}
		if stage.Start != 1_002_500 || stage.End != 1_004_000 {
			t.Errorf("producer_dma [%d, %d], want [1002500, 1004000] (shifted by 2500ns prologue)", stage.Start, stage.End)
		}
	})

	t.Run("NoFalsePrologueWhenEqualOrSubResolution", func(t *testing.T) {
		for _, tc := range []struct {
			name        string
			warpStartTs uint64
		}{
			{name: "EqualStart", warpStartTs: 10_000},
			{name: "SubResolutionJitter", warpStartTs: 9_984}, // 16ns <= 32ns TickResolutionNs
		} {
			t.Run(tc.name, func(t *testing.T) {
				tr := &cudaotlp.IKETTrace{
					SchemaVersion:     "1.0.0",
					TimerResolutionNs: 32,
					RegionTable:       map[int]string{0: "producer_dma"},
					LocationTable:     map[int]cudaotlp.IKETLocation{0: {SM: 1, Warp: 0, Block: 0}},
					Launches: map[string]cudaotlp.IKETLaunch{
						"0": {
							LaunchID:   0,
							KernelName: "megakernel_decode",
							WarpLifetimes: []cudaotlp.IKETWarpLifetime{
								{LocationID: 0, StartTs: tc.warpStartTs, EndTs: 12_000},
							},
							Ranges: []cudaotlp.IKETRange{
								{LocationID: 0, StartTs: 10_000, EndTs: 11_500, DurNs: 1_500, RegionID: 0},
							},
						},
					},
				}
				cal := iket.ClockCalibration{
					Rank:         0,
					HostBaseNs:   1_000_000,
					DeviceBaseNs: 10_000,
					Scale:        1.0,
				}
				spans, _, err := cudaotlp.IKETChildSpans(traceID, parentID, tr, cal, &cudaotlp.IKETOptions{
					TickResolutionNs: 32,
				})
				if err != nil {
					t.Fatalf("IKETChildSpans: %v", err)
				}
				if len(spans) != 1 {
					t.Fatalf("len(spans) = %d, want 1 (no spurious iket_prologue)", len(spans))
				}
				if spans[0].Name == "iket_prologue" {
					t.Fatalf("unexpected iket_prologue span emitted for %s", tc.name)
				}
			})
		}
	})

	t.Run("RejectsInvertedWarpLifetime", func(t *testing.T) {
		tr := &cudaotlp.IKETTrace{
			SchemaVersion:     "1.0.0",
			TimerResolutionNs: 32,
			RegionTable:       map[int]string{0: "producer_dma"},
			LocationTable:     map[int]cudaotlp.IKETLocation{0: {SM: 1, Warp: 0, Block: 0}},
			Launches: map[string]cudaotlp.IKETLaunch{
				"0": {
					LaunchID:   0,
					KernelName: "megakernel_decode",
					WarpLifetimes: []cudaotlp.IKETWarpLifetime{
						{LocationID: 0, StartTs: 12_000, EndTs: 11_000},
					},
					Ranges: []cudaotlp.IKETRange{
						{LocationID: 0, StartTs: 10_000, EndTs: 11_500, DurNs: 1_500, RegionID: 0},
					},
				},
			},
		}
		if _, _, err := cudaotlp.IKETChildSpans(traceID, parentID, tr, nil, nil); !errors.Is(err, cudaotlp.ErrInvertedStageSpan) {
			t.Fatalf("IKETChildSpans(inverted WarpLifetime) err = %v, want ErrInvertedStageSpan", err)
		}
	})
}

func TestIKETChildSpansEffectiveSMClockAndCycles(t *testing.T) {
	traceID := "0102030405060708090a0b0c0d0e0f10"
	parentID := "1112131415161718"

	rawTrace := &iket.Trace{
		TimerResolutionNs: 32,
		StringTable: []string{
			"decode_attention",
			"rmsnorm_no_cycles",
			"zero_dur_stage",
		},
		LocationTable: []iket.Location{
			{SMID: 2, CTAID: [3]int{0, 0, 0}, WarpID: 0},
			{SMID: 2, CTAID: [3]int{0, 0, 0}, WarpID: 1},
		},
		Launches: []iket.Launch{
			{
				KernelName: "ServeDecode",
				GridDimX:   1,
				GridDimY:   1,
				GridDimZ:   1,
				BlockDimX:  64,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges: []iket.Range{
					{
						RangeID:      0,
						RangeNameIdx: 0,
						RangeScope:   iket.ScopeIntraWarp,
						RangeType:    iket.RangePushPop,
						StartTs:      10_000,
						EndTs:        11_000, // 1,000 ns
						Cycles:       2_400,  // 2.4 GHz
						WarpLocIdxs:  []int{0},
					},
					{
						RangeID:      1,
						RangeNameIdx: 0,
						RangeScope:   iket.ScopeIntraWarp,
						RangeType:    iket.RangePushPop,
						StartTs:      10_000,
						EndTs:        11_200, // 1,200 ns
						Cycles:       3_000,  // max cycles = 3,000
						WarpLocIdxs:  []int{1},
					},
					{
						RangeID:      2,
						RangeNameIdx: 1,
						RangeScope:   iket.ScopeIntraWarp,
						RangeType:    iket.RangePushPop,
						StartTs:      12_000,
						EndTs:        12_500, // 500 ns, Cycles == 0
						Cycles:       0,
						WarpLocIdxs:  []int{0},
					},
					{
						RangeID:      3,
						RangeNameIdx: 2,
						RangeScope:   iket.ScopeIntraWarp,
						RangeType:    iket.RangeStartEnd,
						StartTs:      13_000,
						EndTs:        13_000, // 0 ns, Cycles > 0
						Cycles:       480,
						WarpLocIdxs:  []int{0},
					},
				},
			},
		},
	}

	spans, summaries, err := cudaotlp.IKETChildSpans(traceID, parentID, rawTrace, nil, &cudaotlp.IKETOptions{
		Engine:      "ours",
		Concurrency: 1,
		CaptureID:   "cap_dual_clock",
	})
	if err != nil {
		t.Fatalf("IKETChildSpans: %v", err)
	}
	if len(spans) != 4 {
		t.Fatalf("len(spans) = %d, want 4", len(spans))
	}
	if len(summaries) != 3 {
		t.Fatalf("len(summaries) = %d, want 3", len(summaries))
	}

	// Verify StageSummary for decode_attention.
	var attnSum *cudaotlp.StageSummary
	for i := range summaries {
		if summaries[i].StageName == "decode_attention" {
			attnSum = &summaries[i]
			break
		}
	}
	if attnSum == nil {
		t.Fatal("missing decode_attention StageSummary")
	}
	if attnSum.P50DurNs != 1_000 || attnSum.CyclesP50 != 2_400 || attnSum.CyclesMax != 3_000 {
		t.Fatalf("decode_attention summary = %+v, want P50DurNs=1000 CyclesP50=2400 CyclesMax=3000", *attnSum)
	}
	if math.Abs(attnSum.EffectiveSMClockGHz-2.4) > 1e-9 {
		t.Fatalf("decode_attention EffectiveSMClockGHz = %v, want 2.4", attnSum.EffectiveSMClockGHz)
	}

	// Verify spans[0] and spans[1] (decode_attention, Cycles > 0 && DurNs > 0) emit all 3 attributes.
	for _, idx := range []int{0, 1} {
		sp := spans[idx]
		if got, ok := sp.Attrs["iket.cycles_p50"].(int64); !ok || got != 2_400 {
			t.Errorf("spans[%d].Attrs[iket.cycles_p50] = (%v, %T), want int64(2400)", idx, sp.Attrs["iket.cycles_p50"], sp.Attrs["iket.cycles_p50"])
		}
		if got, ok := sp.Attrs["iket.cycles_max"].(int64); !ok || got != 3_000 {
			t.Errorf("spans[%d].Attrs[iket.cycles_max] = (%v, %T), want int64(3000)", idx, sp.Attrs["iket.cycles_max"], sp.Attrs["iket.cycles_max"])
		}
		if got, ok := sp.Attrs["iket.effective_sm_clock_ghz"].(float64); !ok || math.Abs(got-2.4) > 1e-9 {
			t.Errorf("spans[%d].Attrs[iket.effective_sm_clock_ghz] = (%v, %T), want 2.4", idx, sp.Attrs["iket.effective_sm_clock_ghz"], sp.Attrs["iket.effective_sm_clock_ghz"])
		}
	}

	// Verify spans[2] (Cycles == 0) and spans[3] (DurNs == 0) omit the cycle/clock attributes.
	for _, idx := range []int{2, 3} {
		sp := spans[idx]
		for _, k := range []string{"iket.cycles_p50", "iket.cycles_max", "iket.effective_sm_clock_ghz"} {
			if v, exists := sp.Attrs[k]; exists {
				t.Errorf("spans[%d] (%s) unexpectedly emitted %s=%v", idx, sp.Name, k, v)
			}
		}
	}

	// Also verify JSON trace coercion preserves Cycles.
	var jsonBuf bytes.Buffer
	if err := rawTrace.WriteJSON(&jsonBuf); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	jsonSpans, _, err := cudaotlp.IKETChildSpans(traceID, parentID, jsonBuf.Bytes(), nil, nil)
	if err != nil {
		t.Fatalf("IKETChildSpans(JSON bytes): %v", err)
	}
	if got := jsonSpans[0].Attrs["iket.effective_sm_clock_ghz"]; got != 2.4 {
		t.Fatalf("JSON-coerced spans[0] iket.effective_sm_clock_ghz = %v, want 2.4", got)
	}

	// Also verify StageSpan slice coercion preserves Cycles.
	stageSpans, err := iket.StageSpans(rawTrace, nil, 32)
	if err != nil {
		t.Fatalf("iket.StageSpans: %v", err)
	}
	fromStageSpans, _, err := cudaotlp.IKETChildSpans(traceID, parentID, stageSpans, nil, nil)
	if err != nil {
		t.Fatalf("IKETChildSpans([]StageSpan): %v", err)
	}
	if got := fromStageSpans[0].Attrs["iket.cycles_max"]; got != int64(3_000) {
		t.Fatalf("StageSpan-coerced spans[0] iket.cycles_max = %v, want 3000", got)
	}

	// Also verify *cudaotlp.IKETTrace with DurNs > 0 and Cycles > 0.
	coercedTrace := &cudaotlp.IKETTrace{
		SchemaVersion: "1.0.0",
		RegionTable:   map[int]string{1: "epilogue"},
		LocationTable: map[int]cudaotlp.IKETLocation{0: {SM: 1, Block: 0, Warp: 0}},
		Launches: map[string]cudaotlp.IKETLaunch{
			"0": {
				LaunchID:   0,
				KernelName: "epilogue_kernel",
				Ranges: []cudaotlp.IKETRange{
					{LocationID: 0, StartTs: 0, EndTs: 500, DurNs: 500, Cycles: 1_050, RegionID: 1},
				},
			},
		},
	}
	rawCoercedJSON, err := json.Marshal(coercedTrace)
	if err != nil {
		t.Fatal(err)
	}
	cSpans, _, err := cudaotlp.IKETChildSpans(traceID, parentID, rawCoercedJSON, nil, nil)
	if err != nil {
		t.Fatalf("IKETChildSpans(IKETTrace JSON): %v", err)
	}
	if got := cSpans[0].Attrs["iket.effective_sm_clock_ghz"]; got != 2.1 {
		t.Fatalf("IKETTrace JSON iket.effective_sm_clock_ghz = %v, want 2.1", got)
	}

	// Liveness controls: Refused invalid traceID, Planted inverted stage span.
	_, _, refusedErr := cudaotlp.IKETChildSpans("bad-trace-id", parentID, rawTrace, nil, nil)
	inverted := &cudaotlp.IKETTrace{
		SchemaVersion: "1.0.0",
		RegionTable:   map[int]string{1: "inverted"},
		LocationTable: map[int]cudaotlp.IKETLocation{0: {SM: 0}},
		Launches: map[string]cudaotlp.IKETLaunch{
			"0": {
				Ranges: []cudaotlp.IKETRange{
					{LocationID: 0, StartTs: 2000, EndTs: 1000, RegionID: 1},
				},
			},
		},
	}
	planted := 0
	if _, _, pErr := cudaotlp.IKETChildSpans(traceID, parentID, inverted, nil, nil); errors.Is(pErr, cudaotlp.ErrInvertedStageSpan) {
		planted = 1
	}
	if err := cudaliveness.Assert(
		cudaliveness.Refused{Site: "IKETChildSpans invalid trace_id", Rejected: refusedErr != nil, Ran: true},
		cudaliveness.Planted{Site: "IKETChildSpans inverted range", Reported: planted, Ran: true},
	); err != nil {
		t.Fatal(err)
	}
}

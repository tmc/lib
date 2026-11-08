package cudaotlp_test

import (
	"encoding/json"
	"errors"
	"testing"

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

	cal := cudaotlp.ClockCalibration{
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
		cal := cudaotlp.ClockCalibration{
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
				cal := cudaotlp.ClockCalibration{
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

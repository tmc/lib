package obsotlp

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func TestOTLPSchemaAndIKETChildSpans(t *testing.T) {
	traceID := DeterministicTraceID("test-capture-phase5a")

	// 1. Build a StepProfiler summary with both eager and CUDA Graph node
	// launches, memcpy, and NVTX marker records.
	records := []cuptix.ActivityRecord{
		{
			Kind:          cupti.ActivityKindExternalCorrelation,
			ExternalKind:  cupti.ExternalCorrelationKindCustom0,
			CorrelationID: 101,
			ExternalID:    101,
		},
		{
			Kind:          cupti.ActivityKindExternalCorrelation,
			ExternalKind:  cupti.ExternalCorrelationKindCustom0,
			CorrelationID: 102,
			ExternalID:    102,
		},
		{
			Kind:          cupti.ActivityKindExternalCorrelation,
			ExternalKind:  cupti.ExternalCorrelationKindCustom0,
			CorrelationID: 103,
			ExternalID:    103,
		},
		{
			Kind:                cupti.ActivityKindConcurrentKernel,
			Name:                "_Z10gemm_qkv_kernelPf",
			DisplayName:         "gemm_qkv_kernel(float*)",
			CorrelationID:       101,
			Start:               1_000_000,
			End:                 1_250_000,
			StreamID:            7,
			Grid:                [3]int32{80, 1, 1},
			Block:               [3]int32{128, 1, 1},
			RegistersPerThread:  64,
			DynamicSharedMemory: 16384,
			StaticSharedMemory:  4096,
		},
		{
			Kind:                cupti.ActivityKindConcurrentKernel,
			Name:                "_Z16flash_attn_decodePf",
			DisplayName:         "flash_attn_decode(float*)",
			CorrelationID:       102,
			Start:               2_000_000,
			End:                 2_400_000,
			StreamID:            7,
			GraphID:             9,
			GraphNodeID:         42,
			Grid:                [3]int32{40, 2, 1},
			Block:               [3]int32{256, 1, 1},
			RegistersPerThread:  96,
			DynamicSharedMemory: 32768,
		},
		{
			Kind:          cupti.ActivityKindMemcpy,
			Name:          "DtoD",
			CorrelationID: 103,
			Start:         2_400_000,
			End:           2_450_000,
			StreamID:      7,
			Bytes:         65536,
		},
		{
			Kind:   cupti.ActivityKindMarker,
			Name:   "decode_step_0",
			Source: "cudaprof",
			Start:  2_000_000,
			End:    2_450_000,
		},
	}
	labels := map[uint64]map[string]string{
		101: {"step": "prefill_0", "op": "gemm_qkv"},
		102: {"step": "decode_0", "op": "attention_decode"},
		103: {"step": "decode_0", "op": "memcpy/memset"},
	}

	dramRead := int64(8_000_000)
	dramWrite := int64(2_000_000)
	l2Hit := 84.5
	smThru := 61.2
	sysInfo := OTLPSystemInfo{
		Host:               "gpu-host",
		GPUName:            "NVIDIA GB10",
		SMArch:             "sm_121a",
		SMCount:            80,
		DriverVersion:      "580.95.05",
		CUDARuntimeVersion: "13.0",
		CUDAToolkitVersion: "13.0.85",
		CuBLASLtVersion:    "130000",
		NVRTCVersion:       "13.0",
		Engine:             "cu",
		EngineVersion:      "0.1.0",
		BuildCommit:        "0c28fc646",
		CeilingDRAMGBps:    261.6,
		CeilingBF16TFLOPS:  80.08,
	}

	spans, err := ActivitySpans(records, labels, CaptureOptions{
		TraceID:       traceID,
		CaptureID:     "cap_gb10_c1",
		Pass:          PassTimeline,
		Engine:        "cu",
		Concurrency:   1,
		CaptureMethod: "in-process StepProfiler",
		WallClockOff:  1_700_000_000_000_000_000,
		SystemInfo:    sysInfo,
		Counters: map[string]KernelCounters{
			"flash_attn_decode|40,2,1": {
				DRAMReadBytes:   &dramRead,
				DRAMWriteBytes:  &dramWrite,
				L2HitRatePct:    &l2Hit,
				SMThroughputPct: &smThru,
				Flops:           500_000_000,
				PCSampling:      true,
				Samples:         250,
				SASSAvailable:   true,
				StallPct: map[string]float64{
					"long_scoreboard": 42.5,
				},
			},
		},
		SASSHotspots: map[string][]SASSHotspot{
			"flash_attn_decode": {
				{
					PCOffset:       "0x140",
					SASS:           "LDG.E.128 R4, [R2]",
					StallReason:    "long_scoreboard",
					Samples:        106,
					SampleSharePct: 42.4,
				},
			},
		},
		GPUSamples: []GPUSample{
			{
				TimeNs:                 1_700_000_000_001_000_000,
				SMClockMHz:             2415,
				MemClockMHz:            4266,
				PowerW:                 48.5,
				TemperatureC:           52,
				ClocksEventReasons:     "none",
				ClocksEventReasonsMask: "0x0",
				GPUUtilPct:             91,
				MemUtilPct:             68,
			},
		},
	})
	if err != nil {
		t.Fatalf("StepSummarySpans: %v", err)
	}

	// Verify root capture span has why-slower schema.tsv attributes.
	root := spans[0]
	if root.ParentID != "" {
		t.Fatalf("root ParentID = %q, want empty", root.ParentID)
	}
	for _, wantKey := range []string{
		"pass", "span_kind", "engine", "concurrency", "capture_id",
		"gpu_name", "gpu_arch", "sm_arch", "sm_count", "driver_version",
		"cuda_runtime_version", "cuda_toolkit_version", "cublaslt_version",
		"nvrtc_version", "graph_trace_mode", "capture_complete", "dropped_records",
		"kernels_total", "steps_total", "decode_steps", "wall_ms", "busy_ms",
	} {
		if _, ok := root.Attrs[wantKey]; !ok {
			t.Errorf("root capture span missing attribute %q", wantKey)
		}
	}
	if got := root.Attrs["graph_trace_mode"]; got != "node" {
		t.Errorf("root graph_trace_mode = %v, want node", got)
	}

	// Find the flash_attn_decode kernel span to parent our IKET child spans.
	var attnKernelSpan Span
	for _, s := range spans {
		if s.Attrs["span_kind"] == SpanKindKernel && s.Name == "flash_attn_decode" {
			attnKernelSpan = s
			break
		}
	}
	if attnKernelSpan.SpanID == "" {
		t.Fatal("flash_attn_decode kernel span not found")
	}
	if got := attnKernelSpan.Attrs["launch_mode"]; got != "graph" {
		t.Errorf("flash_attn_decode launch_mode = %v, want graph", got)
	}
	if got := attnKernelSpan.Attrs["graph_node_id"]; got != int64(42) {
		t.Errorf("flash_attn_decode graph_node_id = %v, want 42", got)
	}
	if got := attnKernelSpan.Attrs["stall_long_scoreboard_pct"]; got != 42.5 {
		t.Errorf("flash_attn_decode stall_long_scoreboard_pct = %v, want 42.5", got)
	}

	// 2. Append IKET child spans under the flash_attn_decode kernel span,
	// including one resolved stage ("producer_dma", >= 128 ns) and one
	// sub-resolution stage ("sub_tick_Wait", 64 ns < 4 * 32 ns = 128 ns).
	iketTrace := &IKETTrace{
		SchemaVersion:     "1.0.0",
		TimerResolutionNs: 32,
		RegionTable: map[int]string{
			0: "producer_dma",
			1: "mma_compute",
			2: "sub_tick_wait",
		},
		LocationTable: map[int]IKETLocation{
			10: {Cluster: 0, Block: 0, SM: 3, Warp: 0},
			11: {Cluster: 0, Block: 1, SM: 7, Warp: 1},
		},
		Launches: map[string]IKETLaunch{
			"0": {
				LaunchID:   0,
				KernelName: "flash_attn_decode",
				Ranges: []IKETRange{
					{LocationID: 10, StartTs: 1_000, EndTs: 1_640, DurNs: 640, RegionID: 0},
					{LocationID: 11, StartTs: 1_000, EndTs: 1_960, DurNs: 960, RegionID: 0},
					{LocationID: 10, StartTs: 1_640, EndTs: 2_640, DurNs: 1000, RegionID: 1},
					{LocationID: 10, StartTs: 2_640, EndTs: 2_704, DurNs: 64, RegionID: 2},
				},
			},
		},
	}
	cal := clockCalibration{
		Rank:          0,
		HostBaseNs:    attnKernelSpan.Start,
		DeviceBaseNs:  1_000,
		OffsetNs:      int64(attnKernelSpan.Start) - 1_000,
		UncertaintyNs: 1_532,
		Scale:         1.0,
		TimerTickNs:   32,
	}

	var summaries []StageSummary
	spans, summaries, err = AppendIKETChildSpans(spans, attnKernelSpan.SpanID, iketTrace, cal, nil)
	if err != nil {
		t.Fatalf("AppendIKETChildSpans: %v", err)
	}
	if len(summaries) != 3 {
		t.Fatalf("len(summaries) = %d, want 3", len(summaries))
	}

	var foundResolved, foundUnresolved bool
	for _, s := range spans {
		if s.Attrs["span_kind"] != SpanKindIKETStage {
			continue
		}
		if s.ParentID != attnKernelSpan.SpanID {
			t.Errorf("iket child span %q ParentID = %q, want %q", s.Name, s.ParentID, attnKernelSpan.SpanID)
		}
		if s.TraceID != traceID {
			t.Errorf("iket child span %q TraceID = %q, want %q", s.Name, s.TraceID, traceID)
		}
		for _, k := range []string{
			"stage", "stage_name", "sm_id", "warp_id", "block_id", "cta_id",
			"duration_ns", "duration_us", "tick_resolution_ns", "unresolved",
			"stage_p50_ns", "stage_p99_ns", "stage_p50_us", "stage_p99_us",
			"critical_path_share", "warp_skew_ns",
		} {
			if _, ok := s.Attrs[k]; !ok {
				t.Errorf("iket child span %q missing attribute %q", s.Name, k)
			}
		}
		share, _ := s.Attrs["critical_path_share"].(float64)
		if share <= 0 || share > 1.0 {
			t.Errorf("iket child span %q critical_path_share = %v, want in (0, 1]", s.Name, share)
		}
		switch s.Name {
		case "producer_dma":
			if s.Attrs["unresolved"] != false {
				t.Errorf("producer_dma unresolved = %v, want false", s.Attrs["unresolved"])
			}
			if s.Attrs["warp_skew_ns"] != int64(320) {
				t.Errorf("producer_dma warp_skew_ns = %v, want 320", s.Attrs["warp_skew_ns"])
			}
			foundResolved = true
		case "sub_tick_wait":
			if s.Attrs["unresolved"] != true {
				t.Errorf("sub_tick_wait unresolved = %v, want true (64ns < 4*32ns)", s.Attrs["unresolved"])
			}
			foundUnresolved = true
		}
	}
	if !foundResolved || !foundUnresolved {
		t.Fatalf("foundResolved=%v foundUnresolved=%v, want both true", foundResolved, foundUnresolved)
	}

	// 3. Append C7 candidate lineage record.
	spans, err = AppendCandidateLineage(spans, traceID, root.SpanID, CandidateLineage{
		CandidateID:       "cand_0042",
		ParentCandidateID: "cand_0041",
		Generation:        7,
		EClassID:          12,
		ENode:             "fused_qk_norm_rope_sm121a",
		ABBADeltaPct:      -3.85,
		AANoisePct:        0.21,
		GateStatus:        "passed",
		Promoted:          true,
		StartNs:           root.Start,
		EndNs:             root.End,
		Engine:            "cu",
		Concurrency:       1,
		CaptureID:         "cap_gb10_c1",
	})
	if err != nil {
		t.Fatalf("AppendCandidateLineage: %v", err)
	}

	var foundCandidate bool
	for _, s := range spans {
		if s.Attrs["span_kind"] != SpanKindCandidate {
			continue
		}
		foundCandidate = true
		for _, k := range []string{
			"candidate_id", "parent_candidate_id", "generation",
			"eclass_id", "enode", "abba_delta_pct", "aa_noise_pct",
			"gate_status", "promoted",
		} {
			if _, ok := s.Attrs[k]; !ok {
				t.Errorf("candidate span missing attribute %q", k)
			}
		}
		if s.Attrs["candidate_id"] != "cand_0042" || s.Attrs["promoted"] != true {
			t.Errorf("unexpected candidate span attrs: %+v", s.Attrs)
		}
	}
	if !foundCandidate {
		t.Fatal("candidate lineage span not found")
	}

	// 4. Marshal to OTLP/HTTP protobuf and walk the wire message to verify structure.
	wire, err := MarshalTraces(spans, &EncodeOptions{
		ServiceName: DefaultServiceName,
		SystemInfo:  &sysInfo,
	})
	if err != nil {
		t.Fatalf("MarshalTraces: %v", err)
	}
	rsCount := 0
	if err := walk(wire, func(field int, wt int, val []byte, _ uint64) error {
		if field == fieldResourceSpans && wt == 2 {
			rsCount++
		}
		return nil
	}); err != nil {
		t.Fatalf("walk wire protobuf: %v", err)
	}
	if rsCount != 1 {
		t.Fatalf("ResourceSpans count = %d, want 1", rsCount)
	}

	// 5. Also verify JSONL and OTLP/JSON round-trip.
	var jsonlBuf bytes.Buffer
	if err := WriteSpansJSONL(&jsonlBuf, spans); err != nil {
		t.Fatalf("WriteSpansJSONL: %v", err)
	}
	roundTrip, err := ReadSpansJSONL(&jsonlBuf)
	if err != nil {
		t.Fatalf("ReadSpansJSONL: %v", err)
	}
	if len(roundTrip) != len(spans) {
		t.Fatalf("ReadSpansJSONL len = %d, want %d", len(roundTrip), len(spans))
	}
	otlpJSON, err := MarshalTracesJSON(spans, &EncodeOptions{
		ServiceName: DefaultServiceName,
		SystemInfo:  &sysInfo,
	})
	if err != nil {
		t.Fatalf("MarshalTracesJSON: %v", err)
	}
	var parsed map[string]any
	if err := json.Unmarshal(otlpJSON, &parsed); err != nil {
		t.Fatalf("json.Unmarshal(MarshalTracesJSON): %v", err)
	}
}

func TestRejectsInvertedStageSpan(t *testing.T) {
	traceID := "0102030405060708090a0b0c0d0e0f10"
	parentID := "1112131415161718"

	t.Run("IKETTraceRange", func(t *testing.T) {
		inv := &IKETTrace{
			SchemaVersion: "1.0.0",
			RegionTable:   map[int]string{0: "inverted_dma"},
			LocationTable: map[int]IKETLocation{1: {SM: 0, Warp: 0, Block: 0}},
			Launches: map[string]IKETLaunch{
				"0": {
					LaunchID:   0,
					KernelName: "megakernel",
					Ranges: []IKETRange{
						{LocationID: 1, StartTs: 5_000, EndTs: 4_999, RegionID: 0},
					},
				},
			},
		}
		if _, _, err := IKETChildSpans(traceID, parentID, inv, nil, nil); !errors.Is(err, ErrInvertedStageSpan) {
			t.Fatalf("IKETChildSpans err = %v, want ErrInvertedStageSpan", err)
		}
		if _, err := SummarizeIKETStages(inv, nil); !errors.Is(err, ErrInvertedStageSpan) {
			t.Fatalf("SummarizeIKETStages err = %v, want ErrInvertedStageSpan", err)
		}
	})

	t.Run("StageSpanSlice", func(t *testing.T) {
		inv := []StageSpan{
			{StageName: "bad_stage", StartTick: 900, EndTick: 800, SMID: 1, WarpID: 2, BlockID: 0},
		}
		if _, _, err := IKETChildSpans(traceID, parentID, inv, nil, nil); !errors.Is(err, ErrInvertedStageSpan) {
			t.Fatalf("IKETChildSpans([]StageSpan) err = %v, want ErrInvertedStageSpan", err)
		}
	})

	t.Run("MarshalTraces", func(t *testing.T) {
		spans := []Span{{
			TraceID: traceID,
			SpanID:  parentID,
			Name:    "inverted_span",
			Start:   200,
			End:     100,
		}}
		if _, err := MarshalTraces(spans, nil); !errors.Is(err, ErrInvertedStageSpan) {
			t.Fatalf("MarshalTraces err = %v, want ErrInvertedStageSpan", err)
		}
		if _, err := MarshalTracesJSON(spans, nil); !errors.Is(err, ErrInvertedStageSpan) {
			t.Fatalf("MarshalTracesJSON err = %v, want ErrInvertedStageSpan", err)
		}
		if _, err := EncodeRequest("why-slower", spans); !errors.Is(err, ErrInvertedStageSpan) {
			t.Fatalf("EncodeRequest err = %v, want ErrInvertedStageSpan", err)
		}
	})

	t.Run("CandidateLineage", func(t *testing.T) {
		_, err := CandidateLineageSpan(traceID, parentID, CandidateLineage{
			CandidateID: "cand_inv",
			StartNs:     500,
			EndNs:       400,
		})
		if !errors.Is(err, ErrInvertedStageSpan) {
			t.Fatalf("CandidateLineageSpan err = %v, want ErrInvertedStageSpan", err)
		}
	})

	t.Run("ReadSpansJSONL", func(t *testing.T) {
		line := `{"trace_id":"0102030405060708090a0b0c0d0e0f10","span_id":"1112131415161718","name":"bad","start_ns":10,"end_ns":9}` + "\n"
		if _, err := ReadSpansJSONL(strings.NewReader(line)); !errors.Is(err, ErrInvertedStageSpan) {
			t.Fatalf("ReadSpansJSONL err = %v, want ErrInvertedStageSpan", err)
		}
	})
}

func TestRejectsEmptyOTLPBatch(t *testing.T) {
	if _, err := MarshalTraces(nil, nil); !errors.Is(err, ErrEmptyOTLPBatch) {
		t.Fatalf("MarshalTraces(nil) err = %v, want ErrEmptyOTLPBatch", err)
	}
	if _, err := MarshalTracesJSON(nil, nil); !errors.Is(err, ErrEmptyOTLPBatch) {
		t.Fatalf("MarshalTracesJSON(nil) err = %v, want ErrEmptyOTLPBatch", err)
	}
	if _, err := EncodeRequest("why-slower", nil); !errors.Is(err, ErrEmptyOTLPBatch) {
		t.Fatalf("EncodeRequest(nil) err = %v, want ErrEmptyOTLPBatch", err)
	}
	if _, err := StepSummarySpans(nil, CaptureOptions{}); !errors.Is(err, ErrEmptyOTLPBatch) {
		t.Fatalf("StepSummarySpans(nil) err = %v, want ErrEmptyOTLPBatch", err)
	}
	if _, err := ReadSpansJSONL(strings.NewReader("\n  \n")); !errors.Is(err, ErrEmptyOTLPBatch) {
		t.Fatalf("ReadSpansJSONL(empty) err = %v, want ErrEmptyOTLPBatch", err)
	}
}

func TestWhySlowerOTLPSendParity(t *testing.T) {
	in := []Span{
		{
			TraceID:  "0102030405060708090a0b0c0d0e0f10",
			SpanID:   "1112131415161718",
			ParentID: "",
			Name:     "capture cu c1 timeline",
			Start:    1_700_000_000_000_000_000,
			End:      1_700_000_000_500_000_000,
			Attrs: map[string]any{
				"engine":      "cu",
				"concurrency": 1,
				"wall_ms":     500.0,
				"contended":   false,
				"skip_nil":    nil,
			},
			Events: []Event{
				{
					Time: 1_700_000_000_100_000_000,
					Name: "gpu_sample",
					Attrs: map[string]any{
						"sm_clock_mhz": 2415,
						"power_w":      42.5,
					},
				},
			},
			Status:  1,
			Message: "ok",
		},
		{
			TraceID:  "0102030405060708090a0b0c0d0e0f10",
			SpanID:   "2122232425262728",
			ParentID: "1112131415161718",
			Name:     "decode_step",
			Start:    1_700_000_000_010_000_000,
			End:      1_700_000_000_025_000_000,
			Attrs:    map[string]any{"step_index": 0, "busy_ms": 14.25},
		},
	}

	wire, err := EncodeRequest("why-slower", in)
	if err != nil {
		t.Fatalf("EncodeRequest: %v", err)
	}

	var gotService, gotScope string
	var gotSpans []decodedSpan
	err = walk(wire, func(field int, wt int, val []byte, _ uint64) error {
		if field != fieldResourceSpans || wt != 2 {
			return nil
		}
		return walk(val, func(f int, wt int, v []byte, _ uint64) error {
			switch f {
			case fieldRSResource:
				return walk(v, func(f int, _ int, kv []byte, _ uint64) error {
					if f == fieldResourceAttrs {
						k, val := decodeKV(t, kv)
						if k == "service.name" {
							gotService, _ = val.(string)
						}
					}
					return nil
				})
			case fieldRSScope:
				return walk(v, func(f int, _ int, sv []byte, _ uint64) error {
					switch f {
					case fieldSSScope:
						return walk(sv, func(f int, _ int, nv []byte, _ uint64) error {
							if f == fieldScopeName {
								gotScope = string(nv)
							}
							return nil
						})
					case fieldSSSpans:
						gotSpans = append(gotSpans, decodeSpanWire(t, sv))
					}
					return nil
				})
			}
			return nil
		})
	})
	if err != nil {
		t.Fatalf("walk: %v", err)
	}
	if gotService != "why-slower" {
		t.Errorf("service.name = %q, want why-slower", gotService)
	}
	if gotScope != "why-slower/otlpsend" {
		t.Errorf("scope.name = %q, want why-slower/otlpsend", gotScope)
	}
	if len(gotSpans) != 2 {
		t.Fatalf("spans = %d, want 2", len(gotSpans))
	}
	s0 := gotSpans[0]
	if s0.name != "capture cu c1 timeline" || len(s0.parentID) != 0 {
		t.Errorf("span[0] = %+v", s0)
	}
	if s0.attrs["engine"] != "cu" || s0.attrs["concurrency"] != int64(1) || s0.attrs["wall_ms"] != 500.0 || s0.attrs["contended"] != false {
		t.Errorf("span[0] attrs = %+v", s0.attrs)
	}
	if _, hasNil := s0.attrs["skip_nil"]; hasNil {
		t.Errorf("nil attribute must be omitted, got %+v", s0.attrs)
	}
}

func TestNaNAndInfRejected(t *testing.T) {
	base := Span{
		TraceID: "0102030405060708090a0b0c0d0e0f10",
		SpanID:  "1112131415161718",
		Name:    "s",
		Start:   10,
		End:     20,
	}
	for name, bad := range map[string]float64{
		"NaN":  math.NaN(),
		"+Inf": math.Inf(1),
		"-Inf": math.Inf(-1),
	} {
		s := base
		s.Attrs = map[string]any{"x": bad}
		if _, err := EncodeRequest("why-slower", []Span{s}); err == nil {
			t.Errorf("%s attr: expected error, got nil", name)
		}
	}
}

func TestNestedIKETSubStagesAndWriterStreaming(t *testing.T) {
	traceID := DeterministicTraceID("test-nested-iket")
	kernelID := DeterministicSpanID("test-nested-iket", "kernel", "0")

	iketTrace := &IKETTrace{
		SchemaVersion:     "1.0.0",
		TimerResolutionNs: 32,
		RegionTable: map[int]string{
			2:  "rmsnorm",
			11: "rmsnorm.load_sum_sq",
			12: "rmsnorm.block_reduce",
			13: "rmsnorm.scale_pack_store",
		},
		LocationTable: map[int]IKETLocation{
			1: {Cluster: 0, Block: 0, SM: 2, Warp: 0},
			2: {Cluster: 0, Block: 0, SM: 2, Warp: 1},
		},
		Launches: map[string]IKETLaunch{
			"0": {
				LaunchID:   0,
				KernelName: "ServeRMSNorm",
				Ranges: []IKETRange{
					// Warp 0: nested sub-stages popped before enclosing coarse stage
					{LocationID: 1, StartTs: 1_000, EndTs: 1_300, DurNs: 300, RegionID: 11},
					{LocationID: 1, StartTs: 1_300, EndTs: 1_700, DurNs: 400, RegionID: 12},
					{LocationID: 1, StartTs: 1_700, EndTs: 2_000, DurNs: 300, RegionID: 13},
					{LocationID: 1, StartTs: 1_000, EndTs: 2_000, DurNs: 1_000, RegionID: 2},
					// Warp 1 (straggler): slower block_reduce
					{LocationID: 2, StartTs: 1_000, EndTs: 1_300, DurNs: 300, RegionID: 11},
					{LocationID: 2, StartTs: 1_300, EndTs: 1_900, DurNs: 600, RegionID: 12},
					{LocationID: 2, StartTs: 1_900, EndTs: 2_200, DurNs: 300, RegionID: 13},
					{LocationID: 2, StartTs: 1_000, EndTs: 2_200, DurNs: 1_200, RegionID: 2},
				},
			},
		},
	}

	spans, summaries, err := IKETChildSpans(traceID, kernelID, iketTrace, nil, nil)
	if err != nil {
		t.Fatalf("IKETChildSpans: %v", err)
	}
	if len(spans) != 8 {
		t.Fatalf("len(spans) = %d, want 8", len(spans))
	}
	if len(summaries) != 4 {
		t.Fatalf("len(summaries) = %d, want 4", len(summaries))
	}

	// Verify coarse rmsnorm CriticalPathShare is 1.0 (not diluted by nested sub-stages).
	for _, sum := range summaries {
		if sum.StageName == "rmsnorm" {
			if math.Abs(sum.CriticalPathShare-1.0) > 1e-6 {
				t.Errorf("rmsnorm CriticalPathShare = %v, want 1.0", sum.CriticalPathShare)
			}
		}
	}

	coarseSpanIDByWarp := make(map[int]string)
	for _, s := range spans {
		if s.Attrs["iket_depth"] == 0 {
			w := s.Attrs["warp_id"].(int)
			coarseSpanIDByWarp[w] = s.SpanID
			if s.ParentID != kernelID {
				t.Errorf("coarse span %q ParentID = %q, want %q", s.Name, s.ParentID, kernelID)
			}
			if _, hasParentStage := s.Attrs["parent_stage"]; hasParentStage {
				t.Errorf("coarse span %q should not have parent_stage attr", s.Name)
			}
			if w == 1 {
				if s.Attrs["is_straggler_warp"] != true || s.Attrs["warp_skew_from_min_ns"] != int64(200) {
					t.Errorf("warp 1 coarse attrs = %+v", s.Attrs)
				}
			}
		}
	}
	for _, s := range spans {
		if s.Attrs["iket_depth"] == 1 {
			w := s.Attrs["warp_id"].(int)
			wantParent := coarseSpanIDByWarp[w]
			if s.ParentID != wantParent {
				t.Errorf("sub-stage %q (warp %d) ParentID = %q, want %q", s.Name, w, s.ParentID, wantParent)
			}
			if s.Attrs["parent_stage"] != "rmsnorm" {
				t.Errorf("sub-stage %q parent_stage = %v, want rmsnorm", s.Name, s.Attrs["parent_stage"])
			}
		}
	}

	var pbBuf, jsonBuf bytes.Buffer
	if err := WriteTraces(&pbBuf, spans, nil); err != nil || pbBuf.Len() == 0 {
		t.Fatalf("WriteTraces: len=%d err=%v", pbBuf.Len(), err)
	}
	if err := WriteTracesJSON(&jsonBuf, spans, nil); err != nil || jsonBuf.Len() == 0 {
		t.Fatalf("WriteTracesJSON: len=%d err=%v", jsonBuf.Len(), err)
	}

	var partial encoder
	partial.message(1, func(e *encoder) {
		e.varint(1, 3)
		e.string(2, "partial warning")
	})
	rej, msg, err := DecodeExportResponse(partial.buf)
	if err != nil || rej != 3 || msg != "partial warning" {
		t.Fatalf("DecodeExportResponse = (%d, %q, %v), want (3, \"partial warning\", nil)", rej, msg, err)
	}
}

func TestFloatAttrKeyPreservesDoubleOnWholeJSONNumbers(t *testing.T) {
	in := []Span{{
		TraceID: "4bf92f3577b34da6a3ce929d0e0e4736",
		SpanID:  "00f067aa0ba902b7",
		Name:    "llama_infer.session",
		Start:   100,
		End:     200,
		Attrs: map[string]any{
			"span_kind":                  SpanKindCapture,
			"session.child_coverage":     1.0,
			"session.child_coverage_pct": 100.0,
			"gpu.spec_peak_dram_gbps":    273.0,
			"gpu.peak_dram_gbps":         273.0,
			"llama.model.params_b":       8.0,
			"model.layers":               32,
		},
	}}
	if _, err := InspectExport(in); err != nil {
		t.Fatalf("InspectExport: %v", err)
	}
	var jsonl bytes.Buffer
	if err := WriteSpansJSONL(&jsonl, in); err != nil {
		t.Fatalf("WriteSpansJSONL: %v", err)
	}
	spans, err := ReadSpansJSONL(&jsonl)
	if err != nil {
		t.Fatalf("ReadSpansJSONL: %v", err)
	}
	var enc encoder
	if err := encodeSpan(&enc, &spans[0]); err != nil {
		t.Fatalf("encodeSpan: %v", err)
	}
	dec := decodeSpanWire(t, enc.buf)
	for _, k := range []string{
		"session.child_coverage",
		"session.child_coverage_pct",
		"gpu.spec_peak_dram_gbps",
		"gpu.peak_dram_gbps",
		"llama.model.params_b",
	} {
		if _, ok := dec.attrs[k].(float64); !ok {
			t.Fatalf("protobuf attr %q decoded as %T (%v), want float64 (doubleValue)", k, dec.attrs[k], dec.attrs[k])
		}
	}
	if _, ok := dec.attrs["model.layers"].(int64); !ok {
		t.Fatalf("protobuf attr model.layers decoded as %T (%v), want int64", dec.attrs["model.layers"], dec.attrs["model.layers"])
	}
	rawJSON, err := MarshalTracesJSON(spans, nil)
	if err != nil {
		t.Fatalf("MarshalTracesJSON: %v", err)
	}
	s := string(rawJSON)
	if strings.Contains(s, `"key":"session.child_coverage","value":{"intValue"`) ||
		strings.Contains(s, `"key":"gpu.spec_peak_dram_gbps","value":{"intValue"`) {
		t.Fatalf("MarshalTracesJSON encoded float attribute as intValue: %s", s)
	}
}

type decodedSpan struct {
	traceID, spanID, parentID []byte
	name                      string
	kind                      uint64
	start, end                uint64
	attrs                     map[string]any
	events                    int
	status                    uint64
	statusMsg                 string
}

func decodeSpanWire(t *testing.T, b []byte) decodedSpan {
	t.Helper()
	out := decodedSpan{attrs: map[string]any{}}
	err := walk(b, func(f int, wt int, v []byte, u uint64) error {
		switch f {
		case fieldSpanTraceID:
			out.traceID = append([]byte(nil), v...)
		case fieldSpanSpanID:
			out.spanID = append([]byte(nil), v...)
		case fieldSpanParentID:
			out.parentID = append([]byte(nil), v...)
		case fieldSpanName:
			out.name = string(v)
		case fieldSpanKind:
			out.kind = u
		case fieldSpanStart:
			out.start = u
		case fieldSpanEnd:
			out.end = u
		case fieldSpanAttrs:
			k, val := decodeKV(t, v)
			out.attrs[k] = val
		case fieldSpanEvents:
			out.events++
		case fieldSpanStatus:
			_ = walk(v, func(sf int, _ int, sv []byte, su uint64) error {
				switch sf {
				case fieldStatusMessage:
					out.statusMsg = string(sv)
				case fieldStatusCode:
					out.status = su
				}
				return nil
			})
		}
		return nil
	})
	if err != nil {
		t.Fatalf("decodeSpanWire: %v", err)
	}
	return out
}

func decodeKV(t *testing.T, b []byte) (string, any) {
	t.Helper()
	var key string
	var val any
	err := walk(b, func(f int, _ int, v []byte, _ uint64) error {
		switch f {
		case fieldKVKey:
			key = string(v)
		case fieldKVValue:
			return walk(v, func(af int, _ int, av []byte, au uint64) error {
				switch af {
				case fieldAnyString:
					val = string(av)
				case fieldAnyBool:
					val = au != 0
				case fieldAnyInt:
					val = int64(au)
				case fieldAnyDouble:
					val = math.Float64frombits(au)
				}
				return nil
			})
		}
		return nil
	})
	if err != nil {
		t.Fatalf("decodeKV: %v", err)
	}
	return key, val
}

func walk(b []byte, fn func(field int, wireType int, bytesVal []byte, uintVal uint64) error) error {
	for len(b) > 0 {
		tag, n := binary.Uvarint(b)
		if n <= 0 {
			return errors.New("bad tag varint")
		}
		b = b[n:]
		field := int(tag >> 3)
		wt := int(tag & 7)
		switch wt {
		case 0:
			v, n := binary.Uvarint(b)
			if n <= 0 {
				return errors.New("bad varint")
			}
			b = b[n:]
			if err := fn(field, wt, nil, v); err != nil {
				return err
			}
		case 1:
			if len(b) < 8 {
				return errors.New("short fixed64")
			}
			v := binary.LittleEndian.Uint64(b[:8])
			b = b[8:]
			if err := fn(field, wt, nil, v); err != nil {
				return err
			}
		case 2:
			l, n := binary.Uvarint(b)
			if n <= 0 || uint64(len(b)-n) < l {
				return errors.New("bad len-delimited")
			}
			b = b[n:]
			sub := b[:l]
			b = b[l:]
			if err := fn(field, wt, sub, l); err != nil {
				return err
			}
		default:
			return errors.New("unexpected wire type")
		}
	}
	return nil
}

// TestSystemInfoRedactsHost plants a host name, an address and a home
// path in Host: none may reach the resource attributes or a capture's
// spans, and equal names must give equal tokens.
func TestSystemInfoRedactsHost(t *testing.T) {
	for _, host := range []string{"gpu-node-17.example.com", "10.20.30.40", "/home/alice/box"} {
		si := OTLPSystemInfo{Host: host, GPUName: "NVIDIA GB10"}
		attrs := si.ResourceAttrs("svc")
		data, err := MarshalTraces([]Span{{TraceID: "4bf92f3577b34da6a3ce929d0e0e4736", SpanID: "00f067aa0ba902b7", Name: "s", Start: 1, End: 2,
			Attrs: map[string]any{"span_kind": SpanKindCapture}}}, &EncodeOptions{SystemInfo: &si})
		if err != nil {
			t.Fatal(err)
		}
		js, _ := json.Marshal(attrs)
		for _, b := range [][]byte{js, data} {
			for _, v := range []string{host, "gpu-node", "10.20.30.40", "alice"} {
				if bytes.Contains(b, []byte(v)) {
					t.Errorf("host %q: output holds %q", host, v)
				}
			}
		}
		tok, _ := attrs["host"].(string)
		if !strings.HasPrefix(tok, "[site-") || attrs["Host"] != tok {
			t.Errorf("host %q: attrs host=%v Host=%v, want one site token", host, attrs["host"], attrs["Host"])
		}
		if again := si.ResourceAttrs("")["host"]; again != tok {
			t.Errorf("host %q: tokens %v and %v differ", host, tok, again)
		}
		if hostToken(tok) != tok {
			t.Errorf("hostToken(%q) changed a token", tok)
		}
	}
	if a, b := hostToken("node-a"), hostToken("node-b"); a == b {
		t.Errorf("two hosts share token %s", a)
	}
	// Package redact does not replace a value under three bytes: such a
	// name must be dropped, not exported.
	if attrs := (OTLPSystemInfo{Host: "n7"}).ResourceAttrs(""); attrs["host"] != nil || attrs["Host"] != nil {
		t.Errorf("short host exported as host=%v Host=%v", attrs["host"], attrs["Host"])
	}
}

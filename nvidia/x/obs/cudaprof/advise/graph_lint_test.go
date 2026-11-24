package advise

import (
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestDefaultBucketSchedules(t *testing.T) {
	prefill := DefaultPrefillBuckets()
	if len(prefill) != 58 {
		t.Fatalf("len(DefaultPrefillBuckets()) = %d, want 58", len(prefill))
	}
	for i := 1; i < len(prefill); i++ {
		if prefill[i] <= prefill[i-1] {
			t.Fatalf("prefill buckets not strictly ascending at %d: %d <= %d", i, prefill[i], prefill[i-1])
		}
	}

	decode := DefaultDecodeBuckets()
	if len(decode) != 8 {
		t.Fatalf("len(DefaultDecodeBuckets()) = %d, want 8", len(decode))
	}
	for i := 1; i < len(decode); i++ {
		if decode[i] <= decode[i-1] {
			t.Fatalf("decode buckets not strictly ascending at %d: %d <= %d", i, decode[i], decode[i-1])
		}
	}
}

func TestLintGraphsIntentionalBreakableAttentionSplit(t *testing.T) {
	// Breakable prefill: Graph 10 (segment 0) -> eager FA4 prefill attention
	// cleanly bracketed with no sync/DtoH -> Graph 11 (segment 1).
	records := timeline.Records{
		Journals: []timeline.Journal{{Name: "j0", Process: 100, Generation: 1}},
		Calls: []timeline.Call{
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Thread: 1, Correlation: 1, Start: 1_000_000, End: 1_005_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Thread: 1, Correlation: 2, Start: 1_110_000, End: 1_115_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Thread: 1, Correlation: 3, Start: 1_250_000, End: 1_255_000},
		},
		Ranges: []timeline.Range{
			{Journal: "j0", Thread: 1, Start: 990_000, End: 1_400_000, Name: "sglang:tp_worker.forward_batch_generation mode=extend bs=1 num_tokens=512 cuda_graph=true"},
		},
		Graphs: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 7, GraphID: 10, Correlation: 1, Start: 1_010_000, End: 1_100_000},
			{Journal: "j0", Device: 0, Stream: 7, GraphID: 11, Correlation: 3, Start: 1_260_000, End: 1_350_000},
		},
		Activities: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "cutlass_gemm_prefill_seg0", GraphID: 10, Correlation: 1, Start: 1_010_000, End: 1_100_000},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "fa4_prefill_fwd_bf16", GraphID: 0, Correlation: 2, Start: 1_120_000, End: 1_240_000},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "cutlass_gemm_prefill_seg1", GraphID: 11, Correlation: 3, Start: 1_260_000, End: 1_350_000},
		},
	}

	rep := LintGraphs(records, GraphLintOptions{Window: "prefill"})
	if rep.TotalReplays != 2 {
		t.Fatalf("TotalReplays = %d, want 2", rep.TotalReplays)
	}
	if rep.IntentionalAttentionSplits != 1 || rep.RealFallbacks != 0 {
		t.Fatalf("splits=%d fallbacks=%d, want 1 and 0; bursts=%+v", rep.IntentionalAttentionSplits, rep.RealFallbacks, rep.Bursts)
	}
	b := rep.Bursts[0]
	if b.Class != EagerClassIntentionalAttentionSplit {
		t.Errorf("Class = %q, want %q", b.Class, EagerClassIntentionalAttentionSplit)
	}
	if b.Phase != timeline.PhasePrefill {
		t.Errorf("Phase = %q, want prefill", b.Phase)
	}
	if b.StreamPosition.AfterGraphID != 10 || b.StreamPosition.BeforeGraphID != 11 {
		t.Errorf("bracket graphs = (%d, %d), want (10, 11)", b.StreamPosition.AfterGraphID, b.StreamPosition.BeforeGraphID)
	}
	if b.StreamPosition.StreamOrdinal != 2 {
		t.Errorf("StreamOrdinal = %d, want 2", b.StreamPosition.StreamOrdinal)
	}
}

func TestLintGraphsRealFallbacksWithoutStacks(t *testing.T) {
	// Three distinct real fallbacks without Python stack samples:
	// 1. Decode fallback preceded by cuStreamSynchronize
	// 2. Prefill attention kernel preceded by cuMemcpyDtoH_v2 (breaking trigger overrides intentional split!)
	// 3. Decode fallback preceded by cuEventSynchronize
	records := timeline.Records{
		Journals: []timeline.Journal{{Name: "j0", Process: 200, Generation: 1}},
		Calls: []timeline.Call{
			// Replay 1 (decode graph 20)
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Thread: 1, Correlation: 1, Start: 1_000_000, End: 1_005_000},
			// Trigger 1: cuStreamSynchronize -> eager decode fallback
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuStreamSynchronize), Thread: 1, Correlation: 2, Start: 1_120_000, End: 1_130_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Thread: 1, Correlation: 3, Start: 1_135_000, End: 1_140_000},
			// Replay 2 (prefill graph 30)
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Thread: 1, Correlation: 4, Start: 2_000_000, End: 2_005_000},
			// Trigger 2: cuMemcpyDtoH_v2 -> eager attention kernel (real fallback because DtoH broke graph)
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuMemcpyDtoHV2), Thread: 1, Correlation: 5, Start: 2_120_000, End: 2_130_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Thread: 1, Correlation: 6, Start: 2_135_000, End: 2_140_000},
			// Replay 3 (prefill graph 31)
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Thread: 1, Correlation: 7, Start: 2_300_000, End: 2_305_000},
			// Trigger 3: cuEventSynchronize -> eager decode fallback
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuEventSynchronize), Thread: 1, Correlation: 8, Start: 3_000_000, End: 3_010_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Thread: 1, Correlation: 9, Start: 3_015_000, End: 3_020_000},
		},
		Ranges: []timeline.Range{
			{Journal: "j0", Thread: 1, Start: 990_000, End: 1_300_000, Name: "sglang:tp_worker.forward_batch_generation mode=decode bs=8 num_tokens=8 cuda_graph=true"},
			{Journal: "j0", Thread: 1, Start: 1_990_000, End: 2_500_000, Name: "sglang:tp_worker.forward_batch_generation mode=extend bs=1 num_tokens=256 cuda_graph=true"},
			{Journal: "j0", Thread: 1, Start: 2_990_000, End: 3_300_000, Name: "sglang:tp_worker.forward_batch_generation mode=decode bs=8 num_tokens=8 cuda_graph=false"},
		},
		Graphs: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 9, GraphID: 20, Correlation: 1, Start: 1_010_000, End: 1_100_000},
			{Journal: "j0", Device: 0, Stream: 9, GraphID: 30, Correlation: 4, Start: 2_010_000, End: 2_100_000},
			{Journal: "j0", Device: 0, Stream: 9, GraphID: 31, Correlation: 7, Start: 2_310_000, End: 2_400_000},
		},
		Activities: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 9, Subtype: "kernel", Name: "gemv_decode_qkv", GraphID: 20, Correlation: 1, Start: 1_010_000, End: 1_100_000},
			{Journal: "j0", Device: 0, Stream: 9, Subtype: "kernel", Name: "rms_norm_eager", GraphID: 0, Correlation: 3, Start: 1_145_000, End: 1_195_000},
			{Journal: "j0", Device: 0, Stream: 9, Subtype: "kernel", Name: "cutlass_gemm_prefill", GraphID: 30, Correlation: 4, Start: 2_010_000, End: 2_100_000},
			{Journal: "j0", Device: 0, Stream: 9, Subtype: "kernel", Name: "flashinfer_prefill_fwd", GraphID: 0, Correlation: 6, Start: 2_145_000, End: 2_210_000},
			{Journal: "j0", Device: 0, Stream: 9, Subtype: "kernel", Name: "cutlass_gemm_prefill", GraphID: 31, Correlation: 7, Start: 2_310_000, End: 2_400_000},
			{Journal: "j0", Device: 0, Stream: 9, Subtype: "kernel", Name: "swiglu_mlp_eager", GraphID: 0, Correlation: 9, Start: 3_025_000, End: 3_090_000},
		},
	}

	rep := LintGraphs(records, GraphLintOptions{})
	if rep.IntentionalAttentionSplits != 0 || rep.RealFallbacks != 3 {
		t.Fatalf("splits=%d fallbacks=%d, want 0 and 3", rep.IntentionalAttentionSplits, rep.RealFallbacks)
	}

	wantAPIs := []string{"cuStreamSynchronize", "cuMemcpyDtoH_v2", "cuEventSynchronize"}
	wantOrdinals := []int{2, 4, 6}
	wantAfterGraph := []uint32{20, 30, 31}
	for i, b := range rep.Bursts {
		if b.Class != EagerClassRealFallback {
			t.Errorf("burst[%d].Class = %q, want %q", i, b.Class, EagerClassRealFallback)
		}
		if b.AttributionSource != "cuda_api" {
			t.Errorf("burst[%d].AttributionSource = %q, want cuda_api", i, b.AttributionSource)
		}
		if b.PythonCause != nil {
			t.Errorf("burst[%d].PythonCause = %+v, want nil without stacks", i, b.PythonCause)
		}
		if b.Trigger == nil || b.Trigger.API != wantAPIs[i] {
			t.Errorf("burst[%d].Trigger = %+v, want API %q", i, b.Trigger, wantAPIs[i])
		}
		if b.StreamPosition.Stream != 9 || b.StreamPosition.StreamOrdinal != wantOrdinals[i] || b.StreamPosition.AfterGraphID != wantAfterGraph[i] {
			t.Errorf("burst[%d].StreamPosition = %+v, want stream=9 ordinal=%d afterGraph=%d", i, b.StreamPosition, wantOrdinals[i], wantAfterGraph[i])
		}
	}
}

func TestLintGraphsRealFallbackWithPythonStacks(t *testing.T) {
	records := timeline.Records{
		Journals: []timeline.Journal{{Name: "j0", Process: 301, Generation: 1}},
		Calls: []timeline.Call{
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Thread: 1, Correlation: 1, Start: 1_000_000, End: 1_005_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuStreamSynchronize), Thread: 1, Correlation: 2, Start: 1_120_000, End: 1_130_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Thread: 1, Correlation: 3, Start: 1_135_000, End: 1_140_000},
		},
		Graphs: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 5, GraphID: 42, Correlation: 1, Start: 1_010_000, End: 1_100_000},
		},
		Activities: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 5, Subtype: "kernel", Name: "gemv_decode", GraphID: 42, Correlation: 1, Start: 1_010_000, End: 1_100_000},
			{Journal: "j0", Device: 0, Stream: 5, Subtype: "kernel", Name: "eager_fallback_kernel", GraphID: 0, Correlation: 3, Start: 1_145_000, End: 1_200_000},
		},
	}

	samples := []obsprofcore.StackSample{
		{
			Version:    1,
			Type:       "sample",
			Process:    "p301",
			PID:        301,
			Generation: 1,
			Language:   "python",
			Time:       1_125_000,
			Clock:      "monotonic",
			Status:     "clock_unavailable",
			Provenance: "wall_stack_snapshot",
			Frames: []obsprofcore.StackFrame{
				{File: "cudaprofstacks.py", Line: 88, Function: "_sample"},
				{File: "sglang/srt/model_executor/cuda_graph_runner.py", Line: 412, Function: "replay_prepare"},
				{File: "sglang/srt/model_executor/model_runner.py", Line: 920, Function: "forward_decode"},
			},
		},
		// Sample from a different PID should be ignored.
		{
			Version:    1,
			Type:       "sample",
			Process:    "p999",
			PID:        999,
			Generation: 1,
			Language:   "python",
			Time:       1_124_000,
			Clock:      "monotonic",
			Status:     "clock_unavailable",
			Provenance: "wall_stack_snapshot",
			Frames: []obsprofcore.StackFrame{
				{File: "other_worker.py", Line: 10, Function: "unrelated"},
			},
		},
	}

	rep := LintGraphs(records, GraphLintOptions{StackSamples: samples})
	if rep.RealFallbacks != 1 {
		t.Fatalf("RealFallbacks = %d, want 1", rep.RealFallbacks)
	}
	b := rep.Bursts[0]
	if b.AttributionSource != "python_stack+cuda_api" {
		t.Errorf("AttributionSource = %q, want python_stack+cuda_api", b.AttributionSource)
	}
	if b.PythonCause == nil {
		t.Fatal("PythonCause is nil, want matched Python frame")
	}
	if b.PythonCause.File != "sglang/srt/model_executor/cuda_graph_runner.py" || b.PythonCause.Line != 412 || b.PythonCause.Function != "replay_prepare" {
		t.Errorf("PythonCause = %+v, want cuda_graph_runner.py:412 in replay_prepare", b.PythonCause)
	}
	if b.PythonCause.MatchedSamples != 1 {
		t.Errorf("MatchedSamples = %d, want 1", b.PythonCause.MatchedSamples)
	}
	if b.Trigger == nil || b.Trigger.API != "cuStreamSynchronize" {
		t.Errorf("Trigger = %+v, want cuStreamSynchronize", b.Trigger)
	}
}

func TestAnalyzeBucketPadWasteAndOptimalRecommendation(t *testing.T) {
	// Observed prefill distribution concentrated at M=33, 65, 129, 257 under
	// the default 58-bucket schedule (which pads to 48, 96, 160, 320!).
	hist := &BatchMHistogram{
		TotalSteps: 40,
		KnownSteps: 40,
		UniqueM:    []int{33, 65, 129, 257},
		Buckets: []BatchMBucket{
			{M: 33, Steps: 10, SharePct: 25},
			{M: 65, Steps: 10, SharePct: 25},
			{M: 129, Steps: 10, SharePct: 25},
			{M: 257, Steps: 10, SharePct: 25},
		},
	}

	rep := AnalyzeBucketPadWaste(hist, "prefill", DefaultPrefillBuckets(), 0)
	if rep == nil {
		t.Fatal("AnalyzeBucketPadWaste returned nil")
	}
	if rep.CurrentBucketCount != 58 {
		t.Errorf("CurrentBucketCount = %d, want 58", rep.CurrentBucketCount)
	}
	if rep.UsedBucketCount != 4 {
		t.Errorf("UsedBucketCount = %d, want 4", rep.UsedBucketCount)
	}
	// Assigned buckets: 48, 96, 160, 320.
	// Real tokens = 10*(33+65+129+257) = 4840
	// Padded tokens = 10*(48+96+160+320) = 6240
	// Waste tokens = 1400 -> 1400/6240 = 22.44%
	if rep.RealTokens != 4840 || rep.PaddedTokens != 6240 || rep.PadWasteTokens != 1400 {
		t.Errorf("tokens = (real=%d, padded=%d, waste=%d), want (4840, 6240, 1400)",
			rep.RealTokens, rep.PaddedTokens, rep.PadWasteTokens)
	}
	if math.Abs(rep.PadWastePct-22.44) > 0.02 {
		t.Errorf("PadWastePct = %.2f, want ~22.44", rep.PadWastePct)
	}
	if !slices.Equal(rep.RecommendedBuckets, []int{33, 65, 129, 257}) {
		t.Errorf("RecommendedBuckets = %v, want [33 65 129 257]", rep.RecommendedBuckets)
	}
	if rep.RecommendedPadWastePct != 0 {
		t.Errorf("RecommendedPadWastePct = %.2f, want 0", rep.RecommendedPadWastePct)
	}
	if rep.SavedGraphs != 54 {
		t.Errorf("SavedGraphs = %d, want 54", rep.SavedGraphs)
	}

	// Test explicit -max-buckets=2 cap with DP-optimal grouping.
	hist2 := &BatchMHistogram{
		TotalSteps: 20,
		KnownSteps: 20,
		UniqueM:    []int{10, 12, 100, 105},
		Buckets: []BatchMBucket{
			{M: 10, Steps: 5, SharePct: 25},
			{M: 12, Steps: 5, SharePct: 25},
			{M: 100, Steps: 5, SharePct: 25},
			{M: 105, Steps: 5, SharePct: 25},
		},
	}
	rep2 := AnalyzeBucketPadWaste(hist2, "decode", DefaultDecodeBuckets(), 2)
	if !slices.Equal(rep2.RecommendedBuckets, []int{12, 105}) {
		t.Errorf("maxBuckets=2 RecommendedBuckets = %v, want [12 105]", rep2.RecommendedBuckets)
	}
	// Waste: 5*(12-10) + 5*(105-100) = 10 + 25 = 35
	if rep2.RecommendedPadWasteTokens != 35 {
		t.Errorf("RecommendedPadWasteTokens = %d, want 35", rep2.RecommendedPadWasteTokens)
	}

	// Test overflow detection when M exceeds max current bucket.
	histOverflow := &BatchMHistogram{
		TotalSteps: 4,
		KnownSteps: 4,
		UniqueM:    []int{16, 256},
		Buckets: []BatchMBucket{
			{M: 16, Steps: 2, SharePct: 50},
			{M: 256, Steps: 2, SharePct: 50},
		},
	}
	repOv := AnalyzeBucketPadWaste(histOverflow, "decode", DefaultDecodeBuckets(), 0)
	if repOv.OverflowSteps != 2 || repOv.CoveredSteps != 2 {
		t.Errorf("overflow=%d covered=%d, want 2 and 2", repOv.OverflowSteps, repOv.CoveredSteps)
	}
	if !repOv.Entries[1].Overflow {
		t.Errorf("Entries[1].Overflow = false, want true for M=256 > 128")
	}
}

func TestGraphLintReportTable(t *testing.T) {
	records := timeline.Records{
		Journals: []timeline.Journal{{Name: "j0", Process: 10, Generation: 1}},
		Calls: []timeline.Call{
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Thread: 1, Correlation: 1, Start: 1_000_000, End: 1_005_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuStreamSynchronize), Thread: 1, Correlation: 2, Start: 1_120_000, End: 1_130_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Thread: 1, Correlation: 3, Start: 1_135_000, End: 1_140_000},
		},
		Ranges: []timeline.Range{
			{Journal: "j0", Thread: 1, Start: 990_000, End: 1_250_000, Name: "sglang:tp_worker.forward_batch_generation mode=decode bs=5 num_tokens=5 cuda_graph=true"},
		},
		Graphs: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 3, GraphID: 7, Correlation: 1, Start: 1_010_000, End: 1_100_000},
		},
		Activities: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 3, Subtype: "kernel", Name: "gemv_decode", GraphID: 7, Correlation: 1, Start: 1_010_000, End: 1_100_000},
			{Journal: "j0", Device: 0, Stream: 3, Subtype: "kernel", Name: "fallback_op", GraphID: 0, Correlation: 3, Start: 1_145_000, End: 1_200_000},
		},
	}

	rep := LintGraphs(records, GraphLintOptions{Window: "steady"})
	table := rep.Table()
	for _, want := range []string{
		"CUDA Graph Lint [window: steady]",
		"real_fallback",
		"cuStreamSynchronize",
		"Bucket pad-waste (decode):",
		"recommended schedule",
	} {
		if !strings.Contains(table, want) {
			t.Errorf("Table() missing %q:\n%s", want, table)
		}
	}
}

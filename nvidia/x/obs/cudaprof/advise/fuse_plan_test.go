package advise

import (
	"bytes"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestAnalyzeFusePlanRecordsBasicAndCaveat(t *testing.T) {
	// Two occurrences of [rmsnorm -> fp8_quant -> silu_act] with 4 us gaps each.
	records := timeline.Records{
		Activities: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "rmsnorm_bf16", Start: 100_000, End: 120_000},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "fp8_quant_kernel", Start: 124_000, End: 134_000},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "silu_activation", Start: 138_000, End: 148_000},
			// Heavy GEMM breaks the chain.
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "cutlass_gemm_bf16", Start: 150_000, End: 400_000},
			// Second occurrence.
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "rmsnorm_bf16", Start: 500_000, End: 520_000},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "fp8_quant_kernel", Start: 524_000, End: 534_000},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "silu_activation", Start: 538_000, End: 548_000},
		},
	}

	rep := AnalyzeFusePlanRecords(records, FusePlanOptions{Top: 15})
	if rep.Caveat == "" || !strings.Contains(rep.Caveat, "buffer pointers") {
		t.Fatalf("missing dataflow caveat: %q", rep.Caveat)
	}
	if rep.TotalKernels != 7 {
		t.Fatalf("TotalKernels = %d, want 7", rep.TotalKernels)
	}
	if len(rep.Candidates) != 1 {
		t.Fatalf("len(Candidates) = %d, want 1: %+v", len(rep.Candidates), rep.Candidates)
	}
	c := rep.Candidates[0]
	if c.DataflowStatus != DataflowAdjacentUnverified {
		t.Errorf("DataflowStatus = %q, want %q", c.DataflowStatus, DataflowAdjacentUnverified)
	}
	if c.ChainLen != 3 || c.Occurrences != 2 || c.LaunchReduction != 4 {
		t.Errorf("chain stats = (len=%d occ=%d red=%d), want (3, 2, 4)", c.ChainLen, c.Occurrences, c.LaunchReduction)
	}
	if c.GapEliminationNanos != 16_000 {
		t.Errorf("GapEliminationNanos = %d, want 16000", c.GapEliminationNanos)
	}
	if c.Pattern != "[rmsnorm_bf16 -> fp8_quant_kernel -> silu_activation]" {
		t.Errorf("Pattern = %q", c.Pattern)
	}
	if c.EstimatedTotalSavingsNanos <= c.GapEliminationNanos {
		t.Errorf("EstimatedTotalSavingsNanos = %d, want > GapEliminationNanos (%d)", c.EstimatedTotalSavingsNanos, c.GapEliminationNanos)
	}

	var buf bytes.Buffer
	if err := rep.WriteTable(&buf); err != nil {
		t.Fatalf("WriteTable: %v", err)
	}
	out := buf.String()
	for _, want := range []string{DataflowAdjacentUnverified, "rmsnorm_bf16 -> fp8_quant_kernel -> silu_activation", "-4"} {
		if !strings.Contains(out, want) {
			t.Errorf("table missing %q:\n%s", want, out)
		}
	}
}

func TestAnalyzeFusePlanNeverCrossesCollectiveOrSync(t *testing.T) {
	records := timeline.Records{
		Activities: []timeline.Activity{
			// Single fusible kernel before collective -> must NOT fuse with kernel after collective.
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "residual_add_bf16", Start: 100_000, End: 110_000},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "ncclDevKernel_AllReduce_Sum", Start: 111_000, End: 200_000},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "rmsnorm_bf16", Start: 201_000, End: 210_000},
			// Memcpy barrier breaks chain.
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "memcpy", Name: "cudaMemcpyAsync", Start: 211_000, End: 220_000},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "cast_fp16_to_bf16", Start: 221_000, End: 230_000},
			// Sync barrier breaks chain.
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "synchronization", Name: "cudaStreamSynchronize", Start: 231_000, End: 240_000},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "moe_dispatch_tokens", Start: 241_000, End: 250_000},
			// Custom NVLink all_reduce breaks chain.
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "custom_all_reduce_stage1", Start: 251_000, End: 300_000},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "moe_scatter_add", Start: 301_000, End: 310_000},
		},
	}

	rep := AnalyzeFusePlanRecords(records, FusePlanOptions{})
	if len(rep.Candidates) != 0 {
		t.Fatalf("expected 0 candidates across collective/sync/memcpy barriers, got %d: %+v", len(rep.Candidates), rep.Candidates)
	}
}

func TestAnalyzeFusePlanPreservesCaptureTimeScopeAndRanking(t *testing.T) {
	// Capture a CUDA graph with two scopes:
	// - model.layers.7#1: [residual_add -> rmsnorm -> fp8_quant] (bigger savings, 3 replays -> rank 1)
	// - model.layers.8#1: [cast_bf16 -> silu_act] (smaller savings, 3 replays -> rank 2)
	records := timeline.Records{
		Ranges: []timeline.Range{
			{Journal: "j0", Process: 42, Thread: 1, Name: "model.layers.7#1", Start: 105_000, End: 145_000},
			{Journal: "j0", Process: 42, Thread: 1, Name: "model.layers.8#1", Start: 150_000, End: 185_000},
		},
		Calls: []timeline.Call{
			{Journal: "j0", Domain: "runtime", CallbackID: uint32(cupti.RuntimeCBIDCudaStreamBeginCaptureV10000), Process: 42, Thread: 1, Correlation: 1, Start: 100_000, End: 101_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Process: 42, Thread: 1, Correlation: 2, Start: 110_000, End: 112_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Process: 42, Thread: 1, Correlation: 3, Start: 120_000, End: 122_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Process: 42, Thread: 1, Correlation: 4, Start: 130_000, End: 132_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Process: 42, Thread: 1, Correlation: 5, Start: 155_000, End: 157_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Process: 42, Thread: 1, Correlation: 6, Start: 165_000, End: 167_000},
			{Journal: "j0", Domain: "runtime", CallbackID: uint32(cupti.RuntimeCBIDCudaStreamEndCaptureV10000), Process: 42, Thread: 1, Correlation: 7, Start: 190_000, End: 191_000},
		},
	}

	// Add 3 replays of graph 77.
	for r := 0; r < 3; r++ {
		base := int64(1_000_000 + r*500_000)
		corr := uint32(100 + r)
		records.Calls = append(records.Calls, timeline.Call{
			Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch),
			Process: 42, Thread: 1, Correlation: corr, Start: base, End: base + 1_000,
		})
		records.Activities = append(records.Activities,
			timeline.Activity{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "residual_add", Start: base + 10_000, End: base + 40_000, Correlation: corr, GraphID: 77, GraphNodeID: 10},
			timeline.Activity{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "rmsnorm", Start: base + 45_000, End: base + 85_000, Correlation: corr, GraphID: 77, GraphNodeID: 11},
			timeline.Activity{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "fp8_quant", Start: base + 90_000, End: base + 120_000, Correlation: corr, GraphID: 77, GraphNodeID: 12},
			timeline.Activity{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "cast_bf16", Start: base + 125_000, End: base + 135_000, Correlation: corr, GraphID: 77, GraphNodeID: 13},
			timeline.Activity{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "silu_act", Start: base + 137_000, End: base + 147_000, Correlation: corr, GraphID: 77, GraphNodeID: 14},
		)
	}

	rep := AnalyzeFusePlanRecords(records, FusePlanOptions{Top: 15})
	if len(rep.Candidates) != 2 {
		t.Fatalf("len(Candidates) = %d, want 2: %+v", len(rep.Candidates), rep.Candidates)
	}
	if rep.Candidates[0].Rank != 1 || rep.Candidates[0].Scope != "model.layers.7#1" {
		t.Errorf("rank 1 = (%d, %q), want (1, model.layers.7#1)", rep.Candidates[0].Rank, rep.Candidates[0].Scope)
	}
	if rep.Candidates[0].LaunchReduction != 6 {
		t.Errorf("rank 1 LaunchReduction = %d, want 6", rep.Candidates[0].LaunchReduction)
	}
	if rep.Candidates[1].Rank != 2 || rep.Candidates[1].Scope != "model.layers.8#1" {
		t.Errorf("rank 2 = (%d, %q), want (2, model.layers.8#1)", rep.Candidates[1].Rank, rep.Candidates[1].Scope)
	}
	if rep.Candidates[1].LaunchReduction != 3 {
		t.Errorf("rank 2 LaunchReduction = %d, want 3", rep.Candidates[1].LaunchReduction)
	}
	if rep.Candidates[0].EstimatedTotalSavingsNanos <= rep.Candidates[1].EstimatedTotalSavingsNanos {
		t.Errorf("expected rank 1 savings (%d) > rank 2 savings (%d)",
			rep.Candidates[0].EstimatedTotalSavingsNanos, rep.Candidates[1].EstimatedTotalSavingsNanos)
	}
}

func TestAnalyzeFusePlanPointerVerifiedAndTopLimit(t *testing.T) {
	// Pprof-based capture where two adjacent kernels carry identical buffer pointer labels.
	makeSample := func(name, buf string, start, end uint64, id uint64) *profile.Sample {
		fn := &profile.Function{ID: id, Name: name}
		loc := &profile.Location{ID: id, Line: []profile.Line{{Function: fn}}}
		return &profile.Sample{
			Location: []*profile.Location{loc},
			Value:    []int64{int64(end - start)},
			Label: map[string][]string{
				"buffer": {buf},
			},
			NumLabel: map[string][]int64{
				"stream": {7},
				"start":  {int64(start)},
				"end":    {int64(end)},
			},
		}
	}
	s1 := makeSample("moe_dispatch_tokens", "0x7f000100", 10_000, 25_000, 1)
	s2 := makeSample("moe_scatter_add", "0x7f000100", 28_000, 40_000, 2)
	cap := &obsprofcore.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample:     []*profile.Sample{s1, s2},
			Location:   []*profile.Location{s1.Location[0], s2.Location[0]},
			Function:   []*profile.Function{s1.Location[0].Line[0].Function, s2.Location[0].Line[0].Function},
		},
	}

	rep, err := AnalyzeFusePlan(cap, FusePlanOptions{Top: 1})
	if err != nil {
		t.Fatalf("AnalyzeFusePlan: %v", err)
	}
	if len(rep.Candidates) != 1 {
		t.Fatalf("len(Candidates) = %d, want 1", len(rep.Candidates))
	}
	if rep.Candidates[0].DataflowStatus != DataflowPointerVerified {
		t.Errorf("DataflowStatus = %q, want %q", rep.Candidates[0].DataflowStatus, DataflowPointerVerified)
	}
	if rep.Candidates[0].Categories[0] != "moe" || rep.Candidates[0].Categories[1] != "moe" {
		t.Errorf("Categories = %v, want [moe moe]", rep.Candidates[0].Categories)
	}
}

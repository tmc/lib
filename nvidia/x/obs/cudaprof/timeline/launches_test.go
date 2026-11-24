package timeline

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
)

func TestAnalyzeLaunchesBreakdown(t *testing.T) {
	records := Records{
		Calls: []Call{
			// Outside window (before 1_000_000)
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 1, Start: 100_000, End: 105_000},
			// Non-launch API inside window (must be ignored)
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuCtxSynchronize), Correlation: 2, Start: 1_050_000, End: 1_060_000},
			// Launch APIs inside window [1_000_000, 2_000_000]
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 10, Start: 1_100_000, End: 1_110_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 11, Start: 1_200_000, End: 1_210_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 12, Start: 1_300_000, End: 1_305_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 13, Start: 1_400_000, End: 1_405_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernelEx), Correlation: 14, Start: 1_500_000, End: 1_505_000},
			{Journal: "j0", Domain: "runtime", CallbackID: uint32(cupti.RuntimeCBIDCudaLaunchKernelV7000), Correlation: 15, Start: 1_600_000, End: 1_605_000},
		},
		Activities: []Activity{
			// Outside window
			{Journal: "j0", Subtype: "kernel", Name: "warmup_kernel", Start: 110_000, End: 120_000, Correlation: 1},
			// Non-kernel activity (must not count as kernel)
			{Journal: "j0", Subtype: "memcpy", Name: "HtoD", Start: 1_150_000, End: 1_160_000, Correlation: 99},
			// Graphed kernels: 2 via GraphID != 0, 1 via graph-launch correlation attribution
			{Journal: "j0", Subtype: "kernel", Name: "decode_attn", Start: 1_115_000, End: 1_135_000, Correlation: 10, GraphID: 7},
			{Journal: "j0", Subtype: "kernel", Name: "decode_ffn", Start: 1_135_000, End: 1_165_000, Correlation: 10, GraphID: 7},
			{Journal: "j0", Subtype: "kernel", Name: "decode_norm", Start: 1_215_000, End: 1_225_000, Correlation: 11, GraphID: 0},
			// Eager kernels: 2x prefill_gemm, 1x prefill_norm, 1x rope_kernel
			{Journal: "j0", Subtype: "kernel", Name: "prefill_gemm", Start: 1_310_000, End: 1_360_000, Correlation: 12},
			{Journal: "j0", Subtype: "kernel", Name: "prefill_gemm", Start: 1_410_000, End: 1_480_000, Correlation: 13},
			{Journal: "j0", Subtype: "kernel", Name: "prefill_norm", Start: 1_510_000, End: 1_530_000, Correlation: 14},
			{Journal: "j0", Subtype: "kernel", Name: "rope_kernel", Start: 1_610_000, End: 1_620_000, Correlation: 15},
		},
	}

	got := AnalyzeLaunches(records, LaunchOptions{
		Keep:        func(start, end int64) bool { return start >= 1_000_000 && end <= 2_000_000 },
		WindowNanos: 1_000_000, // 1ms
		Top:         2,
	})

	if got.SpanNanos != 1_000_000 {
		t.Errorf("SpanNanos = %d, want 1000000", got.SpanNanos)
	}
	if got.TotalLaunchCalls != 6 {
		t.Fatalf("TotalLaunchCalls = %d, want 6", got.TotalLaunchCalls)
	}
	if math.Abs(got.LaunchCallsPerSec-6000) > 1e-6 {
		t.Errorf("LaunchCallsPerSec = %v, want 6000", got.LaunchCallsPerSec)
	}
	if got.GraphReplays != 2 {
		t.Errorf("GraphReplays = %d, want 2", got.GraphReplays)
	}
	if math.Abs(got.GraphReplayFraction-(2.0/6.0)) > 1e-6 {
		t.Errorf("GraphReplayFraction = %v, want %v", got.GraphReplayFraction, 2.0/6.0)
	}

	wantAPIs := []LaunchAPICount{
		{API: "cuGraphLaunch", Count: 2},
		{API: "cuLaunchKernel", Count: 2},
		{API: "cuLaunchKernelEx", Count: 1},
		{API: "cudaLaunchKernel", Count: 1},
	}
	if len(got.APICalls) != len(wantAPIs) {
		t.Fatalf("APICalls = %+v, want %+v", got.APICalls, wantAPIs)
	}
	for i := range wantAPIs {
		if got.APICalls[i] != wantAPIs[i] {
			t.Errorf("APICalls[%d] = %+v, want %+v", i, got.APICalls[i], wantAPIs[i])
		}
	}

	if got.GraphKernels.Count != 3 || got.GraphKernels.TotalNanos != 60_000 {
		t.Errorf("GraphKernels = %+v, want {Count:3 TotalNanos:60000}", got.GraphKernels)
	}
	if got.EagerKernels.Count != 4 || got.EagerKernels.TotalNanos != 150_000 {
		t.Errorf("EagerKernels = %+v, want {Count:4 TotalNanos:150000}", got.EagerKernels)
	}

	if len(got.TopEagerKernels) != 2 {
		t.Fatalf("len(TopEagerKernels) = %d, want 2: %+v", len(got.TopEagerKernels), got.TopEagerKernels)
	}
	if got.TopEagerKernels[0].Kernel != "prefill_gemm" || got.TopEagerKernels[0].Count != 2 || got.TopEagerKernels[0].TotalNanos != 120_000 || got.TopEagerKernels[0].MeanNanos != 60_000 || math.Abs(got.TopEagerKernels[0].EagerLaunchPct-50.0) > 1e-6 {
		t.Errorf("TopEagerKernels[0] = %+v, want prefill_gemm count=2 total=120000 mean=60000 pct=50", got.TopEagerKernels[0])
	}
	// Tie-break by TotalNanos: prefill_norm (20_000) beats rope_kernel (10_000).
	if got.TopEagerKernels[1].Kernel != "prefill_norm" || got.TopEagerKernels[1].Count != 1 || got.TopEagerKernels[1].TotalNanos != 20_000 {
		t.Errorf("TopEagerKernels[1] = %+v, want prefill_norm count=1 total=20000", got.TopEagerKernels[1])
	}
}

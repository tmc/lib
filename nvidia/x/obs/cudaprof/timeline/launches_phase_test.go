package timeline

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
)

func TestAnalyzeLaunchesPhaseMixedEagerPrefillGraphedDecode(t *testing.T) {
	records := Records{
		Calls: []Call{
			// Decode graph replay #1 (corr 10)
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 10, Start: 1_000_000, End: 1_005_000},
			// Decode graph replay #2 (corr 11)
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 11, Start: 1_500_000, End: 1_505_000},
			// Eager prefill burst launches (corr 20..24)
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 20, Start: 2_000_000, End: 2_002_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 21, Start: 2_060_000, End: 2_062_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 22, Start: 2_120_000, End: 2_122_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 23, Start: 2_180_000, End: 2_182_000},
			// Staging memcpy #1 before 2-shot all-reduce: present as BOTH host call and device activity (corr 30 -> must deduplicate to 1)
			{Journal: "j0", Domain: "runtime", CallbackID: uint32(cupti.RuntimeCBIDCudaMemcpyAsyncV3020), Correlation: 30, Start: 2_210_000, End: 2_215_000},
			// 2-shot custom all-reduce kernel launch (corr 24)
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 24, Start: 2_220_000, End: 2_222_000},
			// Staging memcpy #2 after 2-shot all-reduce: host-only cuMemcpyDtoDAsync (corr 31 -> must count as 1)
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuMemcpyDtoDAsyncV2), Correlation: 31, Start: 2_295_000, End: 2_300_000},
		},
		Activities: []Activity{
			// Unrelated HtoD memcpy far from any collective (>500us away)
			{Journal: "j0", Device: 0, Subtype: "memcpy", Name: "HtoD", Start: 100_000, End: 110_000, Correlation: 99},

			// Decode graph replay #1 (4 kernels, 100_000 ns total)
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "BatchDecodeWithPagedKVCacheKernel", Start: 1_010_000, End: 1_040_000, Correlation: 10, GraphID: 7},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "nvjet_bf16_16x64_gemm", Start: 1_040_000, End: 1_060_000, Correlation: 10, GraphID: 7},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "rmsnorm_kernel", Start: 1_060_000, End: 1_070_000, Correlation: 10, GraphID: 7},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "custom_all_reduce_2shot_bf16", Start: 1_070_000, End: 1_110_000, Correlation: 10, GraphID: 7},

			// Decode graph replay #2 (4 kernels, 100_000 ns total)
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "BatchDecodeWithPagedKVCacheKernel", Start: 1_510_000, End: 1_540_000, Correlation: 11, GraphID: 7},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "nvjet_bf16_16x64_gemm", Start: 1_540_000, End: 1_560_000, Correlation: 11, GraphID: 7},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "rmsnorm_kernel", Start: 1_560_000, End: 1_570_000, Correlation: 11, GraphID: 7},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "custom_all_reduce_2shot_bf16", Start: 1_570_000, End: 1_610_000, Correlation: 11, GraphID: 7},

			// Eager prefill burst (5 kernels, 250_000 ns total; neutral kernels inherit prefill)
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "BatchPrefillWithPagedKVCacheKernel", Start: 2_010_000, End: 2_060_000, Correlation: 20},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "nvjet_bf16_128x256_gemm", Start: 2_065_000, End: 2_145_000, Correlation: 21, Grid: [3]int{256, 2, 1}},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "rmsnorm_kernel", Start: 2_150_000, End: 2_170_000, Correlation: 22},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "rotary_embedding_kernel", Start: 2_185_000, End: 2_205_000, Correlation: 23},
			// Staging memcpy #1 device activity (corr 30, deduplicated with host Call corr 30)
			{Journal: "j0", Device: 0, Subtype: "memcpy", Name: "DtoD", Start: 2_215_000, End: 2_220_000, Correlation: 30},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "custom_all_reduce_2shot_bf16", Start: 2_225_000, End: 2_305_000, Correlation: 24},
		},
	}

	got := AnalyzeLaunches(records, LaunchOptions{})
	if len(got.Phases) != 2 {
		t.Fatalf("len(Phases) = %d, want 2 (prefill, decode): %+v", len(got.Phases), got.Phases)
	}

	pf := got.PhaseStats(PhasePrefill)
	if pf.GraphedKernels != 0 || pf.EagerKernels != 5 || pf.GraphReplays != 0 || pf.MemcpyAround2Shot != 2 {
		t.Errorf("prefill = %+v, want graphed=0 eager=5 replays=0 memcpy_around_2shot=2", pf)
	}
	if pf.GPUNanos != 250_000 || math.Abs(pf.GPUMS-0.250) > 1e-6 {
		t.Errorf("prefill GPU = (%d ns, %v ms), want (250000, 0.25)", pf.GPUNanos, pf.GPUMS)
	}

	dc := got.PhaseStats(PhaseDecode)
	if dc.GraphedKernels != 8 || dc.EagerKernels != 0 || dc.GraphReplays != 2 || dc.MemcpyAround2Shot != 0 {
		t.Errorf("decode = %+v, want graphed=8 eager=0 replays=2 memcpy_around_2shot=0", dc)
	}
	if dc.GPUNanos != 200_000 || math.Abs(dc.GPUMS-0.200) > 1e-6 {
		t.Errorf("decode GPU = (%d ns, %v ms), want (200000, 0.20)", dc.GPUNanos, dc.GPUMS)
	}
}

func TestAnalyzeLaunchesPhaseBreakablePrefillGraph(t *testing.T) {
	// Baseline: eager prefill (20 eager kernels + 4 staging memcpys around 2-shot all-reduces).
	var eagerRecs Records
	ts := int64(1_000_000)
	for i := range 20 {
		corr := uint32(100 + i)
		name := "rmsnorm_kernel"
		switch i % 5 {
		case 0:
			name = "fa4_prefill_fwd_kernel"
		case 1:
			name = "cutlass_gemm_128x128_bf16"
		case 4:
			name = "all_reduce_2shot_pull_kernel"
			// Staging memcpy immediately before every 2-shot all-reduce.
			mcCorr := uint32(500 + i)
			eagerRecs.Calls = append(eagerRecs.Calls, Call{
				Journal: "j0", Domain: "runtime", CallbackID: uint32(cupti.RuntimeCBIDCudaMemcpyAsyncV3020),
				Correlation: mcCorr, Start: ts - 5_000, End: ts - 2_000,
			})
			eagerRecs.Activities = append(eagerRecs.Activities, Activity{
				Journal: "j0", Device: 0, Subtype: "memcpy", Name: "DtoD",
				Start: ts - 2_000, End: ts, Correlation: mcCorr,
			})
		}
		eagerRecs.Calls = append(eagerRecs.Calls, Call{
			Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel),
			Correlation: corr, Start: ts, End: ts + 2_000,
		})
		eagerRecs.Activities = append(eagerRecs.Activities, Activity{
			Journal: "j0", Device: 0, Subtype: "kernel", Name: name,
			Start: ts + 5_000, End: ts + 45_000, Correlation: corr,
		})
		ts += 60_000
	}

	// Breakable prefill graph: 19 kernels replayed inside 1 CUDA graph + 1 eager boundary kernel;
	// 0 staging memcpys around 2-shot all-reduces.
	var graphedRecs Records
	graphedRecs.Calls = append(graphedRecs.Calls,
		Call{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 1, Start: 1_000_000, End: 1_002_000},
		Call{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 2, Start: 1_050_000, End: 1_055_000},
	)
	graphedRecs.Activities = append(graphedRecs.Activities, Activity{
		Journal: "j0", Device: 0, Subtype: "kernel", Name: "prefill_prepare_metadata",
		Start: 1_005_000, End: 1_025_000, Correlation: 1,
	})
	gts := int64(1_060_000)
	for i := range 19 {
		name := "rmsnorm_kernel"
		switch i % 5 {
		case 0:
			name = "fa4_prefill_fwd_kernel"
		case 1:
			name = "cutlass_gemm_128x128_bf16"
		case 4:
			name = "all_reduce_2shot_pull_kernel"
		}
		graphedRecs.Activities = append(graphedRecs.Activities, Activity{
			Journal: "j0", Device: 0, Subtype: "kernel", Name: name,
			Start: gts, End: gts + 40_000, Correlation: 2, GraphID: 42,
		})
		gts += 40_000
	}

	eagerOut := AnalyzeLaunches(eagerRecs, LaunchOptions{})
	graphedOut := AnalyzeLaunches(graphedRecs, LaunchOptions{})

	eagerPF := eagerOut.PhaseStats(PhasePrefill)
	graphedPF := graphedOut.PhaseStats(PhasePrefill)

	if eagerPF.EagerKernels != 20 || eagerPF.GraphedKernels != 0 || eagerPF.MemcpyAround2Shot != 4 {
		t.Fatalf("eager prefill = %+v, want eager=20 graphed=0 memcpy_around_2shot=4", eagerPF)
	}
	if graphedPF.EagerKernels != 1 || graphedPF.GraphedKernels != 19 || graphedPF.GraphReplays != 1 || graphedPF.MemcpyAround2Shot != 0 {
		t.Fatalf("graphed prefill = %+v, want eager=1 graphed=19 replays=1 memcpy_around_2shot=0", graphedPF)
	}

	dropPct := float64(eagerPF.EagerKernels-graphedPF.EagerKernels) * 100 / float64(eagerPF.EagerKernels)
	if dropPct < 90.0 {
		t.Errorf("eager prefill launch drop = %.1f%%, want >= 90%%", dropPct)
	}
}

func TestAnalyzeLaunchesPhaseNVTXHintsAndOpaqueReplay(t *testing.T) {
	records := Records{
		Ranges: []Range{
			{Journal: "j0", Process: 100, Thread: 1, Name: `cudaprof:v1 {"phase":"prefill","step":0}`, Start: 1_000_000, End: 1_200_000},
			{Journal: "j0", Process: 100, Thread: 1, Name: "sglang/forward_decode", Start: 2_000_000, End: 2_200_000},
		},
		Calls: []Call{
			// Generic eager kernel inside NVTX prefill range
			{Journal: "j0", Process: 100, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 1, Start: 1_010_000, End: 1_015_000},
			// Opaque decode graph replay inside NVTX decode range (0 inner kernels)
			{Journal: "j0", Process: 100, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 2, Start: 2_010_000, End: 2_015_000},
			// Unclassified eager kernel outside any NVTX range (>2ms later)
			{Journal: "j0", Process: 100, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 3, Start: 6_000_000, End: 6_005_000},
		},
		Activities: []Activity{
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "generic_op_a", Start: 1_020_000, End: 1_120_000, Correlation: 1},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "generic_op_unknown", Start: 6_010_000, End: 6_060_000, Correlation: 3},
		},
	}

	got := AnalyzeLaunches(records, LaunchOptions{})
	if len(got.Phases) != 3 {
		t.Fatalf("len(Phases) = %d, want 3 (prefill, decode, unknown): %+v", len(got.Phases), got.Phases)
	}
	if pf := got.PhaseStats(PhasePrefill); pf.EagerKernels != 1 || pf.GPUNanos != 100_000 {
		t.Errorf("prefill = %+v, want eager=1 gpu_nanos=100000", pf)
	}
	if dc := got.PhaseStats(PhaseDecode); dc.GraphReplays != 1 || dc.GraphedKernels != 0 {
		t.Errorf("decode = %+v, want replays=1 graphed=0", dc)
	}
	if un := got.PhaseStats(PhaseUnknown); un.EagerKernels != 1 || un.GPUNanos != 50_000 {
		t.Errorf("unknown = %+v, want eager=1 gpu_nanos=50000", un)
	}
}

func TestAnalyzeLaunchesPhaseBurstSplitting(t *testing.T) {
	records := Records{
		Calls: []Call{
			// Eager prefill burst
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 1, Start: 1_000_000, End: 1_002_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 2, Start: 1_030_000, End: 1_032_000},
			// Back-to-back eager decode burst (strong decode kernel splits burst)
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 3, Start: 1_060_000, End: 1_062_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 4, Start: 1_090_000, End: 1_092_000},
			// >2ms gap -> separate unclassified burst
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 5, Start: 4_000_000, End: 4_002_000},
		},
		Activities: []Activity{
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "prefill_attn", Start: 1_005_000, End: 1_025_000, Correlation: 1},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "rmsnorm_kernel", Start: 1_035_000, End: 1_055_000, Correlation: 2},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "paged_attention_v2", Start: 1_065_000, End: 1_085_000, Correlation: 3},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "silu_and_mul_kernel", Start: 1_095_000, End: 1_115_000, Correlation: 4},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "standalone_helper", Start: 4_005_000, End: 4_025_000, Correlation: 5},
		},
	}

	got := AnalyzeLaunches(records, LaunchOptions{})
	if pf := got.PhaseStats(PhasePrefill); pf.EagerKernels != 2 || pf.GPUNanos != 40_000 {
		t.Errorf("prefill = %+v, want eager=2 gpu_nanos=40000", pf)
	}
	if dc := got.PhaseStats(PhaseDecode); dc.EagerKernels != 2 || dc.GPUNanos != 40_000 {
		t.Errorf("decode = %+v, want eager=2 gpu_nanos=40000", dc)
	}
	if un := got.PhaseStats(PhaseUnknown); un.EagerKernels != 1 || un.GPUNanos != 20_000 {
		t.Errorf("unknown = %+v, want eager=1 gpu_nanos=20000", un)
	}
}

func TestAnalyzeLaunchesPhaseBreakablePrefillInterleavedEager(t *testing.T) {
	// Simulate a breakable prefill step:
	//   - 1 eager setup kernel immediately before prefill segment replay #1
	//   - prefill segment graph replay #1 (large-M GEMM + rmsnorm)
	//   - 2 eager attention/helper kernels bracketed between replay #1 and #2
	//     (names without explicit "prefill"/"varlen" markers, like flash_fwd_kernel)
	//   - prefill segment graph replay #2 (large-M GEMM + rmsnorm)
	//   - 1 eager epilogue kernel immediately after replay #2
	//   - 1 unrelated standalone kernel > 5 ms later (must remain unknown)
	records := Records{
		Calls: []Call{
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 1, Start: 1_000_000, End: 1_002_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 2, Start: 1_050_000, End: 1_055_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 3, Start: 1_200_000, End: 1_202_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 4, Start: 1_260_000, End: 1_262_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 5, Start: 1_320_000, End: 1_325_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 6, Start: 1_500_000, End: 1_502_000},
			{Journal: "j0", Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 7, Start: 8_000_000, End: 8_002_000},
		},
		Activities: []Activity{
			// Eager setup immediately before prefill replay #1
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "prepare_slot_mapping", Start: 1_005_000, End: 1_025_000, Correlation: 1},
			// Prefill segment replay #1
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "cutlass_gemm_128x256_bf16", Start: 1_060_000, End: 1_140_000, Correlation: 2, GraphID: 10},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "rmsnorm_kernel", Start: 1_140_000, End: 1_180_000, Correlation: 2, GraphID: 10},
			// Eager attention + helper bracketed between prefill replays #1 and #2
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "flash_fwd_kernel", Start: 1_205_000, End: 1_255_000, Correlation: 3},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "attn_output_cast", Start: 1_265_000, End: 1_295_000, Correlation: 4},
			// Prefill segment replay #2
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "cutlass_gemm_128x256_bf16", Start: 1_330_000, End: 1_410_000, Correlation: 5, GraphID: 11},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "rmsnorm_kernel", Start: 1_410_000, End: 1_450_000, Correlation: 5, GraphID: 11},
			// Eager epilogue immediately after prefill replay #2
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "logits_gather_kernel", Start: 1_505_000, End: 1_535_000, Correlation: 6},
			// Distant unrelated kernel (> 6 ms later) stays unknown
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "background_housekeeping", Start: 8_005_000, End: 8_025_000, Correlation: 7},
		},
	}

	got := AnalyzeLaunches(records, LaunchOptions{})
	pf := got.PhaseStats(PhasePrefill)
	if pf.GraphReplays != 2 || pf.GraphedKernels != 4 || pf.EagerKernels != 4 {
		t.Fatalf("prefill = %+v, want replays=2 graphed=4 eager=4", pf)
	}
	if pf.GPUNanos != 370_000 {
		t.Errorf("prefill GPUNanos = %d, want 370000", pf.GPUNanos)
	}
	un := got.PhaseStats(PhaseUnknown)
	if un.EagerKernels != 1 || un.GPUNanos != 20_000 {
		t.Errorf("unknown = %+v, want eager=1 gpu_nanos=20000", un)
	}
}

package egservecmd

import (
	"fmt"
	"strings"
	"testing"
)

func TestLiveGPUBenchmarkCUDAGeneration(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	iters := srv.buildSimpleKernelStreamIterations(1)
	if len(iters) != 24 {
		t.Fatalf("len(iters) = %d, want 24", len(iters))
	}

	cudaSrc := BuildLiveGPUBenchmarkCUDA(iters, 25, 200)
	for i := range 24 {
		fnName := fmt.Sprintf("cand_%02d_fused_rmsnorm_swiglu_gemv", i)
		if !strings.Contains(cudaSrc, fnName) {
			t.Fatalf("generated CUDA benchmark missing kernel %q", fnName)
		}
	}

	for _, want := range []string{
		"#include <cuda_runtime.h>",
		"#include <stdio.h>",
		"#include <stdlib.h>",
		"#include <math.h>",
		"#include <stdint.h>",
		"cudaGetDeviceProperties(&prop, 0)",
		"cudaEventElapsedTime(&ms, start, stop)",
		"const int warmup_runs = 25;",
		"const int timed_runs = 200;",
		"EG_GPU_JSON:",
		`"iteration":14,"phase":"elide_stage_sync_barrier","executed":false,"skip_reason":"static_barrier_hazard"`,
		`"iteration":15,"phase":"named_barrier_nonuniform","executed":false,"skip_reason":"static_barrier_hazard"`,
		`"iteration":20,"phase":"cp_async_missing_wait_group","executed":false,"skip_reason":"static_barrier_hazard"`,
		"h_ref_07",
	} {
		if !strings.Contains(cudaSrc, want) {
			t.Fatalf("generated CUDA benchmark missing substring %q", want)
		}
	}

	// Ensure unsafe candidates #14, #15, #20 are never launched via <<<1, 256>>>.
	for _, unsafeIdx := range []int{14, 15, 20} {
		launchCall := fmt.Sprintf("cand_%02d_fused_rmsnorm_swiglu_gemv<<<1, 256>>>", unsafeIdx)
		if strings.Contains(cudaSrc, launchCall) {
			t.Fatalf("unsafe candidate #%02d should be skipped, but found launch %q", unsafeIdx, launchCall)
		}
	}
}

func TestLiveGPUApplyBenchmarkOutput(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	iters := srv.buildSimpleKernelStreamIterations(1)

	// Synthetic device output: candidate i takes 40-i us, #08 fails the
	// numerical check, #14, #15 and #20 were not run.
	var stdout strings.Builder
	for _, it := range iters {
		idx := it.Iteration
		switch idx {
		case 14, 15, 20:
			fmt.Fprintf(&stdout, "EG_GPU_JSON:{\"iteration\":%d,\"phase\":%q,\"executed\":false,\"skip_reason\":\"static_barrier_hazard\"}\n", idx, it.Phase)
		case 8:
			fmt.Fprintf(&stdout, "EG_GPU_JSON:{\"iteration\":8,\"phase\":%q,\"executed\":true,\"latency_us\":16.5,\"max_abs_err\":0.0542,\"numeric_ok\":false}\n", it.Phase)
		default:
			fmt.Fprintf(&stdout, "EG_GPU_JSON:{\"iteration\":%d,\"phase\":%q,\"executed\":true,\"latency_us\":%d,\"max_abs_err\":0.000012,\"numeric_ok\":true}\n", idx, it.Phase, 40-idx)
		}
	}

	const prov = "cudaEventElapsedTime (test)"
	updated, meas, err := ApplyLiveGPUBenchmarkOutput(iters, stdout.String(), prov)
	if err != nil {
		t.Fatalf("ApplyLiveGPUBenchmarkOutput: %v", err)
	}
	if len(meas) != 24 || len(updated) != 24 {
		t.Fatalf("len(meas)=%d len(updated)=%d, want 24", len(meas), len(updated))
	}
	if u := updated[0]; u.LatencyUs != 40 || u.HoldoutSpeedup != 1 || u.Measurement != "measured: "+prov {
		t.Fatalf("updated[0] latency=%v speedup=%v measurement=%q", u.LatencyUs, u.HoldoutSpeedup, u.Measurement)
	}
	if u := updated[10]; u.LatencyUs != 30 || u.HoldoutSpeedup != 1.33 {
		t.Fatalf("updated[10] latency=%v speedup=%v, want 30 and 40/30", u.LatencyUs, u.HoldoutSpeedup)
	}
	if !strings.Contains(updated[8].RejectReason, "0.0542") || updated[8].Promoted {
		t.Fatalf("#08 RejectReason=%q Promoted=%v, want the measured error and no promotion", updated[8].RejectReason, updated[8].Promoted)
	}
	for _, i := range []int{14, 15, 20} {
		if u := updated[i]; u.Measurement != MeasurementUnknown || u.LatencyUs != 0 || u.RejectReason == "" || u.Promoted {
			t.Fatalf("skipped #%02d: measurement=%q latency=%v reject=%q promoted=%v", i, u.Measurement, u.LatencyUs, u.RejectReason, u.Promoted)
		}
	}
	// Only the fastest passing candidate is promoted.
	for i, u := range updated {
		if u.Promoted != (i == 23) {
			t.Fatalf("#%02d Promoted=%v, want only #23", i, u.Promoted)
		}
	}
	if last := updated[23]; last.BestIteration != 23 || last.BestLatencyUs != 17 || !strings.Contains(last.InlineAnnotatedText, "latency: 17.00 us") {
		t.Fatalf("#23 best=%d bestLatency=%v text:\n%s", last.BestIteration, last.BestLatencyUs, last.InlineAnnotatedText)
	}
}

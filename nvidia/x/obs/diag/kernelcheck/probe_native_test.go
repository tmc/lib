package kernelcheck

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// vec4Src is vector add in float4 steps with no tail: correct only when
// n % 4 == 0. At any other n its last step reads and writes past n.
const vec4Src = `extern "C" __global__ void __launch_bounds__(128) add_kernel(const float* x, const float* y, float* out, int n) {
	int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
	if (i >= n) return;
	float4 a = *(const float4*)(x + i);
	float4 b = *(const float4*)(y + i);
	*(float4*)(out + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
`

// TestShapeAssumptionsNative checks, on the local GPU, that the probes find
// the float4 kernel's unstated n % 4 == 0 assumption, that stating it gives
// a valid receipt that verifies live, and that the receipt's timing has
// three independent runs.
//
// Run under gpu-lock with CUDA_KERNELCHECK_NATIVE=1.
func TestShapeAssumptionsNative(t *testing.T) {
	if os.Getenv("CUDA_KERNELCHECK_NATIVE") != "1" {
		t.Skip("CUDA_KERNELCHECK_NATIVE=1 required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	nvcc, _ := cudatest.NVCC(t)
	dir := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	compile := func(name, src string) string {
		cu := filepath.Join(dir, name+".cu")
		cb := filepath.Join(dir, name+".cubin")
		if err := os.WriteFile(cu, []byte(src), 0o600); err != nil {
			t.Fatal(err)
		}
		if out, err := exec.CommandContext(ctx, nvcc, "-arch=sm_121a", "-cubin", "-o", cb, cu).CombinedOutput(); err != nil {
			t.Fatalf("nvcc %s: %v\n%s", name, err, out)
		}
		return cb
	}
	plain, vec4 := compile("plain", plainSrc), compile("vec4", vec4Src)
	const n = 1 << 20
	build := func(assume int64) *receipt.Receipt {
		t.Helper()
		var assumes []receipt.ShapeAssumption
		if assume > 0 {
			assumes = []receipt.ShapeAssumption{{Param: "n", MultipleOf: assume}}
		}
		r, err := BuildReceipt(ctx, ReceiptConfig{
			BasePath: plain, CandPath: vec4, Assumes: assumes,
			BaseLaunch: LaunchParams{ElemsPerProgram: 128, Threads: 128},
			CandLaunch: LaunchParams{ElemsPerProgram: 512, Threads: 128},
			Kernel:     "add_kernel", N: n, Warmup: 2, Rounds: 20, MinSpeedup: 0.5, Seed: 1, ToolName: "cudabin",
		})
		if err != nil {
			t.Fatalf("BuildReceipt (assume %d): %v", assume, err)
		}
		return r
	}

	// Unstated: the candidate fails every probe that is not a multiple of 4.
	r := build(0)
	a := r.AssumptionsCheck
	if r.Verdict != receipt.Fail || a == nil || a.Verdict != receipt.Fail || r.Timing != nil {
		t.Fatalf("unstated assumption: verdict %s assumptions %+v timing %v, want FAIL at shape-assumptions with no timing", r.Verdict, a, r.Timing)
	}
	var want []int64
	for _, p := range a.Probes {
		if p%4 != 0 {
			want = append(want, p)
		}
	}
	if !slices.Equal(a.Results.Candidate.Failing, want) || len(a.Results.Baseline.Failing) != 0 {
		t.Fatalf("failing probes: baseline %v candidate %v, want none and %v", a.Results.Baseline.Failing, a.Results.Candidate.Failing, want)
	}
	if !strings.HasPrefix(a.Detail, "unstated assumption: candidate fails at n=") {
		t.Fatalf("detail %q", a.Detail)
	}
	t.Logf("unstated: %s", a.Detail)

	// Stated: the check passes; the baseline's copy of the assumption is
	// reported as not required.
	r = build(4)
	if r.AssumptionsCheck.Verdict != receipt.Pass || r.Timing == nil || len(r.Timing.Runs) != receipt.MinTimingRuns {
		t.Fatalf("stated assumption: assumptions %+v timing %+v", r.AssumptionsCheck, r.Timing)
	}
	for i, run := range r.Timing.Runs {
		t.Logf("run %d: seed %d median %.4f ci95 [%.4f, %.4f] post_parity %d/%d",
			i, run.Seed, run.MedianSpeedup, run.CI95[0], run.CI95[1], run.PostParity.Passed, run.PostParity.Checked)
	}
	baseCubin, err := ReadCubin(plain)
	if err != nil {
		t.Fatal(err)
	}
	candCubin, err := ReadCubin(vec4)
	if err != nil {
		t.Fatal(err)
	}
	rep, err := receipt.Verify(ctx, r, baseCubin, candCubin, VerifierRunner{})
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	if !rep.Agree || rep.AssumptionsCheck != receipt.ClaimReproduced || rep.Timing != receipt.ClaimReproduced {
		t.Fatalf("live verify: agree %v assumptions %s timing %s fields %+v", rep.Agree, rep.AssumptionsCheck, rep.Timing, rep.Fields)
	}
	if !slices.Contains(rep.Info, "baseline: n % 4 == 0 stated but not required (informational)") {
		t.Fatalf("info %q, want the baseline's assumption reported as not required", rep.Info)
	}
}

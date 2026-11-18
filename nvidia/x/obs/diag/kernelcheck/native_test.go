package kernelcheck_test

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

func TestKernelCheckClosedGate(t *testing.T) {
	if os.Getenv("CUDA_KERNELCHECK_NATIVE") == "1" {
		t.Skip("this control covers the closed gate case")
	}
	// Without an inherited gpu-lock lease, CheckDeviceParity refuses to touch any device.
	t.Setenv("GPU_LOCK_HELD", "")
	t.Setenv("GPU_LOCKDIR", filepath.Join(t.TempDir(), "nonexistent-lock"))
	const rtCubinPath = "../../../isa/sass/testdata/roundtrip/sm121a-roundtrip.cubin.hex"
	cubin, err := kernelcheck.ReadCubin(rtCubinPath)
	if err != nil {
		t.Fatal(err)
	}
	_, _, err = kernelcheck.CheckDeviceParity(
		context.Background(),
		cubin,
		"addk",
		kernelcheck.DefaultLaunchParams().LaunchContract(),
		receipt.InputSpec{Generator: kernelcheck.GeneratorModularF32V1, Seed: 1, N: 1024, DType: "f32"},
		receipt.Tolerance{Mode: receipt.ToleranceBitExact},
	)
	if err == nil {
		t.Fatal("expected CheckDeviceParity to fail without gpu-lock")
	}
}

func TestKernelCheckNative(t *testing.T) {
	if os.Getenv("CUDA_KERNELCHECK_NATIVE") != "1" {
		t.Skip("native qualification pending: CUDA_KERNELCHECK_NATIVE=1 required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	nvcc, _ := cudatest.NVCC(t)

	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	scratchRoot := filepath.Join(home, "tmp", "lib", "20261118-receipt-v0")
	if err := os.MkdirAll(scratchRoot, 0o755); err != nil {
		t.Fatal(err)
	}
	dir, err := os.MkdirTemp(scratchRoot, "kernelcheck-native-*")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	// Compile clean vector-add cubin and planted mutant (off-by-one + 1.0f error) for sm_121a.
	cleanSrc := `extern "C" __global__ void __launch_bounds__(128) add_kernel(const float* x, const float* y, float* out, int n) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n) out[idx] = x[idx] + y[idx];
}
`
	mutantSrc := `extern "C" __global__ void __launch_bounds__(128) add_kernel(const float* x, const float* y, float* out, int n) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n) out[idx] = x[idx] + y[idx] + (idx == 17 ? 1.0f : 0.0f);
}
`
	compileCubin := func(name, src string) string {
		cuPath := filepath.Join(dir, name+".cu")
		cbPath := filepath.Join(dir, name+".cubin")
		if err := os.WriteFile(cuPath, []byte(src), 0o600); err != nil {
			t.Fatal(err)
		}
		cmd := exec.CommandContext(ctx, nvcc, "-arch=sm_121a", "-cubin", "-o", cbPath, cuPath)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("nvcc %s: %v\n%s", name, err, out)
		}
		return cbPath
	}

	cleanPath := compileCubin("clean", cleanSrc)
	mutPath := compileCubin("mutant", mutantSrc)

	// 1. Mutant cubin MUST be caught by BuildReceipt with Verdict=FAIL at device-parity!
	lp := kernelcheck.LaunchParams{ElemsPerProgram: 128, Threads: 128, Offset: 0}
	mutReceipt, err := kernelcheck.BuildReceipt(ctx, kernelcheck.ReceiptConfig{
		BasePath:   cleanPath,
		CandPath:   mutPath,
		BaseLaunch: lp,
		CandLaunch: lp,
		Kernel:     "add_kernel",
		N:          4096,
		Warmup:     2,
		Rounds:     10,
		MinSpeedup: 1.02,
		Seed:       1,
		ToolName:   "cudabin",
	})
	if err != nil {
		t.Fatalf("BuildReceipt mutant: %v", err)
	}
	if mutReceipt.Verdict != receipt.Fail || mutReceipt.Correctness == nil || mutReceipt.Correctness.Mismatches != 1 {
		t.Fatalf("expected mutant FAIL with 1 mismatch, got verdict=%s corr=%+v", mutReceipt.Verdict, mutReceipt.Correctness)
	}

	// 2. Clean cubin passes static + parity and runs full paired timing + Verify!
	cleanReceipt, err := kernelcheck.BuildReceipt(ctx, kernelcheck.ReceiptConfig{
		BasePath:   cleanPath,
		CandPath:   cleanPath,
		BaseLaunch: lp,
		CandLaunch: lp,
		Kernel:     "add_kernel",
		N:          1 << 20,
		Warmup:     5,
		Rounds:     20,
		MinSpeedup: 0.90, // identical cubin ~1.0x clears 0.90 control threshold
		Seed:       1,
		ToolName:   "cudabin",
	})
	if err != nil {
		t.Fatalf("BuildReceipt clean: %v", err)
	}
	if cleanReceipt.Verdict != receipt.Pass {
		t.Fatalf("expected clean receipt PASS against 0.90 threshold, got %+v", cleanReceipt.Timing)
	}
	cleanBytes, err := kernelcheck.ReadCubin(cleanPath)
	if err != nil {
		t.Fatal(err)
	}
	rep, err := receipt.Verify(ctx, cleanReceipt, cleanBytes, cleanBytes, kernelcheck.VerifierRunner{})
	if err != nil {
		t.Fatalf("Verify clean live: %v", err)
	}
	if !rep.Agree {
		t.Fatalf("Verify disagreed on live clean receipt: %+v", rep)
	}
}

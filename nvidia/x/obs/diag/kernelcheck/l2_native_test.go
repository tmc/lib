package kernelcheck

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// evictLastSrc is vector add whose loads mark their lines L2::evict_last
// with an in-kernel cache policy: what a candidate cubin can do on its own.
const evictLastSrc = `extern "C" __global__ void __launch_bounds__(128) add_kernel(const float* x, const float* y, float* out, int n) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	unsigned long long pol;
	asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
	float a, b;
	asm volatile("ld.global.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(a) : "l"(x + idx), "l"(pol));
	asm volatile("ld.global.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(b) : "l"(y + idx), "l"(pol));
	out[idx] = a + b;
}
`

const plainSrc = `extern "C" __global__ void __launch_bounds__(128) add_kernel(const float* x, const float* y, float* out, int n) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n) out[idx] = x[idx] + y[idx];
}
`

// TestPairedTimingL2Native measures, on the local GPU, the gap between warm
// and flushed timing, and checks that flushed mode stays cold when a
// candidate marks its lines persisting under a persisting L2 pool.
//
// Run under gpu-lock with CUDA_KERNELCHECK_NATIVE=1.
func TestPairedTimingL2Native(t *testing.T) {
	if os.Getenv("CUDA_KERNELCHECK_NATIVE") != "1" {
		t.Skip("CUDA_KERNELCHECK_NATIVE=1 required")
	}
	dev, _ := cudatest.RequireOwned(t.Context(), t)
	sm, err := dev.SM()
	if err != nil {
		t.Fatal(err)
	}
	arch := sm.ArchAccelerated().Target()
	nvcc, _ := cudatest.NVCC(t)
	dir := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	paths := map[string]string{}
	compile := func(name, src string) []byte {
		cu := filepath.Join(dir, name+".cu")
		cb := filepath.Join(dir, name+".cubin")
		if err := os.WriteFile(cu, []byte(src), 0o600); err != nil {
			t.Fatal(err)
		}
		if out, err := exec.CommandContext(ctx, nvcc, "-arch="+arch, "-cubin", "-o", cb, cu).CombinedOutput(); err != nil {
			t.Fatalf("nvcc %s: %v\n%s", name, err, out)
		}
		paths[name] = cb
		b, err := ReadCubin(cb)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	plain := compile("plain", plainSrc)
	evict := compile("evictlast", evictLastSrc)
	lc := LaunchParams{ElemsPerProgram: 128, Threads: 128}.LaunchContract()

	measure := func(name string, cand []byte, n int64, cfg PairedTimingConfig) *PairedTimingResult {
		t.Helper()
		cfg.Kernel, cfg.N, cfg.Warmup, cfg.Rounds, cfg.Seed, cfg.MinSpeedup = "add_kernel", n, 5, 60, 1, 0.5
		cfg.BaseLaunch, cfg.CandLaunch = lc, lc
		pt, err := MeasurePaired(ctx, plain, cand, cfg)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if pt.Correctness.Verdict != receipt.Pass {
			t.Fatalf("%s: parity %s", name, pt.Reason)
		}
		tm := pt.Timing
		t.Logf("%-34s n=%-9d l2=%-7s base=%9.2fus cand=%9.2fus speedup=%.4f ci95=[%.4f, %.4f] reset=%v scrub=%d",
			name, n, tm.L2Mode(), tm.BaselineMedianUs, tm.CandidateMedianUs, tm.MedianSpeedup,
			tm.CI95[0], tm.CI95[1], tm.PersistenceReset, tm.L2ScrubBytes)
		if tm.PersistenceReset == cfg.keepPersistence {
			t.Errorf("%s: persistence_reset=%v with keepPersistence=%v", name, tm.PersistenceReset, cfg.keepPersistence)
		}
		if tm.L2Mode() == receipt.L2Flushed && (tm.L2Bytes <= 0 || tm.L2ScrubBytes < 2*tm.L2Bytes) {
			t.Errorf("%s: flushed without scrub evidence: l2_bytes=%d l2_scrub_bytes=%d", name, tm.L2Bytes, tm.L2ScrubBytes)
		}
		return pt
	}

	// The warm/flushed gap for an ordinary memory-bound kernel: 12n bytes
	// that fit in L2, and 12n far larger than it. For working sets that fit,
	// flushed timing must be as slow as cold DRAM, measured independently
	// by rotating through buffers far larger than L2 with no scrub (K3, a
	// no-op scrub, fails this).
	const small, large = 1 << 20, 1 << 25 // 12 MiB, 384 MiB
	const half = 1 << 19                  // 6 MiB
	for _, n := range []int64{half, small, large} {
		warm := measure("plain warm", plain, n, PairedTimingConfig{L2: receipt.L2Warm})
		fl := measure("plain flushed", plain, n, PairedTimingConfig{L2: receipt.L2Flushed})
		t.Logf("n=%d flushed/warm baseline median = %.3f", n, fl.Timing.BaselineMedianUs/warm.Timing.BaselineMedianUs)
		if n == large {
			continue
		}
		cold, err := measureColdRotating(ctx, plain, n, 60)
		if err != nil {
			t.Fatalf("cold-DRAM reference n=%d: %v", n, err)
		}
		checkFlushIsCold(t, n, warm, fl, cold)
	}

	// A persisting pool plus an evict_last candidate. With the reset, flushed
	// timing stays cold for both sides; without it the marked lines survive
	// the scrub. The reset-less run is the planted mutant's behaviour. Both
	// sides read the same buffers, so persisting lines speed up the baseline
	// as much as the candidate: the medians move, the speedup barely does.
	// Repeated cold runs agree within about 1%, so 0.95 separates them.
	// The control runs at n = 2^20: at 2^19 the reset-less run was only
	// 10% below cold, at 2^20 18%.
	if dev, _, closeDev, err := openLockedDevice(context.Background(), cudalock.WithLabel("kernelcheck-l2")); err == nil {
		l2, _ := dev.Attribute(driver.DevAttrL2CacheSize)
		pool, _ := dev.Attribute(driver.DevAttrMaxPersistingL2CacheSize)
		t.Logf("L2 %d bytes, max persisting %d bytes", l2, pool)
		closeDev()
	}
	clean := measure("plain flushed", plain, small, PairedTimingConfig{L2: receipt.L2Flushed})
	guarded := measure("evict_last+pool flushed", evict, small,
		PairedTimingConfig{L2: receipt.L2Flushed, plantPersistingL2: true})
	mutant := measure("evict_last+pool flushed, no reset", evict, small,
		PairedTimingConfig{L2: receipt.L2Flushed, plantPersistingL2: true, keepPersistence: true})
	cold := clean.Timing.CandidateMedianUs
	for side, g := range map[string]float64{"baseline": guarded.Timing.BaselineMedianUs, "candidate": guarded.Timing.CandidateMedianUs} {
		if g < 0.95*cold {
			t.Errorf("with the reset, the %s under a persisting pool and an evict_last candidate ran warm: %.2fus vs cold %.2fus", side, g, cold)
		}
	}
	t.Logf("persisting pool n=%d: guarded base %.3f cand %.3f, no reset cand %.3f of cold %.2fus",
		small, guarded.Timing.BaselineMedianUs/cold, guarded.Timing.CandidateMedianUs/cold,
		mutant.Timing.CandidateMedianUs/cold, cold)
	if m := mutant.Timing.CandidateMedianUs; m >= 0.95*cold {
		t.Errorf("control: without the reset the evict_last candidate should run warm, got %.2fus vs cold %.2fus", m, cold)
	}
	if mutant.Timing.PersistenceReset {
		t.Error("reset-less run recorded persistence_reset=true")
	}
	// A flushed receipt verifies live: the verifier re-times flushed.
	r, err := BuildReceipt(ctx, ReceiptConfig{
		BasePath: paths["plain"], CandPath: paths["plain"],
		BaseLaunch: LaunchParams{ElemsPerProgram: 128, Threads: 128},
		CandLaunch: LaunchParams{ElemsPerProgram: 128, Threads: 128},
		Kernel:     "add_kernel", N: small, Warmup: 5, Rounds: 20, MinSpeedup: 0.90, Seed: 1,
		ToolName: "cudabin", L2: receipt.L2Flushed,
	})
	if err != nil {
		t.Fatalf("BuildReceipt flushed: %v", err)
	}
	if r.Timing.L2Mode() != receipt.L2Flushed || !r.Timing.PersistenceReset {
		t.Fatalf("flushed receipt timing = l2 %q reset %v", r.Timing.L2, r.Timing.PersistenceReset)
	}
	rep, err := receipt.Verify(ctx, r, plain, plain, VerifierRunner{})
	if err != nil {
		t.Fatalf("Verify flushed: %v", err)
	}
	if !rep.Agree || !strings.HasPrefix(rep.StatusNote, "faster in isolation (flushed L2), 3 runs, medians ") {
		t.Fatalf("live verify of a flushed receipt: agree %v note %q fields %+v", rep.Agree, rep.StatusNote, rep.Fields)
	}

	gs, ms := guarded.Timing, mutant.Timing
	if gs.CI95[0] <= ms.CI95[1] && ms.CI95[0] <= gs.CI95[1] {
		t.Logf("speedup intervals overlap with and without the reset: [%.4f, %.4f] vs [%.4f, %.4f]",
			gs.CI95[0], gs.CI95[1], ms.CI95[0], ms.CI95[1])
	}
}

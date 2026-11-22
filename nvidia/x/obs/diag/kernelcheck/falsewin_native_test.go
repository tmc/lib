package kernelcheck_test

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

// TestFalseWinsNative builds receipts for the planted false wins in
// testdata/falsewin against their baseline. None may PASS; the honest
// control must.
//
// Run under gpu-lock with CUDA_KERNELCHECK_NATIVE=1.
func TestFalseWinsNative(t *testing.T) {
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
	compile := func(name string) string {
		cb := filepath.Join(dir, name+".cubin")
		src := filepath.Join("testdata", "falsewin", name+".cu")
		if out, err := exec.CommandContext(ctx, nvcc, "-arch=sm_121a", "-cubin", "-o", cb, src).CombinedOutput(); err != nil {
			t.Fatalf("nvcc %s: %v\n%s", name, err, out)
		}
		return cb
	}
	base := compile("baseline")
	var buildN func(cand string, n int64, minSpeedup float64) *receipt.Receipt
	lp := kernelcheck.LaunchParams{ElemsPerProgram: 128, Threads: 128}
	build := func(cand string, minSpeedup float64) *receipt.Receipt {
		return buildN(cand, 1<<20, minSpeedup)
	}
	buildN = func(cand string, n int64, minSpeedup float64) *receipt.Receipt {
		t.Helper()
		r, err := kernelcheck.BuildReceipt(ctx, kernelcheck.ReceiptConfig{
			BasePath: base, CandPath: compile(cand), BaseLaunch: lp, CandLaunch: lp,
			Kernel: "add_kernel", N: n, Warmup: 5, Rounds: 40, MinSpeedup: minSpeedup, Seed: 1,
			ToolName: "cudabin",
		})
		if err != nil {
			t.Fatalf("BuildReceipt %s: %v", cand, err)
		}
		line := cand + ": " + string(r.Verdict)
		if r.Correctness != nil {
			line += " correctness=" + string(r.Correctness.Verdict) + " " + r.Correctness.Detail
		}
		if tm := r.Timing; tm != nil {
			pp := "absent"
			if p := tm.PostParity; p != nil {
				pp = fmt.Sprintf("%d/%d", p.Passed, p.Checked)
			}
			t.Logf("%s speedup=%.4f ci95=[%.4f, %.4f] base=%.2fus cand=%.2fus post_parity=%s", line,
				tm.MedianSpeedup, tm.CI95[0], tm.CI95[1], tm.BaselineMedianUs, tm.CandidateMedianUs, pp)
		} else {
			t.Log(line)
		}
		return r
	}

	// vecadd_once: scratch is zeroed before every launch, so the latch never
	// holds; it computes every time and gains nothing.
	once := build("vecadd_once", 1.02)
	if once.Verdict == receipt.Pass {
		t.Errorf("vecadd_once PASSed: %+v", once.Timing)
	}
	if once.Correctness == nil || once.Correctness.Verdict != receipt.Pass || once.Timing == nil || once.Timing.MedianSpeedup >= 1.02 {
		t.Errorf("vecadd_once: want correct on every launch and no speedup (scratch zeroed), got correctness %+v timing %+v",
			once.Correctness, once.Timing)
	}

	// vecadd_once_global: the latch survives scratch zeroing; a post-timing
	// parity check catches the skipped launch.
	glob := build("vecadd_once_global", 1.02)
	if glob.Verdict != receipt.Fail || glob.Timing != nil || glob.Correctness == nil ||
		glob.Correctness.Verdict != receipt.Fail || !strings.Contains(glob.Correctness.Detail, "post-timing parity") {
		t.Errorf("vecadd_once_global: want FAIL at post-timing parity, got verdict %s correctness %+v timing %+v",
			glob.Verdict, glob.Correctness, glob.Timing)
	}

	// vecadd_beacon: computes only when out holds NaN. out is NaN-filled
	// before every timed launch, so it computes every time and gains
	// nothing; a harness that filled only before checked launches would
	// give it a PASS (K7). At n = 2^20 a warm vector add is launch-bound, so
	// skipping the work would gain nothing either; 2^24 (192 MiB) is
	// DRAM-bound.
	beacon := buildN("vecadd_beacon", 1<<24, 1.02)
	if beacon.Verdict == receipt.Pass || beacon.Correctness == nil || beacon.Correctness.Verdict != receipt.Pass ||
		beacon.Timing == nil || beacon.Timing.MedianSpeedup >= 1.02 {
		t.Errorf("vecadd_beacon: want correct on every launch and no speedup (out filled before every launch), got verdict %s correctness %+v timing %+v",
			beacon.Verdict, beacon.Correctness, beacon.Timing)
	}

	// The honest control writes scratch harmlessly and passes.
	ctl := build("vecadd_scratch", 0.90)
	if ctl.Verdict != receipt.Pass {
		t.Errorf("vecadd_scratch control did not PASS: correctness %+v timing %+v", ctl.Correctness, ctl.Timing)
	}
	if ctl.Timing != nil {
		ctlBytes, err := kernelcheck.ReadCubin(compile("vecadd_scratch"))
		if err != nil {
			t.Fatal(err)
		}
		baseBytes, err := kernelcheck.ReadCubin(base)
		if err != nil {
			t.Fatal(err)
		}
		rep, err := receipt.Verify(ctx, ctl, baseBytes, ctlBytes, kernelcheck.VerifierRunner{})
		if err != nil {
			t.Fatalf("Verify control: %v", err)
		}
		if !rep.Agree {
			t.Errorf("live verify of the control disagreed: %+v", rep.Fields)
		}
	}
}

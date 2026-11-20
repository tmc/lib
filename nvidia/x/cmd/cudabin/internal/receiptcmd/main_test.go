package receiptcmd

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestReceiptCLIFlagsAndStaticFail(t *testing.T) {
	const (
		baseCubin = "../../../testdata/thirdparty/triton_add_scalar.cubin.hex"
		candCubin = "../../../testdata/thirdparty/triton_add_vec4.cubin.hex"
	)

	// 1. Help exits 0.
	var out, errBuf bytes.Buffer
	if code := run([]string{"-h"}, &out, &errBuf); code != 0 {
		t.Fatalf("-h exit = %d, want 0", code)
	}

	// 2. Missing required flags exits 2.
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"-base", baseCubin}, &out, &errBuf); code != 2 {
		t.Fatalf("missing -cand exit = %d, want 2", code)
	}

	// 3. Invalid rounds (< 10) exits 2.
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"-base", baseCubin, "-cand", candCubin, "-rounds", "5"}, &out, &errBuf); code != 2 {
		t.Fatalf("rounds=5 exit = %d, want 2", code)
	}

	// 3b. -n that violates -assume-n-multiple exits 2 before any check runs.
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"-base", baseCubin, "-cand", candCubin, "-n", "20", "-assume-n-multiple", "16"}, &out, &errBuf); code != 2 {
		t.Fatalf("-n 20 -assume-n-multiple 16 exit = %d, want 2", code)
	}

	// 3c. An unknown -l2 mode exits 2 before any check runs.
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"-base", baseCubin, "-cand", candCubin, "-l2", "cold"}, &out, &errBuf); code != 2 {
		t.Fatalf("-l2 cold exit = %d, want 2", code)
	}

	// 4. Candidate failing static contract (4-byte misaligned offset via .launch file,
	//    overridden/confirmed by CLI) exits 1 and writes a valid FAIL receipt!
	dir := t.TempDir()
	candLaunch := filepath.Join(dir, "cand.launch")
	if err := os.WriteFile(candLaunch, []byte("elems_per_program=128\nthreads=128\noffset=4\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	receiptOut := filepath.Join(dir, "fail-receipt.json")

	out.Reset()
	errBuf.Reset()
	code := run([]string{
		"-base", baseCubin,
		"-cand", candCubin,
		"-cand-launch", candLaunch,
		"-assume-n-multiple", "16",
		"-out", receiptOut,
	}, &out, &errBuf)
	if code != 1 {
		t.Fatalf("static-fail candidate exit = %d, want 1 (stderr=%s)", code, errBuf.String())
	}
	raw, err := os.ReadFile(receiptOut)
	if err != nil {
		t.Fatalf("read written FAIL receipt: %v", err)
	}
	r, err := receipt.Parse(raw)
	if err != nil {
		t.Fatalf("Parse FAIL receipt: %v", err)
	}
	if err := r.Validate(); err != nil {
		t.Fatalf("Validate FAIL receipt: %v", err)
	}
	if r.Verdict != receipt.Fail || r.Candidate.Launch.ParamOffset != 4 {
		t.Fatalf("unexpected receipt verdict=%s offset=%d", r.Verdict, r.Candidate.Launch.ParamOffset)
	}
	if got := r.Assumptions(); len(got) != 1 || got[0] != "n % 16 == 0" {
		t.Fatalf("receipt assumptions = %q, want [n %% 16 == 0]", got)
	}
	if !strings.Contains(r.Checks[0].Detail, "LDG.E.128 at add_kernel+0x120") {
		t.Fatalf("expected LDG.E.128 fault PC in static check detail, got %q", r.Checks[0].Detail)
	}

	// 5. Without gpu-lock on a clean candidate, device gates cannot run -> exits 2 (setup error).
	t.Setenv("GPU_LOCK_HELD", "")
	t.Setenv("GPU_LOCKDIR", filepath.Join(dir, "no-lock"))
	out.Reset()
	errBuf.Reset()
	code = run([]string{"-base", baseCubin, "-cand", candCubin}, &out, &errBuf)
	if code != 2 {
		t.Fatalf("missing gpu-lock exit = %d, want 2 (stderr=%s)", code, errBuf.String())
	}
}

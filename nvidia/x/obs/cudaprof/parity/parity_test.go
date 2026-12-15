package parity

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

func TestParseProcFiles(t *testing.T) {
	meminfo := "MemTotal:       131072000 kB\nMemFree:         2000000 kB\nMemAvailable:   16777216 kB\n"
	gotMem, err := parseProcKiB(meminfo, "MemAvailable:")
	if err != nil || gotMem != 16.0 {
		t.Fatalf("MemAvailable = %.2f GiB, err=%v; want 16.00", gotMem, err)
	}
	status := "Name:\tworker\nVmRSS:\t4194304 kB\nRssFile:\t2097152 kB\n"
	gotRss, err := parseProcKiB(status, "RssFile:")
	if err != nil || gotRss != 2.0 {
		t.Fatalf("RssFile = %.2f GiB, err=%v; want 2.00", gotRss, err)
	}
	stat := "12345 (my (cuda) worker) R 1 2 3 4 5 6 100 0 42 0 10 20\n"
	gotFlt, err := parseProcStatMajFlt(stat)
	if err != nil || gotFlt != 42 {
		t.Fatalf("majflt = %d, err=%v; want 42", gotFlt, err)
	}
}

func TestValidateReceiptRejectsMTimeAndMismatch(t *testing.T) {
	p := ValidateReceipt(&Receipt{
		ParityInput: diff.ParityInput{
			BinarySHA256: "b1", PromptSHA256: "p1", CaptureSHA256: "c1",
			Passed: true, MTimeOnly: true,
		},
	}, "b1", "p1", "c1", true)
	if p.Passed {
		t.Fatal("expected mtime-only receipt to be rejected in strict mode")
	}

	p = ValidateReceipt(&Receipt{
		ParityInput: diff.ParityInput{
			BinarySHA256: "wrong", PromptSHA256: "p1", CaptureSHA256: "c1", Passed: true,
		},
	}, "b1", "p1", "c1", true)
	if p.Passed {
		t.Fatal("expected binary_sha256 mismatch to fail closed")
	}

	p = ValidateReceipt(&Receipt{
		ParityInput: diff.ParityInput{
			BinarySHA256: "b1", PromptSHA256: "p1", CaptureSHA256: "c1", Passed: true,
		},
	}, "b1", "p1", "c1", true)
	if !p.Passed || p.Status != diff.StatusMeasured {
		t.Fatalf("expected valid receipt to pass, got %+v", p)
	}
}

func TestRecordAndDiffEndToEnd(t *testing.T) {
	dir := t.TempDir()
	binFile := filepath.Join(dir, "worker")
	capFile := filepath.Join(dir, "capture.bin")
	if err := os.WriteFile(binFile, []byte("binary-v2"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(capFile, []byte("capture-v2"), 0o600); err != nil {
		t.Fatal(err)
	}
	binHash, _ := SHA256File(binFile)
	capHash, _ := SHA256File(capFile)
	prompt := []byte("hello parity")
	promptHash := SHA256Bytes(prompt)

	d, cand := RecordAndDiff(t, nil, nil, Config{
		BinaryPath:        binFile,
		CapturePath:       capFile,
		PromptData:        prompt,
		GitSHA:            "deadbeef",
		UnifiedMemory:     true,
		DisableMemSampler: true,
		RequireFinalize:   true,
		FinalizeFunc:      func() bool { return true },
	}, func() (*diff.Snapshot, *Receipt, error) {
		return &diff.Snapshot{
			Memory: diff.MemoryInput{
				MinMemAvailStatus: diff.StatusMeasured, MinMemAvailGiB: 12.0,
				RssFileStatus: diff.StatusMeasured, MajFltStatus: diff.StatusMeasured,
				TopAllocsStatus: diff.StatusMeasured,
			},
		}, &Receipt{
			ParityInput: diff.ParityInput{
				BinarySHA256: binHash, PromptSHA256: promptHash, CaptureSHA256: capHash,
				Passed: true,
			},
			ProcessWallMS: 123.4,
		}, nil
	})

	if got := ExitCode(d); got != diff.ExitOK {
		t.Fatalf("ExitCode = %d, want %d; diff=%+v", got, diff.ExitOK, d)
	}
	if cand.ProcessWallMS == nil || *cand.ProcessWallMS < 123.4 {
		t.Fatalf("ProcessWallMS = %v, want >= 123.4", cand.ProcessWallMS)
	}
	args := CaptureArgs(Config{CapturePath: capFile})
	if len(args) != 3 || args[0] != "--preset=parity" {
		t.Fatalf("unexpected CaptureArgs: %v", args)
	}
}

func TestRenderAgentErgonomicsFixes(t *testing.T) {
	longSrc := "nvidia/x/inference/engines/deepseek_v3/kernels/very_long_directory_name/mla_decode_paged_kv_attention_sm121a.cu:1428"
	d := &diff.Diff{
		Mode: "2way", ExitCode: diff.ExitOK, GitSHA: "abc1234",
		GitDirty: true, OverrideFlags: []string{"--allow-withheld"},
		Gates: []diff.Gate{
			{Name: "parity", Status: diff.GatePass, ValueStatus: diff.StatusMeasured},
			{Name: "telemetry", Status: diff.GateUnmeasured, ValueStatus: diff.StatusUnmeasured, HowToMeasure: "run with --preset=parity"},
		},
		Memory: diff.MemorySnapshot{
			MinMemAvailStatus: diff.StatusUnmeasured, RssFileStatus: diff.StatusUnmeasured, MajFltStatus: diff.StatusUnmeasured,
		},
		Counterfactuals: []diff.Counterfactual{
			{ID: "cf1", Kind: "op_gap", Summary: "fuse rmsnorm into gemm", CeilingMS: -12.5, Disjoint: true, Source: longSrc, VerifyAction: "go test ./kernels -run TestMLA"},
			{ID: "cf2", Kind: "launch_tax", Summary: "enable cuda graphs", CeilingMS: -4.0, Disjoint: true, Source: "engine/graph.go:88"},
			{ID: "cf3", Kind: "memcpy", Summary: "pin host buffer", CeilingMS: -1.5, Disjoint: true, Source: "engine/mem.go:42"},
		},
	}

	if got := ExitCode(d); got != diff.ExitBlocked {
		t.Fatalf("ExitCode with GitDirty+OverrideFlags = %d, want %d", got, diff.ExitBlocked)
	}
	out := RenderAgent(d, RenderOptions{})
	if lines := strings.Split(strings.TrimSuffix(out, "\n"), "\n"); len(lines) > MaxAgentLines {
		t.Fatalf("RenderAgent exceeded %d lines: got %d", MaxAgentLines, len(lines))
	}
	for _, want := range []string{
		"REJECTED [GIT_DIRTY=true]",
		"REJECTED [OVERRIDE_FLAGS=--allow-withheld]",
		"UNMEASURED (BLIND_SPOT): gate.telemetry [NOT A PASS] | HOW_TO_MEASURE:",
		"UNMEASURED (BLIND_SPOT): memory.min_mem_avail,rss_file_delta,maj_flt [NOT A PASS]",
		"exit=4 (BLOCKED)",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in RenderAgent output:\n%s", want, out)
		}
	}
	if strings.Contains(out, ".pprof") {
		t.Errorf("invented placeholder .pprof in RenderAgent output:\n%s", out)
	}

	d.GitDirty = false
	d.OverrideFlags = nil
	outOK := RenderAgent(d, RenderOptions{})
	for _, want := range []string{
		"exit=0 (OK)",
		"[1] ACTION: fuse rmsnorm into gemm",
		"where: source=" + longSrc,
		"[2] QUEUE (do not edit until [1] verified):",
		"[3] QUEUE (do not edit until [1] verified):",
	} {
		if !strings.Contains(outOK, want) {
			t.Errorf("missing %q in unblocked RenderAgent output:\n%s", want, outOK)
		}
	}
	if strings.Contains(outOK, ".pprof") {
		t.Errorf("invented placeholder .pprof in unblocked output:\n%s", outOK)
	}

	for i := 0; i < 100; i++ {
		d.Ops = append(d.Ops, diff.OpDelta{MatchTier: "nvtx", Key: "op_many", CandKernel: "kernel_many", Source: longSrc})
	}
	capped := RenderAgent(d, RenderOptions{})
	if lines := strings.Split(strings.TrimSuffix(capped, "\n"), "\n"); len(lines) > MaxAgentLines {
		t.Fatalf("capped RenderAgent exceeded %d lines: got %d", MaxAgentLines, len(lines))
	}
	if !strings.Contains(capped, "where: source="+longSrc) {
		t.Fatalf("source was truncated or dropped under line cap:\n%s", capped)
	}

	// Unmeasured parity must fail closed to ExitBlocked (4) and emit FIX BLOCKER=parity FIRST.
	unm := &diff.Diff{
		Mode: "single", ExitCode: diff.ExitOK,
		Gates: []diff.Gate{{Name: "parity", Status: diff.GateUnmeasured, ValueStatus: diff.StatusUnmeasured, HowToMeasure: "attach hash-bound parity.Receipt"}},
	}
	if got := ExitCode(unm); got != diff.ExitBlocked {
		t.Fatalf("ExitCode(unmeasured parity) = %d, want %d", got, diff.ExitBlocked)
	}
	outUnm := RenderAgent(unm, RenderOptions{})
	for _, want := range []string{"exit=4 (BLOCKED)", "UNMEASURED (BLIND_SPOT): gate.parity [NOT A PASS]", "FIX BLOCKER=parity FIRST"} {
		if !strings.Contains(outUnm, want) {
			t.Errorf("missing %q in unmeasured parity output:\n%s", want, outUnm)
		}
	}
}

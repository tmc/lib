package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

func TestRunAgentDiffCommandExitCodesAndFormats(t *testing.T) {
	dir := t.TempDir()
	candPath := filepath.Join(dir, "cand.json")
	fin := true
	cand := &diff.Snapshot{
		Label: "cand", CaptureSHA256: "cap1", BinarySHA256: "bin1", PromptSHA256: "prm1",
		GitSHA: "abc1234", UnifiedMemory: true,
		Parity: &diff.ParityInput{
			Status: diff.StatusMeasured, Passed: true,
			CaptureSHA256: "cap1", BinarySHA256: "bin1", PromptSHA256: "prm1",
		},
		Telemetry: diff.TelemetryInput{Status: diff.StatusMeasured, CollectorFinalized: &fin},
		Memory: diff.MemoryInput{
			MinMemAvailStatus: diff.StatusMeasured, MinMemAvailGiB: 16.0,
			RssFileStatus: diff.StatusMeasured, MajFltStatus: diff.StatusMeasured, TopAllocsStatus: diff.StatusMeasured,
		},
	}
	raw, err := json.Marshal(cand)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(candPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	var out bytes.Buffer
	if err := runAgentDiffCommand([]string{"-cand", candPath, "-format", "agent"}, &out); err != nil {
		t.Fatalf("expected ExitOK, got err=%v", err)
	}
	if !strings.Contains(out.String(), "exit=0 (OK)") || strings.Contains(out.String(), ".pprof") {
		t.Fatalf("unexpected agent output:\n%s", out.String())
	}

	var exitErr *exitCodeError
	if err := runAgentDiffCommand([]string{"-format", "agent"}, &out); !errors.As(err, &exitErr) || exitErr.Code != diff.ExitUsage {
		t.Fatalf("want ExitUsage (2), got %v", err)
	}
	if err := runAgentDiffCommand([]string{"-cand", filepath.Join(dir, "missing.json")}, &out); !errors.As(err, &exitErr) || exitErr.Code != diff.ExitError {
		t.Fatalf("want ExitError (1), got %v", err)
	}

	cand.GitDirty = true
	raw, _ = json.Marshal(cand)
	_ = os.WriteFile(candPath, raw, 0o600)
	out.Reset()
	if err := runAgentDiffCommand([]string{"-cand", candPath, "-format", "agent"}, &out); !errors.As(err, &exitErr) || exitErr.Code != diff.ExitBlocked {
		t.Fatalf("want ExitBlocked (4), got %v", err)
	}
	if !strings.Contains(out.String(), "REJECTED [GIT_DIRTY=true]") {
		t.Fatalf("expected GIT_DIRTY rejection badge:\n%s", out.String())
	}

	out.Reset()
	_ = runAgentDiffCommand([]string{"-cand", candPath, "-format", "facts"}, &out)
	if !strings.Contains(out.String(), "mode=single") {
		t.Fatalf("expected facts output:\n%s", out.String())
	}
	if got := parity.ExitCode(nil); got != diff.ExitError {
		t.Fatalf("ExitCode(nil) = %d, want %d", got, diff.ExitError)
	}
}

func TestParseAdviseArgsAgentFlags(t *testing.T) {
	opts, err := parseAdviseArgs([]string{
		"--format=agent", "-base", "ref.pprof", "-prev", "prev.pprof",
		"--parity-receipt=receipt.json", "--mem-floor-gib=8.5", "cand.pprof",
	})
	if err != nil {
		t.Fatalf("parseAdviseArgs: %v", err)
	}
	if opts.format != "agent" || opts.base != "ref.pprof" || opts.prev != "prev.pprof" ||
		opts.parityReceipt != "receipt.json" || opts.memFloorGiB == nil || *opts.memFloorGiB != 8.5 || opts.capture != "cand.pprof" {
		t.Fatalf("unexpected parsed opts: %+v", opts)
	}

	opts2, err := parseAdviseArgs([]string{"-format", "facts", "cand.pprof"})
	if err != nil || opts2.format != "facts" {
		t.Fatalf("parseAdviseArgs(-format facts) = %+v, %v", opts2, err)
	}

	badCases := [][]string{
		{"--format=agent"},
		{"--format=bogus", "cand.pprof"},
		{"--format=agent", "--mem-floor-gib=-1", "cand.pprof"},
		{"--format=json", "-prev", "prev.pprof", "cand.pprof"},
		{"--format=json", "--parity-receipt", "r.json", "cand.pprof"},
		{"--format=json", "--mem-floor-gib", "8", "cand.pprof"},
		{"--format=agent", "-per-process", "cand.pprof"},
	}
	for _, args := range badCases {
		if _, err := parseAdviseArgs(args); err == nil {
			t.Errorf("parseAdviseArgs(%v) succeeded, want error", args)
		}
	}
}

func writeTestAgentCapture(t *testing.T, path string, kernelName string, startNS, endNS uint64, unifiedMem bool) string {
	t.Helper()
	cap := compareCapture([]rec{
		{subtype: "kernel", name: kernelName, start: startNS, end: endNS},
	}, map[string]any{
		"collector_finalized": true,
		"run_completeness":    "complete",
	})
	cap.SystemInfo = &cudaprof.SystemInfo{
		GPUName:   "NVIDIA RTX 5090",
		GitCommit: "deadbeef",
	}
	if unifiedMem {
		cap.SystemInfo.GPUName = "NVIDIA Thor"
		cap.SystemInfo.SMArch = "sm_110a"
		cap.Descriptors = append(cap.Descriptors, cudaprof.MetricDescriptor{
			ID:   "min_mem_avail_gib",
			Name: "min_mem_avail_gib",
			Unit: "GiB",
		})
		cap.Observations = append(cap.Observations, cudaprof.Observation{
			DescriptorID: "min_mem_avail_gib",
			Availability: "collected",
			Value:        json.RawMessage("7.71"),
		})
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create %s: %v", path, err)
	}
	if err := cudaprof.Write(f, cap); err != nil {
		f.Close()
		t.Fatalf("write %s: %v", path, err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("close %s: %v", path, err)
	}
	sha, err := parity.SHA256File(path)
	if err != nil {
		t.Fatalf("sha256 %s: %v", path, err)
	}
	return sha
}

func writeTestParityReceipt(t *testing.T, path string, r parity.Receipt) {
	t.Helper()
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatalf("marshal receipt: %v", err)
	}
	if err := os.WriteFile(path, b, 0o600); err != nil {
		t.Fatalf("write receipt: %v", err)
	}
}

func TestRunAdviseCommandAgentAndFactsModes(t *testing.T) {
	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.pprof")
	prevPath := filepath.Join(dir, "prev.pprof")
	candPath := filepath.Join(dir, "cand.pprof")
	umCandPath := filepath.Join(dir, "um_cand.pprof")

	writeTestAgentCapture(t, basePath, "gemm_bf16", 1_000_000, 3_000_000, false)
	writeTestAgentCapture(t, prevPath, "gemm_bf16", 1_000_000, 4_000_000, false)
	candSHA := writeTestAgentCapture(t, candPath, "gemm_bf16", 1_000_000, 5_000_000, false)
	umCandSHA := writeTestAgentCapture(t, umCandPath, "gemm_bf16", 1_000_000, 5_000_000, true)

	passReceipt := filepath.Join(dir, "pass_receipt.json")
	writeTestParityReceipt(t, passReceipt, parity.Receipt{
		ParityInput: diff.ParityInput{
			Status:        diff.StatusMeasured,
			Passed:        true,
			CaptureSHA256: candSHA,
			BinarySHA256:  "bin-sha-1",
			PromptSHA256:  "prompt-sha-1",
			TokenAgree:    128,
			TokenTotal:    128,
		},
		GitSHA: "deadbeef",
	})

	// 1. 2-way --format=agent with valid hash-bound receipt -> exit 0, bypasses legacy prose.
	var runErr error
	out := captureStdout(t, func() error {
		runErr = runAdviseCommand([]string{"--format=agent", "-base", basePath, "--parity-receipt", passReceipt, candPath})
		return nil
	})
	if runErr != nil {
		t.Fatalf("2-way agent expected exit 0, got err=%v\nout:\n%s", runErr, out)
	}
	if !strings.Contains(out, "CUDAPROF AGENT DIFF | mode=2way | exit=0 (OK)") {
		t.Fatalf("unexpected 2-way agent header:\n%s", out)
	}
	if strings.Contains(out, "CUDA Kernel Advice Report") {
		t.Fatalf("agent format must bypass legacy prose output:\n%s", out)
	}
	if lines := strings.Split(strings.TrimSpace(out), "\n"); len(lines) > parity.MaxAgentLines {
		t.Fatalf("agent output exceeded %d lines: got %d", parity.MaxAgentLines, len(lines))
	}

	// 2. 3-way --format=facts -> exit 0, mode=3way.
	outFacts := captureStdout(t, func() error {
		runErr = runAdviseCommand([]string{"--format=facts", "-base", basePath, "-prev", prevPath, "--parity-receipt", passReceipt, candPath})
		return nil
	})
	if runErr != nil {
		t.Fatalf("3-way facts expected exit 0, got err=%v\nout:\n%s", runErr, outFacts)
	}
	if !strings.Contains(outFacts, "mode=3way exit=0") {
		t.Fatalf("unexpected 3-way facts output:\n%s", outFacts)
	}

	// 3. Missing --parity-receipt fails closed with exit 4 (ExitBlocked).
	var exitErr *exitCodeError
	outUnmeasured := captureStdout(t, func() error {
		runErr = runAdviseCommand([]string{"--format=agent", "-base", basePath, candPath})
		return nil
	})
	if !errors.As(runErr, &exitErr) || exitErr.Code != diff.ExitBlocked {
		t.Fatalf("missing receipt: want exit %d, got %v", diff.ExitBlocked, runErr)
	}
	if !strings.Contains(outUnmeasured, "exit=4 (BLOCKED)") || !strings.Contains(outUnmeasured, "parity=UNMEASURED") {
		t.Fatalf("expected fail-closed unmeasured parity output:\n%s", outUnmeasured)
	}

	// 4. Failing parity receipt -> exit 4 (ExitBlocked).
	failReceipt := filepath.Join(dir, "fail_receipt.json")
	writeTestParityReceipt(t, failReceipt, parity.Receipt{
		ParityInput: diff.ParityInput{
			Status:        diff.StatusMeasured,
			Passed:        false,
			CaptureSHA256: candSHA,
			BinarySHA256:  "bin-sha-1",
			PromptSHA256:  "prompt-sha-1",
			TokenAgree:    6,
			TokenTotal:    128,
			Detail:        "6/128 token agreement",
		},
		GitSHA: "deadbeef",
	})
	outFail := captureStdout(t, func() error {
		runErr = runAdviseCommand([]string{"--format=agent", "-base", basePath, "--parity-receipt", failReceipt, candPath})
		return nil
	})
	if !errors.As(runErr, &exitErr) || exitErr.Code != diff.ExitBlocked {
		t.Fatalf("failing receipt: want exit %d, got %v", diff.ExitBlocked, runErr)
	}
	if !strings.Contains(outFail, "FIX BLOCKER=parity") {
		t.Fatalf("expected parity blocker output:\n%s", outFail)
	}

	// 5. Unified memory with --mem-floor-gib=8.0 and collected 7.71 GiB -> exit 4 (ExitBlocked).
	umReceipt := filepath.Join(dir, "um_receipt.json")
	writeTestParityReceipt(t, umReceipt, parity.Receipt{
		ParityInput: diff.ParityInput{
			Status:        diff.StatusMeasured,
			Passed:        true,
			CaptureSHA256: umCandSHA,
			BinarySHA256:  "bin-sha-1",
			PromptSHA256:  "prompt-sha-1",
		},
		GitSHA: "deadbeef",
	})
	outUM := captureStdout(t, func() error {
		runErr = runAdviseCommand([]string{"--format=agent", "--parity-receipt", umReceipt, "--mem-floor-gib=8.0", umCandPath})
		return nil
	})
	if !errors.As(runErr, &exitErr) || exitErr.Code != diff.ExitBlocked {
		t.Fatalf("UM mem floor: want exit %d, got %v\nout:\n%s", diff.ExitBlocked, runErr, outUM)
	}
	if !strings.Contains(outUM, "mem_floor=FAIL") || !strings.Contains(outUM, "FIX BLOCKER=mem_floor") {
		t.Fatalf("expected mem_floor gate block:\n%s", outUM)
	}

	// 6. Missing capture file -> exit 1 (ExitError).
	errMissing := runAdviseCommand([]string{"--format=agent", filepath.Join(dir, "nope.pprof")})
	if !errors.As(errMissing, &exitErr) || exitErr.Code != diff.ExitError {
		t.Fatalf("missing capture: want exit %d, got %v", diff.ExitError, errMissing)
	}

	// 7. Usage error in agent mode -> exit 2 (ExitUsage).
	errUsage := runAdviseCommand([]string{"--format=agent"})
	if !errors.As(errUsage, &exitErr) || exitErr.Code != diff.ExitUsage {
		t.Fatalf("usage error: want exit %d, got %v", diff.ExitUsage, errUsage)
	}
	badReceipt := filepath.Join(dir, "bad_receipt.json")
	_ = os.WriteFile(badReceipt, []byte("{not-json"), 0o600)
	errBadReceipt := runAdviseCommand([]string{"--format=agent", "--parity-receipt", badReceipt, candPath})
	if !errors.As(errBadReceipt, &exitErr) || exitErr.Code != diff.ExitUsage {
		t.Fatalf("malformed receipt: want exit %d, got %v", diff.ExitUsage, errBadReceipt)
	}
}

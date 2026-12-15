package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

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

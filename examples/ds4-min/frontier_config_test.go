package main

import (
	"bytes"
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFrontierCLIConfigReachesRevisionGate(t *testing.T) {
	dir := t.TempDir()
	prompt := filepath.Join(dir, "prompt.json")
	if err := os.WriteFile(prompt, []byte("[1,2]\n"), 0600); err != nil {
		t.Fatal(err)
	}
	var out, log bytes.Buffer
	err := runFrontierBenchmark(context.Background(), []string{
		"-model", filepath.Join(dir, "missing.gguf"),
		"-backend", "cpu", "-prompt-tokens", prompt,
		"-revision", "frontier-regression-impossible-vcs-revision",
		"-receipt", filepath.Join(dir, "missing-receipt.json"),
		"-ctx-start", "1024", "-ctx-max", "1024", "-ctx-alloc", "4096",
		"-step-incr", "1024", "-step-mul", "1", "-gen-tokens", "128",
		"-teacher-forced-decode",
	}, &out, &log)
	if err == nil || (err.Error() != "frontier-bench: missing executable build metadata" &&
		err.Error() != "frontier-bench: revision must match clean executable VCS metadata") {
		t.Fatalf("frontier_config_reaches_revision_gate: got %v, want build metadata refusal", err)
	}
	if out.Len() != 0 || log.Len() != 0 {
		t.Fatalf("unexpected benchmark output: stdout=%q stderr=%q", out.String(), log.String())
	}
}

// The revision check must follow configuration parsing. Otherwise a test
// binary, which never has clean VCS metadata, stops at the revision check
// and TestFrontierCLIConfigReachesRevisionGate cannot see a parser refusal.
func TestFrontierCLIParsesBeforeRevisionGate(t *testing.T) {
	dir := t.TempDir()
	err := runFrontierBenchmark(context.Background(), []string{
		"-model", filepath.Join(dir, "missing.gguf"),
		"-backend", "cpu", "-prompt-tokens", filepath.Join(dir, "missing-prompt.json"),
		"-revision", "frontier-regression-impossible-vcs-revision",
		"-receipt", filepath.Join(dir, "missing-receipt.json"),
	}, io.Discard, io.Discard)
	if err == nil || !strings.Contains(err.Error(), "read prompt tokens") {
		t.Fatalf("frontier_config_parses_before_revision_gate: got %v, want prompt read refusal", err)
	}
}

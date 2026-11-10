package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"testing"
)

func TestFrontierCLICaptureConfigReachesRevisionGate(t *testing.T) {
	dir := t.TempDir()
	prompt := filepath.Join(dir, "prompt.json")
	if err := os.WriteFile(prompt, []byte("[1,2]\n"), 0600); err != nil {
		t.Fatal(err)
	}
	var out, log bytes.Buffer
	err := runFrontierBenchmark(context.Background(), []string{
		"-model", filepath.Join(dir, "missing.gguf"),
		"-backend", "cuda", "-prompt-tokens", prompt,
		"-revision", "frontier-regression-impossible-vcs-revision",
		"-receipt", filepath.Join(dir, "missing-receipt.json"),
		"-ctx-start", "1024", "-ctx-max", "1024", "-ctx-alloc", "4096",
		"-step-incr", "1024", "-step-mul", "1", "-gen-tokens", "128",
		"-teacher-forced-decode", "-cuda-profiler-phase", "generation",
	}, &out, &log)
	if err == nil || (err.Error() != "frontier-bench: missing executable build metadata" &&
		err.Error() != "frontier-bench: revision must match clean executable VCS metadata") {
		t.Fatalf("frontier_config_reaches_revision_gate: got %v, want build metadata refusal", err)
	}
	if out.Len() != 0 || log.Len() != 0 {
		t.Fatalf("unexpected benchmark output: stdout=%q stderr=%q", out.String(), log.String())
	}
}

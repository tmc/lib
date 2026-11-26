package egcompilecmd

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestAOTArtifacts(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "out")
	common := []string{"-facts", "testdata/llama-3.2-1b-instruct.facts.json", "-device", "NVIDIA H200", "-m", "1", "-seq", "256"}
	runArgs := func(args ...string) (int, []byte, string) {
		t.Helper()
		var stdout, stderr bytes.Buffer
		rc := run(append(append([]string(nil), common...), args...), &stdout, &stderr)
		return rc, stdout.Bytes(), stderr.String()
	}
	if rc, stdout, stderr := runArgs("-aot-out", dir); rc != 0 || len(stdout) != 0 {
		t.Fatalf("generate: status %d, stdout %q, stderr %q", rc, stdout, stderr)
	}
	for _, tt := range []struct{ file, format string }{
		{"kernels.cu", "cuda"},
		{"kernels_tvmffi.h", "tvmffi"},
		{"plan.json", "json"},
	} {
		t.Run(tt.file, func(t *testing.T) {
			got, err := os.ReadFile(filepath.Join(dir, tt.file))
			if err != nil {
				t.Fatal(err)
			}
			if rc, want, stderr := runArgs("-format", tt.format); rc != 0 || len(want) == 0 || !bytes.Equal(got, want) {
				t.Fatalf("artifact differs from stdout format: status %d, stderr %q", rc, stderr)
			}
		})
	}
	if rc, _, stderr := runArgs("-aot-check", dir); rc != 0 {
		t.Fatalf("check: status %d, stderr %q", rc, stderr)
	}
	path := filepath.Join(dir, "plan.json")
	if err := os.WriteFile(path, []byte("{}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if rc, _, stderr := runArgs("-aot-out", dir); rc != 1 || !strings.Contains(stderr, "create AOT directory") {
		t.Fatalf("overwrite: status %d, stderr %q", rc, stderr)
	}
	if rc, _, stderr := runArgs("-aot-check", dir); rc != 1 || !strings.Contains(stderr, "plan.json") || !strings.Contains(stderr, "artifact drift") {
		t.Fatalf("drift check: status %d, stderr %q", rc, stderr)
	}
	if got, err := os.ReadFile(path); err != nil || string(got) != "{}\n" {
		t.Fatalf("check or failed regeneration changed plan: %q, %v", got, err)
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if rc, _, stderr := runArgs("-aot-check", dir); rc != 1 || !strings.Contains(stderr, "plan.json") {
		t.Fatalf("missing artifact: status %d, stderr %q", rc, stderr)
	}
	if rc, _, stderr := runArgs("-aot-check", dir, "-format", "cuda"); rc != 2 {
		t.Fatalf("conflicting flags: status %d, stderr %q", rc, stderr)
	}
}

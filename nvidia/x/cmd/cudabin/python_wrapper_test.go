package main_test

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
)

func TestPythonSubprocessWrapper(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping CLI binary build and Python subprocess suite in -short mode")
	}
	pyBin, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 unavailable")
	}

	work := t.TempDir()
	binDir := filepath.Join(work, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}

	localGenFiles, _ := filepath.Glob(filepath.Join("..", "..", "isa", "sass", "isa_sm*.gen.go"))
	buildEnv := append(cmdwork.Env(t, os.Environ()), "CGO_ENABLED=0")
	for _, tool := range []struct {
		name string
		pkg  string
	}{
		{"cudavet", "../cudavet"},
		{"cudabin", "."},
	} {
		outBin := filepath.Join(binDir, tool.name)
		cmd := exec.Command("go", "build", "-trimpath", "-ldflags=-s -w", "-o", outBin, tool.pkg)
		cmd.Env = buildEnv
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("build %s: %v\n%s", tool.name, err, out)
		}
		if len(localGenFiles) == 0 {
			// Verify default clean-checkout binary does not embed ISA strBlobs.
			rawBin, err := os.ReadFile(outBin)
			if err != nil {
				t.Fatal(err)
			}
			for _, marker := range []string{
				"al2p__RaNonRZAL2Pal2p__RaRZ",
				"INVALIDATOMOP11INVALIDATOMOP12",
			} {
				if bytes.Contains(rawBin, []byte(marker)) {
					t.Fatalf("built %s binary embeds ISA table blob marker %q", tool.name, marker)
				}
			}
		}
	}

	// Symlink python3 into binDir so PATH contains ONLY cudavet, cudabin, and python3
	// (no nvdisasm, nvcc, go, or system CUDA directories). Note: macOS Homebrew Python
	// frameworks resolve relative to the real executable path, so invoke pyBin directly
	// while keeping PATH restricted strictly to binDir.
	pyRoot, err := filepath.Abs("../python")
	if err != nil {
		t.Fatal(err)
	}
	tmpRun := filepath.Join(work, "tmp")
	if err := os.MkdirAll(tmpRun, 0o755); err != nil {
		t.Fatal(err)
	}

	cmd := exec.Command(pyBin, "-B", "-m", "unittest", "discover", "-s", filepath.Join(pyRoot, "tests"), "-v")
	cmd.Dir = pyRoot
	cmd.Env = []string{
		"PATH=" + binDir,
		"PYTHONPATH=" + pyRoot,
		"PYTHONDONTWRITEBYTECODE=1",
		"HOME=" + work,
		"TMPDIR=" + tmpRun,
	}
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("python subprocess wrapper tests failed: %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "OK") {
		t.Fatalf("unexpected unittest output:\n%s", out)
	}
}

package afmoe

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

type ptxHazard struct {
	Line     int
	Rule     string
	Function string
}

// The checker is internal to the nvidia module. Run its command on the
// generated PTX so these tests use the same rules as the repository scan.
func checkPTXHazards(t *testing.T, ptx string) []ptxHazard {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "kernel.ptx")
	if err := os.WriteFile(path, []byte(ptx), 0o600); err != nil {
		t.Fatal(err)
	}
	checker := filepath.Join(dir, "ptxhazard")
	build := exec.CommandContext(t.Context(), "go", "build", "-o", checker, "./internal/cmd/ptxhazard")
	build.Dir = "../../../nvidia"
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build ptxhazard: %v\n%s", err, out)
	}
	out, err := exec.CommandContext(t.Context(), checker, path).CombinedOutput()
	var exit *exec.ExitError
	if err != nil && !(errors.As(err, &exit) && exit.ExitCode() == 1) {
		t.Fatalf("ptxhazard: %v\n%s", err, out)
	}
	var findings []ptxHazard
	for line := range strings.Lines(string(out)) {
		diagnostic, ok := strings.CutPrefix(line, path+":")
		fields := strings.SplitN(diagnostic, ": ", 5)
		if !ok || len(fields) != 5 {
			t.Fatalf("invalid ptxhazard diagnostic %q", line)
		}
		n, err := strconv.Atoi(fields[0])
		if err != nil {
			t.Fatal(err)
		}
		findings = append(findings, ptxHazard{Line: n, Rule: fields[2], Function: fields[3]})
	}
	return findings
}

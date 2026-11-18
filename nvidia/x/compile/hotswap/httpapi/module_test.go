package httpapi

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestMCPModuleBoundary(t *testing.T) {
	nvidiaDir, err := filepath.Abs("../../../..")
	if err != nil {
		t.Fatal(err)
	}
	repoRoot := filepath.Dir(nvidiaDir)
	gowork := "off"
	var useDirs, replaces []string
	for _, sib := range []string{"ebpfhost", "egraphcore", "gguf"} {
		dir := filepath.Join(repoRoot, sib)
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			useDirs = append(useDirs, dir)
			replaces = append(replaces, fmt.Sprintf("replace github.com/tmc/lib/%s v0.1.0 => %s", sib, dir))
		}
	}
	if len(useDirs) > 0 {
		// Include only nvidia and its leaf sibling modules (never cudahotswapmcp)
		// so MCP leakage into nvidia is caught even before v0.1.0 tags exist.
		var b strings.Builder
		b.WriteString("go 1.27.0\n\nuse (\n\t" + nvidiaDir + "\n")
		for _, d := range useDirs {
			b.WriteString("\t" + d + "\n")
		}
		b.WriteString(")\n\n")
		for _, r := range replaces {
			b.WriteString(r + "\n")
		}
		workFile := filepath.Join(t.TempDir(), "go.work")
		if err := os.WriteFile(workFile, []byte(b.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		gowork = workFile
	}

	command := exec.Command("go", "list", "-m", "all")
	command.Dir = nvidiaDir
	command.Env = append(os.Environ(), "GOWORK="+gowork)
	output, err := command.CombinedOutput()
	if err != nil {
		t.Fatalf("module inventory: %v: %s", err, output)
	}
	for _, line := range strings.Split(string(output), "\n") {
		if strings.HasPrefix(line, "github.com/modelcontextprotocol/") {
			t.Fatalf("MCP dependency leaked into nvidia: %s", line)
		}
	}
}

package instrument

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestBuildScriptModuleRoot(t *testing.T) {
	if _, err := exec.LookPath("sh"); err != nil {
		t.Skip("no sh")
	}
	script, err := filepath.Abs("runbook/build.sh")
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("sh", script)
	cmd.Env = append(os.Environ(), "BUILD_PRINT_ROOT=1")
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("build.sh: %v", err)
	}
	root := strings.TrimSpace(string(out))
	mod, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		t.Fatalf("resolved root %q: %v", root, err)
	}
	if !strings.Contains(string(mod), "\nmodule github.com/tmc/lib/nvidia\n") && !strings.HasPrefix(string(mod), "module github.com/tmc/lib/nvidia\n") {
		t.Errorf("root %q go.mod is not the nvidia module", root)
	}
	// build.sh builds ./x/obs/diag/... and x/cmd from the root.
	for _, d := range []string{"x/cmd", "x/obs/diag/peerprobe"} {
		if fi, err := os.Stat(filepath.Join(root, d)); err != nil || !fi.IsDir() {
			t.Errorf("root %q has no %s", root, d)
		}
	}
}

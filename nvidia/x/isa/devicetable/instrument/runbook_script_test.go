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

func TestRemoteNode(t *testing.T) {
	if _, err := exec.LookPath("sh"); err != nil {
		t.Skip("no sh")
	}
	script, err := filepath.Abs("runbook/numa.sh")
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name   string
		cpus   map[string]string // node id to cpulist
		local  string
		want   string
		wantOK bool
	}{
		{"skips cpuless node", map[string]string{"0": "0-71", "1": "", "2": "72-143"}, "0", "2", true},
		{"local is higher", map[string]string{"0": "0-71", "1": "", "2": "72-143"}, "2", "0", true},
		{"noncontiguous ids", map[string]string{"0": "0-71", "4": "", "8": "72-143"}, "0", "8", true},
		{"only cpuless remote", map[string]string{"0": "0-71", "1": ""}, "0", "", false},
		{"single node", map[string]string{"0": "0-71"}, "0", "", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sys := t.TempDir()
			for id, cpus := range tt.cpus {
				d := filepath.Join(sys, "node"+id)
				if err := os.Mkdir(d, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(d, "cpulist"), []byte(cpus+"\n"), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			cmd := exec.Command("sh", "-c", `. "$1"; remote_node "$2"`, "sh", script, tt.local)
			cmd.Env = append(os.Environ(), "SYSNODE="+sys)
			out, err := cmd.Output()
			if ok := err == nil; ok != tt.wantOK {
				t.Fatalf("remote_node(%s) ok = %v, want %v (err %v)", tt.local, ok, tt.wantOK, err)
			}
			if got := strings.TrimSpace(string(out)); got != tt.want {
				t.Errorf("remote_node(%s) = %q, want %q", tt.local, got, tt.want)
			}
		})
	}
}

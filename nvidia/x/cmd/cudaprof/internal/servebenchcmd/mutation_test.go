package servebenchcmd

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/tools/txtar"
	"rsc.io/script"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// Compile-time check that servebench.SystemInfo has the exact same struct layout
// and field tags as cudadiag.SystemInfo while keeping servebench's non-test
// sources stdlib-only.
var _ = diag.SystemInfo(SystemInfo{})

// TestMutation builds servebench with a wrong TTFT computation and checks
// that testdata/script/ttft.txt fails against it, and TestMinimalImports
// verifies servebenchcmd's narrow nvidia/x import surface.
func TestMutation(t *testing.T) {
	if testing.Short() {
		t.Skip("builds a mutated binary per case")
	}
	tests := []struct {
		name     string
		file     string
		old, new string
	}{
		{
			// The role-only chunk a chat server sends first is taken
			// as the first token.
			name: "role-chunk-is-first-token",
			file: "client.go",
			old:  "if ttft == 0 && hasText {",
			new:  "if ttft == 0 {",
		},
		{
			// The clock starts when the response headers arrive,
			// which hides queueing and prefill on servers that send
			// headers with the first token.
			name: "clock-starts-at-headers",
			file: "client.go",
			old:  "start := time.Now()\n\tresp, err := client.Do(req)\n",
			new:  "resp, err := client.Do(req)\n\tstart := time.Now()\n",
		},
	}
	ar, err := txtar.ParseFile("testdata/script/ttft.txt")
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			origPath, err := cmdwork.Path(tt.file)
			if err != nil {
				t.Fatal(err)
			}
			data, err := os.ReadFile(origPath)
			if err != nil {
				t.Fatal(err)
			}
			if n := bytes.Count(data, []byte(tt.old)); n != 1 {
				t.Fatalf("mutation site %q found %d times in %s, want 1", tt.old, n, tt.file)
			}
			data = bytes.Replace(data, []byte(tt.old), []byte(tt.new), 1)
			tmp := t.TempDir()
			mutPath := filepath.Join(tmp, tt.file)
			if err := os.WriteFile(mutPath, data, 0o666); err != nil {
				t.Fatal(err)
			}
			ovBytes, err := json.Marshal(struct {
				Replace map[string]string
			}{
				Replace: map[string]string{origPath: mutPath},
			})
			if err != nil {
				t.Fatal(err)
			}
			ovPath := filepath.Join(tmp, "overlay.json")
			if err := os.WriteFile(ovPath, ovBytes, 0o666); err != nil {
				t.Fatal(err)
			}
			bin := t.TempDir()
			parentBin := filepath.Join(bin, "cudaprof-parent")
			build := exec.Command("go", "build", "-overlay="+ovPath, "-o", parentBin, "../..")
			build.Env = cmdwork.Env(t, os.Environ())
			if out, err := build.CombinedOutput(); err != nil {
				t.Fatalf("build servebench: %v\n%s", err, out)
			}
			wrapper := "#!/bin/sh\nexec \"" + parentBin + "\" servebench \"$@\"\n"
			if err := os.WriteFile(filepath.Join(bin, "servebench"), []byte(wrapper), 0o755); err != nil {
				t.Fatal(err)
			}

			engine, env := scriptEngine(t, bin)
			work := t.TempDir()
			for _, f := range ar.Files {
				if err := os.WriteFile(filepath.Join(work, f.Name), f.Data, 0o666); err != nil {
					t.Fatal(err)
				}
			}
			s, err := script.NewState(context.Background(), work, append(env, "WORK="+work))
			if err != nil {
				t.Fatal(err)
			}
			var log strings.Builder
			err = engine.Execute(s, "ttft.txt", bufio.NewReader(bytes.NewReader(ar.Comment)), &log)
			if err == nil {
				t.Fatalf("ttft.txt passed against the mutated binary:\n%s", log.String())
			}
			if !strings.Contains(err.Error(), "summary.ttft.") {
				t.Fatalf("ttft.txt failed, but not on a TTFT check: %v", err)
			}
			t.Logf("killed: %v", err)
		})
	}
}

func TestMinimalImports(t *testing.T) {
	cmd := exec.Command("go", "list", "-f", "{{range .Imports}}{{.}}\n{{end}}", ".")
	cmd.Env = cmdwork.Env(t, os.Environ())
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("go list: %v\n%s", err, out)
	}
	for _, imp := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		if !strings.Contains(imp, ".") {
			continue // stdlib
		}
		switch imp {
		case "github.com/tmc/lib/nvidia/x/host/timing",
			"github.com/tmc/lib/nvidia/x/host/eval/agenttrace",
			"github.com/tmc/lib/nvidia/x/obs/diag",
			"github.com/tmc/lib/nvidia/x/obs/telemetry":
		default:
			t.Errorf("unexpected non-stdlib import %q", imp)
		}
	}
}

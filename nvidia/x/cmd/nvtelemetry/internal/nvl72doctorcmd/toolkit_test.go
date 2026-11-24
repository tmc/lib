package nvl72doctorcmd

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// fakeNVCC writes an nvcc that reports release and fails any compile.
func fakeNVCC(t *testing.T, release string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("the fake nvcc is a shell script")
	}
	path := filepath.Join(t.TempDir(), "nvcc")
	script := "#!/bin/sh\ncase \"$1\" in\n--version) echo 'Cuda compilation tools, release " + release + ", V" + release + ".1';;\n*) echo 'ptxas error : fake compile' >&2; exit 1;;\nesac\n"
	if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestFabricKernelNeedsToolkit(t *testing.T) {
	var fabricK, cudaK kernel
	for _, k := range kernels() {
		switch k.name {
		case "fabric_put_16":
			fabricK = k
		case "tile_bf16":
			cudaK = k
		}
	}
	if fabricK.emit == nil || cudaK.emit == nil {
		t.Fatal("kernel list lacks fabric_put_16 or tile_bf16")
	}
	tests := []struct {
		name    string
		release string
		k       kernel
		notRun  string // substring of Compile.NotRun, or "" if the compile must run
	}{
		{"fabric on 13.0", "13.0", fabricK, "requires toolkit 13.5, found 13.0"},
		{"fabric on 13.4", "13.4", fabricK, "requires toolkit 13.5, found 13.4"},
		{"fabric on 13.5", "13.5", fabricK, ""},
		{"fabric on 14.0", "14.0", fabricK, ""},
		{"cuda kernel on 13.0", "13.0", cudaK, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, b, ok := compileKernel(context.Background(), fakeNVCC(t, tt.release), t.TempDir(), tt.k, "sm_103a", time.Minute)
			if !ok {
				t.Fatal("kernel not built for sm_103a")
			}
			if tt.notRun != "" {
				if !strings.Contains(c.NotRun, tt.notRun) || c.Error != "" {
					t.Errorf("NotRun = %q, Error = %q; want NotRun containing %q and no error", c.NotRun, c.Error, tt.notRun)
				}
				got := checkStatus(checkKernel(context.Background(), sass.Disassembler{Path: "/nonexistent"}, tt.k, "sm_103a", c, b, &CubinManifest{}))
				if got["compile"] != "not_run" {
					t.Errorf("compile check = %q, want not_run", got["compile"])
				}
				return
			}
			if c.NotRun != "" {
				t.Errorf("NotRun = %q, want the compile to run", c.NotRun)
			}
			if !strings.Contains(c.Error, "fake compile") {
				t.Errorf("Error = %q, want the fake compile failure", c.Error)
			}
		})
	}
}

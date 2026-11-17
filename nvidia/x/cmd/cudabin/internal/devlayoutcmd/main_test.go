package devlayoutcmd

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRun(t *testing.T) {
	dir := t.TempDir()
	spec := filepath.Join(dir, "ring_layout.devlayout")
	if err := os.WriteFile(spec, []byte("struct Ring ring_t {\n\tHead head uint32\n\tData data *float32\n}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cuh := filepath.Join(dir, "ring.h")
	var stderr bytes.Buffer
	if err := run([]string{"-pkg", "ring", "-header", "ringHeader", "-cuh", cuh, spec}, &stderr); err != nil {
		t.Fatalf("run: %v\n%s", err, stderr.String())
	}
	for _, c := range []struct{ file, want string }{
		{"ring_layout.gen.go", "const ringHeader = `"},
		{"ring_layout.gen.go", "var _ = [1]struct{}{}[unsafe.Offsetof(Ring{}.Data)-8]"},
		{"ring_layout.gen_test.go", "func TestDevlayoutRingLayoutDevice(t *testing.T) {"},
		{"ring_layout.gen_test.go", "cudatest.VerifyDeviceLayout(dev, spec, ringHeader)"},
		{"ring_layout.gen_test.go", `os.ReadFile("ring_layout.gen.go")`},
		{"ring.h", "struct ring_t {\n    unsigned int head;\n    float* data;\n};"},
	} {
		data, err := os.ReadFile(filepath.Join(dir, c.file))
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(data), c.want) {
			t.Errorf("%s does not contain %q:\n%s", c.file, c.want, data)
		}
	}
}

func TestRunErrors(t *testing.T) {
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad.devlayout")
	if err := os.WriteFile(bad, []byte("struct A a {\n\tX x int\n}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		args []string
		want string
	}{
		{"noargs", []string{"-pkg", "p"}, "usage"},
		{"nopkg", []string{"-pkg", "", bad}, "no package name"},
		{"missing", []string{"-pkg", "p", filepath.Join(dir, "none.devlayout")}, "no such file"},
		{"spec", []string{"-pkg", "p", bad}, `bad.devlayout:2: unknown type "int"`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := run(tt.args, new(bytes.Buffer))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("run(%q) = %v, want error containing %q", tt.args, err, tt.want)
			}
		})
	}
	if _, err := os.Stat(filepath.Join(dir, "bad.gen.go")); err == nil {
		t.Errorf("run wrote bad.gen.go for a spec it rejected")
	}
}

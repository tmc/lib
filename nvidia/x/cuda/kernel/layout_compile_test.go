package kernel

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// TestGoAssertions builds the generated Go for a spec, then for the same
// spec with one field moved, which must not compile.
func TestGoAssertions(t *testing.T) {
	gobin, err := exec.LookPath("go")
	if err != nil {
		t.Fatalf("go command not found: %v", err)
	}
	src := []byte("struct A a {\nX x int32\nY y int64\nZ z [3]uint8\n}\n")
	build := func(t *testing.T, mutate func(*LayoutSpec)) (string, error) {
		spec, err := ParseLayout("t.devlayout", src)
		if err != nil {
			t.Fatal(err)
		}
		mutate(spec)
		gosrc, err := spec.GoSource("p", "hdr")
		if err != nil {
			t.Fatal(err)
		}
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module p\n\ngo 1.22\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "p.go"), gosrc, 0o644); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command(gobin, "build", ".")
		cmd.Dir = dir
		cmd.Env = append(os.Environ(), "GOWORK=off", "GOFLAGS=")
		out, err := cmd.CombinedOutput()
		return string(out), err
	}
	tests := []struct {
		name   string
		mutate func(*LayoutSpec)
		ok     bool
	}{
		{"spec", func(*LayoutSpec) {}, true},
		{"offset", func(s *LayoutSpec) { s.Structs[0].Fields[1].Offset += 4 }, false},
		{"offsetlow", func(s *LayoutSpec) { s.Structs[0].Fields[1].Offset -= 4 }, false},
		{"size", func(s *LayoutSpec) { s.Structs[0].Size += 8 }, false},
		{"align", func(s *LayoutSpec) { s.Structs[0].Align = 4 }, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			out, err := build(t, tt.mutate)
			if tt.ok && err != nil {
				t.Fatalf("build failed: %v\n%s", err, out)
			}
			if !tt.ok && (err == nil || !strings.Contains(out, "p.go")) {
				t.Fatalf("build of mismatched layout = %v, want a compile error\n%s", err, out)
			}
		})
	}
}

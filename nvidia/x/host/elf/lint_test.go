package elf

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// rawNewFileAllowed lists the files, relative to the nvidia module root,
// that may call debug/elf's NewFile directly, and why. Everything else that
// reads ELF reads a cubin and must open it with [OpenCubin], which reads the
// legacy headers CUDA 12 nvcc writes.
var rawNewFileAllowed = map[string]string{
	"x/host/elf/cubin.go":                           "OpenCubin itself",
	"x/host/elf/elf.go":                             "Read, the general ELF reader",
	"x/host/elf/cubin_test.go":                      "checks that debug/elf rejects what OpenCubin reads",
	"x/obs/bpf/tracehost_collector.go":              "a host shared library mapped into the process, not a cubin",
	"x/obs/internal/obsprofcore/profile_test.go":    "checks a synthesized host ELF binary, not a cubin",
	"x/compile/kernelhub/fatbin.go":                 "reads the .nv_fatbin section of a host extension module, not a cubin",
	"x/compile/kernelhub/layer_norm_native_test.go": "reads the .nv_fatbin section of a host extension module, not a cubin",
}

// TestNoRawNewFile fails when a file in the nvidia module outside
// rawNewFileAllowed calls debug/elf's NewFile, and when an allowed file no
// longer does, so the list cannot go stale.
func TestNoRawNewFile(t *testing.T) {
	probs, err := rawNewFileProblems("../../..", rawNewFileAllowed)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range probs {
		t.Error(p)
	}
}

func TestRawNewFileProblems(t *testing.T) {
	root := t.TempDir()
	write := func(name, src string) {
		path := filepath.Join(root, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	raw := `package p; import "debug/elf"; var _, _ = elf.NewFile(nil)`
	write("x/a/a.go", raw)
	write("x/b/b.go", raw)
	write("x/c/c.go", `package p`)
	write("x/a/testdata/t.go", raw)
	probs, err := rawNewFileProblems(root, map[string]string{"x/a/a.go": "", "x/c/c.go": ""})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{
		"x/b/b.go calls elf.NewFile; open cubins with elfinspect.OpenCubin, or add the file to rawNewFileAllowed with the reason it reads no cubin",
		"rawNewFileAllowed lists x/c/c.go, which no longer calls elf.NewFile; remove it",
	}
	if !slices.Equal(probs, want) {
		t.Errorf("problems:\n got %q\nwant %q", probs, want)
	}
	if probs, _ := rawNewFileProblems(filepath.Join(root, "x/c"), nil); len(probs) != 1 || !strings.Contains(probs[0], "scan is broken") {
		t.Errorf("a tree with no NewFile call: %q", probs)
	}
}

// rawNewFileProblems scans the Go files under root, skipping testdata,
// vendor and dot directories, and reports each file that calls NewFile
// without being allowed, and each allowed file that does not.
func rawNewFileProblems(root string, allowed map[string]string) ([]string, error) {
	var found []string
	fset := token.NewFileSet()
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if n := d.Name(); n == "testdata" || n == "vendor" || strings.HasPrefix(n, ".") && path != root {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(path, ".go") {
			return nil
		}
		f, err := parser.ParseFile(fset, path, nil, parser.SkipObjectResolution)
		if err != nil {
			return err
		}
		if callsNewFile(f) {
			rel, _ := filepath.Rel(root, path)
			found = append(found, filepath.ToSlash(rel))
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(found) == 0 {
		return []string{"found no NewFile call at all, not even OpenCubin's; the scan is broken"}, nil
	}
	var probs []string
	for _, f := range found {
		if _, ok := allowed[f]; !ok {
			probs = append(probs, f+" calls elf.NewFile; open cubins with elfinspect.OpenCubin, or add the file to rawNewFileAllowed with the reason it reads no cubin")
		}
	}
	var stale []string
	for f := range allowed {
		if !slices.Contains(found, f) {
			stale = append(stale, "rawNewFileAllowed lists "+f+", which no longer calls elf.NewFile; remove it")
		}
	}
	slices.Sort(stale)
	return append(probs, stale...), nil
}

// callsNewFile reports whether f calls NewFile from an import of debug/elf,
// under whatever name f imports it.
func callsNewFile(f *ast.File) bool {
	var names []string
	for _, imp := range f.Imports {
		if p, _ := strconv.Unquote(imp.Path.Value); p == "debug/elf" {
			name := "elf"
			if imp.Name != nil {
				name = imp.Name.Name
			}
			names = append(names, name)
		}
	}
	if len(names) == 0 {
		return false
	}
	found := false
	ast.Inspect(f, func(n ast.Node) bool {
		sel, ok := n.(*ast.SelectorExpr)
		if !ok || sel.Sel.Name != "NewFile" {
			return true
		}
		if id, ok := sel.X.(*ast.Ident); ok && slices.Contains(names, id.Name) {
			found = true
		}
		return !found
	})
	return found
}

func TestCallsNewFile(t *testing.T) {
	tests := []struct {
		name, src string
		want      bool
	}{
		{"plain", `package p; import "debug/elf"; var _, _ = elf.NewFile(nil)`, true},
		{"renamed", `package p; import dwarfelf "debug/elf"; var _, _ = dwarfelf.NewFile(nil)`, true},
		{"open only", `package p; import "debug/elf"; var _, _ = elf.Open("x")`, false},
		{"other package", `package p; import elf "example.com/elf"; var _, _ = elf.NewFile(nil)`, false},
		{"method", `package p; import "debug/elf"; type t struct{}; func (t) NewFile() {}; var _ elf.Class; func f(x t) { x.NewFile() }`, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f, err := parser.ParseFile(token.NewFileSet(), "p.go", tt.src, 0)
			if err != nil {
				t.Fatal(err)
			}
			if got := callsNewFile(f); got != tt.want {
				t.Errorf("callsNewFile = %v, want %v", got, tt.want)
			}
		})
	}
}

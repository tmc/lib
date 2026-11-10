package main

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/changeadmission"
)

var errExit = errors.New("exit status 1")

func TestCountTestJSON(t *testing.T) {
	tests := []struct {
		name   string
		in     string
		err    error
		want   changeadmission.Counts
		passed []string
	}{
		{name: "pass and skip", in: `{"Action":"run","Package":"p","Test":"TestA"}
{"Action":"pass","Package":"p","Test":"TestA"}
{"Action":"skip","Package":"p","Test":"TestB"}
{"Action":"pass","Package":"p"}`, want: changeadmission.Counts{Total: 2, Passed: 1, Skipped: 1}, passed: []string{"TestA"}},
		{name: "failing test fails its package once", in: `{"Action":"fail","Package":"p","Test":"TestA"}
{"Action":"fail","Package":"p"}`, err: errExit, want: changeadmission.Counts{Total: 1, Failed: 1}},
		{name: "build failure", in: `{"Action":"fail","Package":"p"}`, err: errExit, want: changeadmission.Counts{Total: 1, Failed: 1}},
		{name: "not test2json", in: "# p\n./p.go:1: syntax error", err: errExit, want: changeadmission.Counts{Total: 1, Failed: 1}},
		{name: "exit without failure event", in: `{"Action":"pass","Package":"p","Test":"TestA"}`, err: errExit,
			want: changeadmission.Counts{Total: 2, Passed: 1, Failed: 1}, passed: []string{"TestA"}},
		{name: "package without tests", in: `{"Action":"skip","Package":"p"}`, want: changeadmission.Counts{}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, passed := countTestJSON([]byte(tt.in), tt.err)
			if got != tt.want || !slices.Equal(passed, tt.passed) {
				t.Errorf("countTestJSON = %+v %q, want %+v %q", got, passed, tt.want, tt.passed)
			}
		})
	}
}

const testPatch = `diff --git a/nvidia/x/foo/foo_test.go b/nvidia/x/foo/foo_test.go
--- a/nvidia/x/foo/foo_test.go
+++ b/nvidia/x/foo/foo_test.go
@@ -1,2 +1,4 @@
+func TestFoo(t *testing.T) {}
+func ExampleFoo() {}
 func helper() {}
+func TestFoo(t *testing.T) {}
diff --git a/nvidia/x/foo/testdata/golden/out.json b/nvidia/x/foo/testdata/golden/out.json
diff --git a/nvidia/x/bar/results.txt b/nvidia/x/bar/results.txt
diff --git a/nvidia/x/bar/bench.jsonl b/nvidia/x/bar/bench.jsonl
diff --git a/examples/main.go b/examples/main.go
diff --git a/README.md b/README.md
`

func TestPatchParsing(t *testing.T) {
	files := patchFiles([]byte(testPatch))
	want := []string{"nvidia/x/foo/foo_test.go", "nvidia/x/foo/testdata/golden/out.json", "nvidia/x/bar/results.txt", "nvidia/x/bar/bench.jsonl", "examples/main.go", "README.md"}
	if !slices.Equal(files, want) {
		t.Errorf("patchFiles = %q, want %q", files, want)
	}
	if got, want := addedTests([]byte(testPatch)), []string{"TestFoo", "ExampleFoo"}; !slices.Equal(got, want) {
		t.Errorf("addedTests = %q, want %q", got, want)
	}
	if got, want := shippedEvidence(files), []string{"nvidia/x/foo/testdata/golden/out.json", "nvidia/x/bar/results.txt", "nvidia/x/bar/bench.jsonl"}; !slices.Equal(got, want) {
		t.Errorf("shippedEvidence = %q, want %q", got, want)
	}
}

func TestTouchedPackages(t *testing.T) {
	tree := t.TempDir()
	for _, f := range []string{"nvidia/go.mod", "nvidia/x/foo/foo.go", "nvidia/x/foo/testdata/golden/out.json", "nvidia/x/bar/bar.go", "examples/go.mod", "examples/main.go", "README.md"} {
		name := filepath.Join(tree, filepath.FromSlash(f))
		os.MkdirAll(filepath.Dir(name), 0o755)
		os.WriteFile(name, nil, 0o644)
	}
	files := []string{"nvidia/x/foo/foo.go", "nvidia/x/foo/testdata/golden/out.json", "nvidia/x/bar/notes.md", "nvidia/x/gone/gone.go", "examples/main.go", "README.md"}
	mods, err := touchedPackages(tree, files)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, m := range mods {
		got = append(got, m.rel+":"+strings.Join(m.pkgs, ","))
	}
	want := []string{"nvidia:./x/foo", "examples:."}
	if !slices.Equal(got, want) {
		t.Errorf("touchedPackages = %q, want %q", got, want)
	}
}

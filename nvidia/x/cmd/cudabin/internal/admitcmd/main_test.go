package admitcmd

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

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

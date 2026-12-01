package nvrtc

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestDependencyScanFollowsContinuedInclude(t *testing.T) {
	dir := t.TempDir()
	header := filepath.Join(dir, "value.h")
	for _, tt := range []struct{ name, src string }{
		{"continued directive", "#inc\\\nlude <value.h>\n"},
		{"continued operand", "#include \\\r\n<value.h>\n"},
		{"continued define before include", "#define TWICE(x) \\\n  ((x) + (x))\n#include <value.h>\n"},
		{"escaped backslash then continuation", "#define BS '\\\\'\n#inc\\\nlude <value.h>\n"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if err := os.WriteFile(header, []byte("#define VALUE 1\n"), 0o600); err != nil {
				t.Fatal(err)
			}
			before, tracked := resolveExternalDependencies(tt.src, []string{"-I" + dir}, nil)
			if !tracked || len(before) != 1 || before[0].Path != header || !before[0].Tracked {
				t.Fatalf("continued include not followed: %+v complete=%v", before, tracked)
			}
			if err := os.WriteFile(header, []byte("#define VALUE 2\n"), 0o600); err != nil {
				t.Fatal(err)
			}
			after, _ := resolveExternalDependencies(tt.src, []string{"-I" + dir}, nil)
			if computeDependencyKey(before) == computeDependencyKey(after) {
				t.Fatal("header edit did not change the dependency key")
			}
		})
	}
}

// A line comment continued onto the next line swallows it, so the
// preprocessor never sees that line as a directive.
func TestDependencyScanContinuedLineComment(t *testing.T) {
	deps, tracked := resolveExternalDependencies("// note \\\n#include <absent.h>\n", nil, nil)
	if !tracked || len(deps) != 0 {
		t.Fatalf("commented-out include = %+v complete=%v, want none, complete", deps, tracked)
	}
}

func TestDependencyScanInertDirectives(t *testing.T) {
	for _, src := range []string{
		"#line 19\n",
		"#line 19 \"serve.cu\"\n",
		"#pragma unroll\n",
		"#pragma unroll 4\n",
		"#pragma once\n",
		"  #  pragma nounroll\n",
		"#pragma push_macro(\"X\")\n#pragma pop_macro(\"X\")\n",
		"#pragma nv_diag_suppress 177\n",
		"#pragma diag_default 20012\n",
	} {
		deps, tracked := resolveExternalDependencies(src, nil, nil)
		if !tracked || len(deps) != 0 {
			t.Errorf("%q: deps=%+v complete=%v, want none, complete", src, deps, tracked)
		}
	}
}

// TestCompileCacheHeaderEdit checks the whole path: a source with pragmas
// and continuations is reusable, an unchanged header hits the cache, and an
// edited header misses it.
func TestCompileCacheHeaderEdit(t *testing.T) {
	dir := t.TempDir()
	header := filepath.Join(dir, "value.h")
	for _, tt := range []struct {
		name, src string
		header    bool
	}{
		{"pragma only", "#pragma unroll\n" + cachePreflightSource + "\n", false},
		{"continued include", "#define TWICE(x) \\\n  ((x) + (x))\n#inc\\\nlude <value.h>\n#pragma unroll\n" + cachePreflightSource + "\n", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if err := os.WriteFile(header, []byte("#define VALUE 1\n"), 0o600); err != nil {
				t.Fatal(err)
			}
			p, _ := cachePreflightFixture(t)
			opts := append(cachePreflightOptions(p), WithIncludePaths(dir))
			useTestCache(t)
			prep, err := Prepare(tt.src, opts...)
			if err != nil {
				t.Fatal(err)
			}
			id := prep.Identity()
			if !id.Reusable {
				t.Fatalf("not reusable: %q", id.Reason)
			}
			seeded := &CompiledModule{key: id.Key, output: OutputPTX, ptx: "seeded", compilerOptions: id.Options, compilerOptionsKnown: true}
			if err := storeCache(id.Key, seeded); err != nil {
				t.Fatal(err)
			}
			m, err := Compile(tt.src, opts...)
			if err != nil || m.PTX() != "seeded" {
				t.Fatalf("unchanged inputs: ptx=%q err=%v, want cache hit", ptxOf(m), err)
			}
			if !tt.header {
				return
			}
			if err := os.WriteFile(header, []byte("#define VALUE 2\n"), 0o600); err != nil {
				t.Fatal(err)
			}
			m, err = Compile(tt.src, opts...)
			if !errors.Is(err, p.miss) {
				t.Fatalf("edited header: ptx=%q err=%v, want cache miss", ptxOf(m), err)
			}
		})
	}
}

func ptxOf(m *CompiledModule) string {
	if m == nil {
		return ""
	}
	return m.PTX()
}

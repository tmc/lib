package main

import (
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
)

// A C++ symbol names the record but does not describe its fields. Even the
// parameter width is unchanged here. Feed the generated witness checker the
// other binding's layout to simulate a stale result without requiring NVRTC.
func TestSameSymbolDifferentLayout(t *testing.T) {
	lib := testLibclangPath(t)
	work := cmdwork.WorkspaceFile(t)
	dir := t.TempDir()
	t.Chdir(dir)
	t.Setenv("GOPACKAGE", "variants")
	t.Setenv("CUDABIND_NATIVE", "0")
	const src = `
struct Params {
    FIELD n;
    long long stride;
};
__global__ void transform(Params p) {}
`
	if err := os.WriteFile("variant.cu", []byte(src), 0600); err != nil {
		t.Fatal(err)
	}
	var symbol string
	for _, tt := range []struct{ name, field string }{
		{"Small", "int"},
		{"Large", "long long"},
	} {
		cfg, err := newConfig([]string{"-libclang", lib, "-type", tt.name, "-prefix", tt.name,
			"-o", tt.name + ".go", "-D", "FIELD=" + tt.field, "variant.cu"})
		if err != nil {
			t.Fatal(err)
		}
		m, err := parse(cfg)
		if err != nil {
			t.Fatal(err)
		}
		if len(m.kernels) != 1 || len(m.kernels[0].params) != 1 || m.kernels[0].params[0].width != 16 {
			t.Fatalf("%s: want one kernel with a 16-byte argument", tt.name)
		}
		k := m.kernels[0]
		if !k.cxx || k.mangled == "" || symbol != "" && k.mangled != symbol {
			t.Fatalf("%s: expected identical C++ linkage, got %q after %q", tt.name, k.mangled, symbol)
		}
		symbol = k.mangled
		if err := run(cfg); err != nil {
			t.Fatal(err)
		}
	}
	const probe = `package variants

import (
	"strings"
	"testing"
)

func TestStaleLayout(t *testing.T) {
	if (*Small)(nil).ModuleHash() == (*Large)(nil).ModuleHash() {
		t.Fatal("distinct define sets have the same module hash")
	}
	layout, err := LargeLayoutExpected()
	if err != nil {
		t.Fatal(err)
	}
	values := make([]int64, len(layout))
	for i, item := range layout {
		values[i] = item.v
	}
	if err := LargeCheckLayout(values); err != nil {
		t.Fatal(err)
	}
	if err := SmallCheckLayout(values); err == nil || !strings.Contains(err.Error(), "sizeof(Params.n)") {
		t.Fatalf("stale field width: got %v", err)
	}
}
`
	if err := os.WriteFile("variant_test.go", []byte(probe), 0600); err != nil {
		t.Fatal(err)
	}
	compileAndTestGenerated(t, work, dir)
}

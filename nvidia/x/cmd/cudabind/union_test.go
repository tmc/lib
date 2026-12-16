package main

import (
	"os"
	"strings"
	"testing"
)

func TestUnionView(t *testing.T) {
	lib := testLibclangPath(t)
	t.Chdir(t.TempDir())
	t.Setenv("GOPACKAGE", "views")
	const src = `
namespace {
union Table {
    unsigned words[2];
    unsigned half[1];
    float floats[2];
};
template <int N> __global__ void apply(Table x) {}
}
`
	if err := os.WriteFile("u.cu", []byte(src), 0600); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct{ view, want string }{
		{"", "opaque by-value"},
		{"Table.unknown", "no matching union"},
		{"Table.half", "covering the entire union"},
		{"Table.floats", "unsigned integer"},
		{"Table.words", ""},
	} {
		args := []string{"-libclang", lib, "-type", "Mod", "-instantiate", "apply2=apply<2>"}
		if tt.view != "" {
			args = append(args, "-union", tt.view)
		}
		cfg, err := newConfig(append(args, "u.cu"))
		if err != nil {
			t.Fatal(err)
		}
		err = run(cfg)
		if tt.want != "" {
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("view %q: got %v, want %q", tt.view, err, tt.want)
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		b, err := os.ReadFile(testName(cfg.output))
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(b), "(anonymous namespace)::") || !strings.Contains(string(b), "sizeof(Table.words)") {
			t.Error("missing or invalid union layout witness")
		}
	}
}

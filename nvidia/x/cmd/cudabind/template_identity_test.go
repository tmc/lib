package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTemplateIdentity(t *testing.T) {
	lib := testLibclangPath(t)
	for _, tt := range []struct {
		name, source, expr string
	}{
		{"overload", `
// cudabind: len(wrong) >= 4
template <class T> __global__ void pick(T *wrong) {}
// cudabind: len(out) >= 2
template <int N> __global__ void pick(float *out) {}
`, "pick<4>"},
		{"redeclaration", `
// cudabind: len(out) >= 2
template <class T> __global__ void pick(T *out);
template <class T> __global__ void pick(T *other) {}
`, "pick<float>"},
		{"using", `
namespace a {
template <class T> __global__ void pick(T *wrong) {}
}
namespace b {
// cudabind: len(out) >= 2
template <class T> __global__ void pick(T *out) {}
}
using b::pick;
`, "pick<float>"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "kernel.cu"), []byte(tt.source), 0o600); err != nil {
				t.Fatal(err)
			}
			m, err := parse(&config{
				dir: dir, file: "kernel.cu", typeName: "Module",
				libclang: lib, arch: "sm_80", std: "c++17",
				kernels: []string{"none"}, instantiates: []string{"chosen=" + tt.expr},
			})
			if err != nil {
				t.Fatal(err)
			}
			k := m.kernels[0]
			if k.params[0].cName != "out" || len(k.contracts) != 1 {
				t.Fatalf("parameter %q with %d contracts, want out with one contract", k.params[0].cName, len(k.contracts))
			}
		})
	}
}

func TestTemplateIdentityAmbiguous(t *testing.T) {
	dir := t.TempDir()
	const src = `
template <class T> __global__ void pick(T *out) {}
template <class T> __global__ void pick(T value) {}
`
	if err := os.WriteFile(filepath.Join(dir, "kernel.cu"), []byte(src), 0o600); err != nil {
		t.Fatal(err)
	}
	_, err := parse(&config{
		dir: dir, file: "kernel.cu", typeName: "Module",
		libclang: testLibclangPath(t), arch: "sm_80", std: "c++17",
		kernels: []string{"none"}, instantiates: []string{"chosen=pick<float>"},
	})
	if err == nil || !strings.Contains(err.Error(), "overload") {
		t.Fatalf("ambiguous template: got %v, want an overload error", err)
	}
}

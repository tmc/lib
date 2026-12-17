package main

import (
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
)

func TestNullableSelection(t *testing.T) {
	p := param{cName: "x_ptr", name: "xPtr", slice: true}
	n := param{cName: "n"}
	a := &kernel{name: "ns::k<1>", templateBase: "ns::k", params: []param{p, n}}
	b := &kernel{name: "ns::k<2>", templateBase: "ns::k", params: []param{p, n}}
	m := &module{kernels: []*kernel{a, b}}
	for _, tt := range []struct {
		spec    string
		wantErr string
		both    bool
	}{
		{"ns::k.x_ptr", "", true},
		{"ns::k<1>.x_ptr", "", false},
		{"ns::k.n", "no pointer parameter", false},
		{"ns::k.xPtr", "no pointer parameter", false},
		{"other.x_ptr", "unknown kernel", false},
		{"ns::k", "want kernel.param", false},
		{"ns::k.", "want kernel.param", false},
		{".x_ptr", "want kernel.param", false},
	} {
		t.Run(tt.spec, func(t *testing.T) {
			cfg := &config{nullable: []string{tt.spec}}
			err := validateNullable(cfg, m)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("got %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !nullable(cfg, a, p) || nullable(cfg, b, p) != tt.both || nullable(cfg, a, n) {
				t.Fatal("incorrect nullable selection")
			}
		})
	}
	b.params = []param{n}
	if validateNullable(&config{nullable: []string{"ns::k.x_ptr"}}, m) == nil {
		t.Fatal("accepted missing pointer on second specialization")
	}
}

func TestNullableLaunch(t *testing.T) {
	lib := testLibclangPath(t)
	work := cmdwork.WorkspaceFile(t)
	dir := t.TempDir()
	t.Chdir(dir)
	t.Setenv("GOPACKAGE", "nullablegen")
	const cu = `
extern "C" __global__ void optional(int *x, int *y) {}
extern "C" __global__ void required(int *x) {}
extern "C" __global__ void shadow(int *cudabind_mod_arg) {}
extern "C" __global__ void scalar(int n) {}
extern "C" __global__ void empty() {}
// cudabind: len(x) >= n
extern "C" __global__ void bounded(int *x, int n) {}
`
	if err := os.WriteFile("test.cu", []byte(cu), 0600); err != nil {
		t.Fatal(err)
	}
	cfg, err := newConfig([]string{
		"-type", "Mod", "-libclang", lib,
		"-nullable", "optional.x", "-nullable", "optional.y",
		"-nullable", "bounded.x", "test.cu",
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := run(cfg); err != nil {
		t.Fatal(err)
	}
	const test = `package nullablegen

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestLaunch(t *testing.T) {
	var m Mod
	var x cuda.Slice[int32]
	one := [3]uint32{1, 1, 1}
	for _, tt := range []struct {
		err  error
		want string
	}{
		{m.Optional(nil, one, one, x, x), "closed module"},
		{m.Shadow(nil, one, one, x), "cudabind_mod_arg has 0 elements"},
		{m.Empty(nil, one, one), "empty: closed module"},
		{m.Scalar(nil, one, one, 0), "scalar: closed module"},
		{(*Mod)(nil).Required(nil, one, one, x), "required: nil module"},
		{m.Required(nil, one, one, x), "x has 0 elements"},
		{m.Bounded(nil, one, one, x, 1), "len(x) >= n"},
	} {
		if tt.err == nil || !strings.Contains(tt.err.Error(), tt.want) {
			t.Errorf("got %v, want %s", tt.err, tt.want)
		}
	}
}
`
	if err := os.WriteFile("probe_test.go", []byte(test), 0600); err != nil {
		t.Fatal(err)
	}
	compileAndTestGenerated(t, work, dir)
}

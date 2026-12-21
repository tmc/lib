package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestProvenanceProjection(t *testing.T) {
	cfg := &config{dir: t.TempDir(), file: "k.cu", deviceOnly: true, includes: []string{"a", "b"}}
	m := &module{files: []string{cfg.file}, globals: []*global{{name: "tbl::w", cxx: true}}}
	compute := func(source string) provenanceData {
		t.Helper()
		if err := os.WriteFile(filepath.Join(cfg.dir, cfg.file), []byte(source), 0600); err != nil {
			t.Fatal(err)
		}
		p, err := computeProvenance(cfg, m, "ptx", "fixed")
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	p := compute("int host;\n__device__ int value;\n")
	q := compute("int temp;\n__device__ int value;\n")
	if p.projectionSHA256 == "" || p.projectionSHA256 != q.projectionSHA256 || p.moduleSHA256 == q.moduleSHA256 {
		t.Fatal("host-only renaming must change the raw digest and preserve the projection")
	}
	r := compute("int host;\n__device__ int other;\n")
	if p.projectionSHA256 == r.projectionSHA256 {
		t.Fatal("device edit left the projection unchanged")
	}
	if strings.Join(p.includes, ",") != "a,b" || strings.Join(p.globals, ",") != "tbl::w" {
		t.Fatalf("includes %q globals %q", p.includes, p.globals)
	}
	for _, tc := range []struct {
		name   string
		change func(*provenanceData)
	}{
		{"include order", func(q *provenanceData) { q.includes = []string{"b", "a"} }},
		{"global", func(q *provenanceData) { q.globals = nil }},
		{"union", func(q *provenanceData) { q.unions = []string{"Table.words"} }},
		{"clang target", func(q *provenanceData) { q.parseArch = "sm_120" }},
		{"projection", func(q *provenanceData) { q.projectionSHA256 = r.projectionSHA256 }},
	} {
		q := p
		tc.change(&q)
		if hashProvenance(q) == p.moduleSHA256 {
			t.Errorf("changing %s did not change module hash", tc.name)
		}
	}
}

func TestPhysicalVetSharesPTXInputs(t *testing.T) {
	cfg := &config{dir: t.TempDir(), file: "k.cu", output: "k.go", pkg: "testpkg", typeName: "K", outputKind: "ptx", arch: "sm_80", libclang: testLibclangPath(t)}
	if err := os.WriteFile(filepath.Join(cfg.dir, cfg.file), []byte("namespace tbl { __device__ int x; }\n__global__ void add() {}\n"), 0600); err != nil {
		t.Fatal(err)
	}
	m, err := parse(cfg)
	if err != nil {
		t.Fatal(err)
	}
	binding, test, err := generate(cfg, m)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(test), `compileKForTarget("", nvrtc.WithDeviceArch(dev), nvrtc.WithOutput(nvrtc.OutputCUBIN))`) || strings.Contains(string(test), "nvrtc.Compile(") {
		t.Fatal("physical vet bypassed the shared compilation path")
	}
	for _, want := range []string{`nvrtc.WithName("/k.cu")`, "compileKForTarget(extra, nvrtc.WithArch(major, minor), nvrtc.WithOutput(nvrtc.OutputPTX)", "has changed since", "exprs = append(exprs, gl.name)", "tbl::x"} {
		if !strings.Contains(string(binding), want) {
			t.Errorf("missing %q", want)
		}
	}
}

package main

import (
	"go/build"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
)

func TestBuildConstraint(t *testing.T) {
	for _, bad := range []string{"", "!", "!cgo ||", "cgo\n//go:build linux", "cgo\r"} {
		if _, err := newConfig([]string{"-type", "M", "-build", bad, "x.cu"}); err == nil {
			t.Errorf("accepted -build %q", bad)
		}
	}

	lib := testLibclangPath(t)
	work := cmdwork.WorkspaceFile(t)
	dir := t.TempDir()
	t.Chdir(dir)
	t.Setenv("GOPACKAGE", "mixed")
	t.Setenv("CGO_ENABLED", "0")
	for name, data := range map[string]string{
		"x.cu": "__global__ void scale(float *x) { *x *= 2; }\n",
		"x.c":  "#error must not compile host source\n",
	} {
		if err := os.WriteFile(name, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	cfg, err := newConfig([]string{"-type", "M", "-libclang", lib, "-build", "!cgo", "-cuptitest", "x.cu"})
	if err != nil {
		t.Fatal(err)
	}
	if err := run(cfg); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{cfg.output, testName(cfg.output), cuptiTestName(cfg.output)} {
		for _, cgo := range []bool{false, true} {
			ctx := build.Default
			ctx.CgoEnabled = cgo
			match, err := ctx.MatchFile(filepath.Dir(name), name)
			if err != nil || match == cgo {
				t.Errorf("MatchFile(%s) with cgo=%t = %t, %v", name, cgo, match, err)
			}
		}
	}
	compileAndTestGenerated(t, work, dir)
}

func TestProjection(t *testing.T) {
	for _, raw := range []string{
		"",
		"#include <stdio.h>\r\n__global__ void k() {}\r\n",
		"void host() {\n#if X\n  puts(\"π\");\n#endif\n}\n__device__ int i;\n",
		"int a; int b;\n\n__constant__ int table[2];",
	} {
		checkProjection(t, raw, deviceOnlyCUDA(raw))
	}
}

func checkProjection(t *testing.T, raw, filtered string) {
	t.Helper()
	b := []byte(raw)
	last := 0
	p := filterCUDA(raw, nil)
	for _, span := range p.spans {
		lo, hi := span[0], span[1]
		if lo < last || lo >= hi || hi > len(b) {
			t.Fatalf("invalid range %v after %d", span, last)
		}
		for i := lo; i < hi; i++ {
			if b[i] != '\r' && b[i] != '\n' {
				b[i] = ' '
			}
		}
		last = hi
	}
	var out strings.Builder
	prev := 0
	for _, ins := range p.insertions {
		out.Write(b[prev:ins.pos])
		out.WriteString(ins.text)
		prev = ins.pos
	}
	out.Write(b[prev:])
	if out.String() != filtered {
		t.Fatal("range projection changed filter output")
	}
}

func TestDeviceHeaderOrder(t *testing.T) {
	var g gen
	g.deviceHeaders([]fileDigest{{path: "a/x.h"}, {path: "b/x.h"}, {path: "a/y.h"}, {path: "y.h"}}, []string{"b", "a", "."})
	for _, name := range []string{`WithHeader("x.h", sources["b/x.h"])`, `WithHeader("y.h", sources["y.h"])`} {
		if !strings.Contains(g.String(), name) || strings.Count(g.String(), "WithHeader(") != 5 {
			t.Fatalf("missing %s or duplicate alias:\n%s", name, g.String())
		}
	}
}

func TestMacroDeviceDeclaration(t *testing.T) {
	dir := t.TempDir()
	cfg := &config{dir: dir, file: "kernel.cu", libclang: testLibclangPath(t), arch: "sm_80", deviceOnly: true, list: true}
	for file, src := range map[string]string{
		"kernel.cu": "#include \"local.cuh\"\nKERNEL void add(int *p) { *p += value; }\n",
		"local.cuh": "#define KERNEL __global__\n#define DEVICE __device__\nDEVICE int value;\nvoid unrelated() {}\n",
		"unused.cu": "#error unrelated\n",
	} {
		if err := os.WriteFile(filepath.Join(dir, file), []byte(src), 0600); err != nil {
			t.Fatal(err)
		}
	}
	m, err := parse(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.projected) != 2 || len(m.inventory) != 2 || strings.Contains(m.projected["local.cuh"].text, "unrelated") {
		t.Fatalf("projected files %+v, inventory %+v", m.projected, m.inventory)
	}
}

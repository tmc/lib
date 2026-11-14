package main

import (
	"flag"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph"
)

var update = flag.Bool("update", false, "rewrite testdata/census from generateQwenMegakernels")

// TestCensusSources checks that testdata/census holds the exact text
// generateQwenMegakernels returns for each plan it is given, so that
// nvidia/x/kernelbudget, which cannot import this package, compiles what
// OptimizeAndCompileQwen compiles. The text depends only on the plan: it
// embeds plan.String(), and the plan's fused_rope_store_kv and
// fused_swiglu_gemv choose the RoPE and the GateUp and DownAdd variants.
// The configuration is not read.
//
// fused.cu is the plan OptimizeAndCompileQwen extracts, the only one the
// program compiles; unfused.cu is the plan of the same layer with no
// rewrite applied, which holds the three baseline variants.
func TestCensusSources(t *testing.T) {
	tests := []struct {
		file         string
		rules        []*egraph.Rewrite
		rope, swiGLU bool // fused variants the plan selects
	}{
		{"fused.cu", qwenFusionRules(), true, true},
		{"unfused.cu", nil, false, false},
	}
	cfg := DefaultQwenConfig()
	for _, tt := range tests {
		plan, err := qwenLayerPlan(tt.rules)
		if err != nil {
			t.Fatalf("%s: %v", tt.file, err)
		}
		if rope, swiGLU := hasOp(plan, "fused_rope_store_kv"), hasOp(plan, "fused_swiglu_gemv"); rope != tt.rope || swiGLU != tt.swiGLU {
			t.Errorf("%s: plan selects fused RoPE %v, SwiGLU %v; want %v, %v", tt.file, rope, swiGLU, tt.rope, tt.swiGLU)
		}
		src, err := generateQwenMegakernels(plan, &cfg)
		if err != nil {
			t.Fatalf("%s: %v", tt.file, err)
		}
		path := filepath.Join("testdata", "census", tt.file)
		if *update {
			if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, []byte(src), 0o644); err != nil {
				t.Fatal(err)
			}
			continue
		}
		want, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("%v (run go test -run TestCensusSources -update)", err)
		}
		if src != string(want) {
			t.Errorf("generateQwenMegakernels differs from %s; run go test -run TestCensusSources -update and re-record the kernelbudget census", path)
		}
	}
}

// TestPlanChangesCompiledCode checks which kernels the plan choice changes
// in the code NVRTC compiles, comments aside. Of the plan's two rewrites,
// only fused_swiglu_gemv reaches compiled code, through the loop fusion
// of QwenFusedGateUpSilu; the RoPE and DownAdd kernels are the same code
// under either plan. The census agrees: in testdata/census.jsonl of
// nvidia/x/kernelbudget the fused and unfused units differ in text bytes
// only for QwenFusedGateUpSilu.
func TestPlanChangesCompiledCode(t *testing.T) {
	cfg := DefaultQwenConfig()
	code := func(rules []*egraph.Rewrite) map[string]string {
		plan, err := qwenLayerPlan(rules)
		if err != nil {
			t.Fatal(err)
		}
		src, err := generateQwenMegakernels(plan, &cfg)
		if err != nil {
			t.Fatal(err)
		}
		return kernelCode(src)
	}
	fused, unfused := code(qwenFusionRules()), code(nil)
	if len(fused) < 2 {
		t.Fatalf("fused plan: %d kernels, want several", len(fused)-1)
	}
	var differ []string
	for name, body := range fused {
		if b, ok := unfused[name]; !ok || b != body {
			differ = append(differ, name)
		}
	}
	for name := range unfused {
		if _, ok := fused[name]; !ok {
			differ = append(differ, name)
		}
	}
	slices.Sort(differ)
	if want := []string{"QwenFusedGateUpSilu"}; !slices.Equal(differ, want) {
		t.Errorf("plans differ in compiled code of %q, want %q", differ, want)
	}
}

// kernelCode splits CUDA source into its extern "C" __global__ entry
// functions by name, each with its // comments, blank lines and
// indentation removed. The text before the first entry is under "".
func kernelCode(src string) map[string]string {
	var b strings.Builder
	for line := range strings.Lines(src) {
		line, _, _ = strings.Cut(line, "//")
		if line = strings.TrimSpace(line); line != "" {
			b.WriteString(line)
			b.WriteByte('\n')
		}
	}
	const decl = `extern "C" __global__ void `
	parts := strings.Split(b.String(), decl)
	ks := map[string]string{"": parts[0]}
	for _, p := range parts[1:] {
		name, _, _ := strings.Cut(p, "(")
		ks[name] = p
	}
	return ks
}

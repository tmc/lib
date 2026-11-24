package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
)

func TestCuptiTestFlagParsing(t *testing.T) {
	cfg, err := newConfig([]string{"-type", "Mod", "-cuptitest", "k.cu"})
	if err != nil {
		t.Fatalf("newConfig(-cuptitest): %v", err)
	}
	if !cfg.cuptiTest {
		t.Fatal("cfg.cuptiTest = false, want true")
	}
	if got := cuptiTestName("k.cu.gen.go"); got != "k.cu.gen_cuptitest_test.go" {
		t.Fatalf("cuptiTestName = %q, want k.cu.gen_cuptitest_test.go", got)
	}
}

func TestGenerateCuptiTest_SIMTAndTileIR(t *testing.T) {
	libPath := testLibclangPath(t)
	baseWork := cmdwork.WorkspaceFile(t)

	cases := []struct {
		name      string
		typeName  string
		fileName  string
		flags     []string
		cuSource  string
		wantNames []string
	}{
		{
			name:     "SIMT",
			typeName: "SimtMod",
			fileName: "simt.cu",
			flags:    []string{"-std", "c++17", "-cuptitest"},
			cuSource: `
// cudabind: len(out) >= n
extern "C" __global__ void rms_norm(float* out, int n) {}
extern "C" __global__ void rope_apply(float* out, int n) {}
`,
			wantNames: []string{"rms_norm", "rope_apply"},
		},
		{
			name:     "PureTileIR",
			typeName: "TileMod",
			fileName: "tile.cu",
			flags:    []string{"-tile", "-std", "c++20", "-cuptitest"},
			cuSource: `#include <cuda/tile>
// cudabind: grid.x >= n
// cudabind: len(out) >= n
extern "C" __tile_global__ void tile_gemm(float* out, int n) {
    namespace ct = ::cuda::tiles;
    (void)sizeof(ct::shape<128, 128>);
}
`,
			wantNames: []string{"tile_gemm"},
		},
		{
			name:     "MixedPTXTileIR",
			typeName: "MixedMod",
			fileName: "mixed.cu",
			flags:    []string{"-tile", "-std", "c++20", "-cuptitest"},
			cuSource: `#include "cuda_tile.h"
extern "C" __global__ void simt_attn(float* out, int n) {}
extern "C" __tile_global__ void tile_attn(float* out, int n) {
    namespace ct = ::cuda::tiles;
    (void)sizeof(ct::shape<64, 128>);
}
`,
			wantNames: []string{"simt_attn", "tile_attn"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, tc.fileName), []byte(tc.cuSource), 0o600); err != nil {
				t.Fatal(err)
			}
			t.Chdir(dir)
			t.Setenv("GOPACKAGE", "tileirgen")
			args := append([]string{"-libclang", libPath, "-type", tc.typeName}, tc.flags...)
			args = append(args, tc.fileName)
			cfg, err := newConfig(args)
			if err != nil {
				t.Fatal(err)
			}
			if err := run(cfg); err != nil {
				t.Fatal(err)
			}
			cuptiFile := filepath.Join(dir, cuptiTestName(tc.fileName+".gen.go"))
			body, err := os.ReadFile(cuptiFile)
			if err != nil {
				t.Fatalf("missing generated cuptitest file %s: %v", cuptiFile, err)
			}
			s := string(body)
			for _, want := range []string{
				"Test" + tc.typeName + "CuptiSyntheticAttribution",
				"Test" + tc.typeName + "CuptiGraphNodeAttribution",
				"SyntheticSession:            true",
				"RequireMatchedOps:           true",
				"DisallowUnattributed:        true",
				"RequireGraphNodeAttribution: true",
				"DisableGraphNodeTracking:    false",
				"NOT hardware or",
				"cudaprof.StartStepProfiler(",
				"cudaprof.DoOp(",
				"memcpy_kernel",
				"P50DurNs",
				"CyclesP50",
				"CyclesMax",
				tc.typeName + "CuptiGoldenPprofVerifier",
				tc.typeName + "CuptiIKETVerifier",
			} {
				if !strings.Contains(s, want) {
					t.Errorf("generated cuptitest missing %q", want)
				}
			}

			// Add negative invariant controls that run inside the generated package
			// alongside Test<Type>CuptiSyntheticAttribution during `go test`.
			negTest := `package tileirgen

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func TestCuptiInvariantRefusals(t *testing.T) {
	// Refuse staging memcpy_kernel.
	repMemcpy := &cudaprof.StepSummary{
		Ops:                  []cudaprof.OpSummary{{Op: "op0", Launches: 1, KernelCount: 1, KernelDurationNs: 100, TotalDurationNs: 100}},
		Records:              []cudaprof.StepDeviceRecord{{Record: cuptix.ActivityRecord{Kind: cupti.ActivityKindConcurrentKernel, Name: "staging_memcpy_kernel", GraphNodeID: 1}, Op: "op0", DurationNs: 100}},
		KernelSpanNs:         100,
		StepSpanNs:           100,
		AttributedDurationNs: 100,
		AttributedLaunches:   1,
	}
	if err := ` + tc.typeName + `CheckCuptiInvariants(repMemcpy, ` + tc.typeName + `CuptiInvariants{ExpectedLaunches: map[string]int{"staging_memcpy_kernel": 1}}); err == nil || !strings.Contains(err.Error(), "memcpy_kernel") {
		t.Fatalf("memcpy_kernel error = %v", err)
	}

	// Refuse eager fallback (GraphNodeID == 0 and SourceGraphNodeID == 0).
	repEager := &cudaprof.StepSummary{
		Ops:                  []cudaprof.OpSummary{{Op: "op0", Launches: 1, KernelCount: 1, KernelDurationNs: 100, TotalDurationNs: 100}},
		Records:              []cudaprof.StepDeviceRecord{{Record: cuptix.ActivityRecord{Kind: cupti.ActivityKindConcurrentKernel, Name: "` + tc.wantNames[0] + `"}, Op: "op0", DurationNs: 100}},
		KernelSpanNs:         100,
		StepSpanNs:           100,
		AttributedDurationNs: 100,
		AttributedLaunches:   1,
	}
	if err := ` + tc.typeName + `CheckCuptiInvariants(repEager, ` + tc.typeName + `CuptiInvariants{ExpectedLaunches: map[string]int{"` + tc.wantNames[0] + `": 1}}); err == nil || !strings.Contains(err.Error(), "eager fallback") {
		t.Fatalf("eager fallback error = %v", err)
	}

	// Refuse inverted IKET cycles (CyclesP50 > CyclesMax).
	if err := ` + tc.typeName + `VerifyIKETSummaries(t, []cudaprof.StageSummary{{StageName: "s", P50DurNs: 100, MaxDurNs: 100, CyclesP50: 500, CyclesMax: 400}}); err == nil || !strings.Contains(err.Error(), "CyclesP50") {
		t.Fatalf("IKET cycles error = %v", err)
	}
}
`
			if err := os.WriteFile(filepath.Join(dir, "cupti_refusals_test.go"), []byte(negTest), 0o600); err != nil {
				t.Fatal(err)
			}

			// Compiles AND executes Test<Type>CuptiSyntheticAttribution + TestCuptiInvariantRefusals offline!
			compileAndTestGenerated(t, baseWork, dir)
		})
	}
}

func TestGenerate_WithoutCuptiTestFlagDoesNotEmitCuptiFile(t *testing.T) {
	libPath := testLibclangPath(t)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "plain.cu"), []byte(`extern "C" __global__ void k(float* x) {}`+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Chdir(dir)
	t.Setenv("GOPACKAGE", "plain")
	cfg, err := newConfig([]string{"-libclang", libPath, "-type", "PlainMod", "-std", "c++17", "plain.cu"})
	if err != nil {
		t.Fatal(err)
	}
	if err := run(cfg); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, cuptiTestName("plain.cu.gen.go"))); !os.IsNotExist(err) {
		t.Fatalf("unexpected cuptitest file emitted without -cuptitest: %v", err)
	}
}

func TestGenerateCuptiTest_LiveProfilerStopDeferGuard(t *testing.T) {
	cfg := &config{
		file:     "k.cu",
		output:   "k.cu.gen.go",
		pkg:      "pkg",
		typeName: "LiveMod",
		args:     []string{"-type", "LiveMod", "-cuptitest", "k.cu"},
	}
	m := &module{
		kernels: []*kernel{{name: "k0"}},
	}
	src, err := generateCuptiTest(cfg, m)
	if err != nil {
		t.Fatalf("generateCuptiTest: %v", err)
	}

	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "k_cuptitest_test.go", src, 0)
	if err != nil {
		t.Fatalf("parse generated cuptitest: %v\n%s", err, src)
	}
	var fn *ast.FuncDecl
	for _, d := range f.Decls {
		if fd, ok := d.(*ast.FuncDecl); ok && fd.Name.Name == "TestLiveModCuptiGraphNodeAttribution" {
			fn = fd
			break
		}
	}
	if fn == nil || fn.Body == nil {
		t.Fatalf("missing TestLiveModCuptiGraphNodeAttribution in:\n%s", src)
	}

	startIdx, deferIdx, runnerIdx, stopIdx := -1, -1, -1, -1
	deferGuardsStop := false
	for i, stmt := range fn.Body.List {
		stmtSrc := string(src[fset.Position(stmt.Pos()).Offset:fset.Position(stmt.End()).Offset])
		if startIdx < 0 && strings.Contains(stmtSrc, "cudaprof.StartStepProfiler(") {
			startIdx = i
		}
		if ds, ok := stmt.(*ast.DeferStmt); ok && strings.Contains(stmtSrc, "prof.Stop()") {
			deferIdx = i
			ast.Inspect(ds, func(n ast.Node) bool {
				if _, ok := n.(*ast.IfStmt); ok {
					deferGuardsStop = true
				}
				return true
			})
		}
		if runnerIdx < 0 && strings.Contains(stmtSrc, "LiveModCuptiLiveStepRunner(") {
			runnerIdx = i
		}
		if i > runnerIdx && runnerIdx >= 0 && strings.Contains(stmtSrc, "prof.Stop()") {
			stopIdx = i
		}
	}
	if startIdx < 0 {
		t.Fatalf("StartStepProfiler call not found in TestLiveModCuptiGraphNodeAttribution")
	}
	if deferIdx < 0 {
		t.Fatalf("expected defer guard calling prof.Stop() in TestLiveModCuptiGraphNodeAttribution:\n%s", src)
	}
	if !(startIdx < deferIdx && deferIdx < runnerIdx) {
		t.Fatalf("expected StartStepProfiler (%d) < defer prof.Stop (%d) < CuptiLiveStepRunner (%d)", startIdx, deferIdx, runnerIdx)
	}
	if !deferGuardsStop {
		t.Fatalf("expected defer prof.Stop() to be guarded by an idempotent stopped bool so normal path does not double-stop")
	}
	if stopIdx < 0 {
		t.Fatalf("expected normal-path prof.Stop() call after CuptiLiveStepRunner")
	}
}

func TestGenerateCuptiTest_CppMangledAndExternC(t *testing.T) {
	libPath := testLibclangPath(t)
	baseWork := cmdwork.WorkspaceFile(t)

	dir := t.TempDir()
	cu := `
extern "C" __global__ void c_rms_norm(float* out, int n) {}
__global__ void cpp_add(float* out, int n) {}
namespace ops {
__global__ void cpp_scale(float* out, float alpha, int n) {}
}
`
	if err := os.WriteFile(filepath.Join(dir, "mixed_linkage.cu"), []byte(cu), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Chdir(dir)
	t.Setenv("GOPACKAGE", "tileirgen")
	cfg, err := newConfig([]string{"-libclang", libPath, "-type", "LinkMod", "-std", "c++17", "-cuptitest", "mixed_linkage.cu"})
	if err != nil {
		t.Fatal(err)
	}
	if err := run(cfg); err != nil {
		t.Fatal(err)
	}

	probe := `package tileirgen

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func TestCuptiMangledAndExternCCensus(t *testing.T) {
	makeReport := func(names ...string) *cudaprof.StepSummary {
		var ops []cudaprof.OpSummary
		var recs []cudaprof.StepDeviceRecord
		for i, name := range names {
			op := "op" + string(rune('0'+i))
			ops = append(ops, cudaprof.OpSummary{Op: op, Launches: 1, KernelCount: 1, KernelDurationNs: 100, TotalDurationNs: 100})
			recs = append(recs, cudaprof.StepDeviceRecord{
				Record:     cuptix.ActivityRecord{Kind: cupti.ActivityKindConcurrentKernel, Name: name, GraphNodeID: uint64(i + 1)},
				Op:         op,
				DurationNs: 100,
			})
		}
		dur := uint64(len(names) * 100)
		return &cudaprof.StepSummary{
			Ops:                  ops,
			Records:              recs,
			KernelSpanNs:         dur,
			StepSpanNs:           dur,
			AttributedDurationNs: dur,
			AttributedLaunches:   len(names),
		}
	}

	// Default census uses unmangled k.name; CUPTI reports unmangled extern "C"
	// and Itanium-mangled C++ kernel names (both global and namespaced).
	liveReport := makeReport("c_rms_norm", "_Z7cpp_addPfi", "_ZN3ops9cpp_scaleEPffi")
	if err := LinkModCheckCuptiInvariants(liveReport, LinkModCuptiInvariants{
		ExpectedLaunches: LinkModDefaultCuptiExpectedLaunches(),
		AllowEager:       false,
	}); err != nil {
		t.Fatalf("mangled C++ + extern C census failed: %v", err)
	}

	// Explicit mangled key in ExpectedLaunches continues to match directly.
	if err := LinkModCheckCuptiInvariants(makeReport("_Z7cpp_addPfi"), LinkModCuptiInvariants{
		ExpectedLaunches: map[string]int{"_Z7cpp_addPfi": 1},
		AllowEager:       false,
	}); err != nil {
		t.Fatalf("explicit mangled census failed: %v", err)
	}

	// Must NOT false-positive match a kernel with a shared prefix/substring.
	if err := LinkModCheckCuptiInvariants(makeReport("c_rms_norm", "_Z14cpp_add_helperPfi", "_ZN3ops9cpp_scaleEPffi"), LinkModCuptiInvariants{
		ExpectedLaunches: LinkModDefaultCuptiExpectedLaunches(),
		AllowEager:       false,
	}); err == nil || !strings.Contains(err.Error(), "cpp_add") {
		t.Fatalf("expected failure for prefix-mismatched mangled kernel, got %v", err)
	}
}
`
	if err := os.WriteFile(filepath.Join(dir, "cupti_mangled_test.go"), []byte(probe), 0o600); err != nil {
		t.Fatal(err)
	}
	compileAndTestGenerated(t, baseWork, dir)
}

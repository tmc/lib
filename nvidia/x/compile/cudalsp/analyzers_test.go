package cudalsp

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
)

func TestDetectLanguage(t *testing.T) {
	tests := []struct {
		name   string
		uri    string
		langID string
		want   Language
	}{
		{"go ext", "file:///src/launch.go", "", LangGo},
		{"cuda cu", "file:///src/kernel.cu", "", LangCUDA},
		{"cuda cuh", "file:///src/quant.cuh", "", LangCUDA},
		{"cpp", "file:///src/host.cpp", "", LangCUDA},
		{"tileir", "file:///ir/gemm.tileir", "", LangTileIR},
		{"mlir", "file:///ir/gemm.mlir", "", LangTileIR},
		{"ptx", "file:///out/saxpy.ptx", "", LangPTX},
		{"sass", "file:///out/saxpy.sass", "", LangSASS},
		{"virtual ptx", "cudalsp://compile/abcdef1234567890/saxpy.ptx", "", LangPTX},
		{"profile json", "file:///prof/run.cudaprof.json", "", LangProfile},
		{"cubin", "file:///out/saxpy.cubin", "", LangCubin},
		{"explicit langID", "file:///untitled", "cuda-cpp", LangCUDA},
		{"unknown", "file:///README.md", "", LangUnknown},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := DetectLanguage(tc.uri, tc.langID); got != tc.want {
				t.Errorf("DetectLanguage(%q, %q) = %q, want %q", tc.uri, tc.langID, got, tc.want)
			}
		})
	}
}

func TestApplyTextChanges(t *testing.T) {
	tests := []struct {
		name    string
		init    string
		changes []TextDocumentContentChangeEvent
		want    string
		wantErr bool
	}{
		{
			name:    "full replace",
			init:    "old text",
			changes: []TextDocumentContentChangeEvent{{Text: "new text"}},
			want:    "new text",
		},
		{
			name: "incremental single line",
			init: "hello world\nsecond line\n",
			changes: []TextDocumentContentChangeEvent{{
				Range: &Range{Start: Position{Line: 0, Character: 6}, End: Position{Line: 0, Character: 11}},
				Text:  "cuda",
			}},
			want: "hello cuda\nsecond line\n",
		},
		{
			name: "incremental multi line",
			init: "a\nb\nc\n",
			changes: []TextDocumentContentChangeEvent{{
				Range: &Range{Start: Position{Line: 0, Character: 1}, End: Position{Line: 2, Character: 0}},
				Text:  "\nX\n",
			}},
			want: "a\nX\nc\n",
		},
		{
			name: "invalid reversed range",
			init: "abcdef",
			changes: []TextDocumentContentChangeEvent{{
				Range: &Range{Start: Position{Line: 0, Character: 4}, End: Position{Line: 0, Character: 2}},
				Text:  "x",
			}},
			wantErr: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ApplyTextChanges(tc.init, tc.changes)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %q", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Errorf("got %q, want %q", got, tc.want)
			}
		})
	}
}

const samplePTX = `.version 8.5
.target sm_90
.address_size 64

.file 1 "saxpy.cu"

.visible .entry saxpy(
	.param .u64 saxpy_param_0,
	.param .u64 saxpy_param_1,
	.param .f32 saxpy_param_2
)
{
	.reg .b64 %rd<4>;
	.reg .f32 %f<4>;
	.loc 1 6 0
	ld.param.u64 %rd1, [saxpy_param_0];
	ld.param.u64 %rd2, [saxpy_param_1];
	ld.param.f32 %f1, [saxpy_param_2];
	ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd1];
	st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
$L_done:
	bra $L_done;
	ret;
}
`

const sampleCUDA = `#include "helpers.cuh"

__device__ float helper_fma(float a, float b, float c) {
    return a * b + c;
}

__global__ void saxpy(const float* x, float* y, float a) {
    int i = threadIdx.x;
    y[i] = helper_fma(a, x[i], y[i]);
}
`

const sampleHeader = `// helpers.cuh
__device__ inline float clamp0(float v) { return v > 0.0f ? v : 0.0f; }
`

const sampleTileIR = `cuda_tile.module @kernels {
  cuda_tile.entry @saxpy(%arg0: !cuda_tile.ptr<f32>, %arg1: !cuda_tile.ptr<f32>) {
    %tok = cuda_tile.make_token : !cuda_tile.token
    %val, %tok2 = cuda_tile.load_ptr_tko %arg0, %tok : (!cuda_tile.ptr<f32>, !cuda_tile.token) -> (!cuda_tile.tile<16xf32>, !cuda_tile.token) loc("saxpy.cu":6:0)
    cuda_tile.return
  }
}
`

const sampleSASS = `.text.saxpy:
	//## File "saxpy.cu", line 6
	/*0000*/ S2R R0, SR_TID.X ;
	/*0010*/ IMAD.SHL.U32 R1, R0, 0x4, RZ ;
	/*0020*/ STS [R1+0x1000], R0 ;
	/*0030*/ ISETP.LT.AND P0, PT, R0, 0x10, PT ;
	/*0040*/ @!P0 BAR.SYNC 0x0 ;
	/*0050*/ BAR.SYNC 0x0 ;
	/*0060*/ BRA 0x0080 ;
	/*0070*/ NOP ;
	/*0080*/ EXIT ;
`

const sampleGo = `package host

type Kernel struct{}

func (Kernel) Launch(x, y uintptr, a float32) {}

func runSaxpy(k Kernel, x, y uintptr) {
	k.Launch(x, y, 2.0)
}
`

func TestGoAnalyzer(t *testing.T) {
	eng := NewEngine(EngineOptions{})
	goURI := "file:///ws/launch.go"
	ptxURI := "file:///ws/saxpy.ptx"
	eng.OpenDocument(ptxURI, "ptx", 1, samplePTX)
	eng.OpenDocument(goURI, "go", 1, sampleGo)

	// Unlinked Go launch must emit hint (never fabricate provenance).
	snap := eng.Snapshot()
	var foundUnverified bool
	for _, d := range snap.Diagnostics(goURI) {
		if d.Code == "launchgo.unverified" && d.Severity == SeverityHint {
			foundUnverified = true
		}
	}
	if !foundUnverified {
		t.Fatalf("expected launchgo.unverified hint diagnostic, got %+v", snap.Diagnostics(goURI))
	}

	// Register explicit provenance link from Go to PTX -> alignment diagnostic appears.
	goDoc := snap.Document(goURI)
	ptxDoc := snap.Document(ptxURI)
	snap, err := eng.LinkArtifacts(ProvenanceLink{
		FromURI:    goURI,
		FromDigest: goDoc.SHA256,
		ToURI:      ptxURI,
		ToDigest:   ptxDoc.SHA256,
		Kind:       "go-launch",
		Entry:      "saxpy",
		Provenance: "test:go-launch-link",
	})
	if err != nil {
		t.Fatalf("LinkArtifacts: %v", err)
	}
	var foundAlign bool
	for _, d := range snap.Diagnostics(goURI) {
		if d.Code == "launch.contract.alignment" {
			foundAlign = true
		}
	}
	if !foundAlign {
		t.Errorf("expected launch.contract.alignment diagnostic after provenance link, got %+v", snap.Diagnostics(goURI))
	}

	// Hover on launch site reports provenance and alignment contract.
	h := snap.Hover(goURI, Position{Line: 7, Character: 3})
	if h == nil || !strings.Contains(h.Contents.Value, "test:go-launch-link") || !strings.Contains(h.Contents.Value, "16B") {
		t.Errorf("unexpected Go launch hover: %+v", h)
	}

	// Go parse error produces SeverityError diagnostic.
	eng.OpenDocument("file:///ws/broken.go", "go", 1, "package broken\nfunc (\n")
	diags := eng.Snapshot().Diagnostics("file:///ws/broken.go")
	if len(diags) == 0 || diags[0].Severity != SeverityError {
		t.Errorf("expected Go parse error diagnostic, got %+v", diags)
	}
}

type stubCUDAFrontend struct {
	called bool
}

func (s *stubCUDAFrontend) ParseCUDA(uri string, src []byte) (*CUDAAnalysis, error) {
	s.called = true
	return &CUDAAnalysis{
		Frontend: "stub-treesitter",
		Functions: []CUDAFunction{{
			Name:      "custom_kernel",
			Entry:     true,
			Qualifier: "__global__",
			Signature: "__global__ void custom_kernel()",
			Line:      1,
			EndLine:   2,
		}},
	}, nil
}

func TestCUDAAnalyzerAndPluggableFrontend(t *testing.T) {
	eng := NewEngine(EngineOptions{})
	cuURI := "file:///ws/saxpy.cu"
	hdrURI := "file:///ws/helpers.cuh"
	ptxURI := "file:///ws/saxpy.ptx"
	eng.OpenDocument(hdrURI, "cuda", 1, sampleHeader)
	eng.OpenDocument(cuURI, "cuda", 1, sampleCUDA)
	eng.OpenDocument(ptxURI, "ptx", 1, samplePTX)

	snap := eng.Snapshot()
	syms := snap.DocumentSymbols(cuURI)
	if len(syms) != 2 {
		t.Fatalf("expected 2 CUDA symbols (helper_fma, saxpy), got %+v", syms)
	}

	// Go-to-Def on #include "helpers.cuh" jumps to header.
	defs := snap.Definition(cuURI, Position{Line: 0, Character: 12})
	if len(defs) == 0 || defs[0].URI != hdrURI {
		t.Errorf("expected #include definition to jump to %s, got %+v", hdrURI, defs)
	}

	// Go-to-Def on helper_fma call jumps to device function declaration.
	defs = snap.Definition(cuURI, Position{Line: 8, Character: 15})
	if len(defs) == 0 || defs[0].URI != cuURI || defs[0].Range.Start.Line != 2 {
		t.Errorf("expected helper_fma definition at line 2, got %+v", defs)
	}

	// Provenance-linked PTX with mismatched baseline signature triggers hotswap.abi error on CUDA.
	eng.SetBaselineSignature("saxpy", cuda.Signature{
		KernelName: "saxpy",
		Params:     []cuda.Param{{Name: "only_one", Type: "u64", Size: 8}},
	})
	snap = eng.Snapshot()
	snap, err := eng.LinkArtifacts(ProvenanceLink{
		FromURI:    cuURI,
		FromDigest: snap.Document(cuURI).SHA256,
		ToURI:      ptxURI,
		ToDigest:   snap.Document(ptxURI).SHA256,
		Kind:       "cuda-to-ptx",
		Entry:      "saxpy",
		Provenance: "nvrtc:sm_90",
	})
	if err != nil {
		t.Fatalf("LinkArtifacts: %v", err)
	}
	var foundABI bool
	for _, d := range snap.Diagnostics(cuURI) {
		if d.Code == "hotswap.abi" && d.Severity == SeverityError {
			foundABI = true
		}
	}
	if !foundABI {
		t.Errorf("expected hotswap.abi error on CUDA doc, got %+v", snap.Diagnostics(cuURI))
	}

	// Unclosed brace produces syntax diagnostic.
	eng.OpenDocument("file:///ws/bad.cu", "cuda", 1, "__global__ void broken() {\n  int x = 1;\n")
	badDiags := eng.Snapshot().Diagnostics("file:///ws/bad.cu")
	if len(badDiags) == 0 || badDiags[0].Severity != SeverityError {
		t.Errorf("expected CUDA syntax error for unclosed brace, got %+v", badDiags)
	}

	// Pluggable CUDAFrontend override.
	stub := &stubCUDAFrontend{}
	eng2 := NewEngine(EngineOptions{CUDAFrontend: stub})
	eng2.OpenDocument("file:///ws/custom.cu", "cuda", 1, "__global__ void custom_kernel() {}")
	if !stub.called {
		t.Fatal("expected custom CUDAFrontend.ParseCUDA to be called")
	}
	h := eng2.Snapshot().Hover("file:///ws/custom.cu", Position{Line: 0, Character: 10})
	if h == nil || !strings.Contains(h.Contents.Value, "stub-treesitter") {
		t.Errorf("expected stub-treesitter in hover, got %+v", h)
	}
}

func TestTileIRAnalyzer(t *testing.T) {
	eng := NewEngine(EngineOptions{})
	uri := "file:///ws/saxpy.tileir"
	eng.OpenDocument(uri, "tileir", 1, sampleTileIR)
	snap := eng.Snapshot()

	// Should flag both scalar memory fallback warning and verify token hazard error.
	var foundFallback, foundTokenHazard bool
	for _, d := range snap.Diagnostics(uri) {
		if d.Code == "tileir.audit.scalar_fallback" && d.Severity == SeverityWarning {
			foundFallback = true
		}
		if strings.HasPrefix(d.Code, "tileir.token.") && d.Severity == SeverityError {
			foundTokenHazard = true
		}
	}
	if !foundFallback {
		t.Errorf("expected tileir.audit.scalar_fallback warning, got %+v", snap.Diagnostics(uri))
	}
	if !foundTokenHazard {
		t.Errorf("expected tileir.token.* error from tileir.Verify(), got %+v", snap.Diagnostics(uri))
	}

	// Hover on load_ptr_tko returns opspec documentation.
	h := snap.Hover(uri, Position{Line: 3, Character: 22})
	if h == nil || !strings.Contains(h.Contents.Value, "load_ptr_tko") {
		t.Errorf("expected Tile IR hover for load_ptr_tko, got %+v", h)
	}

	// Completion offers cuda_tile ops.
	comp := snap.Completion(uri, Position{Line: 3, Character: 25})
	if comp == nil || len(comp.Items) == 0 {
		t.Fatalf("expected Tile IR completion items")
	}

	// Formatting round-trips via tileir.Module.String().
	edits, err := snap.Format(uri)
	if err != nil {
		t.Fatalf("Format(tileir): %v", err)
	}
	if len(edits) > 0 && !strings.Contains(edits[0].NewText, "cuda_tile.module") {
		t.Errorf("unexpected formatted Tile IR: %q", edits[0].NewText)
	}

	// Document symbols include saxpy.
	syms := snap.DocumentSymbols(uri)
	if len(syms) != 1 || syms[0].Name != "saxpy" {
		t.Errorf("expected Tile IR symbol saxpy, got %+v", syms)
	}
}

func TestPTXAnalyzer(t *testing.T) {
	yieldParam := 0
	eng := NewEngine(EngineOptions{
		YieldParam: &yieldParam,
		BaselineSignatures: map[string]cuda.Signature{
			"saxpy": {
				KernelName: "saxpy",
				Params:     []cuda.Param{{Name: "a", Type: "u64", Size: 8}}, // mismatched count
			},
		},
	})
	uri := "file:///ws/saxpy.ptx"
	eng.OpenDocument(uri, "ptx", 1, samplePTX)
	snap := eng.Snapshot()

	var foundABI, foundYield bool
	for _, d := range snap.Diagnostics(uri) {
		if d.Code == "hotswap.abi" && d.Severity == SeverityError {
			foundABI = true
		}
		if d.Code == "hotswap.yield" {
			foundYield = true
		}
	}
	if !foundABI {
		t.Errorf("expected hotswap.abi diagnostic, got %+v", snap.Diagnostics(uri))
	}
	if !foundYield {
		t.Errorf("expected hotswap.yield diagnostic (bra self-loop is unbounded), got %+v", snap.Diagnostics(uri))
	}

	// Derived alignment inlay hint on .entry line.
	hints := snap.InlayHints(uri, Range{Start: Position{Line: 0}, End: Position{Line: 25}})
	var foundAlignHint bool
	for _, h := range hints {
		if strings.Contains(h.Label, "16B") {
			foundAlignHint = true
		}
	}
	if !foundAlignHint {
		t.Errorf("expected 16B alignment inlay hint on PTX entry, got %+v", hints)
	}

	// Hover on ld.global.v4.f32 returns PTX ISA documentation.
	h := snap.Hover(uri, Position{Line: 18, Character: 4})
	if h == nil || !strings.Contains(strings.ToLower(h.Contents.Value), "ld") {
		t.Errorf("expected PTX ISA hover on ld instruction, got %+v", h)
	}

	// Go-to-Def on branch target $L_done jumps to label definition line.
	defs := snap.Definition(uri, Position{Line: 21, Character: 8})
	if len(defs) == 0 || defs[0].Range.Start.Line != 20 {
		t.Errorf("expected PTX label definition at line 20, got %+v", defs)
	}

	// PTX formatting via ptxast.Print works.
	edits, err := snap.Format(uri)
	if err != nil {
		t.Fatalf("Format(ptx): %v", err)
	}
	if len(edits) == 0 || !strings.Contains(edits[0].NewText, ".version 8.5") {
		t.Errorf("expected non-empty formatted PTX edit, got %+v", edits)
	}

	// Syntax error produces ptx.parse error.
	eng.OpenDocument("file:///ws/bad.ptx", "ptx", 1, ".version 8.5\n.entry broken( { }\n")
	badDiags := eng.Snapshot().Diagnostics("file:///ws/bad.ptx")
	if len(badDiags) == 0 || badDiags[0].Code != "ptx.parse" {
		t.Errorf("expected ptx.parse error, got %+v", badDiags)
	}
}

func TestSASSAnalyzer(t *testing.T) {
	eng := NewEngine(EngineOptions{
		SharedLimit: &sass.SharedLimit{Bytes: 2048, BlockX: 32}, // 0x1000 > 2048 -> proved OOB!
		BlockDims:   [3]int{32, 1, 1},
		MaxThreads:  32,
	})
	uri := "file:///ws/saxpy.sass"
	eng.OpenDocument(uri, "sass", 1, sampleSASS)
	snap := eng.Snapshot()

	var foundOOB, foundBarrier bool
	for _, d := range snap.Diagnostics(uri) {
		if d.Code == "sass.shared_oob" && d.Severity == SeverityError {
			foundOOB = true
		}
		if d.Code == "sass.barrier_divergent" && d.Severity == SeverityError {
			foundBarrier = true
		}
	}
	if !foundOOB {
		t.Errorf("expected sass.shared_oob error, got %+v", snap.Diagnostics(uri))
	}
	if !foundBarrier {
		t.Errorf("expected sass.barrier_divergent error, got %+v", snap.Diagnostics(uri))
	}

	// Hover on STS reports opcode, PC, and honest unmeasured occupancy (never fabricated).
	h := snap.Hover(uri, Position{Line: 4, Character: 10})
	if h == nil || !strings.Contains(h.Contents.Value, "STS") || !strings.Contains(h.Contents.Value, "unmeasured") {
		t.Errorf("expected SASS hover with STS and unmeasured occupancy, got %+v", h)
	}

	// Branch Go-to-Def on BRA 0x0080 jumps to EXIT line (line 10).
	defs := snap.Definition(uri, Position{Line: 8, Character: 12})
	if len(defs) == 0 || defs[0].Range.Start.Line != 10 {
		t.Errorf("expected SASS BRA target at line 10, got %+v", defs)
	}

	// Document symbols include function and basic block children.
	syms := snap.DocumentSymbols(uri)
	if len(syms) != 1 || syms[0].Name != "saxpy" || len(syms[0].Children) < 2 {
		t.Errorf("expected SASS function symbol with basic blocks, got %+v", syms)
	}

	// Invalid CUBIN returns a clean error without panicking.
	if _, _, err := eng.OpenCubin("bad.cubin", []byte("not-an-elf"), ""); err == nil {
		t.Error("expected OpenCubin to reject invalid binary")
	}
}

func makeValidAdviseJSON(t *testing.T, entry, artifactDigest, file string, line int, pc uint64) []byte {
	t.Helper()
	share := 42.5
	ev, err := obsevidence.NewEvidence(obsevidence.EvidenceRecord{
		Class:  obsevidence.Derived,
		Number: &share,
		Unit:   "percent",
		Basis:  "device_time_nanos / total_device_time_nanos",
		Source: obsevidence.EvidenceSource{
			Identity: obsevidence.EvidenceIdentity{
				ArtifactDigest: artifactDigest,
				Entry:          entry,
				Target:         "sm_90",
				CompilerKey:    strings.Repeat("b", 64),
				WorkloadKey:    strings.Repeat("c", 64),
			},
			Producer: "cudaprof-test",
			Locator:  "capture#1",
		},
	})
	if err != nil {
		t.Fatalf("NewEvidence: %v", err)
	}
	rep := advise.Report{
		Items: []advise.Item{{
			Rule:                     "memory.uncoalesced",
			ClassifiedShare:          &ev,
			Severity:                 advise.SeverityCost,
			Category:                 advise.CategoryMemory,
			EvidenceLevel:            advise.EvidenceObserved,
			Location:                 advise.Location{Kernel: entry, File: file, Line: line, PC: pc},
			Finding:                  "uncoalesced global memory transactions",
			ActionableRecommendation: "vectorize loads to 128-bit",
		}},
	}
	data, err := json.Marshal(&rep)
	if err != nil {
		t.Fatalf("Marshal advise.Report: %v", err)
	}
	return data
}

func TestAttachProfileValidationAndProvenance(t *testing.T) {
	eng := NewEngine(EngineOptions{})
	cuURI := "file:///ws/saxpy.cu"
	otherURI := "file:///ws/other_saxpy.cu"
	eng.OpenDocument(cuURI, "cuda", 1, sampleCUDA)
	// Different file with SAME kernel symbol name "saxpy" but different digest.
	eng.OpenDocument(otherURI, "cuda", 1, "// different file\n"+sampleCUDA)

	cuDigest := eng.Snapshot().Document(cuURI).SHA256

	// 1. Reject report that fails ValidateEvidence() (fabricated measured profile share).
	badJSON := []byte(`{"items":[{"rule":"bad.rule","severity":"Cost","category":"Memory","evidence_level":"observed","location":{"kernel":"saxpy"},"finding":"fake","actionable_recommendation":"none","classified_share":{"class":"measured","number":50,"unit":"percent","basis":"ratio","source":{"identity":{"artifact_digest":"` + cuDigest + `","entry":"saxpy","target":"sm_90","compiler_key":"` + strings.Repeat("b", 64) + `","workload_key":"` + strings.Repeat("c", 64) + `"},"producer":"fake","locator":"1"}}}]}`)
	if _, _, err := eng.AttachProfile("bad.json", badJSON, ProfileProvenance{ArtifactDigest: cuDigest}); err == nil {
		t.Fatal("expected AttachProfile to reject fabricated measured share via ValidateEvidence()")
	}

	// 2. Reject report with empty rule id.
	emptyRuleJSON := []byte(`{"items":[{"rule":"","severity":"Cost","category":"Memory","evidence_level":"unmeasured","location":{"kernel":"saxpy"},"finding":"missing rule","actionable_recommendation":"none"}]}`)
	if _, _, err := eng.AttachProfile("empty.json", emptyRuleJSON, ProfileProvenance{ArtifactDigest: cuDigest}); err == nil {
		t.Fatal("expected AttachProfile to reject empty rule id")
	}

	// 3. Valid report projects ONLY onto cuURI (matching digest), NEVER onto otherURI.
	validJSON := makeValidAdviseJSON(t, "saxpy", cuDigest, "saxpy.cu", 8, 0)
	prof, snap, err := eng.AttachProfile("run.cudaprof.json", validJSON, ProfileProvenance{
		ArtifactDigest: cuDigest,
		Provenance:     "cupti:run-1",
	})
	if err != nil {
		t.Fatalf("AttachProfile valid: %v", err)
	}
	if snap.VirtualDocument(prof.VirtualURI) == nil {
		t.Fatalf("expected virtual summary doc at %s", prof.VirtualURI)
	}

	var foundOnMatched bool
	for _, d := range snap.Diagnostics(cuURI) {
		if d.Source == "cudalsp/cudaprof" && strings.Contains(d.Message, "[derived]") {
			foundOnMatched = true
		}
	}
	if !foundOnMatched {
		t.Errorf("expected [derived] cudaprof diagnostic on matched CUDA doc, got %+v", snap.Diagnostics(cuURI))
	}

	// Negative provenance control: otherURI has the exact same kernel name "saxpy"
	// but a different digest and no provenance link -> must receive ZERO profile diagnostics!
	for _, d := range snap.Diagnostics(otherURI) {
		if d.Source == "cudalsp/cudaprof" {
			t.Errorf("PROVENANCE VIOLATION: profile leaked onto unlinked doc with same symbol name: %+v", d)
		}
	}

	// Negative stale-digest control: attaching with BOTH TargetURI and ArtifactDigest
	// must stop projecting findings as soon as the document is edited (changing SHA-256).
	if _, snap, err = eng.AttachProfile("run-both.cudaprof.json", validJSON, ProfileProvenance{
		TargetURI:      cuURI,
		ArtifactDigest: cuDigest,
		Provenance:     "cupti:run-both",
	}); err != nil {
		t.Fatalf("AttachProfile with TargetURI+ArtifactDigest: %v", err)
	}
	snap, err = eng.ChangeDocument(cuURI, 2, []TextDocumentContentChangeEvent{{Text: "// edited\n" + sampleCUDA}})
	if err != nil {
		t.Fatalf("ChangeDocument: %v", err)
	}
	for _, d := range snap.Diagnostics(cuURI) {
		if d.Source == "cudalsp/cudaprof" {
			t.Errorf("PROVENANCE VIOLATION: stale profile continued projecting onto edited doc despite digest mismatch: %+v", d)
		}
	}
}

func TestSemanticTokensDoNotOverlap(t *testing.T) {
	tests := []struct {
		uri  string
		text string
	}{
		{"file:///test.go", "package main\nfunc main() {} // comment"},
		{"file:///test.cu", "__global__ void k() {} // comment"},
		{"file:///test.tileir", "cuda_tile.module @m {\n cuda_tile.entry @k(%p: !cuda_tile.ptr<f32>) {\n cuda_tile.return\n }\n}"},
		{"file:///test.ptx", ".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry k() {\n mov.u32 %r1, %tid.x;\n ret;\n}"},
		{"file:///test.sass", ".text.k:\n /*0000*/ @P0 MOV R1, R2 ;"},
		{"file:///test.cudaprof.json", "{}"},
	}
	for _, tt := range tests {
		t.Run(tt.uri, func(t *testing.T) {
			snap := NewEngine(EngineOptions{}).OpenDocument(tt.uri, "", 1, tt.text)
			data := snap.SemanticTokens(tt.uri).Data
			if len(data)%5 != 0 {
				t.Fatalf("incomplete token: %v", data)
			}
			if !strings.HasSuffix(tt.uri, ".json") && len(data) == 0 {
				t.Fatal("expected at least one token")
			}
			var start, end uint32
			for i := 0; i < len(data); i += 5 {
				if data[i] != 0 {
					start, end = 0, 0
				}
				start += data[i+1]
				if start < end || data[i+2] == 0 {
					t.Fatalf("invalid token at index %d: start=%d previous end=%d data=%v", i/5, start, end, data)
				}
				end = start + data[i+2]
			}
		})
	}
}

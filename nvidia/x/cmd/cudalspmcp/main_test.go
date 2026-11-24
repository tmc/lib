package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
	"github.com/tmc/lib/nvidia/x/host/txtar"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
	"github.com/tmc/lib/treesitter"
	"github.com/tmc/lib/treesitter/astedit"
)

func connectInMemory(t *testing.T, h *harness) (*mcp.ClientSession, func()) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	s := newServer(h)
	left, right := mcp.NewInMemoryTransports()
	ss, err := s.Connect(ctx, left, nil)
	if err != nil {
		cancel()
		t.Fatalf("server Connect: %v", err)
	}
	client := mcp.NewClient(&mcp.Implementation{Name: "test-client", Version: "0.1.0"}, nil)
	cs, err := client.Connect(ctx, right, nil)
	if err != nil {
		_ = ss.Close()
		cancel()
		t.Fatalf("client Connect: %v", err)
	}
	return cs, func() {
		_ = cs.Close()
		_ = ss.Close()
		cancel()
	}
}

func callToolJSON[T any](t *testing.T, cs *mcp.ClientSession, name string, args map[string]any) (T, bool, string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	res, err := cs.CallTool(ctx, &mcp.CallToolParams{Name: name, Arguments: args})
	if err != nil {
		t.Fatalf("CallTool(%s): %v", name, err)
	}
	var raw string
	if len(res.Content) > 0 {
		if tc, ok := res.Content[0].(*mcp.TextContent); ok {
			raw = tc.Text
		}
	}
	var out T
	if raw != "" {
		_ = json.Unmarshal([]byte(raw), &out)
	}
	return out, res.IsError, raw
}

func TestAllMCPToolsRegistered(t *testing.T) {
	h, err := newHarness(harnessConfig{})
	if err != nil {
		t.Fatalf("newHarness: %v", err)
	}
	cs, cleanup := connectInMemory(t, h)
	defer cleanup()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	listed, err := cs.ListTools(ctx, nil)
	if err != nil {
		t.Fatalf("ListTools: %v", err)
	}
	got := make([]string, 0, len(listed.Tools))
	for _, tool := range listed.Tools {
		got = append(got, tool.Name)
	}
	slices.Sort(got)
	want := []string{
		"advise_feedback",
		"advise_findings",
		"advise_stats",
		"attempt_begin",
		"attempt_end",
		"check_correctness",
		"export_txtar",
		"hypothesis_add",
		"hypothesis_update",
		"lsp_correlate",
		"lsp_diagnostics",
		"lsp_hover",
		"lsp_link_artifacts",
		"lsp_profile_advise",
		"session_conclude",
		"session_export_txtar",
		"session_list",
		"session_read",
		"session_start",
		"vfs_ast_outline",
		"vfs_diff",
		"vfs_edit",
		"vfs_list",
		"vfs_read",
		"vfs_revert",
	}
	if !slices.Equal(got, want) {
		t.Fatalf("registered tools = %v, want %v", got, want)
	}
}

func TestTSCUDAFrontendFallbackAndNative(t *testing.T) {
	unavailEd := astedit.New(astedit.LanguageLoaderFunc(func(string) (*treesitter.Language, error) {
		return nil, astedit.ErrUnavailable
	}))
	fe := newTSCUDAFrontend(unavailEd)
	src := []byte(`#include "common.cuh"
__device__ float scale(float x) { return x * 2.0f; }
__global__ void saxpy(const float* x, float* y) {
    int i = threadIdx.x;
    y[i] = scale(x[i]);
}
`)
	analysis, err := fe.ParseCUDA("file:///kernel/saxpy.cu", src)
	if err != nil {
		t.Fatalf("ParseCUDA fallback error: %v", err)
	}
	if analysis.Frontend != "cudacallgraph-fallback" {
		t.Errorf("Frontend = %q, want cudacallgraph-fallback", analysis.Frontend)
	}
	if len(analysis.Includes) != 1 || analysis.Includes[0].Path != "common.cuh" {
		t.Errorf("Includes = %+v, want [common.cuh]", analysis.Includes)
	}
	if len(analysis.Functions) != 2 {
		t.Fatalf("Functions = %+v, want 2 functions", analysis.Functions)
	}

	// Verify native tree-sitter C frontend when c grammar is installed.
	if _, err := astedit.DefaultLoader().LoadLanguage("c"); err == nil {
		nativeFE := newTSCUDAFrontend(astedit.New(nil))
		cSrc := []byte("int add(int a, int b) {\n    return a + b;\n}\n")
		cAnalysis, err := nativeFE.ParseCUDA("file:///src/add.c", cSrc)
		if err != nil {
			t.Fatalf("ParseCUDA native C: %v", err)
		}
		if cAnalysis.Frontend != "treesitter/c" {
			t.Errorf("Frontend = %q, want treesitter/c", cAnalysis.Frontend)
		}
		if len(cAnalysis.Functions) != 1 || cAnalysis.Functions[0].Name != "add" {
			t.Errorf("Functions = %+v, want [add]", cAnalysis.Functions)
		}
	}
}

func TestVFSToolsNativeTreeSitterC(t *testing.T) {
	if _, err := astedit.DefaultLoader().LoadLanguage("c"); err != nil {
		if errors.Is(err, astedit.ErrUnavailable) {
			t.Skipf("native tree-sitter c grammar unavailable: %v", err)
		}
		t.Fatalf("LoadLanguage(c): %v", err)
	}

	dir := t.TempDir()
	seedPath := filepath.Join(dir, "seed.txtar")
	seedData := `-- src/math.c --
#define SCALE 2

int sum_array(const int *a, int n) {
    int acc = 0;
    for (int i = 0; i < n; i++) {
        acc += a[i] * SCALE;
    }
    return acc;
}
`
	if err := os.WriteFile(seedPath, []byte(seedData), 0o644); err != nil {
		t.Fatal(err)
	}

	h, err := newHarness(harnessConfig{
		SeedPath:      seedPath,
		WritablePaths: []string{"src/math.c"},
		OutDir:        filepath.Join(dir, "out"),
	})
	if err != nil {
		t.Fatalf("newHarness: %v", err)
	}
	cs, cleanup := connectInMemory(t, h)
	defer cleanup()

	// Outline with native tree-sitter C grammar.
	outline, isErr, raw := callToolJSON[vfsASTOutlineOutput](t, cs, "vfs_ast_outline", map[string]any{"path": "src/math.c"})
	if isErr {
		t.Fatalf("vfs_ast_outline error: %s", raw)
	}
	if outline.Backend != "treesitter/c" {
		t.Fatalf("outline backend = %q, want treesitter/c", outline.Backend)
	}
	var loopID, fnID string
	for _, n := range outline.Nodes {
		if n.Kind == "for_statement" {
			loopID = n.ID
		}
		if n.Kind == "function_definition" && n.Name == "sum_array" {
			fnID = n.ID
		}
	}
	if loopID == "" || fnID == "" {
		t.Fatalf("missing expected outline nodes (loop=%q fn=%q): %+v", loopID, fnID, outline.Nodes)
	}

	// Bounded S-expression query.
	qOut, isErr, raw := callToolJSON[vfsASTOutlineOutput](t, cs, "vfs_ast_outline", map[string]any{
		"path":        "src/math.c",
		"query":       "(for_statement) @loop",
		"max_matches": 5,
	})
	if isErr || len(qOut.Matches) != 1 {
		t.Fatalf("vfs_ast_outline query failed (isErr=%v): %s", isErr, raw)
	}

	// Read symbol whole and body.
	bodyOut, isErr, raw := callToolJSON[vfsReadSymbolOutput](t, cs, "vfs_read", map[string]any{
		"path":   "src/math.c",
		"symbol": "sum_array",
		"part":   "body",
	})
	if isErr || bodyOut.Backend != "treesitter/c" || !strings.Contains(bodyOut.Text, "acc += a[i] * SCALE;") {
		t.Fatalf("vfs_read symbol body failed (isErr=%v): %s", isErr, raw)
	}

	// Syntax gate rejects broken syntax by default.
	_, isErr, raw = callToolJSON[vfsEditOutput](t, cs, "vfs_edit", map[string]any{
		"path":         "src/math.c",
		"expected_rev": 0,
		"edits": []map[string]any{{
			"op":       "replace_symbol_body",
			"symbol":   "sum_array",
			"new_text": "{ int broken = (1 + ; }",
		}},
	})
	if !isErr {
		t.Fatalf("expected syntax gate rejection, got success: %s", raw)
	}

	// Replace node + insert before node atomically.
	editOut, isErr, raw := callToolJSON[vfsEditOutput](t, cs, "vfs_edit", map[string]any{
		"path":         "src/math.c",
		"expected_rev": 0,
		"edits": []map[string]any{
			{"op": "insert_before_node", "node_id": fnID, "new_text": "// Computes sum.\n"},
			{"op": "replace_node", "node_id": loopID, "new_text": "for (int i = 0; i < n; i++) {\n        acc += a[i];\n    }"},
		},
	})
	if isErr || editOut.NewRev != 1 || editOut.Backend != "treesitter/c" {
		t.Fatalf("vfs_edit replace_node failed (isErr=%v): %s", isErr, raw)
	}
	if !strings.Contains(editOut.Diff, "+// Computes sum.") || !strings.Contains(editOut.Diff, "+        acc += a[i];") {
		t.Errorf("unexpected diff:\n%s", editOut.Diff)
	}

	// Replace query match with expect_matches.
	qEdit, isErr, raw := callToolJSON[vfsEditOutput](t, cs, "vfs_edit", map[string]any{
		"path":         "src/math.c",
		"expected_rev": 1,
		"edits": []map[string]any{{
			"op":             "replace_query_match",
			"query":          `((identifier) @id (#eq? @id "SCALE"))`,
			"capture":        "id",
			"expect_matches": 1,
			"new_text":       "FACTOR",
		}},
	})
	if isErr || qEdit.NewRev != 2 {
		t.Fatalf("vfs_edit replace_query_match failed (isErr=%v): %s", isErr, raw)
	}

	// Diff rev 0 -> 2 and revert to 0.
	diffOut, isErr, raw := callToolJSON[vfsDiffOutput](t, cs, "vfs_diff", map[string]any{"from_rev": 0})
	if isErr || diffOut.ToRev != 2 || !strings.Contains(diffOut.Diff, "FACTOR") {
		t.Fatalf("vfs_diff failed (isErr=%v): %s", isErr, raw)
	}
	revOut, isErr, raw := callToolJSON[vfsRevertOutput](t, cs, "vfs_revert", map[string]any{"target_rev": 0})
	if isErr || revOut.NewRev != 3 {
		t.Fatalf("vfs_revert failed (isErr=%v): %s", isErr, raw)
	}
	rr, isErr, raw := callToolJSON[txtar.ReadResult](t, cs, "vfs_read", map[string]any{"path": "src/math.c"})
	if isErr || !strings.Contains(rr.Text, "#define SCALE 2") {
		t.Fatalf("post-revert read mismatch (isErr=%v): %s", isErr, raw)
	}
}

func TestRootDirLSPProfileAndExport(t *testing.T) {
	dir := t.TempDir()
	wsDir := filepath.Join(dir, "ws")
	if err := os.MkdirAll(filepath.Join(wsDir, "compiled"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(wsDir, "kernel"), 0o755); err != nil {
		t.Fatal(err)
	}
	cuSrc := `__global__ void saxpy(const float* x, float* y, float a) {
    int i = threadIdx.x;
    y[i] = a * x[i] + y[i];
}
`
	ptxSrc := `.version 8.5
.target sm_90
.address_size 64
.file 1 "saxpy.cu"
.visible .entry saxpy(.param .u64 p0, .param .u64 p1, .param .f32 p2)
{
	.reg .b64 %rd<3>;
	.reg .f32 %f<3>;
	.loc 1 3 0
	ld.param.u64 %rd1, [p0];
	ld.param.u64 %rd2, [p1];
	ld.global.v4.f32 {%f0, %f1, %f2, %f0}, [%rd1];
	ret;
}
`
	if err := os.WriteFile(filepath.Join(wsDir, "kernel", "saxpy.cu"), []byte(cuSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wsDir, "compiled", "saxpy.ptx"), []byte(ptxSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	// Create a valid cudaprof/advise report bound by exact CUDA digest provenance.
	cuDigest := sha256Hex([]byte(cuSrc))
	share := 38.0
	ev, err := obsevidence.NewEvidence(obsevidence.EvidenceRecord{
		Class:  obsevidence.Derived,
		Number: &share,
		Unit:   "percent",
		Basis:  "stall_cycles / total_cycles",
		Source: obsevidence.EvidenceSource{
			Identity: obsevidence.EvidenceIdentity{
				ArtifactDigest: cuDigest,
				Entry:          "saxpy",
				Target:         "sm_90",
				CompilerKey:    strings.Repeat("a", 64),
				WorkloadKey:    strings.Repeat("b", 64),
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
			Location:                 advise.Location{Kernel: "saxpy", File: "saxpy.cu", Line: 3},
			Finding:                  "uncoalesced global loads",
			ActionableRecommendation: "vectorize to float4",
		}},
	}
	profBytes, err := json.Marshal(&rep)
	if err != nil {
		t.Fatal(err)
	}
	profPath := filepath.Join(dir, "profile.json")
	if err := os.WriteFile(profPath, profBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	// Verify invalid profile is rejected by ValidateEvidence().
	badProfPath := filepath.Join(dir, "bad_profile.json")
	badProf := `{"items":[{"rule":"","severity":"Cost","category":"Memory","evidence_level":"unmeasured","location":{"kernel":"saxpy"},"finding":"bad","actionable_recommendation":"none"}]}`
	if err := os.WriteFile(badProfPath, []byte(badProf), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := newHarness(harnessConfig{RootDir: wsDir, ProfilePath: badProfPath}); err == nil {
		t.Fatal("expected invalid profile to be rejected")
	}

	outDir := filepath.Join(dir, "out")
	h, err := newHarness(harnessConfig{
		RootDir:     wsDir,
		ProfilePath: profPath,
		OutDir:      outDir,
	})
	if err != nil {
		t.Fatalf("newHarness: %v", err)
	}

	// Register explicit provenance link between CUDA and PTX for correlation test.
	snap := h.engine.Snapshot()
	if _, err := h.engine.LinkArtifacts(cudalsp.ProvenanceLink{
		FromURI:    vfsURI("kernel/saxpy.cu"),
		FromDigest: snap.Document(vfsURI("kernel/saxpy.cu")).SHA256,
		ToURI:      vfsURI("compiled/saxpy.ptx"),
		ToDigest:   snap.Document(vfsURI("compiled/saxpy.ptx")).SHA256,
		Kind:       "cuda-to-ptx",
		Entry:      "saxpy",
		Provenance: "test:nvrtc",
	}); err != nil {
		t.Fatalf("LinkArtifacts: %v", err)
	}

	cs, cleanup := connectInMemory(t, h)
	defer cleanup()

	// Root mode defaults all files to ModeReadOnly.
	listOut, isErr, raw := callToolJSON[vfsListOutput](t, cs, "vfs_list", map[string]any{})
	if isErr {
		t.Fatalf("vfs_list error: %s", raw)
	}
	for _, f := range listOut.Files {
		if f.Path == "kernel/saxpy.cu" && f.Mode != txtar.ModeReadOnly {
			t.Errorf("expected root file %s to be readonly, got %s", f.Path, f.Mode)
		}
	}

	// PTX outline via cudalsp symbols.
	ptxOut, isErr, raw := callToolJSON[vfsASTOutlineOutput](t, cs, "vfs_ast_outline", map[string]any{"path": "compiled/saxpy.ptx"})
	if isErr || ptxOut.Backend != "cudalsp/symbols" || len(ptxOut.Nodes) == 0 || ptxOut.Nodes[0].Name != "saxpy" {
		t.Fatalf("PTX outline failed (isErr=%v): %s", isErr, raw)
	}

	// LSP diagnostics include projected cudaprof finding on kernel/saxpy.cu.
	diags, isErr, raw := callToolJSON[lspDiagnosticsOutput](t, cs, "lsp_diagnostics", map[string]any{"path": "kernel/saxpy.cu"})
	if isErr {
		t.Fatalf("lsp_diagnostics error: %s", raw)
	}
	var foundProfDiag bool
	for _, d := range diags.DiagnosticsByPath["kernel/saxpy.cu"] {
		if d.Source == "cudalsp/cudaprof" && d.Code == "memory.uncoalesced" {
			foundProfDiag = true
		}
	}
	if !foundProfDiag {
		t.Errorf("expected cudaprof diagnostic on kernel/saxpy.cu, got %+v", diags.DiagnosticsByPath)
	}

	// LSP hover on CUDA kernel line.
	hov, isErr, raw := callToolJSON[lspHoverOutput](t, cs, "lsp_hover", map[string]any{
		"path": "kernel/saxpy.cu",
		"line": 2,
		"col":  4,
	})
	if isErr || !hov.Found || !strings.Contains(hov.Contents, "saxpy") {
		t.Fatalf("lsp_hover failed (isErr=%v): %s", isErr, raw)
	}

	// LSP correlate CUDA line 3 (0-based line 2) -> PTX .loc 1 3 0 and profile item.
	corr, isErr, raw := callToolJSON[cudalsp.CorrelationResult](t, cs, "lsp_correlate", map[string]any{
		"path": "kernel/saxpy.cu",
		"line": 2,
		"col":  0,
	})
	if isErr || len(corr.PTX) == 0 || len(corr.Profile) == 0 {
		t.Fatalf("lsp_correlate missing PTX/profile correlation (isErr=%v): %s", isErr, raw)
	}

	// LSP profile advise.
	adv, isErr, raw := callToolJSON[lspProfileAdviseOutput](t, cs, "lsp_profile_advise", map[string]any{"kernel": "saxpy"})
	if isErr || !adv.Attached || len(adv.Items) != 1 || adv.Items[0].EvidenceClass != "derived" {
		t.Fatalf("lsp_profile_advise failed (isErr=%v): %s", isErr, raw)
	}
	// Provenance filter by path: matches kernel/saxpy.cu (digest matches) and never matches unlinked doc or bare filename.
	advPath, isErr, raw := callToolJSON[lspProfileAdviseOutput](t, cs, "lsp_profile_advise", map[string]any{"path": "kernel/saxpy.cu"})
	if isErr || len(advPath.Items) != 1 {
		t.Fatalf("lsp_profile_advise(path=kernel/saxpy.cu) failed (isErr=%v): %s", isErr, raw)
	}
	advOther, isErr, raw := callToolJSON[lspProfileAdviseOutput](t, cs, "lsp_profile_advise", map[string]any{"path": "compiled/saxpy.ptx"})
	if isErr || len(advOther.Items) != 0 {
		t.Fatalf("lsp_profile_advise(path=compiled/saxpy.ptx) leaked unverified items (isErr=%v): %s", isErr, raw)
	}
	// Bare filename without ArtifactDigest or TargetURI must never match a document.
	unverified := &cudalsp.AttachedProfile{
		ID: "unverified",
		Report: &advise.Report{Items: []advise.Item{{
			Rule:     "memory.uncoalesced",
			Location: advise.Location{Kernel: "saxpy", File: "saxpy.cu", Line: 3},
		}}},
	}
	if profileItemMatchesDoc(unverified, unverified.Report.Items[0], h.engine.Snapshot().Document(vfsURI("kernel/saxpy.cu"))) {
		t.Fatal("profileItemMatchesDoc matched by bare filename without digest or TargetURI provenance")
	}

	// export_txtar rejects traversal filename and writes clean bundle.
	_, isErr, _ = callToolJSON[exportTxtarOutput](t, cs, "export_txtar", map[string]any{"filename": "../escape.txtar"})
	if !isErr {
		t.Fatal("expected export_txtar to reject path traversal filename")
	}
	exp, isErr, raw := callToolJSON[exportTxtarOutput](t, cs, "export_txtar", map[string]any{
		"filename": "snapshot.txtar",
		"comment":  "manual checkpoint",
	})
	if isErr || exp.Path == "" || exp.SHA256 == "" {
		t.Fatalf("export_txtar failed (isErr=%v): %s", isErr, raw)
	}
	diskBytes, err := os.ReadFile(exp.Path)
	if err != nil {
		t.Fatalf("read exported txtar: %v", err)
	}
	if sha256Hex(diskBytes) != exp.SHA256 {
		t.Errorf("disk sha256 = %s, tool returned %s", sha256Hex(diskBytes), exp.SHA256)
	}
}

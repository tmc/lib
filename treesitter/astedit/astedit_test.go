package astedit_test

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/treesitter"
	"github.com/tmc/lib/treesitter/astedit"
)

func requireNativeGrammar(t *testing.T, lang string) {
	t.Helper()
	if _, err := astedit.DefaultLoader().LoadLanguage(lang); err != nil {
		if errors.Is(err, astedit.ErrUnavailable) {
			t.Skipf("native tree-sitter %s grammar unavailable: %v", lang, err)
		}
		t.Fatalf("LoadLanguage(%q): %v", lang, err)
	}
}

func TestSupportedLanguages(t *testing.T) {
	got := astedit.SupportedLanguages()
	want := []string{"c", "cpp", "cuda", "go"}
	if len(got) != len(want) {
		t.Fatalf("SupportedLanguages() = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("SupportedLanguages()[%d] = %q, want %q", i, got[i], want[i])
		}
	}
}

func TestUnavailableAndUnsupportedGraceful(t *testing.T) {
	unavail := astedit.New(astedit.LanguageLoaderFunc(func(name string) (*treesitter.Language, error) {
		return nil, astedit.ErrUnavailable
	}))

	src := []byte("int main() { return 0; }\n")

	if _, err := unavail.Outline("c", src); !errors.Is(err, astedit.ErrUnavailable) {
		t.Errorf("Outline err = %v, want ErrUnavailable", err)
	}
	if _, err := unavail.QueryOutline("c", src, "(function_definition) @fn", 10); !errors.Is(err, astedit.ErrUnavailable) {
		t.Errorf("QueryOutline err = %v, want ErrUnavailable", err)
	}
	if _, err := unavail.ReadSymbol("c", src, "main", "whole"); !errors.Is(err, astedit.ErrUnavailable) {
		t.Errorf("ReadSymbol err = %v, want ErrUnavailable", err)
	}
	if _, err := unavail.Apply("c", src, []astedit.Edit{{
		Op:          astedit.ReplaceLines,
		StartLine:   1,
		EndLine:     1,
		ExpectedOld: "int main() { return 0; }",
		NewText:     "int main() { return 1; }",
	}}, astedit.ApplyOptions{}); !errors.Is(err, astedit.ErrUnavailable) {
		t.Errorf("Apply err = %v, want ErrUnavailable", err)
	}

	if _, err := unavail.Outline("brainfuck", src); !errors.Is(err, astedit.ErrUnsupportedLanguage) {
		t.Errorf("unsupported lang err = %v, want ErrUnsupportedLanguage", err)
	}
	if _, err := unavail.ReadSymbol("c", src, "main", "invalid_part"); err == nil {
		t.Error("ReadSymbol accepted invalid part")
	}
}

type cudaLockCase struct {
	name    string
	oldSrc  string
	newSrc  string
	locked  []string
	wantErr bool
	wantSub string
}

const baseCUDAKernel = `#include <cuda_runtime.h>
#define TILE_M 16

__device__ float helper(float x) {
    return x * 2.0f;
}

extern "C" __global__ __launch_bounds__(256, 2)
void layer0_qkvr(const float* __restrict__ x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int k = 0; k < TILE_M; k++) {
        if (i < n) out[i] = helper(x[i]);
    }
}

template <int BLOCK_SIZE, typename T>
__global__ void templated_scale(const T* in, T* out, int n) {
    int i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (i < n) out[i] = in[i];
}
`

func cudaLockCases() []cudaLockCase {
	return []cudaLockCase{
		{
			name:   "body_edit_passes",
			oldSrc: baseCUDAKernel,
			newSrc: strings.Replace(baseCUDAKernel, "out[i] = helper(x[i]);", "out[i] = helper(x[i]) + 1.0f;", 1),
			locked: []string{"layer0_qkvr", "templated_scale"},
		},
		{
			name:   "signature_whitespace_and_comment_reformat_passes",
			oldSrc: baseCUDAKernel,
			newSrc: strings.Replace(baseCUDAKernel,
				"void layer0_qkvr(const float* __restrict__ x, float* out, int n)",
				"void layer0_qkvr(\n    const float *__restrict__ x, /* input */\n    float *out,\n    int n)", 1),
			locked: []string{"layer0_qkvr"},
		},
		{
			name:   "unlocked_device_helper_signature_change_passes",
			oldSrc: baseCUDAKernel,
			newSrc: strings.Replace(baseCUDAKernel, "float helper(float x)", "float helper(float x, float bias)", 1),
			locked: []string{"layer0_qkvr"},
		},
		{
			name:    "param_type_drift_refused",
			oldSrc:  baseCUDAKernel,
			newSrc:  strings.Replace(baseCUDAKernel, "int n) {", "long n) {", 1),
			locked:  []string{"layer0_qkvr"},
			wantErr: true,
			wantSub: "parameter list changed",
		},
		{
			name:    "param_added_refused",
			oldSrc:  baseCUDAKernel,
			newSrc:  strings.Replace(baseCUDAKernel, "float* out, int n)", "float* out, int n, float scale)", 1),
			locked:  []string{"layer0_qkvr"},
			wantErr: true,
			wantSub: "parameter list changed",
		},
		{
			name:    "param_qualifier_removed_refused",
			oldSrc:  baseCUDAKernel,
			newSrc:  strings.Replace(baseCUDAKernel, "const float* __restrict__ x", "float* x", 1),
			locked:  []string{"layer0_qkvr"},
			wantErr: true,
			wantSub: "parameter list changed",
		},
		{
			name:    "launch_bounds_changed_refused",
			oldSrc:  baseCUDAKernel,
			newSrc:  strings.Replace(baseCUDAKernel, "__launch_bounds__(256, 2)", "__launch_bounds__(512, 1)", 1),
			locked:  []string{"layer0_qkvr"},
			wantErr: true,
			wantSub: "qualifiers changed",
		},
		{
			name:    "global_changed_to_device_refused",
			oldSrc:  baseCUDAKernel,
			newSrc:  strings.Replace(baseCUDAKernel, "__global__ __launch_bounds__", "__device__ __launch_bounds__", 1),
			locked:  []string{"layer0_qkvr"},
			wantErr: true,
			wantSub: "missing or no longer __global__",
		},
		{
			name:    "extern_c_removed_refused",
			oldSrc:  baseCUDAKernel,
			newSrc:  strings.Replace(baseCUDAKernel, `extern "C" `, "", 1),
			locked:  []string{"layer0_qkvr"},
			wantErr: true,
			wantSub: "linkage changed",
		},
		{
			name:    "template_params_changed_refused",
			oldSrc:  baseCUDAKernel,
			newSrc:  strings.Replace(baseCUDAKernel, "template <int BLOCK_SIZE, typename T>", "template <int BLOCK_SIZE, int UNROLL, typename T>", 1),
			locked:  []string{"templated_scale"},
			wantErr: true,
			wantSub: "template parameters changed",
		},
		{
			name:    "missing_locked_entry_in_old_refused",
			oldSrc:  baseCUDAKernel,
			newSrc:  baseCUDAKernel,
			locked:  []string{"does_not_exist"},
			wantErr: true,
			wantSub: "not found as __global__ in original source",
		},
		{
			name:   "empty_locked_list_noop",
			oldSrc: baseCUDAKernel,
			newSrc: "void completely_different() {}\n",
			locked: nil,
		},
	}
}

func runCUDALockCases(t *testing.T, ed *astedit.Editor) {
	t.Helper()
	for _, tc := range cudaLockCases() {
		t.Run(tc.name, func(t *testing.T) {
			err := ed.CheckCUDASignatureLock([]byte(tc.oldSrc), []byte(tc.newSrc), tc.locked)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("CheckCUDASignatureLock succeeded, want error containing %q", tc.wantSub)
				}
				if !errors.Is(err, astedit.ErrSignatureDrift) {
					t.Errorf("err = %v, want ErrSignatureDrift", err)
				}
				if tc.wantSub != "" && !strings.Contains(err.Error(), tc.wantSub) {
					t.Errorf("err = %q, want substring %q", err.Error(), tc.wantSub)
				}
				return
			}
			if err != nil {
				t.Fatalf("CheckCUDASignatureLock unexpected error: %v", err)
			}
		})
	}
}

func TestCheckCUDASignatureLock_Fallback(t *testing.T) {
	ed := astedit.New(astedit.LanguageLoaderFunc(func(name string) (*treesitter.Language, error) {
		return nil, astedit.ErrUnavailable
	}))
	runCUDALockCases(t, ed)
}

func TestCheckCUDASignatureLock_ExternCBlockFallback(t *testing.T) {
	ed := astedit.New(astedit.LanguageLoaderFunc(func(name string) (*treesitter.Language, error) {
		return nil, astedit.ErrUnavailable
	}))
	oldSrc := []byte(`extern "C" {
__global__ void saxpy(int n, float a, const float *x, float *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}
}
`)
	goodNew := []byte(`extern "C" {
__global__ void saxpy(int n, float a, const float *x, float *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaf(a, x[i], y[i]);
}
}
`)
	badNew := []byte(`__global__ void saxpy(int n, float a, const float *x, float *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaf(a, x[i], y[i]);
}
`)
	if err := ed.CheckCUDASignatureLock(oldSrc, goodNew, []string{"saxpy"}); err != nil {
		t.Fatalf("extern C block body edit failed: %v", err)
	}
	if err := ed.CheckCUDASignatureLock(oldSrc, badNew, []string{"saxpy"}); !errors.Is(err, astedit.ErrSignatureDrift) {
		t.Fatalf("removing extern C block: err = %v, want ErrSignatureDrift", err)
	}
}

func TestCheckCUDASignatureLock_NativeCUDA(t *testing.T) {
	requireNativeGrammar(t, "cuda")
	runCUDALockCases(t, astedit.New(nil))
}

const sampleC = `#define SCALE 2

struct Vec2 {
    float x;
    float y;
};

int global_count = 0;

int sum_array(const int *a, int n) {
    int acc = 0;
    for (int i = 0; i < n; i++) {
        acc += a[i] * SCALE;
    }
    return acc;
}
`

func TestOutlineReadAndApply_C(t *testing.T) {
	requireNativeGrammar(t, "c")
	src := []byte(sampleC)

	t.Run("outline", func(t *testing.T) {
		nodes, err := astedit.Outline("c", src)
		if err != nil {
			t.Fatalf("Outline: %v", err)
		}
		assertContainsOutline(t, nodes, "preproc_def", "SCALE")
		assertContainsOutline(t, nodes, "struct_specifier", "Vec2")
		assertContainsOutline(t, nodes, "declaration", "global_count")
		assertContainsOutline(t, nodes, "function_definition", "sum_array")
		assertContainsOutline(t, nodes, "for_statement", "")

		// Determinism check: a second Outline returns identical IDs and spans.
		nodes2, err := astedit.Outline("c", src)
		if err != nil {
			t.Fatalf("second Outline: %v", err)
		}
		if len(nodes) != len(nodes2) {
			t.Fatalf("outline length mismatch: %d vs %d", len(nodes), len(nodes2))
		}
		for i := range nodes {
			if nodes[i] != nodes2[i] {
				t.Errorf("node[%d] nondeterministic: %+v vs %+v", i, nodes[i], nodes2[i])
			}
		}
	})

	t.Run("query_outline", func(t *testing.T) {
		matches, err := astedit.QueryOutline("c", src, "(for_statement) @loop", 10)
		if err != nil {
			t.Fatalf("QueryOutline: %v", err)
		}
		if len(matches) != 1 || len(matches[0].Captures) != 1 {
			t.Fatalf("matches = %+v, want 1 match with 1 capture", matches)
		}
		cap := matches[0].Captures[0]
		if cap.Name != "loop" || cap.Node.Kind != "for_statement" || cap.Node.ID == "" {
			t.Errorf("capture = %+v", cap)
		}
		// Bound check: maxMatches caps returned matches.
		idMatches, err := astedit.QueryOutline("c", src, "(identifier) @id", 2)
		if err != nil {
			t.Fatalf("QueryOutline bounded: %v", err)
		}
		if len(idMatches) != 2 {
			t.Errorf("bounded matches = %d, want 2", len(idMatches))
		}
	})

	t.Run("read_symbol", func(t *testing.T) {
		whole, err := astedit.ReadSymbol("c", src, "sum_array", "")
		if err != nil {
			t.Fatalf("ReadSymbol whole: %v", err)
		}
		if whole.Part != "whole" || !strings.HasPrefix(whole.Text, "int sum_array") {
			t.Errorf("whole = %+v", whole)
		}

		body, err := astedit.ReadSymbol("c", src, "sum_array", "body")
		if err != nil {
			t.Fatalf("ReadSymbol body: %v", err)
		}
		if body.Part != "body" || !strings.HasPrefix(body.Text, "{") || !strings.HasSuffix(body.Text, "}") {
			t.Errorf("body = %+v", body)
		}
		if strings.Contains(body.Text, "int sum_array") {
			t.Errorf("body unexpectedly contains signature: %q", body.Text)
		}

		if _, err := astedit.ReadSymbol("c", src, "SCALE", "body"); !errors.Is(err, astedit.ErrNoBody) {
			t.Errorf("ReadSymbol macro body err = %v, want ErrNoBody", err)
		}
		if _, err := astedit.ReadSymbol("c", src, "missing_fn", "whole"); !errors.Is(err, astedit.ErrSymbolNotFound) {
			t.Errorf("ReadSymbol missing err = %v, want ErrSymbolNotFound", err)
		}
	})

	t.Run("apply_operations", func(t *testing.T) {
		nodes, err := astedit.Outline("c", src)
		if err != nil {
			t.Fatal(err)
		}
		var loopID, fnID string
		for _, n := range nodes {
			if n.Kind == "for_statement" {
				loopID = n.ID
			}
			if n.Kind == "function_definition" && n.Name == "sum_array" {
				fnID = n.ID
			}
		}

		// ReplaceNode on the loop.
		res, err := astedit.Apply("c", src, []astedit.Edit{{
			Op:      astedit.ReplaceNode,
			NodeID:  loopID,
			NewText: "for (int i = 0; i < n; i++) {\n        acc += a[i];\n    }",
		}}, astedit.ApplyOptions{DiffPath: "sum.c"})
		if err != nil {
			t.Fatalf("ReplaceNode: %v", err)
		}
		if !strings.Contains(string(res.NewSource), "acc += a[i];") {
			t.Errorf("ReplaceNode result = %q", res.NewSource)
		}
		if !strings.Contains(res.Diff, "--- a/sum.c") || !strings.Contains(res.Diff, "+        acc += a[i];") {
			t.Errorf("unexpected diff:\n%s", res.Diff)
		}
		if len(res.SyntaxErrors) != 0 {
			t.Errorf("unexpected syntax errors: %+v", res.SyntaxErrors)
		}
		if len(res.ChangedRanges) == 0 {
			t.Error("ReplaceNode returned empty ChangedRanges")
		}

		// InsertBeforeNode + InsertAfterNode.
		res, err = astedit.Apply("c", src, []astedit.Edit{
			{Op: astedit.InsertBeforeNode, NodeID: fnID, NewText: "// Computes scaled sum.\n"},
			{Op: astedit.InsertAfterNode, NodeID: fnID, NewText: "\n// End of sum_array."},
		}, astedit.ApplyOptions{})
		if err != nil {
			t.Fatalf("InsertBefore/After: %v", err)
		}
		gotStr := string(res.NewSource)
		if !strings.Contains(gotStr, "// Computes scaled sum.\nint sum_array") || !strings.Contains(gotStr, "}\n// End of sum_array.") {
			t.Errorf("InsertBefore/After result:\n%s", gotStr)
		}

		// ReplaceSymbolBody.
		res, err = astedit.Apply("c", src, []astedit.Edit{{
			Op:      astedit.ReplaceSymbolBody,
			Symbol:  "sum_array",
			NewText: "{\n    return n * SCALE;\n}",
		}}, astedit.ApplyOptions{})
		if err != nil {
			t.Fatalf("ReplaceSymbolBody: %v", err)
		}
		if !strings.Contains(string(res.NewSource), "int sum_array(const int *a, int n) {\n    return n * SCALE;\n}") {
			t.Errorf("ReplaceSymbolBody result:\n%s", res.NewSource)
		}

		// ReplaceQueryMatch with ExpectMatches guard.
		res, err = astedit.Apply("c", src, []astedit.Edit{{
			Op:            astedit.ReplaceQueryMatch,
			Query:         `((identifier) @id (#eq? @id "SCALE"))`,
			Capture:       "id",
			ExpectMatches: 2, // macro name + usage inside sum_array
			NewText:       "FACTOR",
		}}, astedit.ApplyOptions{})
		if err != nil {
			t.Fatalf("ReplaceQueryMatch: %v", err)
		}
		if strings.Contains(string(res.NewSource), "SCALE") || strings.Count(string(res.NewSource), "FACTOR") != 2 {
			t.Errorf("ReplaceQueryMatch result:\n%s", res.NewSource)
		}

		// ExpectMatches mismatch rejected.
		if _, err := astedit.Apply("c", src, []astedit.Edit{{
			Op:            astedit.ReplaceQueryMatch,
			Query:         `(for_statement) @loop`,
			ExpectMatches: 2,
			NewText:       ";",
		}}, astedit.ApplyOptions{}); !errors.Is(err, astedit.ErrMatchCountMismatch) {
			t.Errorf("ExpectMatches mismatch err = %v, want ErrMatchCountMismatch", err)
		}

		// ReplaceLines with ExpectedOld anchor.
		res, err = astedit.Apply("c", src, []astedit.Edit{{
			Op:          astedit.ReplaceLines,
			StartLine:   1,
			EndLine:     1,
			ExpectedOld: "#define SCALE 2",
			NewText:     "#define SCALE 4",
		}}, astedit.ApplyOptions{})
		if err != nil {
			t.Fatalf("ReplaceLines: %v", err)
		}
		if !strings.HasPrefix(string(res.NewSource), "#define SCALE 4\n") {
			t.Errorf("ReplaceLines result:\n%s", res.NewSource)
		}

		// ReplaceLines anchor mismatch rejected.
		if _, err := astedit.Apply("c", src, []astedit.Edit{{
			Op:          astedit.ReplaceLines,
			StartLine:   1,
			EndLine:     1,
			ExpectedOld: "#define SCALE 999",
			NewText:     "#define SCALE 4",
		}}, astedit.ApplyOptions{}); !errors.Is(err, astedit.ErrAnchorMismatch) {
			t.Errorf("ReplaceLines mismatch err = %v, want ErrAnchorMismatch", err)
		}
	})

	t.Run("overlapping_edits_rejected", func(t *testing.T) {
		nodes, err := astedit.Outline("c", src)
		if err != nil {
			t.Fatal(err)
		}
		var fnID, loopID string
		for _, n := range nodes {
			if n.Kind == "function_definition" {
				fnID = n.ID
			}
			if n.Kind == "for_statement" {
				loopID = n.ID
			}
		}
		// fnID contains loopID, so replacing both overlaps.
		res, err := astedit.Apply("c", src, []astedit.Edit{
			{Op: astedit.ReplaceNode, NodeID: fnID, NewText: "int sum_array(const int *a, int n) { return 0; }"},
			{Op: astedit.ReplaceNode, NodeID: loopID, NewText: ";"},
		}, astedit.ApplyOptions{})
		if !errors.Is(err, astedit.ErrOverlappingEdits) {
			t.Fatalf("overlap err = %v, want ErrOverlappingEdits", err)
		}
		if len(res.NewSource) != 0 {
			t.Errorf("expected nil NewSource on rejected overlap, got %q", res.NewSource)
		}

		// Two insertions at the exact same byte offset also conflict.
		if _, err := astedit.Apply("c", src, []astedit.Edit{
			{Op: astedit.InsertBeforeNode, NodeID: fnID, NewText: "// a\n"},
			{Op: astedit.InsertBeforeNode, NodeID: fnID, NewText: "// b\n"},
		}, astedit.ApplyOptions{}); !errors.Is(err, astedit.ErrOverlappingEdits) {
			t.Errorf("duplicate insert offset err = %v, want ErrOverlappingEdits", err)
		}
	})

	t.Run("syntax_gate_strict_vs_warn", func(t *testing.T) {
		badEdit := []astedit.Edit{{
			Op:      astedit.ReplaceSymbolBody,
			Symbol:  "sum_array",
			NewText: "{ int broken = (1 + ; }",
		}}

		// GateStrict (default) rejects.
		res, err := astedit.Apply("c", src, badEdit, astedit.ApplyOptions{SyntaxGate: astedit.GateStrict})
		if !errors.Is(err, astedit.ErrSyntaxError) {
			t.Fatalf("GateStrict err = %v, want ErrSyntaxError", err)
		}
		if len(res.SyntaxErrors) == 0 {
			t.Error("GateStrict did not report SyntaxErrors")
		}
		if len(res.NewSource) != 0 {
			t.Error("GateStrict returned NewSource on rejected edit")
		}

		// GateStrict + AllowSyntaxError admits.
		res, err = astedit.Apply("c", src, badEdit, astedit.ApplyOptions{
			SyntaxGate:       astedit.GateStrict,
			AllowSyntaxError: true,
		})
		if err != nil {
			t.Fatalf("GateStrict+AllowSyntaxError err = %v", err)
		}
		if len(res.NewSource) == 0 || len(res.SyntaxErrors) == 0 {
			t.Errorf("expected admitted NewSource and SyntaxErrors, got len=%d errs=%d", len(res.NewSource), len(res.SyntaxErrors))
		}

		// GateWarn admits and reports syntax errors.
		res, err = astedit.Apply("c", src, badEdit, astedit.ApplyOptions{SyntaxGate: astedit.GateWarn})
		if err != nil {
			t.Fatalf("GateWarn err = %v", err)
		}
		if len(res.NewSource) == 0 || len(res.SyntaxErrors) == 0 {
			t.Errorf("GateWarn: got len=%d errs=%d", len(res.NewSource), len(res.SyntaxErrors))
		}
	})
}

func TestOutlineReadAndApply_CUDA(t *testing.T) {
	requireNativeGrammar(t, "cuda")
	src := []byte(baseCUDAKernel)

	nodes, err := astedit.Outline("cuda", src)
	if err != nil {
		t.Fatalf("Outline(cuda): %v", err)
	}
	assertContainsOutline(t, nodes, "preproc_def", "TILE_M")
	assertContainsOutline(t, nodes, "function_definition", "helper")
	assertContainsOutline(t, nodes, "function_definition", "layer0_qkvr")
	assertContainsOutline(t, nodes, "template_declaration", "templated_scale")
	assertContainsOutline(t, nodes, "for_statement", "")

	body, err := astedit.ReadSymbol("cuda", src, "layer0_qkvr", "body")
	if err != nil {
		t.Fatalf("ReadSymbol(cuda, layer0_qkvr, body): %v", err)
	}
	if !strings.Contains(body.Text, "blockIdx.x") {
		t.Errorf("kernel body = %q", body.Text)
	}

	// Body edit with signature lock passes.
	res, err := astedit.Apply("cuda", src, []astedit.Edit{{
		Op:      astedit.ReplaceSymbolBody,
		Symbol:  "layer0_qkvr",
		NewText: "{\n    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i < n) out[i] = x[i];\n}",
	}}, astedit.ApplyOptions{
		SyntaxGate:        astedit.GateStrict,
		LockedCUDAEntries: []string{"layer0_qkvr"},
	})
	if err != nil {
		t.Fatalf("Apply CUDA body edit: %v", err)
	}
	if !strings.Contains(string(res.NewSource), "if (i < n) out[i] = x[i];") {
		t.Errorf("unexpected NewSource:\n%s", res.NewSource)
	}

	// Signature edit with lock is refused.
	_, err = astedit.Apply("cuda", src, []astedit.Edit{{
		Op:          astedit.ReplaceLines,
		StartLine:   9,
		EndLine:     9,
		ExpectedOld: "void layer0_qkvr(const float* __restrict__ x, float* out, int n) {",
		NewText:     "void layer0_qkvr(const float* __restrict__ x, float* out, long n) {",
	}}, astedit.ApplyOptions{
		SyntaxGate:        astedit.GateStrict,
		LockedCUDAEntries: []string{"layer0_qkvr"},
	})
	if !errors.Is(err, astedit.ErrSignatureDrift) {
		t.Fatalf("locked signature edit err = %v, want ErrSignatureDrift", err)
	}
}

const sampleCPP = `namespace math {

using Scalar = float;

class Accumulator {
public:
    Scalar value;
};

template <typename T>
T sum_range(const T *xs, int n) {
    T acc = 0;
    for (int i = 0; i < n; i++) {
        acc += xs[i];
    }
    return acc;
}

}
`

func TestOutlineReadAndApply_CPP(t *testing.T) {
	requireNativeGrammar(t, "cpp")
	src := []byte(sampleCPP)

	nodes, err := astedit.Outline("cpp", src)
	if err != nil {
		t.Fatalf("Outline(cpp): %v", err)
	}
	assertContainsOutline(t, nodes, "namespace_definition", "math")
	assertContainsOutline(t, nodes, "alias_declaration", "Scalar")
	assertContainsOutline(t, nodes, "class_specifier", "Accumulator")
	assertContainsOutline(t, nodes, "template_declaration", "sum_range")
	assertContainsOutline(t, nodes, "for_statement", "")

	body, err := astedit.ReadSymbol("cpp", src, "sum_range", "body")
	if err != nil {
		t.Fatalf("ReadSymbol(cpp, sum_range, body): %v", err)
	}
	if !strings.Contains(body.Text, "acc += xs[i];") {
		t.Errorf("sum_range body = %q", body.Text)
	}

	res, err := astedit.Apply("cpp", src, []astedit.Edit{{
		Op:      astedit.ReplaceSymbolBody,
		Symbol:  "sum_range",
		NewText: "{\n    return n > 0 ? xs[0] : 0;\n}",
	}}, astedit.ApplyOptions{SyntaxGate: astedit.GateStrict, DiffPath: "math.cpp"})
	if err != nil {
		t.Fatalf("Apply(cpp): %v", err)
	}
	if !strings.Contains(string(res.NewSource), "return n > 0 ? xs[0] : 0;") {
		t.Errorf("Apply(cpp) NewSource:\n%s", res.NewSource)
	}
	if len(res.ChangedRanges) == 0 {
		t.Error("Apply(cpp) returned empty ChangedRanges")
	}
}

const sampleGo = `package kernel

const DefaultBlock = 256

type Config struct {
	Grid  int
	Block int
}

func (c *Config) TotalThreads() int {
	return c.Grid * c.Block
}

func LaunchSum(xs []int) int {
	total := 0
	for _, x := range xs {
		total += x
	}
	return total
}
`

func TestOutlineReadAndApply_Go(t *testing.T) {
	requireNativeGrammar(t, "go")
	src := []byte(sampleGo)

	nodes, err := astedit.Outline("go", src)
	if err != nil {
		t.Fatalf("Outline(go): %v", err)
	}
	assertContainsOutline(t, nodes, "const_declaration", "DefaultBlock")
	assertContainsOutline(t, nodes, "type_spec", "Config")
	assertContainsOutline(t, nodes, "method_declaration", "Config.TotalThreads")
	assertContainsOutline(t, nodes, "function_declaration", "LaunchSum")
	assertContainsOutline(t, nodes, "for_statement", "")

	// ReadSymbol supports both qualified "Config.TotalThreads" and unique bare "TotalThreads".
	for _, sym := range []string{"Config.TotalThreads", "TotalThreads"} {
		sl, err := astedit.ReadSymbol("go", src, sym, "body")
		if err != nil {
			t.Fatalf("ReadSymbol(%q): %v", sym, err)
		}
		if !strings.Contains(sl.Text, "c.Grid * c.Block") {
			t.Errorf("ReadSymbol(%q) = %q", sym, sl.Text)
		}
	}

	res, err := astedit.Apply("go", src, []astedit.Edit{{
		Op:      astedit.ReplaceSymbolBody,
		Symbol:  "LaunchSum",
		NewText: "{\n\treturn len(xs)\n}",
	}}, astedit.ApplyOptions{SyntaxGate: astedit.GateStrict, DiffPath: "kernel.go"})
	if err != nil {
		t.Fatalf("Apply(go): %v", err)
	}
	if !strings.Contains(string(res.NewSource), "func LaunchSum(xs []int) int {\n\treturn len(xs)\n}") {
		t.Errorf("Apply(go) result:\n%s", res.NewSource)
	}
	if !strings.Contains(res.Diff, "--- a/kernel.go") {
		t.Errorf("Apply(go) diff:\n%s", res.Diff)
	}

	// GateStrict rejects broken Go edit.
	if _, err := astedit.Apply("go", src, []astedit.Edit{{
		Op:      astedit.ReplaceSymbolBody,
		Symbol:  "LaunchSum",
		NewText: "{ return ( }",
	}}, astedit.ApplyOptions{SyntaxGate: astedit.GateStrict}); !errors.Is(err, astedit.ErrSyntaxError) {
		t.Errorf("Go GateStrict err = %v, want ErrSyntaxError", err)
	}
}

func assertContainsOutline(t *testing.T, nodes []astedit.NodeSummary, kind, name string) {
	t.Helper()
	for _, n := range nodes {
		if n.Kind == kind && (name == "" || n.Name == name) {
			if n.ID == "" || n.StartLine < 1 || n.EndLine < n.StartLine || n.EndByte < n.StartByte {
				t.Errorf("malformed NodeSummary: %+v", n)
			}
			return
		}
	}
	t.Errorf("outline missing kind=%q name=%q; got %+v", kind, name, nodes)
}

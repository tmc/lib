//go:build linux

package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// The batched prefill front end exists so that one pass over a weight matrix
// serves a whole group of tokens. Every unbatched ds4_q8_0_matvec_q8_1 launch
// left on the prefill path costs a second full read of its weights, and a
// reverted call site is invisible in the outputs: they stay bit-identical and
// only device time moves. These tests read the routing source so that returning
// a call site to the per-token encoder fails here, without a GPU.
//
// The census that fixes the budget (2026-09-15, prefill of 2048 tokens) measured
// 86.00 ds4_q8_0_matvec_q8_1 launches per prefill token. That is exactly two per
// layer over cudaLayers layers: l.sharedGate and l.sharedUp, the only unbatched
// callers the prefill path reached.

// cudaSessionSource is the file that owns prefill routing.
const cudaSessionSource = "cuda_session_linux.go"

// cudaQ81Unbatched is the single-token Q8_1 projection as the routing source
// spells it. It is a dispatcher, not the encoder: it chooses between the dense
// artifact in device memory and the model mapping and then launches exactly one
// matvec either way, so counting calls to it counts launches. The encoder it
// wraps is audited separately, below, so the indirection cannot grow a second
// entry point that escapes this census.
const cudaQ81Unbatched = "decodeQ81"

// cudaQ81UnbatchedCallers names every function that may call the unbatched Q8_1
// matvec dispatcher. evalLayerQKVInputs and evalLayerFFNShared serve the single-token
// path; encodeQ80Matvec is the generic dense route.
var cudaQ81UnbatchedCallers = []string{"encodeQ80Matvec", "evalLayerFFNShared", "evalLayerQKVInputs"}

// cudaQ81BatchTensors is the group-amortized weight list, in launch order.
// The first three are the arm DS4_CUDA_DISABLE_ATTN_QKV_D2R=1 selects; the
// shipped path sends them through the INT8 tensor-core GEMM instead, and the
// budget below still bounds what the matvec would launch if it were selected.
var cudaQ81BatchTensors = []string{"l.attnQA", "l.attnQB", "l.attnKV", "l.sharedGate", "l.sharedUp"}

// cudaSessionFunctions indexes the routing source by function name. Names repeat
// across receivers, so every declaration is kept and the callee queries take the
// union: a duplicate can only raise a launch count, never hide one.
func cudaSessionFunctions(t *testing.T) map[string][]*ast.FuncDecl {
	t.Helper()
	file, err := parser.ParseFile(token.NewFileSet(), cudaSessionSource, nil, 0)
	if err != nil {
		t.Fatalf("parse %s: %v", cudaSessionSource, err)
	}
	functions := make(map[string][]*ast.FuncDecl)
	for _, decl := range file.Decls {
		if fn, ok := decl.(*ast.FuncDecl); ok {
			functions[fn.Name.Name] = append(functions[fn.Name.Name], fn)
		}
	}
	for _, name := range []string{"evalLayerBatch", "evalLayerFFN", "evalLayerFFNShared"} {
		if len(functions[name]) != 1 {
			t.Fatalf("%s: %s has %d declarations, want 1", cudaSessionSource, name, len(functions[name]))
		}
	}
	return functions
}

// cudaCallees returns the names called directly by any of decls, both
// r.method(...) and plain call(...) forms, without duplicates.
func cudaCallees(decls []*ast.FuncDecl) []string {
	var names []string
	for _, fn := range decls {
		ast.Inspect(fn, func(n ast.Node) bool {
			if name, ok := cudaCalledName(n); ok && !slices.Contains(names, name) {
				names = append(names, name)
			}
			return true
		})
	}
	return names
}

// cudaCallCount counts direct calls to name across decls, repeats included.
func cudaCallCount(decls []*ast.FuncDecl, name string) int {
	count := 0
	for _, fn := range decls {
		ast.Inspect(fn, func(n ast.Node) bool {
			if called, ok := cudaCalledName(n); ok && called == name {
				count++
			}
			return true
		})
	}
	return count
}

func cudaCalledName(n ast.Node) (string, bool) {
	call, ok := n.(*ast.CallExpr)
	if !ok {
		return "", false
	}
	switch target := call.Fun.(type) {
	case *ast.SelectorExpr:
		return target.Sel.Name, true
	case *ast.Ident:
		return target.Name, true
	}
	return "", false
}

// cudaReachable returns the names reachable from root within the routing source,
// root excluded.
func cudaReachable(functions map[string][]*ast.FuncDecl, root string) []string {
	var order []string
	seen := map[string]bool{root: true}
	queue := []string{root}
	for len(queue) > 0 {
		name := queue[0]
		queue = queue[1:]
		for _, callee := range cudaCallees(functions[name]) {
			if seen[callee] {
				continue
			}
			seen[callee] = true
			order = append(order, callee)
			queue = append(queue, callee)
		}
	}
	slices.Sort(order)
	return order
}

func cudaCallersOf(functions map[string][]*ast.FuncDecl, callee string) []string {
	var callers []string
	for name, decls := range functions {
		if slices.Contains(cudaCallees(decls), callee) {
			callers = append(callers, name)
		}
	}
	slices.Sort(callers)
	return callers
}

// TestCUDAPrefillQ81LaunchBudget pins the prefill path's per-token count of
// unbatched Q8_1 matvec launches at zero and the group's batched count at one
// launch per shared weight.
func TestCUDAPrefillQ81LaunchBudget(t *testing.T) {
	functions := cudaSessionFunctions(t)

	callers := cudaCallersOf(functions, cudaQ81Unbatched)
	if !slices.Equal(callers, cudaQ81UnbatchedCallers) {
		t.Errorf("unbatched Q8_1 matvec callers %v, want %v", callers, cudaQ81UnbatchedCallers)
	}
	if encoder := cudaCallersOf(functions, "encodeQ80MatvecQ81"); !slices.Equal(encoder, []string{cudaQ81Unbatched}) {
		t.Errorf("unbatched Q8_1 matvec encoder callers %v, want [%s]", encoder, cudaQ81Unbatched)
	}

	// The prefill front end must reach none of the single-token callers. It
	// reaches encodeQ80Matvec only through compress, for the optional F16-or-Q8_0
	// indexer query, which sits inside the token-ordered compressor region.
	reachable := cudaReachable(functions, "evalLayerBatch")
	for _, name := range []string{"evalLayerQKV", "evalLayerQKVInputs", "evalLayerFFNShared", "evalLayerFFN", "evalLayerProjected"} {
		if slices.Contains(reachable, name) {
			t.Errorf("evalLayerBatch reaches %s: prefill has returned to a single-token projection", name)
		}
	}
	for _, name := range []string{"evalLayerAttention", "evalLayerFFNPre", "evalLayerFFNPost"} {
		if !slices.Contains(reachable, name) {
			t.Errorf("evalLayerBatch no longer reaches %s", name)
		}
	}
	if slices.Contains(reachable, "encodeQ80Matvec") {
		if indexer := cudaCallersOf(functions, "encodeQ80Matvec"); !slices.Contains(indexer, "compress") {
			t.Errorf("evalLayerBatch reaches encodeQ80Matvec from %v, want only compress", indexer)
		}
	}

	// Decode keeps the single-token shared projection, two launches per layer.
	if n := cudaCallCount(functions["evalLayerFFN"], "evalLayerFFNShared"); n != 1 {
		t.Errorf("evalLayerFFN calls evalLayerFFNShared %d times, want 1", n)
	}
	if n := cudaCallCount(functions["evalLayerFFNShared"], cudaQ81Unbatched); n != 2 {
		t.Fatalf("evalLayerFFNShared encodes %d unbatched Q8_1 matvecs, want 2 (shared gate, shared up)", n)
	}

	batched, envelope := cudaQ81BatchWeights(t, functions["evalLayerBatch"])
	if !slices.Equal(batched, cudaQ81BatchTensors) {
		t.Fatalf("evalLayerBatch batches %v, want %v", batched, cudaQ81BatchTensors)
	}
	wantEnvelope := []string{"l.attnQA", "l.attnKV"}
	if !slices.Equal(envelope, wantEnvelope) {
		t.Fatalf("evalLayerBatch qkvD2R envelope fallback batches %v, want %v", envelope, wantEnvelope)
	}
	if slices.Contains(reachable, "encodeObservedOutputHead") {
		t.Errorf("evalLayerBatch reaches encodeObservedOutputHead")
	}

	// Count what the prefill path still encodes per token per layer, from the
	// source rather than from a constant, so restoring a call site raises the
	// count instead of leaving the budget vacuously true. encodeQ80Matvec is
	// excluded and audited above.
	unbatchedPerLayer := 0
	for _, name := range append([]string{"evalLayerBatch"}, reachable...) {
		if name == "encodeQ80Matvec" {
			continue
		}
		unbatchedPerLayer += cudaCallCount(functions[name], cudaQ81Unbatched)
	}
	if unbatchedPerLayer != 0 {
		t.Errorf("prefill encodes %d unbatched Q8_1 matvecs per token per layer, want 0", unbatchedPerLayer)
	}

	// The census measured 86.00 unbatched launches per prefill token: the two
	// shared projections over every layer. Batching them at the group width
	// leaves len(cudaQ81BatchTensors) launches per layer per group.
	if eliminated := 2 * cudaLayers; eliminated != 86 {
		t.Errorf("the shared FFN is %d launches per token but the census pinned 86.00; re-measure before trusting this budget", eliminated)
	}
	// A group is the configured chunk, not the maximum, so the rate is per
	// configured width. The budget is pinned as literals: 5 batched weights
	// over 43 layers is 215 launches per group, one per weight per layer,
	// whatever the width. Deriving the want from the same constants as the
	// rate would let both move together.
	for _, tt := range []struct {
		width    int
		perGroup int
	}{
		{256, 215}, {2048, 215}, {4096, 215},
	} {
		if got := cudaQ81LaunchesPerGroup(tt.width); got != tt.perGroup {
			t.Errorf("width %d: %d batched Q8_1 launches per group, want %d", tt.width, got, tt.perGroup)
		}
		want := float64(tt.perGroup) / float64(tt.width)
		if per := float64(cudaQ81LaunchesPerGroup(tt.width)) / float64(tt.width); per != want {
			t.Errorf("width %d: batched Q8_1 launches per prefill token %g, want %g", tt.width, per, want)
		}
	}
	for width := 256; width <= cudaPrefillGroupWidth; width += 256 {
		if got := cudaQ81LaunchesPerGroup(width); got != 215 {
			t.Errorf("width %d: %d batched Q8_1 launches per group, want 215", width, got)
		}
	}
}

// cudaQ81LaunchesPerGroup is the number of batched Q8_1 launches one prefill
// group of width tokens makes: each batched weight on each layer is split into
// calls of at most cudaPrefillQ81Chunk rows.
func cudaQ81LaunchesPerGroup(width int) int {
	calls := (width + cudaPrefillQ81Chunk - 1) / cudaPrefillQ81Chunk
	return len(cudaQ81BatchTensors) * cudaLayers * calls
}

// cudaQ81BatchWeights returns the weight expression of each direct
// encodeQ80MatvecQ81Batch call in decls, in source order. Calls inside the
// mutually-exclusive "if qkvD2R { ... return ... }" envelope-fallback branch
// are returned separately after verifying that the branch unconditionally returns.
func cudaQ81BatchWeights(t *testing.T, decls []*ast.FuncDecl) (batched, envelope []string) {
	t.Helper()
	extractWeight := func(call *ast.CallExpr) (string, bool) {
		target, ok := call.Fun.(*ast.SelectorExpr)
		if !ok || target.Sel.Name != "encodeQ80MatvecQ81Batch" || len(call.Args) == 0 {
			return "", false
		}
		arg, ok := call.Args[0].(*ast.SelectorExpr)
		if !ok {
			t.Fatalf("encodeQ80MatvecQ81Batch weight argument is not a field selector")
		}
		base, ok := arg.X.(*ast.Ident)
		if !ok {
			t.Fatalf("encodeQ80MatvecQ81Batch weight argument has no simple base")
		}
		return base.Name + "." + arg.Sel.Name, true
	}
	for _, fn := range decls {
		ast.Inspect(fn, func(n ast.Node) bool {
			if stmt, ok := n.(*ast.IfStmt); ok {
				if cond, ok := stmt.Cond.(*ast.Ident); ok && cond.Name == "qkvD2R" && stmt.Else == nil {
					if len(stmt.Body.List) == 0 {
						t.Fatalf("if qkvD2R body is empty")
					}
					if _, returns := stmt.Body.List[len(stmt.Body.List)-1].(*ast.ReturnStmt); !returns {
						t.Fatalf("if qkvD2R branch must end with return to stay mutually exclusive with the fallback matvec arm")
					}
					ast.Inspect(stmt.Body, func(inner ast.Node) bool {
						if call, ok := inner.(*ast.CallExpr); ok {
							if w, ok := extractWeight(call); ok {
								envelope = append(envelope, w)
							}
						}
						return true
					})
					return false
				}
			}
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			if w, ok := extractWeight(call); ok {
				batched = append(batched, w)
			}
			return true
		})
	}
	return batched, envelope
}

// TestCUDAQ81UnbatchedEncoderIsConfined keeps the unbatched encoder from
// acquiring a caller in a file the launch budget does not read. The head
// observer and shape-decode files serve single-token paths outside Flash prefill.
func TestCUDAQ81UnbatchedEncoderIsConfined(t *testing.T) {
	names, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatalf("glob: %v", err)
	}
	want := []string{
		"cuda_head_observer_linux.go",
		"cuda_q81_linux.go",
		cudaSessionSource,
		"cuda_shape_attention_projection_linux.go",
		"cuda_shape_decode_linux.go",
		"cuda_shape_ffn_linux.go",
		"cuda_shape_output_linux.go",
	}
	slices.Sort(want)
	var found []string
	for _, name := range names {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		data, err := os.ReadFile(name)
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		if strings.Contains(string(data), "encodeQ80MatvecQ81(") {
			found = append(found, name)
		}
	}
	slices.Sort(found)
	if !slices.Equal(found, want) {
		t.Errorf("files naming the unbatched Q8_1 matvec encoder %v, want %v", found, want)
	}
}

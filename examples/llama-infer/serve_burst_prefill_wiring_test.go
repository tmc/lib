//go:build !tpu

package main

import (
	"context"
	"go/ast"
	"go/parser"
	"go/token"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

// TestBurstPrefillBackendWiring runs a prefill-only step of a long prompt
// on the serving loop over a fake device: its prompt room is the burst
// prefill budget when one is set, and the chunk budget otherwise.
func TestBurstPrefillBackendWiring(t *testing.T) {
	for _, tt := range []struct{ burst, want int }{{0, 512}, {1024, 1024}} {
		dev := newFakeStepDevice()
		snap := *defaultServeSettingsSnapshot()
		snap.Prefill.ChunkRows, snap.Prefill.BurstPrefillTokens = 512, tt.burst
		dev.snapshot = &snap
		l := newFakeServeLoop(t, 1, dev)
		l.maxSeqLen = 4096
		done := make(chan continuousbatch.Result, 1)
		l.StartPrefill([]continuousbatch.PrefillRequest{{Context: context.Background(), State: &continuousbatch.State{PromptTokenIDs: promptOf(1, 1500)}}},
			func(_ int, r continuousbatch.Result) { done <- r })
		if r := waitResult(t, done, "prompt"); r.Err != nil {
			t.Fatal(r.Err)
		}
		if steps := dev.stepRows(); len(steps[0]) != tt.want {
			t.Errorf("burst %d: first prefill step took %d rows, want %d", tt.burst, len(steps[0]), tt.want)
		}
	}
}

func TestBurstPrefillCapacityWiring(t *testing.T) {
	f, err := parser.ParseFile(token.NewFileSet(), "serve_cuda.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"newServeStepWithSettings", "layout", "runWith", "ops"} {
		found := false
		ast.Inspect(f, func(n ast.Node) bool {
			fn, ok := n.(*ast.FuncDecl)
			if !ok || fn.Name.Name != name {
				return true
			}
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				a, ok := n.(*ast.AssignStmt)
				if !ok || len(a.Lhs) != 1 || len(a.Rhs) != 1 {
					return true
				}
				lhs, ok := a.Lhs[0].(*ast.Ident)
				if !ok || lhs.Name != "R" {
					return true
				}
				rhs, ok := a.Rhs[0].(*ast.SelectorExpr)
				if !ok || rhs.Sel.Name != "maxRows" {
					return true
				}
				owner, ok := rhs.X.(*ast.Ident)
				if ok && owner.Name == "s" {
					found = true
				}
				return true
			})
			return false
		})
		if !found {
			t.Errorf("%s does not use the allocated row capacity for its stride", name)
		}
	}
}

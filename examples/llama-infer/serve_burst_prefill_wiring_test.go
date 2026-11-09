package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"testing"
)

// These source checks cover wiring excluded by Darwin build constraints. They
// complement admission tests and Linux layout tests; they do not execute CUDA.
func TestBurstPrefillBackendWiring(t *testing.T) {
	f, err := parser.ParseFile(token.NewFileSet(), "serve_backend_cuda.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	found := false
	ast.Inspect(f, func(n ast.Node) bool {
		fn, ok := n.(*ast.FuncDecl)
		if !ok || fn.Name.Name != "runRowsLocked" {
			return true
		}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			if call, ok := n.(*ast.CallExpr); ok {
				if ident, ok := call.Fun.(*ast.Ident); ok && ident.Name == "servePromptRowLimit" {
					found = true
				}
			}
			return true
		})
		return false
	})
	if !found {
		t.Fatal("runRowsLocked does not use the burst prefill budget for prompt room")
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

package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"testing"
)

// Darwin cannot execute CUDA capture. This source gate checks that measured
// steps call s.graph(sh) on first use when !s.eager, and that startup
// pre-capture (serve.pre_capture_graphs) defaults to false.
func TestStepCapturesMissingShapeOnFirstUse(t *testing.T) {
	if s := defaultServeSettingsSnapshot(); s.Prefill.PreCaptureGraphs {
		t.Fatal("default PreCaptureGraphs = true, want false so startup does not pre-capture 1,718 graphs")
	}
	f, err := parser.ParseFile(token.NewFileSet(), "serve_cuda.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	foundGraphCall := false
	ast.Inspect(f, func(n ast.Node) bool {
		fn, ok := n.(*ast.FuncDecl)
		if !ok || (fn.Name.Name != "run" && fn.Name.Name != "runTraced") {
			return true
		}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			if branch, ok := n.(*ast.IfStmt); ok {
				if cond, ok := branch.Cond.(*ast.SelectorExpr); ok && cond.Sel.Name == "managed" {
					t.Error("run branches on s.managed to bypass s.graph(sh) first-use capture")
				}
			}
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := call.Fun.(*ast.SelectorExpr)
			if ok && sel.Sel.Name == "graph" {
				foundGraphCall = true
			}
			return true
		})
		return false
	})
	if !foundGraphCall {
		t.Fatal("run does not call s.graph(sh) for first-use capture/replay")
	}
}

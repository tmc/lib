package main

import (
	"go/ast"
	"go/types"

	"golang.org/x/tools/go/analysis"
)

var graphExecUpdateAnalyzer = &analysis.Analyzer{
	Name: "graphexecupdate",
	Doc:  "check that errors from executable graph updates are handled",
	Run:  runGraphExecUpdate,
}

func runGraphExecUpdate(pass *analysis.Pass) (any, error) {
	update := func(fn *types.Func) bool {
		return methodOf(fn, "driver", "GraphExec", "Update") ||
			methodOf(fn, "x/cuda/graph", "Exec", "Update")
	}
	report := func(call *ast.CallExpr) {
		pass.Reportf(call.Pos(), "error from graph executable update is discarded; a rejected update leaves the previous graph in place")
	}
	eachBareCall(pass, func(call *ast.CallExpr, fn *types.Func, _ *ast.BlockStmt, _ []ast.Node) {
		if update(fn) {
			report(call)
		}
	})
	for _, file := range srcFiles(pass) {
		ast.Inspect(file, func(n ast.Node) bool {
			a, ok := n.(*ast.AssignStmt)
			if !ok || len(a.Lhs) != len(a.Rhs) {
				return true
			}
			for i, lhs := range a.Lhs {
				id, ok := lhs.(*ast.Ident)
				if !ok || id.Name != "_" {
					continue
				}
				if c, ok := ast.Unparen(a.Rhs[i]).(*ast.CallExpr); ok && update(callee(pass.TypesInfo, c)) {
					report(c)
				}
			}
			return true
		})
	}
	return nil, nil
}

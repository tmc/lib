package main

import (
	"go/ast"
	"go/token"
	"go/types"

	"golang.org/x/tools/go/analysis"
)

var inflightAnalyzer = &analysis.Analyzer{
	Name: "inflight",
	Doc:  "check graph executable updates while an earlier launch is in flight",
	Run:  runInflight,
}

// Only consecutive statements in the same block are checked. An intervening
// operation may synchronize through a helper that this checker cannot see.
func runInflight(pass *analysis.Pass) (any, error) {
	info := pass.TypesInfo
	for _, file := range srcFiles(pass) {
		ast.Inspect(file, func(n ast.Node) bool {
			block, ok := n.(*ast.BlockStmt)
			if !ok {
				return true
			}
			for i := 1; i < len(block.List); i++ {
				launch := inflightCall(block.List[i-1])
				update := inflightCall(block.List[i])
				if launch == nil || update == nil ||
					!methodOf(callee(info, launch), "x/cuda/graph", "Exec", "Launch") ||
					!methodOf(callee(info, update), "x/cuda/graph", "Exec", "Update") {
					continue
				}
				// A call that computes the replacement could also synchronize.
				if len(update.Args) != 1 {
					continue
				}
				if _, ok := ast.Unparen(update.Args[0]).(*ast.Ident); !ok {
					continue
				}
				a := inflightReceiver(info, launch)
				if a != nil && a == inflightReceiver(info, update) {
					pass.Reportf(update.Pos(), "graph executable updated immediately after launch; synchronize the launch stream before updating")
				}
			}
			return true
		})
	}
	return nil, nil
}

func inflightReceiver(info *types.Info, c *ast.CallExpr) *types.Var {
	id, ok := receiverExpr(c).(*ast.Ident)
	if !ok {
		return nil
	}
	v, _ := info.ObjectOf(id).(*types.Var)
	return v
}

// Recognize direct calls and the conventional error guard that returns from
// the enclosing function on error. Other branches can wait or change state.
func inflightCall(s ast.Stmt) *ast.CallExpr {
	var expr ast.Expr
	switch s := s.(type) {
	case *ast.ExprStmt:
		expr = s.X
	case *ast.AssignStmt:
		if len(s.Rhs) != 1 {
			return nil
		}
		expr = s.Rhs[0]
	case *ast.IfStmt:
		if s.Else != nil || len(s.Body.List) != 1 || !inflightErrorGuard(s) {
			return nil
		}
		ret, ok := s.Body.List[0].(*ast.ReturnStmt)
		if !ok {
			return nil
		}
		for _, e := range ret.Results {
			if _, ok := ast.Unparen(e).(*ast.Ident); !ok {
				return nil
			}
		}
		return inflightCall(s.Init)
	}
	if expr == nil {
		return nil
	}
	c, _ := ast.Unparen(expr).(*ast.CallExpr)
	return c
}

func inflightErrorGuard(s *ast.IfStmt) bool {
	cond, ok := ast.Unparen(s.Cond).(*ast.BinaryExpr)
	if !ok || cond.Op != token.NEQ {
		return false
	}
	init, ok := s.Init.(*ast.AssignStmt)
	if !ok || len(init.Lhs) != 1 || init.Tok != token.DEFINE {
		return false
	}
	id, ok := ast.Unparen(init.Lhs[0]).(*ast.Ident)
	if !ok {
		return false
	}
	x, xok := ast.Unparen(cond.X).(*ast.Ident)
	y, yok := ast.Unparen(cond.Y).(*ast.Ident)
	return xok && yok && (x.Name == id.Name && y.Name == "nil" || y.Name == id.Name && x.Name == "nil")
}

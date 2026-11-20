package main

import (
	"go/ast"
	"go/token"
	"go/types"

	"golang.org/x/tools/go/analysis"
)

var graphCtxAnalyzer = &analysis.Analyzer{
	Name: "graphctx",
	Doc:  "check function-only kernel nodes replayed on a green context stream",
	Run:  runGraphCtx,
}

// Track a block-local construction sequence. A graph made with New(dev)
// adds function-only nodes under dev's primary context even when the
// resulting Exec is submitted on a green context stream.
func runGraphCtx(pass *analysis.Pass) (any, error) {
	info := pass.TypesInfo
	for _, file := range srcFiles(pass) {
		ast.Inspect(file, func(n ast.Node) bool {
			block, ok := n.(*ast.BlockStmt)
			if !ok {
				return true
			}
			graphs := make(map[*types.Var]*types.Var)
			primaryNodes := make(map[*types.Var]bool)
			execs := make(map[*types.Var]*types.Var)
			streams := make(map[*types.Var]*types.Var)
			for _, s := range block.List {
				c := inflightCall(s)
				if c == nil {
					if graphCtxReturnGuard(s) {
						continue
					}
					clear(graphs)
					clear(primaryNodes)
					clear(execs)
					clear(streams)
					continue
				}
				fn := callee(info, c)
				v := graphCtxDefinition(info, s)
				recv := inflightReceiver(info, c)
				switch {
				case calleeIn(info, c, "x/cuda/graph") == "New" && v != nil && len(c.Args) == 1 && !c.Ellipsis.IsValid():
					graphs[v] = graphCtxVariable(info, c.Args[0])
				case methodOf(fn, "x/cuda", "Device", "NewGreenStream") && v != nil && recv != nil:
					streams[v] = recv
				case methodOf(fn, "x/cuda/graph", "Graph", "AddLaunch") || methodOf(fn, "x/cuda/graph", "Graph", "AddLauncher"):
					if graphs[recv] != nil {
						primaryNodes[recv] = true
					}
				case methodOf(fn, "x/cuda/graph", "Graph", "Instantiate") && v != nil:
					if primaryNodes[recv] {
						execs[v] = graphs[recv]
					}
				case methodOf(fn, "x/cuda/graph", "Exec", "Launch") && len(c.Args) == 1:
					if d := execs[recv]; d != nil && streams[graphCtxVariable(info, c.Args[0])] == d {
						pass.Reportf(c.Pos(), "graph launched on a green stream contains a kernel node added in the primary context; capture it on the green stream")
					}
				default:
					clear(graphs)
					clear(primaryNodes)
					clear(execs)
					clear(streams)
				}
			}
			return true
		})
	}
	return nil, nil
}

func graphCtxDefinition(info *types.Info, s ast.Stmt) *types.Var {
	a, ok := s.(*ast.AssignStmt)
	if !ok || a.Tok != token.DEFINE || len(a.Lhs) == 0 {
		return nil
	}
	id, ok := ast.Unparen(a.Lhs[0]).(*ast.Ident)
	if !ok {
		return nil
	}
	v, _ := info.Defs[id].(*types.Var)
	return v
}

func graphCtxVariable(info *types.Info, e ast.Expr) *types.Var {
	id, ok := ast.Unparen(e).(*ast.Ident)
	if !ok {
		return nil
	}
	v, _ := info.ObjectOf(id).(*types.Var)
	return v
}

// A pure error guard either returns immediately or leaves the tracked
// references unchanged. Calls in the returning arm cannot affect replay.
func graphCtxReturnGuard(s ast.Stmt) bool {
	guard, ok := s.(*ast.IfStmt)
	if !ok || guard.Init != nil || guard.Else != nil || len(guard.Body.List) != 1 {
		return false
	}
	if _, ok := guard.Body.List[0].(*ast.ReturnStmt); !ok {
		return false
	}
	cond, ok := ast.Unparen(guard.Cond).(*ast.BinaryExpr)
	if !ok || cond.Op != token.NEQ {
		return false
	}
	x, xok := ast.Unparen(cond.X).(*ast.Ident)
	y, yok := ast.Unparen(cond.Y).(*ast.Ident)
	return xok && yok && (x.Name == "nil" || y.Name == "nil")
}

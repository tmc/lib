package main

import (
	"go/ast"
	"go/token"
	"go/types"
	"strings"

	"golang.org/x/tools/go/analysis"
)

var eventTimingAnalyzer = &analysis.Analyzer{
	Name: "eventtiming",
	Doc:  "check elapsed time calls using events created with timing disabled",
	Run:  runEventTiming,
}

func runEventTiming(pass *analysis.Pass) (any, error) {
	info := pass.TypesInfo
	eachFunc(pass, func(body *ast.BlockStmt) {
		defs := assignments(info, body)
		disabled := make(map[*types.Var]bool)
		inspectShallow(body, func(n ast.Node) bool {
			a, ok := n.(*ast.AssignStmt)
			if !ok || a.Tok != token.DEFINE || len(a.Lhs) != 2 || len(a.Rhs) != 1 {
				return true
			}
			id, ok := a.Lhs[0].(*ast.Ident)
			if !ok {
				return true
			}
			v, _ := info.Defs[id].(*types.Var)
			if v == nil || len(defs[v]) != 1 {
				return true
			}
			c, ok := ast.Unparen(a.Rhs[0]).(*ast.CallExpr)
			if !ok || len(c.Args) != 1 {
				return true
			}
			fn := callee(info, c)
			if fn == nil || !(inPkg(fn.Pkg(), "driver") && fn.Name() == "NewEvent" ||
				methodOf(fn, "x/cuda", "Device", "NewEventWithFlags")) {
				return true
			}
			// driver.EventDisableTiming is the 0x2 bit of EventFlags.
			flags, ok := intConst(info, c.Args[0])
			if ok && flags&2 != 0 {
				disabled[v] = true
			}
			return true
		})
		for _, c := range calls(body) {
			fn := callee(info, c)
			if fn == nil || len(c.Args) != 1 ||
				!(methodOf(fn, "x/cuda", "Event", "ElapsedSince") ||
					(inPkg(fn.Pkg(), "driver") && strings.HasPrefix(fn.Name(), "ElapsedTime") &&
						methodOf(fn, "driver", "Event", fn.Name()))) {
				continue
			}
			for _, e := range []ast.Expr{receiverExpr(c), c.Args[0]} {
				if disabled[objOf(info, e)] {
					pass.Reportf(e.Pos(), "event created with timing disabled cannot measure elapsed time")
				}
			}
		}
	})
	return nil, nil
}

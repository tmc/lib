package main

import (
	"fmt"
	"go/ast"
	"os"

	"golang.org/x/tools/go/analysis"
)

var launchArgsAnalyzer = &analysis.Analyzer{
	Name: "launchargs",
	Doc:  "count inline kernel launch sites with no visible argument validation",
	Run:  runLaunchArgs,
}

func runLaunchArgs(pass *analysis.Pass) (any, error) {
	var unvalidated, total int
	info := pass.TypesInfo
	eachFunc(pass, func(body *ast.BlockStmt) {
		for _, c := range calls(body) {
			if !methodOf(callee(info, c), "x/cuda", "Launcher", "Launch") {
				continue
			}
			known, checked := inlineLaunchValidation(pass, c)
			if known {
				total++
				if !checked {
					unvalidated++
				}
			}
		}
	})
	if total > 0 {
		fmt.Fprintf(os.Stderr, "%s: inline launches without visible argument validation: %d/%d\n", pass.Pkg.Path(), unvalidated, total)
	}
	return nil, nil
}

func inlineLaunchValidation(pass *analysis.Pass, launch *ast.CallExpr) (known, checked bool) {
	// Forwarded arguments may already have been checked by the caller.
	if launch.Ellipsis.IsValid() {
		return false, false
	}
	for e := receiverExpr(launch); e != nil; {
		c, ok := ast.Unparen(e).(*ast.CallExpr)
		if !ok {
			return false, false
		}
		switch calleeIn(pass.TypesInfo, c, "x/cuda") {
		case "WithSignature", "WithCheck":
			checked = true
		case "RawKernel", "OwnedKernel":
			return true, checked
		default:
			fn := callee(pass.TypesInfo, c)
			if fn == nil || !methodOf(fn, "x/cuda", "Launcher", fn.Name()) {
				return false, false
			}
		}
		e = receiverExpr(c)
	}
	return false, false
}

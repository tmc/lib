package main

import (
	"go/ast"
	"go/token"
	"go/types"

	"golang.org/x/tools/go/analysis"
	"golang.org/x/tools/go/cfg"
)

var cuptiFinalizeAnalyzer = &analysis.Analyzer{
	Name: "cuptifinalize",
	Doc:  "check that process exit does not bypass deferred CUPTI finalization",
	Run:  runCUPTIFinalize,
}

func cuptiFinalizer(fn *types.Func) bool {
	if fn == nil {
		return false
	}
	switch {
	case inPkg(fn.Pkg(), "cupti"):
		return fn.Name() == "ActivityFlushAll" || fn.Name() == "Finalize"
	case inPkg(fn.Pkg(), "x/obs/cudaprof"):
		return fn.Name() == "Finalize" ||
			methodOf(fn, "x/obs/cudaprof", "StepProfiler", "Close") ||
			methodOf(fn, "x/obs/cudaprof", "StepProfiler", "Stop") ||
			methodOf(fn, "x/obs/cudaprof", "FlightRecorder", "Stop")
	default:
		return methodOf(fn, "x/obs/cuptix", "ActivitySession", "Close")
	}
}

func runCUPTIFinalize(pass *analysis.Pass) (any, error) {
	info := pass.TypesInfo
	reported := make(map[token.Pos]bool)
	eachFunc(pass, func(body *ast.BlockStmt) {
		// Most functions do not defer a profiler finalizer.
		deferred := make(map[*ast.DeferStmt]*types.Func)
		inspectShallow(body, func(n ast.Node) bool {
			if d, ok := n.(*ast.DeferStmt); ok {
				if fn := callee(info, d.Call); cuptiFinalizer(fn) {
					deferred[d] = fn
				}
			}
			return true
		})
		if len(deferred) == 0 {
			return
		}
		g := cfg.New(body, func(call *ast.CallExpr) bool { return !noReturn(info, call) })
		for _, b := range g.Blocks {
			if !b.Live {
				continue
			}
			for i, node := range b.Nodes {
				d, ok := node.(*ast.DeferStmt)
				if !ok {
					continue
				}
				fn := deferred[d]
				if fn == nil {
					continue
				}
				recv := receiverVar(info, d.Call)
				seen := make(map[*cfg.Block]bool)
				var visit func(*cfg.Block, int)
				visit = func(b *cfg.Block, first int) {
					for _, n := range b.Nodes[first:] {
						switch n.(type) {
						case *ast.DeferStmt, *ast.GoStmt:
							continue
						}
						for _, c := range calls(n) {
							if callee(info, c) == fn && (recvNamed(fn) == nil ||
								recv != nil && recv == receiverVar(info, c)) {
								return // explicitly finalized on this path
							}
							if exits(info, c) && !reported[c.Pos()] {
								reported[c.Pos()] = true
								pass.Reportf(c.Pos(), "process exit skips deferred CUPTI finalization (%s); return or finalize explicitly", fn.Name())
							}
						}
					}
					for _, s := range b.Succs {
						if !seen[s] {
							seen[s] = true
							visit(s, 0)
						}
					}
				}
				visit(b, i+1)
			}
		}
	})
	return nil, nil
}

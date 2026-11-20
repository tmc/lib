package main

import (
	"go/ast"

	"golang.org/x/tools/go/analysis"
)

var launchSmemAnalyzer = &analysis.Analyzer{
	Name: "launchsmem",
	Doc:  "check constant shared memory requests against recorded kernel declarations",
	Run:  runLaunchSmem,
}

func runLaunchSmem(pass *analysis.Pass) (any, error) {
	facts, err := kernelInventory()
	if err != nil {
		return nil, err
	}
	for _, f := range srcFiles(pass) {
		path := launcherFile(pass, f)
		for _, decl := range f.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			var entry string
			var want int
			ambiguous := false
			var identity [2]string
			for _, k := range facts {
				if !matchesLauncher(path, launcherName(fn), k.Launcher) {
					continue
				}
				key := [2]string{k.Unit, k.Entry}
				if identity != [2]string{} && (identity != key || want != k.DeclaredSharedMem) {
					ambiguous = true
					break
				}
				identity, want = key, k.DeclaredSharedMem
				if k.ExternShared != nil && *k.ExternShared && k.CompileError == "" && k.DeclaredSharedMem > 0 {
					entry = k.Entry
				}
			}
			if entry == "" || ambiguous {
				continue
			}
			var launches []*ast.CallExpr
			inspectShallow(fn.Body, func(n ast.Node) bool {
				if c, ok := n.(*ast.CallExpr); ok && methodOf(callee(pass.TypesInfo, c), "x/cuda", "Launcher", "Launch") {
					launches = append(launches, c)
				}
				return true
			})
			if len(launches) != 1 {
				continue
			}
			if got, ok := constantLaunchSmem(pass, launches[0]); ok && got != want {
				pass.Reportf(launches[0].Pos(), "launch requests %d bytes of dynamic shared memory, but recorded kernel %s declares %d", got, entry, want)
			}
		}
	}
	return nil, nil
}

func constantLaunchSmem(pass *analysis.Pass, launch *ast.CallExpr) (int, bool) {
	for e := receiverExpr(launch); e != nil; {
		c, ok := ast.Unparen(e).(*ast.CallExpr)
		if !ok {
			return 0, false
		}
		switch calleeIn(pass.TypesInfo, c, "x/cuda") {
		case "SharedMem":
			if len(c.Args) == 1 {
				return constInt(pass, c.Args[0])
			}
			return 0, false
		case "RawKernel", "OwnedKernel":
			return 0, true
		case "Grid", "Block", "On", "WithAttrs", "WithSignature", "Count", "WithProgrammaticStreamSerialization", "WithClusterDim", "WithCooperative":
			e = receiverExpr(c)
		default:
			return 0, false
		}
	}
	return 0, false
}

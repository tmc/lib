package main

import (
	"fmt"
	"go/ast"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/x/compile/budget"
	"golang.org/x/tools/go/analysis"
)

var kernelInventory = sync.OnceValues(budget.KernelFacts)

var launcherReceiver = strings.NewReplacer("(*", "", "(", "", ")", "")

var kernelLinkAnalyzer = &analysis.Analyzer{
	Name: "kernellink",
	Doc:  "link launch functions to entries in the recorded kernel census",
	Run:  runKernelLink,
}

func runKernelLink(pass *analysis.Pass) (any, error) {
	facts, err := kernelInventory()
	if err != nil {
		return nil, err
	}
	if n := countKernelLinks(pass, facts); n > 0 {
		fmt.Fprintf(os.Stderr, "%s: kernels linked: %d\n", pass.Pkg.Path(), n)
	}
	return nil, nil
}

func countKernelLinks(pass *analysis.Pass, facts []budget.KernelFact) int {
	linked := make(map[[2]string]bool)
	for _, file := range srcFiles(pass) {
		path := launcherFile(pass, file)
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			name := launcherName(fn)
			for _, fact := range facts {
				if fact.SourceSHA256 == "" || fact.CompileError != "" || !matchesLauncher(path, name, fact.Launcher) {
					continue
				}
				linked[[2]string{fact.Unit, fact.Entry}] = true
			}
		}
	}
	return len(linked)
}

func matchesLauncher(path, name, launcher string) bool {
	file, fn, ok := strings.Cut(launcher, " ")
	if !ok || !strings.HasSuffix(file, ".go") || !(path == file || strings.HasSuffix(path, "/"+file)) {
		return false
	}
	return launcherReceiver.Replace(fn) == name
}

func launcherFile(pass *analysis.Pass, file *ast.File) string {
	name := pass.Fset.Position(file.Pos()).Filename
	if abs, err := filepath.Abs(name); err == nil {
		name = abs
	}
	return filepath.ToSlash(name)
}

func launcherName(fn *ast.FuncDecl) string {
	if fn.Recv != nil && len(fn.Recv.List) == 1 {
		recv := ast.Unparen(fn.Recv.List[0].Type)
		if star, ok := recv.(*ast.StarExpr); ok {
			recv = star.X
		}
		if id, ok := recv.(*ast.Ident); ok {
			return id.Name + "." + fn.Name.Name
		}
	}
	return fn.Name.Name
}

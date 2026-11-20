package main

import (
	"go/token"
	"path/filepath"
	"strings"

	"golang.org/x/tools/go/analysis"
)

var cubinKernelAnalyzer = &analysis.Analyzer{
	Name: "cubinkernel",
	Doc:  "run the kernel-side cubin checks on each cubin a //cuda:cubin directive names",
	Run:  runCubinKernel,
}

// kernelChecks are the cubin checks cubinkernel runs: the kernel-side
// checks -checks selects, or all of them.
var kernelChecks checkSet

// runCubinKernel checks each cubin that a //cuda:cubin directive names, once
// per package, with the checks "cudavet cubin" runs that need no launch
// facts (see kernelSide). It reports each error at the first directive
// that names the cubin; unknowns are left to "cudavet cubin".
func runCubinKernel(pass *analysis.Pass) (any, error) {
	seen := make(map[string]bool)
	for _, f := range pass.Files {
		dir := filepath.Dir(pass.Fset.File(f.Pos()).Name())
		for _, cg := range f.Comments {
			for _, c := range cg.List {
				rest, ok := strings.CutPrefix(c.Text, "//cuda:cubin ")
				if !ok {
					continue
				}
				fields := strings.Fields(rest)
				if len(fields) == 0 {
					continue
				}
				path := fields[0]
				if !filepath.IsAbs(path) {
					path = filepath.Join(dir, path)
				}
				if seen[path] {
					continue
				}
				seen[path] = true
				vetDirectiveCubin(pass, c.Pos(), path)
			}
		}
	}
	return nil, nil
}

func vetDirectiveCubin(pass *analysis.Pass, pos token.Pos, path string) {
	set := make(checkSet)
	for _, name := range kernelSide {
		if kernelChecks.has(name) {
			set[name] = true
		}
	}
	rep, err := vetCubinFile(path, cubinOptions{Checks: set, DynSmem: -1})
	if err != nil {
		pass.Reportf(pos, "cubinkernel: %v", err)
		return
	}
	for _, f := range rep.Findings {
		if f.Severity != SeverityError {
			continue
		}
		pass.Report(analysis.Diagnostic{
			Pos:      pos,
			Category: f.Check,
			Message:  f.Check + ": " + f.Posn + ": " + f.Message,
		})
	}
}

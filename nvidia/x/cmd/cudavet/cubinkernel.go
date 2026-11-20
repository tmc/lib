package main

import (
	"fmt"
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

// kernelChecksFlag is -cubinkernel.checks: the kernel-side cubin checks
// cubinkernel runs, comma-separated, or "" for all. cudavet -checks sets it
// from the cubin check names it is given.
var kernelChecksFlag string

func init() {
	cubinKernelAnalyzer.Flags.StringVar(&kernelChecksFlag, "checks", "",
		"comma-separated kernel-side cubin checks to run (default all: "+strings.Join(kernelSide, ", ")+")")
}

// runCubinKernel checks each cubin that a //cuda:cubin directive names, once
// per package, with the checks "cudavet cubin" runs that need no launch
// facts (see kernelSide). It reports each error at the first directive
// that names the cubin; unknowns are left to "cudavet cubin".
func runCubinKernel(pass *analysis.Pass) (any, error) {
	checks, err := parseChecks(kernelChecksFlag, kernelSide)
	if err != nil {
		return nil, fmt.Errorf("-cubinkernel.checks: %v", err)
	}
	set := make(checkSet)
	for _, name := range kernelSide {
		if checks.has(name) {
			set[name] = true
		}
	}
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
				vetDirectiveCubin(pass, c.Pos(), path, set)
			}
		}
	}
	return nil, nil
}

func vetDirectiveCubin(pass *analysis.Pass, pos token.Pos, path string, set checkSet) {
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

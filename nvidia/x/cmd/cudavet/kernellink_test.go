package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"strings"
	"testing"

	"golang.org/x/tools/go/analysis"
)

func TestKernelLinkRealTree(t *testing.T) {
	const dir = "../../nn/attn"
	fset := token.NewFileSet()
	pkgs, err := parser.ParseDir(fset, dir, nil, parser.SkipObjectResolution)
	if err != nil {
		t.Fatal(err)
	}
	var files []*ast.File
	for _, pkg := range pkgs {
		for name, file := range pkg.Files {
			if !strings.HasSuffix(name, "_test.go") {
				files = append(files, file)
			}
		}
	}
	facts, err := kernelInventory()
	if err != nil {
		t.Fatal(err)
	}
	if n := countKernelLinks(&analysis.Pass{Fset: fset, Files: files}, facts); n == 0 {
		t.Fatal("no recorded kernel entries linked to attention launchers")
	}
}

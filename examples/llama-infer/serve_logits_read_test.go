//go:build !tpu

package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"slices"
	"testing"
)

// unscaledLogitReads returns the number of copies of a serveStep's logits to
// the host in f, and describes each one that is not preceded, in the same
// top-level function, by a call to setScaleLogits(true). In FP8 mode serveStep
// folds the lm_head column scale into ServeArgmax and leaves s.logits unscaled
// unless that call is made, so such a read compares unscaled FP8 logits with
// BF16 ones.
func unscaledLogitReads(fset *token.FileSet, f *ast.File) (n int, bad []string) {
	for _, decl := range f.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Body == nil {
			continue
		}
		var enables, reads []token.Pos
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := call.Fun.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			switch sel.Sel.Name {
			case "setScaleLogits":
				if len(call.Args) == 1 {
					if id, ok := call.Args[0].(*ast.Ident); ok && id.Name == "true" {
						enables = append(enables, call.Pos())
					}
				}
			case "CopyToHost":
				if readsLogits(sel.X) {
					reads = append(reads, call.Pos())
				}
			}
			return true
		})
		n += len(reads)
		for _, r := range reads {
			if !slices.ContainsFunc(enables, func(e token.Pos) bool { return e < r }) {
				bad = append(bad, fset.Position(r).String()+" in "+fn.Name.Name)
			}
		}
	}
	return n, bad
}

// readsLogits reports whether x is x.logits or a method chain on it,
// such as x.logits.Slice(0, n).
func readsLogits(x ast.Expr) bool {
	for {
		switch e := x.(type) {
		case *ast.SelectorExpr:
			if e.Sel.Name == "logits" {
				return true
			}
			x = e.X
		case *ast.CallExpr:
			x = e.Fun
		default:
			return false
		}
	}
}

func TestUnscaledLogitReads(t *testing.T) {
	tests := []struct {
		name string
		body string
		bad  int
	}{
		{"no read", `step.run()`, 0},
		{"unscaled", `step.logits.Slice(0, n).CopyToHost(h)`, 1},
		{"unscaled whole", `step.logits.CopyToHost(h)`, 1},
		{"in closure", `dev.WithContext(func() error { return step.logits.Slice(0, n).CopyToHost(h) })`, 1},
		{"scaled", "step.setScaleLogits(true)\nstep.logits.Slice(0, n).CopyToHost(h)", 0},
		{"scaled after read", "step.logits.Slice(0, n).CopyToHost(h)\nstep.setScaleLogits(true)", 1},
		{"turned off", "step.setScaleLogits(false)\nstep.logits.CopyToHost(h)", 1},
		{"other buffer", `step.normX.CopyToHost(h)`, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			src := "package p\nfunc f() {\n" + tt.body + "\n}\n"
			fset := token.NewFileSet()
			f, err := parser.ParseFile(fset, "x.go", src, 0)
			if err != nil {
				t.Fatal(err)
			}
			if _, got := unscaledLogitReads(fset, f); len(got) != tt.bad {
				t.Errorf("unscaledLogitReads = %q, want %d reads", got, tt.bad)
			}
		})
	}
}

// TestLogitReadsAreScaled checks that every test in this package that reads
// serveStep logits to the host turns on FP8 logit scaling first.
func TestLogitReadsAreScaled(t *testing.T) {
	files, err := filepath.Glob("*_test.go")
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	var reads int
	for _, name := range files {
		f, err := parser.ParseFile(fset, name, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		n, bad := unscaledLogitReads(fset, f)
		reads += n
		for _, b := range bad {
			t.Errorf("%s: reads serveStep logits without setScaleLogits(true)", b)
		}
	}
	if reads == 0 {
		t.Fatal("found no serveStep logit reads; the check is looking at the wrong files")
	}
}

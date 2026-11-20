//go:build !tpu

package main

import (
	"go/ast"
	"go/build/constraint"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestQualityMutantRewrites(t *testing.T) {
	tests := []struct {
		name    string
		rewrite func(string) (string, error)
		want    []string
	}{
		{"fp4w", qualityMutantFP4Weights, []string{"if (!slots) {", "serve_qm_round(qa / s, 1, 0, 6.0f) * s", "out4[i] = pack_fp8x4(qa, qb, qc, qd);"}},
		{"fp8softmax", qualityMutantFP8Softmax, []string{"serve_qm_round(e, 3, -6, 448.0f) * v[j]", "cvt_bf2(serve_qm_round(e0, 3, -6, 448.0f), serve_qm_round(e1, 3, -6, 448.0f))", "cvt_bf2(serve_qm_round(e2, 3, -6, 448.0f), serve_qm_round(e3, 3, -6, 448.0f))"}},
	}
	// serve.cu as on disk: a mutant build has already rewritten
	// serveKernelsCUDA.
	orig, err := os.ReadFile("serve.cu")
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			src, err := tt.rewrite(string(orig))
			if err != nil {
				t.Fatal(err)
			}
			if !strings.HasPrefix(src, serveQualityRound) {
				t.Fatal("rewrite does not start with the rounding helper")
			}
			for _, w := range tt.want {
				if !strings.Contains(src, w) {
					t.Errorf("rewritten serve.cu lacks %q", w)
				}
			}
			// A second application finds no anchor: a rewrite whose
			// anchor is gone fails rather than doing nothing.
			if _, err := tt.rewrite(src); err == nil {
				t.Error("rewrite applied to its own output")
			}
		})
	}
}

// TestQualityMutantsGated checks that only a file built with a mutant's
// tag applies it, so no ordinary binary is ever lossy by mistake.
func TestQualityMutantsGated(t *testing.T) {
	tags := map[string]string{
		"qualityMutantFP4Weights": "qualitymutant_fp4w",
		"qualityMutantFP8Softmax": "qualitymutant_fp8softmax",
	}
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	applied := map[string]bool{}
	for _, name := range files {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		src, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, name, src, parser.ParseComments)
		if err != nil {
			t.Fatal(err)
		}
		var expr constraint.Expr
		for _, g := range f.Comments {
			if g.Pos() >= f.Package {
				break
			}
			for _, c := range g.List {
				if constraint.IsGoBuild(c.Text) {
					if expr, err = constraint.Parse(c.Text); err != nil {
						t.Fatalf("%s: %v", name, err)
					}
				}
			}
		}
		inspectUse := func(n ast.Node) bool {
			id, ok := n.(*ast.Ident)
			if !ok {
				return true
			}
			tag, ok := tags[id.Name]
			if !ok {
				return true
			}
			if expr == nil || !requiresTag(expr, tag) {
				t.Errorf("%s: %s used in a file that does not require tag %s", fset.Position(id.Pos()), id.Name, tag)
			}
			applied[id.Name] = true
			return true
		}
		for _, d := range f.Decls {
			if fd, ok := d.(*ast.FuncDecl); ok {
				// A declaration is not a use; its body may hold one.
				if fd.Body != nil {
					ast.Inspect(fd.Body, inspectUse)
				}
				continue
			}
			ast.Inspect(d, inspectUse)
		}
	}
	for name, tag := range tags {
		if !applied[name] {
			t.Errorf("no file built with tag %s applies %s", tag, name)
		}
	}
}

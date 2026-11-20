//go:build !tpu

package main

import (
	"go/ast"
	"go/build/constraint"
	"go/parser"
	"go/token"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

var serveMutants = []string{"loaddep", "flip", "overflow", "firstblock"}

// TestServeMutantsGated checks that a default build cannot plant a
// serving mutant: no non-test file assigns serveMutant, and a file that
// declares it with a value requires the tag servemutant_ of that value.
func TestServeMutantsGated(t *testing.T) {
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	planted := map[string]bool{}
	for _, name := range files {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, name, nil, parser.ParseComments)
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
		ast.Inspect(f, func(n ast.Node) bool {
			var targets []ast.Expr
			switch n := n.(type) {
			case *ast.AssignStmt:
				targets = n.Lhs
			case *ast.UnaryExpr:
				if n.Op == token.AND {
					targets = []ast.Expr{n.X}
				}
			case *ast.ValueSpec:
				for i, id := range n.Names {
					if id.Name != "serveMutant" || len(n.Values) == 0 {
						continue
					}
					var v string
					if lit, ok := n.Values[i].(*ast.BasicLit); ok {
						v, _ = strconv.Unquote(lit.Value)
					}
					if !slices.Contains(serveMutants, v) {
						t.Errorf("%s: serveMutant given a value that is not a known mutant", fset.Position(id.Pos()))
						continue
					}
					if expr == nil || !requiresTag(expr, "servemutant_"+v) {
						t.Errorf("%s: serveMutant = %q in a file that does not require tag servemutant_%s", fset.Position(id.Pos()), v, v)
					}
					planted[v] = true
				}
			}
			for _, e := range targets {
				if id, ok := e.(*ast.Ident); ok && id.Name == "serveMutant" {
					t.Errorf("%s: non-test code assigns serveMutant", fset.Position(id.Pos()))
				}
			}
			return true
		})
	}
	for _, m := range serveMutants {
		if !planted[m] {
			t.Errorf("no file built with tag servemutant_%s plants it", m)
		}
	}
}

// TestServeMutantsDetectable checks, without a device, that each
// token-level mutant changes what it should and nothing else.
func TestServeMutantsDetectable(t *testing.T) {
	rows := func(n int) []serveRow {
		r := make([]serveRow, n)
		for i := range r {
			r[i] = serveRow{slot: i, pos: 15 + 16*i}
		}
		return r
	}
	t.Cleanup(func() { serveMutant = "" })
	for _, tt := range []struct {
		mutant      string
		rows        int
		wantChanged bool
	}{
		{"", 4, false},
		{"loaddep", 1, false},
		{"loaddep", 4, true},
	} {
		serveMutant = tt.mutant
		next := []int32{100, 200, 300, 400}[:tt.rows]
		orig := slices.Clone(next)
		mutateTokens(next, rows(tt.rows))
		if changed := !slices.Equal(next, orig); changed != tt.wantChanged {
			t.Errorf("mutant %q, %d rows: changed = %v, want %v", tt.mutant, tt.rows, changed, tt.wantChanged)
		}
	}

	// flip changes a deterministic share of positions near 1/64,
	// whatever the batch.
	serveMutant = "flip"
	flipped := 0
	for pos := range 64000 {
		next := []int32{int32(pos % 5000)}
		mutateTokens(next, []serveRow{{pos: pos}})
		if next[0] != int32(pos%5000) {
			flipped++
		}
	}
	if flipped < 600 || flipped > 1400 {
		t.Errorf("flip changed %d of 64000 positions, want about 1000", flipped)
	}

	// firstblock reuses a slot's rows past the first block on a prompt
	// that shares only that block.
	serveMutant = "firstblock"
	kv := newServeSlotKV(1)
	resident := make([]int32, 4*servePrefixBlockTokens)
	for i := range resident {
		resident[i] = int32(i)
	}
	kv.commitPrompt(0, resident)
	prompt := slices.Clone(resident)
	prompt[servePrefixBlockTokens+1] = -1
	if got := kv.matchedPrefix(0, prompt); got <= servePrefixBlockTokens {
		t.Errorf("firstblock matched %d tokens of a prompt that differs in its second block, want more than %d", got, servePrefixBlockTokens)
	}
	serveMutant = ""
	if got := kv.matchedPrefix(0, prompt); got != servePrefixBlockTokens {
		t.Errorf("honest match %d tokens, want %d", got, servePrefixBlockTokens)
	}
}

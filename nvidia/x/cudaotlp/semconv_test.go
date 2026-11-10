package cudaotlp

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/spanschema"
)

// TestProductionKeysRegistered scans production map literals, not a
// second list in the test. A new literal attribute (including the
// iket.bogus mutant) requires registration in spanschema.
func TestProductionKeysRegistered(t *testing.T) {
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		name := entry.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		fset := token.NewFileSet()
		file, err := parser.ParseFile(fset, name, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok {
				continue
			}
			// These build OTLP transport envelopes, not profiling attributes.
			if fn.Name.Name == "MarshalTracesJSON" || fn.Name.Name == "jsonAttrs" {
				continue
			}
			ast.Inspect(fn, func(n ast.Node) bool {
				lit, ok := n.(*ast.CompositeLit)
				if !ok {
					return true
				}
				mt, ok := lit.Type.(*ast.MapType)
				if !ok {
					return true
				}
				key, ok := mt.Key.(*ast.Ident)
				if !ok || key.Name != "string" {
					return true
				}
				value, ok := mt.Value.(*ast.Ident)
				if !ok || value.Name != "any" {
					return true
				}
				for _, elt := range lit.Elts {
					kv, ok := elt.(*ast.KeyValueExpr)
					if !ok {
						continue
					}
					text, ok := kv.Key.(*ast.BasicLit)
					if !ok || text.Kind != token.STRING {
						continue
					}
					k, err := strconv.Unquote(text.Value)
					if err != nil {
						t.Fatal(err)
					}
					if !spanschema.Valid(k) {
						t.Errorf("%s: unregistered attribute %q", fset.Position(text.Pos()), k)
					}
				}
				return true
			})
		}
	}
}

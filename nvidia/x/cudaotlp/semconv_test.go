package cudaotlp

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
)

func TestSchemaInventory(t *testing.T) {
	keys := AttributeKeys()
	if !sort.StringsAreSorted(keys) {
		t.Fatal("attribute keys are not sorted")
	}
	for i := 1; i < len(keys); i++ {
		if keys[i] == keys[i-1] {
			t.Fatalf("duplicate key %q", keys[i])
		}
	}
	for _, list := range [][]string{SpanKinds(), KernelRoles()} {
		if !sort.StringsAreSorted(list) || len(slices.Compact(slices.Clone(list))) != len(list) {
			t.Fatalf("vocabulary %v is not sorted and unique", list)
		}
	}
	if !sort.StringsAreSorted(registeredFloatAttributeKeys) {
		t.Fatal("float attribute keys are not sorted")
	}
	for i, k := range registeredFloatAttributeKeys {
		if i > 0 && k == registeredFloatAttributeKeys[i-1] {
			t.Fatalf("duplicate float attribute key %q", k)
		}
		if !ValidAttributeKey(k) {
			t.Fatalf("float attribute key %q is not registered in attributeKeys", k)
		}
	}
	// Scan production map literals, not a second list in the test. A new
	// literal attribute (including the iket.bogus mutant) requires registration.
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
					if !ValidAttributeKey(k) {
						t.Errorf("%s: unregistered attribute %q", fset.Position(text.Pos()), k)
					}
				}
				return true
			})
		}
	}
}

func TestValidAttributeKey(t *testing.T) {
	for _, tc := range []struct {
		key  string
		want bool
	}{
		{"iket.bogus", false}, {"op_gemm_ms", true}, {"op__ms", false},
		{"stall_memory_dependency_pct", true}, {"iket.matmul.p99_ns", true},
		{"iket.a.b.p99_ns", false}, {"iket..max_ns", false},
		{"request.id", true}, {"batch.row", true}, {"trace.step_id", false},
		{"payload_value", true}, {"iket.rmsnorm.payload_p50", true},
		{"iket.rmsnorm.block_reduce.payload_min", true}, {"iket.a.b.payload_max", true},
		{"iket.payload_p50", false}, {"iket.a..b.payload_p50", false},
		{"iket.a-b.payload_p50", false}, {"iket.a.payload_p99", false},
	} {
		if got := ValidAttributeKey(tc.key); got != tc.want {
			t.Errorf("%q=%v want %v", tc.key, got, tc.want)
		}
	}
}

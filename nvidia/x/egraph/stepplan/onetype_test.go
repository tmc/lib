package stepplan_test

import (
	"go/ast"
	"go/parser"
	"go/printer"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/stepplan"
)

// planTypes are the plan's types. Nothing outside this package may declare
// a struct with the same fields, which Go would convert to or from one of
// them: a producer builds a [stepplan.Plan] instead of a copy of it.
var planTypes = []any{
	stepplan.Plan{},
	stepplan.BucketKey{},
	stepplan.BucketPlan{},
}

// TestPlanTypesHaveOneDeclaration fails if a struct declared under nvidia/
// or examples/, outside this package, has the fields of a plan type: the
// same names and types in the same order, tags aside. Such a struct
// converts to and from the plan type, so it is a second copy of it.
// Types are compared as written, so a field whose type is spelled through
// a local alias or a package named unlike its path goes unmatched.
func TestPlanTypesHaveOneDeclaration(t *testing.T) {
	want := make(map[string]string) // field signature -> plan type
	for _, v := range planTypes {
		typ := reflect.TypeOf(v)
		want[reflectSignature(typ)] = typ.Name()
	}
	root, err := filepath.Abs(filepath.Join("..", "..", "..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	self, err := filepath.Abs(".")
	if err != nil {
		t.Fatal(err)
	}
	var files, structs int
	for _, dir := range []string{"nvidia", "examples"} {
		err := filepath.WalkDir(filepath.Join(root, dir), func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				if path == self || d.Name() == "testdata" || strings.HasPrefix(d.Name(), ".") {
					return filepath.SkipDir
				}
				return nil
			}
			if !strings.HasSuffix(path, ".go") {
				return nil
			}
			src, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			fset := token.NewFileSet()
			f, err := parser.ParseFile(fset, path, src, parser.SkipObjectResolution)
			if err != nil {
				return nil // not this test's concern; the build reports it
			}
			files++
			names := importNames(f)
			ast.Inspect(f, func(n ast.Node) bool {
				ts, ok := n.(*ast.TypeSpec)
				if !ok {
					return true
				}
				st, ok := ts.Type.(*ast.StructType)
				if !ok {
					return true
				}
				structs++
				if plan, ok := want[astSignature(fset, st, names)]; ok {
					rel, _ := filepath.Rel(root, path)
					t.Errorf("%s:%d: %s has the fields of stepplan.%s; build a stepplan.%s instead",
						rel, fset.Position(ts.Pos()).Line, ts.Name.Name, plan, plan)
				}
				return true
			})
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	// The walk must have seen the tree, or the test passes on nothing.
	t.Logf("scanned %d files and %d structs", files, structs)
	if files < 1000 || structs < 1000 {
		t.Fatalf("scanned %d files and %d structs under %s, want at least 1000 of each", files, structs, root)
	}
}

// importNames maps the name f refers to each renamed import by to the
// last element of the import path, the name reflect qualifies types with.
// Package names that differ from their path are not resolved.
func importNames(f *ast.File) map[string]string {
	names := make(map[string]string)
	for _, imp := range f.Imports {
		if imp.Name == nil || imp.Name.Name == "_" || imp.Name.Name == "." {
			continue
		}
		path := strings.Trim(imp.Path.Value, `"`)
		names[imp.Name.Name] = path[strings.LastIndex(path, "/")+1:]
	}
	return names
}

// astSignature returns the fields of st in reflectSignature's form: each
// type as written, with renamed imports qualified by their package name
// (see importNames) and this package's qualifier removed.
func astSignature(fset *token.FileSet, st *ast.StructType, names map[string]string) string {
	var b strings.Builder
	for _, field := range st.Fields.List {
		ast.Inspect(field.Type, func(n ast.Node) bool {
			if sel, ok := n.(*ast.SelectorExpr); ok {
				if x, ok := sel.X.(*ast.Ident); ok && names[x.Name] != "" {
					x.Name = names[x.Name]
				}
			}
			return true
		})
		var tb strings.Builder
		printer.Fprint(&tb, fset, field.Type)
		typ := strings.ReplaceAll(unalias(tb.String()), "stepplan.", "")
		if len(field.Names) == 0 { // embedded
			b.WriteString(typ + " " + typ + ";")
			continue
		}
		for _, n := range field.Names {
			b.WriteString(n.Name + " " + typ + ";")
		}
	}
	return b.String()
}

// builtinAlias matches the predeclared aliases, which reflect prints as
// the types they stand for.
var builtinAlias = regexp.MustCompile(`\b(byte|rune|any)\b`)

// unalias spells the predeclared aliases in typ as reflect prints them.
func unalias(typ string) string {
	return builtinAlias.ReplaceAllStringFunc(typ, func(a string) string {
		return map[string]string{"byte": "uint8", "rune": "int32", "any": "interface {}"}[a]
	})
}

// reflectSignature returns the fields of t in astSignature's form, with
// this package's types unqualified and other packages' qualified by name.
func reflectSignature(t reflect.Type) string {
	var b strings.Builder
	for i := range t.NumField() {
		f := t.Field(i)
		typ := strings.ReplaceAll(f.Type.String(), "stepplan.", "")
		if f.Anonymous {
			b.WriteString(typ + " " + typ + ";")
			continue
		}
		b.WriteString(f.Name + " " + typ + ";")
	}
	return b.String()
}

package nvl72

import (
	"go/ast"
	"go/doc"
	"go/doc/comment"
	"go/parser"
	"go/token"
	"os"
	"slices"
	"strings"
	"testing"
)

// TestDocLinks checks that every doc link in the package's doc comments,
// such as [Coordinator] or [Coordinator.Trace], names a symbol the package
// declares, in any build configuration. godoc renders a link to an
// undefined name as plain bracketed text, so nothing else notices it. A
// link to an imported package, such as [cudahostemu.Run], is not checked,
// and neither is a bracketed name that reads as an array dimension: one
// next to another bracket, such as [T][E], a single letter, such as
// bias [E], or the name of a field or method of one of the package's
// types, such as gather [GatherRows].
func TestDocLinks(t *testing.T) {
	bad := undefinedDocLinks(t, ".")
	for _, b := range bad {
		t.Errorf("doc link to undefined symbol %s", b)
	}
}

// TestDocLinksRejects plants a doc link to an undefined symbol and checks
// that undefinedDocLinks reports it, and only it.
func TestDocLinksRejects(t *testing.T) {
	dir := t.TempDir()
	src := `// Package p links [T], [T.M], [T.F], [V], [strings.Cut], [Missing] and
// [T.Gone], and has a shape [N][C], an indexed [V][0], a dimension [N]
// and a dimension named after a field, buf [Count].
package p

import "strings"

var _ = strings.Cut

// T has a field.
type T struct{ F, Count int }

// M is a method.
func (T) M() {}

// V is a variable.
var V int
`
	if err := os.WriteFile(dir+"/p.go", []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	got := undefinedDocLinks(t, dir)
	want := []string{"[Missing] in package doc", "[T.Gone] in package doc"}
	if !slices.Equal(got, want) {
		t.Errorf("undefinedDocLinks = %q, want %q", got, want)
	}
}

// undefinedDocLinks parses every non-test Go file in dir, whatever its
// build constraints, and returns each doc link that names no symbol
// declared in those files, with where it appears.
func undefinedDocLinks(t *testing.T, dir string) []string {
	t.Helper()
	fset := token.NewFileSet()
	ents, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var files []*ast.File
	imports := map[string]bool{}
	for _, e := range ents {
		name := e.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, dir+"/"+name, nil, parser.ParseComments)
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, f)
		for _, imp := range f.Imports {
			path := strings.Trim(imp.Path.Value, `"`)
			name := path[strings.LastIndex(path, "/")+1:]
			if imp.Name != nil {
				name = imp.Name.Name
			}
			imports[name] = true
		}
	}
	pkg, err := doc.NewFromFiles(fset, files, "p", doc.AllDecls|doc.PreserveAST)
	if err != nil {
		t.Fatal(err)
	}

	syms := map[string]bool{}    // "Name" or "Type.Member"
	members := map[string]bool{} // "Member" of any type
	addValues := func(vs []*doc.Value) {
		for _, v := range vs {
			for _, n := range v.Names {
				syms[n] = true
			}
		}
	}
	addValues(pkg.Consts)
	addValues(pkg.Vars)
	for _, f := range pkg.Funcs {
		syms[f.Name] = true
	}
	for _, typ := range pkg.Types {
		syms[typ.Name] = true
		addValues(typ.Consts)
		addValues(typ.Vars)
		for _, f := range typ.Funcs {
			syms[f.Name] = true
		}
		for _, m := range typ.Methods {
			syms[typ.Name+"."+m.Name] = true
			members[m.Name] = true
		}
		ast.Inspect(typ.Decl, func(n ast.Node) bool {
			switch n := n.(type) {
			case *ast.StructType:
				for _, f := range n.Fields.List {
					for _, id := range f.Names {
						syms[typ.Name+"."+id.Name] = true
						members[id.Name] = true
					}
				}
				return false
			case *ast.InterfaceType:
				for _, m := range n.Methods.List {
					for _, id := range m.Names {
						syms[typ.Name+"."+id.Name] = true
					}
				}
				return false
			}
			return true
		})
	}

	// Parse with a lookup that accepts every name, so that each bracketed
	// identifier becomes a link to check instead of plain text.
	p := &comment.Parser{
		LookupPackage: func(name string) (string, bool) {
			if imports[name] {
				return name, true
			}
			return "", false
		},
		LookupSym: func(recv, name string) bool { return true },
	}
	var bad []string
	check := func(where, text string) {
		// walk checks the links of a run of text. A link whose neighbor
		// is another link or ends or starts with a bracket is part of a
		// shape or an index, not a link.
		var walk func([]comment.Text)
		walk = func(xs []comment.Text) {
			bracket := func(i int, end bool) bool {
				if i < 0 || i >= len(xs) {
					return false
				}
				switch x := xs[i].(type) {
				case *comment.DocLink:
					return true
				case comment.Plain:
					if end {
						return strings.HasSuffix(string(x), "]")
					}
					return strings.HasPrefix(string(x), "[")
				}
				return false
			}
			for i, x := range xs {
				switch x := x.(type) {
				case *comment.DocLink:
					if x.ImportPath != "" || bracket(i-1, true) || bracket(i+1, false) ||
						x.Recv == "" && (len(x.Name) == 1 || members[x.Name]) {
						continue
					}
					sym := x.Name
					if x.Recv != "" {
						sym = x.Recv + "." + x.Name
					}
					if !syms[sym] {
						bad = append(bad, "["+sym+"] in "+where)
					}
				case *comment.Link:
					walk(x.Text)
				}
			}
		}
		var block func(comment.Block)
		block = func(b comment.Block) {
			switch b := b.(type) {
			case *comment.Paragraph:
				walk(b.Text)
			case *comment.Heading:
				walk(b.Text)
			case *comment.List:
				for _, it := range b.Items {
					for _, c := range it.Content {
						block(c)
					}
				}
			}
		}
		for _, b := range p.Parse(text).Content {
			block(b)
		}
	}
	check("package doc", pkg.Doc)
	values := func(vs []*doc.Value) {
		for _, v := range vs {
			check(strings.Join(v.Names, ", "), v.Doc)
		}
	}
	values(pkg.Consts)
	values(pkg.Vars)
	for _, f := range pkg.Funcs {
		check(f.Name, f.Doc)
	}
	for _, typ := range pkg.Types {
		check(typ.Name, typ.Doc)
		values(typ.Consts)
		values(typ.Vars)
		for _, f := range typ.Funcs {
			check(f.Name, f.Doc)
		}
		for _, m := range typ.Methods {
			check(typ.Name+"."+m.Name, m.Doc)
		}
	}
	return bad
}

package nvidia_test

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// wrapsLine matches the line naming the C function a declaration wraps and
// the symbols it binds, which may be several tried in turn.
var wrapsLine = regexp.MustCompile(`^Wraps (\w+)(?:, bound as (\w+)|, bound to the first of .+)?\.$`)

// leadWrapsLine matches the lead the generator writes when the C
// documentation has no brief for a function, "X wraps cX.". Since libgen
// abe5f3f1 the symbols it binds follow in a Wraps paragraph of their own.
var leadWrapsLine = regexp.MustCompile(`^(\w+) wraps \w+\.$`)

// unlinkedCNames reports doc comments on exported declarations in the
// generated files of dir that name a C function the package wraps without
// linking it. It also returns the number of wrapped C symbols discovered.
// Such prose points readers at a symbol they cannot call from Go
// when the Go symbol that wraps it is one link away.
func unlinkedCNames(dir string) ([]string, int, error) {
	files, err := filepath.Glob(filepath.Join(dir, "*.gen.go"))
	if err != nil {
		return nil, 0, err
	}
	fset := token.NewFileSet()
	var parsed []*ast.File
	wrapped := make(map[string]bool)
	for _, name := range files {
		f, err := parser.ParseFile(fset, name, nil, parser.ParseComments)
		if err != nil {
			return nil, 0, err
		}
		parsed = append(parsed, f)
		for _, cg := range f.Comments {
			for _, line := range strings.Split(cg.Text(), "\n") {
				if strings.HasPrefix(line, "Wraps ") {
					if m := wrapsLine.FindStringSubmatch(line); m != nil {
						wrapped[m[1]] = true
					}
				}
			}
		}
	}
	if len(wrapped) == 0 {
		return nil, 0, nil
	}

	isWord := func(b byte) bool {
		return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_'
	}

	var bad []string
	check := func(decl string, cg *ast.CommentGroup) {
		if cg == nil || !ast.IsExported(decl) {
			return
		}
		for _, line := range strings.Split(cg.Text(), "\n") {
			if strings.HasPrefix(line, "Wraps ") && wrapsLine.MatchString(line) {
				continue
			}
			if m := leadWrapsLine.FindStringSubmatch(line); m != nil && m[1] == decl {
				continue // the generated lead names what it wraps on purpose, as Wraps does
			}
			for i := 0; i < len(line); {
				if !isWord(line[i]) {
					i++
					continue
				}
				start := i
				for i < len(line) && isWord(line[i]) {
					i++
				}
				// A name inside a doc link or reached through a selector is not prose.
				if start > 0 && (line[start-1] == '[' || line[start-1] == '.') {
					continue
				}
				ident := line[start:i]
				if ident == decl || !wrapped[ident] {
					continue
				}
				pos := fset.Position(cg.Pos())
				bad = append(bad, fmt.Sprintf("%s:%d: %s names %s", filepath.Base(pos.Filename), pos.Line, decl, ident))
			}
		}
	}
	for _, f := range parsed {
		for _, d := range f.Decls {
			switch d := d.(type) {
			case *ast.FuncDecl:
				if strings.HasPrefix(d.Name.Name, "Has") || d.Name.Name == "BoundSymbol" {
					continue // "HasX reports whether cuX resolved" names the symbol on purpose, as BoundSymbol's argument does
				}
				check(d.Name.Name, d.Doc)
			case *ast.GenDecl:
				for _, s := range d.Specs {
					switch s := s.(type) {
					case *ast.TypeSpec:
						doc := s.Doc
						if doc == nil && len(d.Specs) == 1 {
							doc = d.Doc
						}
						check(s.Name.Name, doc)
						if st, ok := s.Type.(*ast.StructType); ok {
							for _, field := range st.Fields.List {
								for _, n := range field.Names {
									check(n.Name, field.Doc)
									check(n.Name, field.Comment)
								}
							}
						}
					case *ast.ValueSpec:
						for _, n := range s.Names {
							check(n.Name, s.Doc)
							check(n.Name, s.Comment)
						}
					}
				}
			}
		}
	}
	return bad, len(wrapped), nil
}

func TestDocLinksWrappedFunctions(t *testing.T) {
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	checked := 0
	for _, e := range entries {
		if !e.IsDir() || e.Name() == "x" || e.Name() == "internal" {
			continue
		}
		bad, n, err := unlinkedCNames(e.Name())
		if err != nil {
			t.Fatalf("%s: %v", e.Name(), err)
		}
		checked += n
		for _, b := range bad {
			t.Errorf("%s/%s", e.Name(), b)
		}
	}
	if checked == 0 {
		t.Fatal("checked 0 wrapped C functions across binding directories")
	}
}

func TestUnlinkedCNames(t *testing.T) {
	dir := t.TempDir()
	src := `package p

// Frob does it. See cuFrob, [Frob], and [Thing.cuFrob].
//
// Wraps cuFrob.
func Frob() {}

// HasFrob reports whether cuFrob resolved.
func HasFrob() bool { return true }

// cuFrob in an unexported doc is not godoc.
func frob() {}

// Thing is a thing.
type Thing struct {
	// N counts calls to cuFrob.
	N int
}
`
	if err := os.WriteFile(filepath.Join(dir, "p.gen.go"), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	bad, checked, err := unlinkedCNames(dir)
	if err != nil {
		t.Fatal(err)
	}
	if checked == 0 {
		t.Fatalf("unlinkedCNames checked = 0, want > 0")
	}
	want := []string{"p.gen.go:3: Frob names cuFrob", "p.gen.go:16: N names cuFrob"}
	if strings.Join(bad, "\n") != strings.Join(want, "\n") {
		t.Errorf("unlinkedCNames = %q, want %q", bad, want)
	}
}

package cudahostemu_test

import (
	"go/ast"
	"go/parser"
	"go/token"
	"regexp"
	"strings"
	"testing"
)

// TestDocTable keeps the package doc's table of modeled constructs honest:
// every row has a known status and names tests that exist in this package,
// or says untested.
func TestDocTable(t *testing.T) {
	fset := token.NewFileSet()
	pkgs, err := parser.ParseDir(fset, ".", nil, parser.ParseComments)
	if err != nil {
		t.Fatal(err)
	}
	tests := make(map[string]bool)
	var doc string
	for _, pkg := range pkgs {
		for name, f := range pkg.Files {
			if name == "doc.go" && f.Doc != nil {
				doc = f.Doc.Text()
			}
			for _, d := range f.Decls {
				if fn, ok := d.(*ast.FuncDecl); ok && fn.Recv == nil && strings.HasSuffix(name, "_test.go") {
					tests[fn.Name.Name] = true
				}
			}
		}
	}
	_, table, ok := strings.Cut(doc, "construct                                      status        tested by\n")
	if !ok {
		t.Fatal("doc.go has no table of modeled constructs")
	}
	table, _, _ = strings.Cut(table, "\n\n")

	statuses := map[string]bool{"modeled": true, "approximated": true, "not modeled": true, "rejected": true}
	columns := regexp.MustCompile(`\s{2,}`)
	rows, tested := 0, 0
	for _, line := range strings.Split(table, "\n") {
		line = strings.TrimPrefix(line, "\t")
		if line == "" {
			continue
		}
		rows++
		// The construct column is 46 characters wide and may fill it.
		if len(line) < 47 || line[46] != ' ' {
			t.Errorf("row %q: construct column is not 46 characters", line)
			continue
		}
		construct := strings.TrimSpace(line[:46])
		f := columns.Split(strings.TrimSpace(line[47:]), -1)
		if len(f) != 2 {
			t.Errorf("row %q: want status and tests after the construct, got %q", construct, f)
			continue
		}
		if !statuses[f[0]] {
			t.Errorf("row %q: unknown status %q", construct, f[0])
		}
		if f[1] == "untested" {
			continue
		}
		tested++
		for _, name := range strings.Split(f[1], ", ") {
			if !strings.HasPrefix(name, "Test") || !tests[name] {
				t.Errorf("row %q names %q, which is not a test in this package", construct, name)
			}
		}
	}
	if rows < 40 || tested < 25 {
		t.Errorf("parsed %d rows, %d of them tested; the table has more, so the parse is wrong", rows, tested)
	}
	t.Logf("%d rows: %d name tests, %d untested", rows, tested, rows-tested)
}

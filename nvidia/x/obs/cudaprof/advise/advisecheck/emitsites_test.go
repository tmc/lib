package advisecheck

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
)

// emitSite is one way an advise finding gets its rule id: a composite
// literal of advise.Item, or one literal argument a helper is called with.
type emitSite struct {
	pos  string // file:line
	rule string
}

// emitDirs are the packages that construct advise.Item values.
var emitDirs = []struct {
	dir   string
	local bool // whether Item is spelled Item rather than advise.Item
}{
	{"..", true},
	{"../../../../cmd/cudaprof", false},
}

// passThrough names the functions that build an Item whose rule is the rule
// of the findings it aggregates. They emit no rule of their own.
var passThrough = map[string]bool{"groupItem": true}

// collectEmitSites parses the non-test Go files of dir and returns every rule
// id an Item literal there can carry. Iteration findings take their rule
// from the iteration package, whose literals iterationRules supplies.
func collectEmitSites(fset *token.FileSet, files map[string]*ast.File, local bool, iterationRules []string) ([]emitSite, error) {
	var sites []emitSite
	var errs []string
	names := make([]string, 0, len(files))
	for name := range files {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		f := files[name]
		for _, decl := range f.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				lit, ok := n.(*ast.CompositeLit)
				if !ok || !isItemType(lit.Type, local) || len(lit.Elts) == 0 {
					// Item{} is the zero value an error return carries, not a finding.
					return true
				}
				pos := fset.Position(lit.Pos())
				at := fmt.Sprintf("%s:%d", filepath.Base(pos.Filename), pos.Line)
				v := ruleValue(lit)
				if v == nil {
					errs = append(errs, at+": advise.Item literal without a Rule")
					return true
				}
				if passThrough[fn.Name.Name] {
					return true
				}
				ids, err := resolveRule(v, fn, iterationRules)
				if err != nil {
					errs = append(errs, at+": "+err.Error())
					return true
				}
				for _, id := range ids {
					sites = append(sites, emitSite{at, id})
				}
				return true
			})
		}
	}
	if len(errs) > 0 {
		return sites, fmt.Errorf("%s", strings.Join(errs, "\n"))
	}
	return sites, nil
}

func isItemType(e ast.Expr, local bool) bool {
	switch t := e.(type) {
	case *ast.Ident:
		return local && t.Name == "Item"
	case *ast.SelectorExpr:
		x, ok := t.X.(*ast.Ident)
		return !local && ok && x.Name == "advise" && t.Sel.Name == "Item"
	}
	return false
}

func ruleValue(lit *ast.CompositeLit) ast.Expr {
	for _, e := range lit.Elts {
		kv, ok := e.(*ast.KeyValueExpr)
		if !ok {
			continue
		}
		if k, ok := kv.Key.(*ast.Ident); ok && k.Name == "Rule" {
			return kv.Value
		}
	}
	return nil
}

// resolveRule returns the rule ids v can take inside fn: a string literal;
// the iteration package's rules behind an "iteration-" prefix; a local
// variable assigned only string literals; or a parameter of a closure
// assigned to a variable, resolved through the literal arguments of every
// call to that variable.
func resolveRule(v ast.Expr, fn *ast.FuncDecl, iterationRules []string) ([]string, error) {
	switch e := v.(type) {
	case *ast.BasicLit:
		s, err := strconv.Unquote(e.Value)
		if err != nil || s == "" {
			return nil, fmt.Errorf("rule %s is not a non-empty string", e.Value)
		}
		return []string{s}, nil
	case *ast.BinaryExpr:
		if p, ok := e.X.(*ast.BasicLit); ok && p.Value == `"iteration-"` {
			var ids []string
			for _, r := range iterationRules {
				ids = append(ids, "iteration-"+r)
			}
			return ids, nil
		}
	case *ast.Ident:
		if ids := assignedLiterals(fn, e.Name); len(ids) > 0 {
			return ids, nil
		}
		if ids := closureArguments(fn, e.Name); len(ids) > 0 {
			return ids, nil
		}
	}
	return nil, fmt.Errorf("rule %s does not resolve to registered literals", exprString(v))
}

func exprString(e ast.Expr) string {
	switch e := e.(type) {
	case *ast.Ident:
		return e.Name
	case *ast.BasicLit:
		return e.Value
	}
	return fmt.Sprintf("%T", e)
}

// assignedLiterals returns the string literals assigned to name in fn, or
// nil if any assignment to it is not a string literal.
func assignedLiterals(fn *ast.FuncDecl, name string) []string {
	var ids []string
	bad := false
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		as, ok := n.(*ast.AssignStmt)
		if !ok || len(as.Lhs) != len(as.Rhs) {
			return true
		}
		for i, l := range as.Lhs {
			if id, ok := l.(*ast.Ident); ok && id.Name == name {
				lit, ok := as.Rhs[i].(*ast.BasicLit)
				if !ok || lit.Kind != token.STRING {
					bad = true
					continue
				}
				s, _ := strconv.Unquote(lit.Value)
				ids = append(ids, s)
			}
		}
		return true
	})
	if bad {
		return nil
	}
	return ids
}

// closureArguments finds a closure in fn that has a parameter called param,
// and returns the literal arguments every call to the closure passes there.
func closureArguments(fn *ast.FuncDecl, param string) []string {
	var ids []string
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		as, ok := n.(*ast.AssignStmt)
		if !ok || len(as.Lhs) != 1 || len(as.Rhs) != 1 {
			return true
		}
		fl, ok := as.Rhs[0].(*ast.FuncLit)
		name, ok2 := as.Lhs[0].(*ast.Ident)
		if !ok || !ok2 {
			return true
		}
		idx := -1
		i := 0
		for _, field := range fl.Type.Params.List {
			for _, n := range field.Names {
				if n.Name == param {
					idx = i
				}
				i++
			}
		}
		if idx < 0 {
			return true
		}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			if c, ok := call.Fun.(*ast.Ident); ok && c.Name == name.Name && idx < len(call.Args) {
				if lit, ok := call.Args[idx].(*ast.BasicLit); ok && lit.Kind == token.STRING {
					s, _ := strconv.Unquote(lit.Value)
					ids = append(ids, s)
				} else {
					ids = append(ids, "<non-literal>")
				}
			}
			return true
		})
		return false
	})
	return ids
}

func parseDir(t *testing.T, fset *token.FileSet, dir string) map[string]*ast.File {
	t.Helper()
	files := make(map[string]*ast.File)
	matches, err := filepath.Glob(filepath.Join(dir, "*.go"))
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range matches {
		if strings.HasSuffix(m, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, m, nil, parser.SkipObjectResolution)
		if err != nil {
			t.Fatal(err)
		}
		files[m] = f
	}
	if len(files) == 0 {
		t.Fatalf("no Go files in %s", dir)
	}
	return files
}

// iterationRules returns the Rule literals of the iteration package's
// findings, which AddIterations prefixes with "iteration-".
func iterationRules(t *testing.T) []string {
	t.Helper()
	fset := token.NewFileSet()
	var rules []string
	for _, f := range parseDir(t, fset, "../../iteration") {
		ast.Inspect(f, func(n ast.Node) bool {
			kv, ok := n.(*ast.KeyValueExpr)
			if !ok {
				return true
			}
			if k, ok := kv.Key.(*ast.Ident); ok && k.Name == "Rule" {
				if lit, ok := kv.Value.(*ast.BasicLit); ok && lit.Kind == token.STRING {
					s, _ := strconv.Unquote(lit.Value)
					rules = append(rules, s)
				}
			}
			return true
		})
	}
	sort.Strings(rules)
	return rules
}

func allEmitSites(t *testing.T) []emitSite {
	t.Helper()
	iter := iterationRules(t)
	if len(iter) == 0 {
		t.Fatal("iteration package has no Rule literals; the collector cannot see them")
	}
	var all []emitSite
	for _, d := range emitDirs {
		fset := token.NewFileSet()
		sites, err := collectEmitSites(fset, parseDir(t, fset, d.dir), d.local, iter)
		if err != nil {
			t.Fatalf("%s:\n%v", d.dir, err)
		}
		all = append(all, sites...)
	}
	return all
}

// TestEmitSitesMatchTable checks that every advise.Item literal carries a
// rule id, that every id is a row of the frozen table, that every row is
// emitted somewhere, and that each row's site count equals the sites found.
func TestEmitSitesMatchTable(t *testing.T) {
	rules, err := Rules()
	if err != nil {
		t.Fatal(err)
	}
	sites := allEmitSites(t)
	got := make(map[string]int)
	for _, s := range sites {
		got[s.rule]++
	}
	want := make(map[string]int)
	total := 0
	for _, r := range rules {
		want[r.ID] = r.Sites
		total += r.Sites
	}
	for id, n := range got {
		if _, ok := want[id]; !ok {
			t.Errorf("rule %q is emitted at %d site(s) but has no row in rules.tsv", id, n)
		}
	}
	for id, n := range want {
		if got[id] != n {
			t.Errorf("rule %q: rules.tsv says %d emit site(s), source has %d", id, n, got[id])
		}
	}
	if len(sites) != total {
		t.Errorf("emit sites = %d, table site total = %d", len(sites), total)
	}
	t.Logf("denominator: %d emit sites, %d rule ids, %d table rows", len(sites), len(got), len(rules))
}

// TestCollectEmitSitesMutants checks that the collector rejects the defects
// it exists to catch. Each mutant must fail; the control must pass.
func TestCollectEmitSitesMutants(t *testing.T) {
	tests := []struct {
		name    string
		src     string
		want    []string
		wantErr string
	}{
		{
			name: "control",
			src:  `func f() { _ = Item{Rule: "a"}; r := "b"; if x { r = "c" }; _ = Item{Rule: r} }`,
			want: []string{"a", "b", "c"},
		},
		{
			name: "closure",
			src:  `func f() { add := func(rule, s string) { _ = Item{Rule: rule} }; add("x", ""); add("y", "") }`,
			want: []string{"x", "y"},
		},
		{
			name: "iteration prefix",
			src:  `func f() { _ = Item{Rule: "iteration-" + g.Rule} }`,
			want: []string{"iteration-idle"},
		},
		{
			name:    "emit site with no id",
			src:     `func f() { _ = Item{Rule: "a"}; _ = Item{Finding: "no id"} }`,
			wantErr: "without a Rule",
		},
		{
			name:    "empty id",
			src:     `func f() { _ = Item{Rule: ""} }`,
			wantErr: "not a non-empty string",
		},
		{
			name:    "computed id",
			src:     `func f(s string) { _ = Item{Rule: s} }`,
			wantErr: "does not resolve",
		},
		{
			name:    "variable assigned a non-literal",
			src:     `func f(s string) { r := "a"; r = s; _ = Item{Rule: r} }`,
			wantErr: "does not resolve",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fset := token.NewFileSet()
			f, err := parser.ParseFile(fset, "m.go", "package advise\n"+tt.src, 0)
			if err != nil {
				t.Fatal(err)
			}
			sites, err := collectEmitSites(fset, map[string]*ast.File{"m.go": f}, true, []string{"idle"})
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("err = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, s := range sites {
				got = append(got, s.rule)
			}
			if strings.Join(got, ",") != strings.Join(tt.want, ",") {
				t.Errorf("rules = %v, want %v", got, tt.want)
			}
		})
	}
}

// TestEmitSitesMutantOnRealSource removes the Rule from one real emit site
// in a copy of the advise package and checks that the collector fails. A
// collector that passed this would pass an id-less site in the tree too.
func TestEmitSitesMutantOnRealSource(t *testing.T) {
	src, err := os.ReadFile("../status.go")
	if err != nil {
		t.Fatal(err)
	}
	const id = `Rule:                     "capture-lossy",`
	if !strings.Contains(string(src), id) {
		t.Fatalf("status.go no longer holds %q; update the mutant", id)
	}
	mutant := strings.Replace(string(src), id, "", 1)
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "status.go", mutant, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := collectEmitSites(fset, map[string]*ast.File{"status.go": f}, true, nil); err == nil {
		t.Fatal("collector accepted status.go with the capture-lossy Rule removed")
	}
}

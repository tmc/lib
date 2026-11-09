//go:build !tpu

package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
)

// A stepSource is the package's non-test Go source, parsed without regard
// to build constraints, indexed for a syntactic call graph.
type stepSource struct {
	fset    *token.FileSet
	files   map[string]*ast.File
	funcs   map[string]*ast.FuncDecl   // "Name" or "Recv.Name"
	methods map[string][]*ast.FuncDecl // method name -> every receiver's
	vars    map[string]token.Pos       // package-level variables
	imports map[*ast.File]map[string]string
}

func parseStepSource(t testing.TB, dir string, src map[string]string) *stepSource {
	t.Helper()
	p := &stepSource{
		fset:    token.NewFileSet(),
		files:   map[string]*ast.File{},
		funcs:   map[string]*ast.FuncDecl{},
		methods: map[string][]*ast.FuncDecl{},
		vars:    map[string]token.Pos{},
		imports: map[*ast.File]map[string]string{},
	}
	if src == nil {
		names, err := filepath.Glob(filepath.Join(dir, "*.go"))
		if err != nil {
			t.Fatal(err)
		}
		src = map[string]string{}
		for _, name := range names {
			if strings.HasSuffix(name, "_test.go") {
				continue
			}
			b, err := os.ReadFile(name)
			if err != nil {
				t.Fatal(err)
			}
			src[filepath.Base(name)] = string(b)
		}
	}
	for name, text := range src {
		f, err := parser.ParseFile(p.fset, name, text, parser.SkipObjectResolution)
		if err != nil {
			t.Fatal(err)
		}
		p.files[name] = f
		imps := map[string]string{}
		for _, is := range f.Imports {
			path, _ := strconv.Unquote(is.Path.Value)
			local := path[strings.LastIndex(path, "/")+1:]
			if is.Name != nil {
				local = is.Name.Name
			}
			imps[local] = path
		}
		p.imports[f] = imps
		for _, decl := range f.Decls {
			switch d := decl.(type) {
			case *ast.FuncDecl:
				key := d.Name.Name
				if d.Recv != nil {
					key = recvType(d) + "." + key
					p.methods[d.Name.Name] = append(p.methods[d.Name.Name], d)
				}
				p.funcs[key] = d
			case *ast.GenDecl:
				if d.Tok != token.VAR {
					continue
				}
				for _, spec := range d.Specs {
					for _, n := range spec.(*ast.ValueSpec).Names {
						p.vars[n.Name] = n.Pos()
					}
				}
			}
		}
	}
	return p
}

func recvType(d *ast.FuncDecl) string {
	t := d.Recv.List[0].Type
	if s, ok := t.(*ast.StarExpr); ok {
		t = s.X
	}
	if ix, ok := t.(*ast.IndexExpr); ok {
		t = ix.X
	}
	return t.(*ast.Ident).Name
}

func (p *stepSource) fileOf(d *ast.FuncDecl) *ast.File {
	for _, f := range p.files {
		if f.Pos() <= d.Pos() && d.End() <= f.End() {
			return f
		}
	}
	return nil
}

// A stepRead is one value a function on the step path reads from outside
// its arguments: a package variable, another package's identifier, or a
// field of the step.
type stepRead struct {
	kind string // "pkgvar", "extern", "field"
	name string
	pos  string
	via  string // the function that reads it
}

// reach returns the functions reachable from entry and what they read.
// The graph is syntactic and over-approximate: a call x.m() reaches every
// method named m in the package, and naming a package function reaches it
// whether or not it is called. A function value built outside the reached
// functions and called through a field is not followed.
func (p *stepSource) reach(entry string) (reached []string, reads []stepRead) {
	reached, reads, _ = p.reachFrom(entry)
	return reached, reads
}

// reachFrom is reach, also returning for each reached function the one
// whose body first reached it. The body of an if statement one of whose
// conjuncts is recv.f != nil, for a method's receiver recv and f one of
// deadFields, is taken as dead and not walked.
func (p *stepSource) reachFrom(entry string, deadFields ...string) (reached []string, reads []stepRead, parent map[string]string) {
	seen := map[*ast.FuncDecl]string{}
	parent = map[string]string{}
	var queue []*ast.FuncDecl
	cur := ""
	push := func(key string, d *ast.FuncDecl) {
		if _, ok := seen[d]; !ok {
			seen[d] = key
			parent[key] = cur
			queue = append(queue, d)
		}
	}
	d := p.funcs[entry]
	if d == nil {
		return nil, nil, nil
	}
	push(entry, d)
	for len(queue) > 0 {
		d := queue[0]
		queue = queue[1:]
		cur = seen[d]
		if d.Body == nil {
			continue
		}
		f := p.fileOf(d)
		imps := p.imports[f]
		locals := localNames(d)
		var recv, recvT string
		if d.Recv != nil && len(d.Recv.List[0].Names) > 0 {
			recv, recvT = d.Recv.List[0].Names[0].Name, recvType(d)
		}
		pos := func(n ast.Node) string {
			ps := p.fset.Position(n.Pos())
			return fmt.Sprintf("%s:%d", ps.Filename, ps.Line)
		}
		fieldOnly := map[*ast.SelectorExpr]bool{}
		var visit func(n ast.Node) bool
		visit = func(n ast.Node) bool {
			switch n := n.(type) {
			case *ast.IfStmt:
				if recv != "" && slices.ContainsFunc(deadFields, func(f string) bool { return guardsNonNil(n.Cond, recv, f) }) {
					for _, c := range []ast.Node{n.Init, n.Cond, n.Else} {
						if c != nil && !reflect.ValueOf(c).IsNil() {
							ast.Inspect(c, visit)
						}
					}
					return false
				}
			case *ast.SelectorExpr:
				// x.f.g selects a field of x.f, and a method value has
				// no fields, so x.f is not a method.
				if in, ok := n.X.(*ast.SelectorExpr); ok {
					fieldOnly[in] = true
				}
				if x, ok := n.X.(*ast.Ident); ok {
					if path, ok := imps[x.Name]; ok && !locals[x.Name] {
						reads = append(reads, stepRead{"extern", path + "." + n.Sel.Name, pos(n), cur})
						return false
					}
					if x.Name == recv && recv != "" {
						if m := p.funcs[recvT+"."+n.Sel.Name]; m != nil {
							push(recvT+"."+n.Sel.Name, m)
						} else {
							reads = append(reads, stepRead{"field", recvT + "." + n.Sel.Name, pos(n), cur})
						}
						return false
					}
				}
				if fieldOnly[n] {
					return true
				}
				for _, m := range p.methods[n.Sel.Name] {
					push(recvType(m)+"."+n.Sel.Name, m)
				}
			case *ast.Ident:
				if locals[n.Name] || n.Name == "_" {
					return true
				}
				if fd := p.funcs[n.Name]; fd != nil {
					push(n.Name, fd)
				}
				if _, ok := p.vars[n.Name]; ok {
					reads = append(reads, stepRead{"pkgvar", n.Name, pos(n), cur})
				}
			}
			return true
		}
		ast.Inspect(d.Body, visit)
	}
	for _, k := range seen {
		reached = append(reached, k)
	}
	sort.Strings(reached)
	return reached, reads, parent
}

// guardsNonNil reports whether cond is, or has as a top-level conjunct,
// recv.field != nil.
func guardsNonNil(cond ast.Expr, recv, field string) bool {
	switch e := cond.(type) {
	case *ast.ParenExpr:
		return guardsNonNil(e.X, recv, field)
	case *ast.BinaryExpr:
		if e.Op == token.LAND {
			return guardsNonNil(e.X, recv, field) || guardsNonNil(e.Y, recv, field)
		}
		if e.Op != token.NEQ {
			return false
		}
		sel, ok := e.X.(*ast.SelectorExpr)
		if !ok || sel.Sel.Name != field {
			return false
		}
		x, ok := sel.X.(*ast.Ident)
		nilY, ok2 := e.Y.(*ast.Ident)
		return ok && ok2 && x.Name == recv && nilY.Name == "nil"
	}
	return false
}

// refusesNonNil reports whether fn begins its work by returning when
// recv.field != nil: one of its top-level statements is an if whose
// condition is exactly that and whose body ends in a return.
func refusesNonNil(fn *ast.FuncDecl, field string) bool {
	recv := fn.Recv.List[0].Names[0].Name
	for _, st := range fn.Body.List {
		is, ok := st.(*ast.IfStmt)
		if !ok || is.Init != nil || is.Else != nil || len(is.Body.List) == 0 {
			continue
		}
		if b, ok := is.Cond.(*ast.BinaryExpr); !ok || b.Op != token.NEQ || !guardsNonNil(b, recv, field) {
			continue
		}
		if _, ok := is.Body.List[len(is.Body.List)-1].(*ast.ReturnStmt); ok {
			return true
		}
	}
	return false
}

// chain returns the call chain from the entry to fn.
func chain(parent map[string]string, fn string) string {
	var c []string
	for fn != "" {
		c = append(c, fn)
		fn = parent[fn]
	}
	slices.Reverse(c)
	return strings.Join(c, " > ")
}

// localNames returns the names a function declares: its receiver,
// parameters, results and every name it defines in its body. A package
// variable shadowed anywhere in the function is treated as shadowed
// throughout it, which can hide a read; TestStepSourceControls covers the
// unshadowed case.
func localNames(d *ast.FuncDecl) map[string]bool {
	names := map[string]bool{}
	addFields := func(fl *ast.FieldList) {
		if fl == nil {
			return
		}
		for _, f := range fl.List {
			for _, n := range f.Names {
				names[n.Name] = true
			}
		}
	}
	addFields(d.Recv)
	addFields(d.Type.Params)
	addFields(d.Type.Results)
	ast.Inspect(d.Body, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.AssignStmt:
			if n.Tok == token.DEFINE {
				for _, l := range n.Lhs {
					if id, ok := l.(*ast.Ident); ok {
						names[id.Name] = true
					}
				}
			}
		case *ast.ValueSpec:
			for _, id := range n.Names {
				names[id.Name] = true
			}
		case *ast.FuncLit:
			addFields(n.Type.Params)
			addFields(n.Type.Results)
		case *ast.RangeStmt:
			for _, e := range []ast.Expr{n.Key, n.Value} {
				if id, ok := e.(*ast.Ident); ok && n.Tok == token.DEFINE {
					names[id.Name] = true
				}
			}
		}
		return true
	})
	return names
}

// assigned reports where name is assigned or has its address taken in
// the package's non-test source, other than in its declaration.
func (p *stepSource) assigned(name string) []string {
	var at []string
	for _, f := range p.files {
		ast.Inspect(f, func(n ast.Node) bool {
			var targets []ast.Expr
			switch n := n.(type) {
			case *ast.AssignStmt:
				targets = n.Lhs
			case *ast.IncDecStmt:
				targets = []ast.Expr{n.X}
			case *ast.UnaryExpr:
				if n.Op == token.AND {
					targets = []ast.Expr{n.X}
				}
			}
			for _, e := range targets {
				if id, ok := e.(*ast.Ident); ok && id.Name == name {
					at = append(at, p.fset.Position(id.Pos()).String())
				}
			}
			return true
		})
	}
	return at
}

// stepDeadFields are the serveStep fields runDescriptor refuses to run
// with: the branches they guard do not run on a descriptor-driven step.
var stepDeadFields = []string{"iket", "reqTrace"}

// stepSideChannels are the reads the descriptor-driven step must not
// make: settings from the environment or a settings registry, and the
// profiler's process-wide correlation state.
func stepSideChannel(r stepRead) bool {
	switch {
	case r.kind == "extern" && slices.Contains([]string{"os.Getenv", "os.LookupEnv", "os.Environ"}, r.name):
		return true
	case r.kind == "extern" && strings.HasSuffix(r.name, "/cudaprof.CorrelationDisposition"):
		return true
	case r.kind == "extern" && strings.Contains(r.name, "/servesettings."):
		return true
	}
	return false
}

// TestDescriptorStepBoundary is the executor-boundary gate: nothing the
// descriptor-driven step can reach reads a setting from the environment,
// a settings registry or the profiler, and every package variable it reads
// is assigned only by tests. runDescriptor refuses an executor built with
// in-kernel or request tracing, so branches taken only when s.iket or
// s.reqTrace is not nil are dead; the test checks those refusals are there
// before relying on them.
func TestDescriptorStepBoundary(t *testing.T) {
	src := parseStepSource(t, ".", nil)
	for _, f := range stepDeadFields {
		if !refusesNonNil(src.funcs["serveStep.runDescriptor"], f) {
			t.Fatalf("runDescriptor does not refuse an executor with s.%s set, so its branches are live", f)
		}
	}
	reached, reads, parent := src.reachFrom("serveStep.runDescriptor", stepDeadFields...)
	// The walk must reach the step's work, or the gate checked nothing.
	for _, want := range []string{"serveStep.runWith", "serveStep.layout", "serveStep.ops", "serveStep.launch", "serveStep.gemmAt", "serveStep.graphFor", "serveStepControl.checkShape"} {
		if !slices.Contains(reached, want) {
			t.Fatalf("walk from runDescriptor did not reach %s; reached %d functions", want, len(reached))
		}
	}
	var pkgvars []string
	for _, r := range reads {
		if stepSideChannel(r) {
			t.Errorf("descriptor step reads %s at %s via %s", r.name, r.pos, chain(parent, r.via))
		}
		if r.kind == "pkgvar" && !slices.Contains(pkgvars, r.name) {
			pkgvars = append(pkgvars, r.name)
		}
	}
	for _, v := range pkgvars {
		if at := src.assigned(v); len(at) > 0 {
			t.Errorf("descriptor step reads package variable %s, which non-test code assigns at %v", v, at)
		}
	}
	t.Logf("denominator: %d functions reached, %d reads checked, %d package variables read (each assigned only by tests or never)", len(reached), len(reads), len(pkgvars))
}

// TestLiveStepSideChannels shows the walker sees the side channels the
// descriptor step avoids: serveLiveCorrelating, which run reaches through
// the s.correlating newServeStep installs, reads the profiler state.
func TestLiveStepSideChannels(t *testing.T) {
	src := parseStepSource(t, ".", nil)
	has := func(entry, dead, name string) bool {
		var fields []string
		if dead != "" {
			fields = []string{dead}
		}
		_, reads, _ := src.reachFrom(entry, fields...)
		for _, r := range reads {
			if stepSideChannel(r) && strings.HasSuffix(r.name, name) {
				return true
			}
		}
		return false
	}
	if has("serveStep.run", "", "CorrelationDisposition") {
		t.Error("the live run reads the profiler state directly; runWith no longer goes through s.correlating")
	}
	if !has("serveLiveCorrelating", "", "CorrelationDisposition") {
		t.Error("walk from serveLiveCorrelating does not see the profiler read")
	}
	// The step reads no setting from the environment since the settings
	// registry; the rule still prunes the trace paths, which the walk
	// reaches without it.
	full, _, _ := src.reachFrom("serveStep.runDescriptor")
	pruned, _, _ := src.reachFrom("serveStep.runDescriptor", stepDeadFields...)
	if len(full) <= len(pruned) {
		t.Errorf("the dead-branch rule prunes nothing: %d functions with it, %d without", len(pruned), len(full))
	}
	t.Logf("descriptor walk: %d functions, %d without the dead-branch rule", len(pruned), len(full))
}

// TestStepSourceControls is the planted-defect control for the walker:
// each planted side channel, reached directly, through a helper, through a
// method of another type and through a closure, must be reported.
func TestStepSourceControls(t *testing.T) {
	const header = "package main\nimport (\n\"os\"\n\"github.com/tmc/lib/nvidia/x/cudaprof\"\n)\ntype serveStep struct{ n int; iket *int }\ntype other struct{}\nvar knob = 1\nfunc init() { knob = 2 }\n"
	tests := []struct {
		name, body string
		want       string
	}{
		{"direct", "func (s *serveStep) runDescriptor() { _ = os.Getenv(\"X\") }", "os.Getenv"},
		{"helper", "func (s *serveStep) runDescriptor() { s.helper() }\nfunc (s *serveStep) helper() { _, _ = os.LookupEnv(\"X\") }", "os.LookupEnv"},
		{"function", "func (s *serveStep) runDescriptor() { f() }\nfunc f() { _ = cudaprof.CorrelationDisposition() }", "cudaprof.CorrelationDisposition"},
		{"other type", "func (s *serveStep) runDescriptor() { var o other; o.m() }\nfunc (other) m() { _ = os.Environ() }", "os.Environ"},
		{"method value", "func (s *serveStep) runDescriptor() { var o other; g := o.m; g() }\nfunc (other) m() { _ = os.Environ() }", "os.Environ"},
		{"method value of a field", "func (s *serveStep) runDescriptor() { var o struct{ x other }; g := o.x.m; g() }\nfunc (other) m() { _ = os.Environ() }", "os.Environ"},
		{"closure", "func (s *serveStep) runDescriptor() { g := func() { _ = os.Getenv(\"Y\") }; g() }", "os.Getenv"},
		{"package var", "func (s *serveStep) runDescriptor() { s.n = knob }", "knob"},
		// The dead-branch rule prunes only s.iket != nil conjuncts.
		{"iket nil branch", "func (s *serveStep) runDescriptor() { if s.iket == nil { _ = os.Getenv(\"X\") } }", "os.Getenv"},
		{"iket disjunction", "func (s *serveStep) runDescriptor() { if s.iket != nil || s.n > 0 { _ = os.Getenv(\"X\") } }", "os.Getenv"},
		{"iket else", "func (s *serveStep) runDescriptor() { if s.iket != nil { s.n++ } else { _ = os.Getenv(\"X\") } }", "os.Getenv"},
		{"other receiver", "func (s *serveStep) runDescriptor() { var o serveStep; if o.iket != nil { _ = os.Getenv(\"X\") } }", "os.Getenv"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			src := parseStepSource(t, "", map[string]string{"x.go": header + tt.body})
			_, reads, _ := src.reachFrom("serveStep.runDescriptor", stepDeadFields...)
			for _, r := range reads {
				if strings.HasSuffix(r.name, tt.want) && (stepSideChannel(r) || r.kind == "pkgvar" && len(src.assigned(r.name)) > 0) {
					return
				}
			}
			t.Errorf("planted %s not reported; reads %+v", tt.want, reads)
		})
	}
}

// TestStepPathInventory writes the side-channel inventory of the live and
// descriptor step paths to the file STEPDESC_INVENTORY names, if set,
// reading the source in STEPDESC_SRC (default the package directory).
func TestStepPathInventory(t *testing.T) {
	out := os.Getenv("STEPDESC_INVENTORY")
	if out == "" {
		t.Skip("STEPDESC_INVENTORY not set")
	}
	dir := os.Getenv("STEPDESC_SRC")
	if dir == "" {
		dir = "."
	}
	src := parseStepSource(t, dir, nil)
	var b strings.Builder
	for _, entry := range []string{"serveStep.run", "serveStep.runDescriptor"} {
		var dead []string
		if entry == "serveStep.runDescriptor" {
			dead = stepDeadFields
		}
		reached, reads, parent := src.reachFrom(entry, dead...)
		if reached == nil {
			continue
		}
		fmt.Fprintf(&b, "## %s: %d functions reached\n\n", entry, len(reached))
		seen := map[string]bool{}
		for _, r := range reads {
			k := r.kind + " " + r.name + " " + r.pos
			if seen[k] {
				continue
			}
			seen[k] = true
			mark := ""
			if stepSideChannel(r) {
				mark = " SIDE-CHANNEL"
			}
			if r.kind == "pkgvar" {
				if at := src.assigned(r.name); len(at) > 0 {
					mark = fmt.Sprintf(" SIDE-CHANNEL (assigned at %v)", at)
				} else {
					mark = " (assigned only by tests or never)"
				}
			}
			fmt.Fprintf(&b, "- %s %s at %s%s (via %s)\n", r.kind, r.name, r.pos, mark, chain(parent, r.via))
		}
		fmt.Fprintf(&b, "\nreached: %s\n\n", strings.Join(reached, " "))
	}
	if err := os.WriteFile(out, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

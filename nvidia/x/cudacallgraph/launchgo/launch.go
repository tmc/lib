// Package launchgo resolves typed Go CUDA launch sites to their available
// kernel identities. A symbol alone never identifies an artifact.
package launchgo

import (
	"crypto/sha256"
	"fmt"
	"go/ast"
	"go/constant"
	"go/token"
	"go/types"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
)

const nvidia = "github.com/tmc/lib/nvidia/"

// Form identifies the CUDA launch API at a site.
type Form string

const (
	DriverKernel   Form = "driver.Function.LaunchKernel"
	DriverKernelEx Form = "driver.Function.LaunchKernelEx"
	KernelEx       Form = "cuda.Kernel.LaunchEx"
	KernelRaw      Form = "cuda.Kernel.LaunchRaw"
	Kernel         Form = "cuda.Kernel.Launch"
	Launcher       Form = "cuda.Launcher.Launch"
	GraphLauncher  Form = "graph.Graph.AddLauncher"
	GraphLaunch    Form = "graph.Graph.AddLaunch"
)

// Target identifies a symbol and the evidence that associates it with a
// particular artifact. A nonempty Symbol alone is only a lookup hint.
type Target struct {
	Symbol string
	Kind   string
	Path   string
	Source string
	Digest string
}

// Site describes a launch and its directly visible argument packing.
type Site struct {
	Call   *ast.CallExpr
	Pos    token.Pos
	Form   Form
	Target Target
	Reason string
}

// Scan returns typed launch calls in source order. Files and info must be
// from the same type-check. An unknown or mutable binding stays unresolved.
func Scan(fset *token.FileSet, files []*ast.File, info *types.Info) []Site {
	return NewResolver(fset, files, info).Scan(files)
}

// NewResolver indexes declarations for resolving launches in one package.
func NewResolver(fset *token.FileSet, files []*ast.File, info *types.Info) *Resolver {
	r := &Resolver{fset: fset, info: info, bindings: make(map[*types.Var]binding), fields: make(map[*types.Var]Target)}
	for _, f := range files {
		if ast.IsGenerated(f) {
			continue
		}
		r.index(f)
	}
	return r
}

// Scan returns launch sites in the given files.
func (r *Resolver) Scan(files []*ast.File) []Site {
	var sites []Site
	for _, f := range files {
		if ast.IsGenerated(f) {
			continue
		}
		ast.Inspect(f, func(n ast.Node) bool {
			c, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			form := r.form(c)
			if form != "" {
				sites = append(sites, r.site(c, form))
			}
			return true
		})
	}
	slices.SortStableFunc(sites, func(a, b Site) int { return int(a.Pos - b.Pos) })
	return sites
}

type binding struct {
	value  ast.Expr
	writes int
}

// Resolver indexes type-checked declarations from a Go package.
type Resolver struct {
	fset     *token.FileSet
	info     *types.Info
	bindings map[*types.Var]binding
	fields   map[*types.Var]Target
}

func (r *Resolver) index(file *ast.File) {
	ast.Inspect(file, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.AssignStmt:
			for i, lhs := range x.Lhs {
				var value ast.Expr
				switch {
				case x.Tok != token.DEFINE:
				case len(x.Rhs) == len(x.Lhs):
					value = x.Rhs[i]
				case i == 0 && len(x.Rhs) == 1:
					value = x.Rhs[0]
				}
				if x.Tok != token.DEFINE || r.newVar(lhs) {
					r.write(lhs, value)
				} else {
					r.write(lhs, nil)
				}
			}
		case *ast.ValueSpec:
			for i, name := range x.Names {
				if i < len(x.Values) {
					r.write(name, x.Values[i])
				}
			}
		case *ast.UnaryExpr:
			if x.Op == token.AND {
				r.write(x.X, nil)
			}
		case *ast.GenDecl:
			if x.Tok == token.TYPE {
				for _, spec := range x.Specs {
					if ts, ok := spec.(*ast.TypeSpec); ok {
						r.indexFields(x.Doc, ts)
					}
				}
			}
		}
		return true
	})
}

func (r *Resolver) newVar(e ast.Expr) bool {
	id, ok := e.(*ast.Ident)
	return ok && r.info.Defs[id] != nil
}

func (r *Resolver) write(e ast.Expr, value ast.Expr) {
	id, ok := ast.Unparen(e).(*ast.Ident)
	if !ok {
		return
	}
	v, ok := r.info.ObjectOf(id).(*types.Var)
	if !ok {
		return
	}
	b := r.bindings[v]
	b.writes++
	b.value = value
	r.bindings[v] = b
}

func (r *Resolver) indexFields(doc *ast.CommentGroup, ts *ast.TypeSpec) {
	st, ok := ts.Type.(*ast.StructType)
	if !ok {
		return
	}
	path := ""
	for _, group := range []*ast.CommentGroup{doc, ts.Doc} {
		if group == nil {
			continue
		}
		for _, comment := range group.List {
			if rest, ok := strings.CutPrefix(comment.Text, "//cuda:cubin "); ok {
				words := strings.Fields(rest)
				if len(words) == 0 {
					continue
				}
				name := words[0]
				if name == "" {
					continue
				}
				filename := r.fset.Position(ts.Pos()).Filename
				if filename == "" {
					continue
				}
				if !filepath.IsAbs(name) {
					name = filepath.Join(filepath.Dir(filename), name)
				}
				path, _ = filepath.Abs(name)
			}
		}
	}
	if path == "" {
		return
	}
	for _, f := range st.Fields.List {
		if f.Tag == nil {
			continue
		}
		raw := r.stringValue(f.Tag)
		if raw == "" {
			tv := constant.MakeFromLiteral(f.Tag.Value, token.STRING, 0)
			if tv.Kind() == constant.String {
				raw = constant.StringVal(tv)
			}
		}
		symbol := reflect.StructTag(raw).Get("cuda")
		if symbol == "" || symbol == "-" {
			continue
		}
		for _, id := range f.Names {
			v, ok := r.info.Defs[id].(*types.Var)
			if ok && (namedType(v.Type(), "driver", "Function") || namedType(v.Type(), "x/cuda", "Kernel")) {
				r.fields[v] = Target{Symbol: symbol, Kind: "cubin", Path: path}
			}
		}
	}
}

func namedType(t types.Type, pkg, name string) bool {
	if t == nil {
		return false
	}
	t = types.Unalias(t)
	if p, ok := t.(*types.Pointer); ok {
		t = types.Unalias(p.Elem())
	}
	n, ok := t.(*types.Named)
	return ok && n.Obj().Name() == name && n.Obj().Pkg() != nil && n.Obj().Pkg().Path() == nvidia+pkg
}

func (r *Resolver) callee(c *ast.CallExpr) *types.Func {
	e := ast.Unparen(c.Fun)
	switch x := e.(type) {
	case *ast.IndexExpr:
		e = ast.Unparen(x.X)
	case *ast.IndexListExpr:
		e = ast.Unparen(x.X)
	}
	switch x := e.(type) {
	case *ast.Ident:
		f, _ := r.info.ObjectOf(x).(*types.Func)
		return f
	case *ast.SelectorExpr:
		f, _ := r.info.ObjectOf(x.Sel).(*types.Func)
		return f
	}
	return nil
}

func method(f *types.Func, pkg, recv, name string) bool {
	if f == nil || f.Name() != name {
		return false
	}
	sig, _ := f.Type().(*types.Signature)
	return sig != nil && sig.Recv() != nil && namedType(sig.Recv().Type(), pkg, recv)
}

func function(f *types.Func, pkg, name string) bool {
	if f == nil || f.Name() != name || f.Pkg() == nil || f.Pkg().Path() != nvidia+pkg {
		return false
	}
	sig, _ := f.Type().(*types.Signature)
	return sig != nil && sig.Recv() == nil
}

func receiver(c *ast.CallExpr) ast.Expr {
	switch x := ast.Unparen(c.Fun).(type) {
	case *ast.SelectorExpr:
		return x.X
	}
	return nil
}

func (r *Resolver) form(c *ast.CallExpr) Form {
	f := r.callee(c)
	if sel, ok := ast.Unparen(c.Fun).(*ast.SelectorExpr); ok {
		if s := r.info.Selections[sel]; s != nil && s.Kind() == types.MethodExpr {
			return ""
		}
	}
	switch {
	case method(f, "driver", "Function", "LaunchKernel"):
		return DriverKernel
	case method(f, "driver", "Function", "LaunchKernelEx"), method(f, "driver", "Function", "LaunchEx"):
		return DriverKernelEx
	case method(f, "x/cuda", "Kernel", "LaunchEx"):
		return KernelEx
	case method(f, "x/cuda", "Kernel", "LaunchRaw"):
		return KernelRaw
	case method(f, "x/cuda", "Kernel", "Launch"):
		return Kernel
	case method(f, "x/cuda", "Launcher", "Launch"):
		return Launcher
	case method(f, "x/cuda/graph", "Graph", "AddLauncher"):
		return GraphLauncher
	case method(f, "x/cuda/graph", "Graph", "AddLaunch"):
		return GraphLaunch
	}
	return ""
}

func (r *Resolver) site(c *ast.CallExpr, form Form) Site {
	s := Site{Call: c, Pos: c.Pos(), Form: form}
	e := receiver(c)
	if (form == GraphLauncher || form == GraphLaunch) && len(c.Args) > 0 {
		e = c.Args[0]
	}
	s.Target, s.Reason = r.target(e, c.Pos(), 0)
	return s
}

func (r *Resolver) value(e ast.Expr, before token.Pos) ast.Expr {
	if e == nil {
		return nil
	}
	e = ast.Unparen(e)
	if x, ok := e.(*ast.Ident); ok {
		v, _ := r.info.ObjectOf(x).(*types.Var)
		if v == nil || v.Parent() == nil || v.Pkg() == nil || v.Parent() == v.Pkg().Scope() {
			return e
		}
		b := r.bindings[v]
		if b.writes == 1 && b.value != nil && b.value.Pos() < before {
			return b.value
		}
	}
	return e
}

// Resolve resolves the kernel or launcher expression used at before.
func (r *Resolver) Resolve(e ast.Expr, before token.Pos) (Target, string) {
	return r.target(e, before, 0)
}

func (r *Resolver) target(e ast.Expr, before token.Pos, depth int) (Target, string) {
	if depth > 64 || e == nil {
		return Target{}, "kernel expression unavailable"
	}
	v := r.value(e, before)
	if v != e {
		return r.target(v, before, depth+1)
	}
	switch x := v.(type) {
	case *ast.SelectorExpr:
		if sel := r.info.Selections[x]; sel != nil {
			if field, ok := sel.Obj().(*types.Var); ok {
				if t, ok := r.fields[field]; ok {
					return t, ""
				}
			}
		}
	case *ast.CallExpr:
		f := r.callee(x)
		if (function(f, "x/cuda", "RawKernel") || function(f, "x/cuda", "OwnedKernel")) && len(x.Args) > 0 {
			return r.target(x.Args[0], before, depth+1)
		}
		if f != nil {
			sig, _ := f.Type().(*types.Signature)
			if sig != nil && sig.Recv() != nil && (namedType(sig.Recv().Type(), "x/cuda", "Launcher") || namedType(sig.Recv().Type(), "x/cuda", "Kernel")) && f.Name() != "Function" {
				return r.target(receiver(x), before, depth+1)
			}
		}
		if len(x.Args) == 1 && (method(f, "driver", "Module", "Function") || method(f, "x/cuda", "Module", "Function")) {
			symbol := r.stringValue(x.Args[0])
			if symbol == "" {
				return Target{}, "kernel symbol is not a constant"
			}
			t := r.module(receiver(x), before, 0)
			t.Symbol = symbol
			if t.Kind == "" {
				return t, "module artifact is unknown"
			}
			return t, ""
		}
	}
	return Target{}, "kernel identity is unknown"
}

func (r *Resolver) module(e ast.Expr, before token.Pos, depth int) Target {
	if depth > 64 || e == nil {
		return Target{}
	}
	v := r.value(e, before)
	if v != e {
		return r.module(v, before, depth+1)
	}
	c, ok := v.(*ast.CallExpr)
	if !ok {
		return Target{}
	}
	f := r.callee(c)
	if function(f, "driver", "ModuleLoad") && len(c.Args) == 1 {
		path := r.stringValue(c.Args[0])
		if filepath.IsAbs(path) && strings.HasSuffix(strings.ToLower(path), ".cubin") {
			return Target{Kind: "cubin", Path: filepath.Clean(path)}
		}
	}
	for _, name := range []string{"Load", "LoadModule", "LoadOutput", "LoadOutputModule", "LoadOwnedOutput"} {
		if method(f, "x/compile/nvrtc", "CompiledModule", name) {
			return r.compile(receiver(c), before, 0)
		}
	}
	return Target{}
}

func (r *Resolver) compile(e ast.Expr, before token.Pos, depth int) Target {
	if depth > 64 || e == nil {
		return Target{}
	}
	v := r.value(e, before)
	if v != e {
		return r.compile(v, before, depth+1)
	}
	c, ok := v.(*ast.CallExpr)
	if !ok {
		return Target{}
	}
	f := r.callee(c)
	idx := -1
	switch {
	case function(f, "x/compile/nvrtc", "Compile"):
		idx = 0
	case function(f, "x/compile/nvrtc", "CompileContext"):
		idx = 1
	}
	if idx < 0 || len(c.Args) <= idx {
		return Target{}
	}
	src := r.stringValue(c.Args[idx])
	if src == "" {
		return Target{}
	}
	return Target{Kind: "cuda", Source: src, Digest: fmt.Sprintf("%x", sha256.Sum256([]byte(src)))}
}

func (r *Resolver) stringValue(e ast.Expr) string {
	if tv := r.info.Types[e]; tv.Value != nil && tv.Value.Kind() == constant.String {
		return constant.StringVal(tv.Value)
	}
	return ""
}

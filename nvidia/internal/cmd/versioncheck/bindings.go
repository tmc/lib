package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/printer"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

func availabilityPresent(root string) (bool, error) {
	b, e := os.ReadFile(filepath.Join(root, "upstream.json"))
	if e != nil {
		return false, e
	}
	var m struct {
		Packages map[string]any `json:"packages"`
	}
	if e = json.Unmarshal(b, &m); e != nil {
		return false, e
	}
	present := 0
	for p := range m.Packages {
		if _, e = os.Stat(filepath.Join(root, p, "api.gen.txt")); e == nil {
			present++
		} else if !os.IsNotExist(e) {
			return false, e
		}
	}
	if len(m.Packages) == 0 {
		return false, fmt.Errorf("empty package inventory")
	}
	if present != 0 && present != len(m.Packages) {
		return false, fmt.Errorf("partial baseline availability coverage")
	}
	return present == len(m.Packages), nil
}
func frozen(root string) (map[string]string, error) {
	files, e := filepath.Glob(filepath.Join(root, "*", "frozennames.txt"))
	if e != nil {
		return nil, e
	}
	out := map[string]string{}
	for _, file := range files {
		b, e := os.ReadFile(file)
		if e != nil {
			return nil, e
		}
		pkg := filepath.Base(filepath.Dir(file))
		scan := bufio.NewScanner(strings.NewReader(string(b)))
		for scan.Scan() {
			line := strings.TrimSpace(scan.Text())
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			parts := strings.Fields(line)
			if len(parts) != 2 {
				return nil, fmt.Errorf("invalid frozen mapping %s", file)
			}
			key := pkg + "." + parts[0]
			if _, ok := out[key]; ok {
				return nil, fmt.Errorf("duplicate frozen mapping %s", key)
			}
			out[key] = parts[1]
		}
		if e = scan.Err(); e != nil {
			return nil, e
		}
	}
	return out, nil
}
func receiver(f *ast.FuncDecl) string {
	if f.Recv == nil {
		return ""
	}
	t := f.Recv.List[0].Type
	if p, ok := t.(*ast.StarExpr); ok {
		t = p.X
	}
	if x, ok := t.(*ast.IndexExpr); ok {
		t = x.X
	}
	if x, ok := t.(*ast.IndexListExpr); ok {
		t = x.X
	}
	if id, ok := t.(*ast.Ident); ok {
		return id.Name + "."
	}
	return ""
}
func stringLiteral(e ast.Expr) (string, bool) {
	l, ok := e.(*ast.BasicLit)
	if !ok || l.Kind != token.STRING {
		return "", false
	}
	s, err := strconv.Unquote(l.Value)
	return s, err == nil
}
func symbols(root string) (map[string][]string, error) {
	files, e := filepath.Glob(filepath.Join(root, "*", "*.gen.go"))
	if e != nil {
		return nil, e
	}
	trees := map[string][]*ast.File{}
	for _, file := range files {
		f, e := parser.ParseFile(token.NewFileSet(), file, nil, 0)
		if e != nil {
			return nil, e
		}
		pkg := filepath.Base(filepath.Dir(file))
		trees[pkg] = append(trees[pkg], f)
	}
	out := map[string][]string{}
	for pkg, fs := range trees {
		chains := map[string][]string{}
		vars := map[string][]string{}
		funcs := map[string]*ast.FuncDecl{}
		for _, f := range fs {
			ast.Inspect(f, func(n ast.Node) bool {
				v, ok := n.(*ast.ValueSpec)
				if !ok {
					return true
				}
				for i, value := range v.Values {
					if i >= len(v.Names) {
						continue
					}
					lit, ok := value.(*ast.CompositeLit)
					if !ok {
						continue
					}
					typ, ok := lit.Type.(*ast.Ident)
					if !ok || typ.Name != "symbolChain" {
						continue
					}
					for _, el := range lit.Elts {
						kv, ok := el.(*ast.KeyValueExpr)
						if !ok {
							continue
						}
						k, ok := kv.Key.(*ast.Ident)
						if !ok || k.Name != "symbols" {
							continue
						}
						list, ok := kv.Value.(*ast.CompositeLit)
						if !ok {
							continue
						}
						for _, s := range list.Elts {
							if text, ok := stringLiteral(s); ok {
								chains[v.Names[i].Name] = append(chains[v.Names[i].Name], text)
							}
						}
					}
				}
				return true
			})
		}
		assign := func(name string, rhs ast.Expr) {
			call, ok := rhs.(*ast.CallExpr)
			if !ok || len(call.Args) != 1 {
				return
			}
			fn, ok := call.Fun.(*ast.Ident)
			if !ok {
				return
			}
			if fn.Name == "registerSym" {
				if s, ok := stringLiteral(call.Args[0]); ok {
					vars[name] = []string{s}
				}
			}
			if fn.Name == "registerSymChain" {
				a, ok := call.Args[0].(*ast.UnaryExpr)
				if !ok || a.Op != token.AND {
					return
				}
				if id, ok := a.X.(*ast.Ident); ok {
					vars[name] = chains[id.Name]
				}
			}
		}
		for _, f := range fs {
			ast.Inspect(f, func(n ast.Node) bool {
				switch n := n.(type) {
				case *ast.CallExpr:
					if fn, ok := n.Fun.(*ast.Ident); ok && (fn.Name == "register" || fn.Name == "registerFFI") && len(n.Args) == 2 {
						if ptr, ok := n.Args[0].(*ast.UnaryExpr); ok && ptr.Op == token.AND {
							if id, ok := ptr.X.(*ast.Ident); ok {
								if symbol, ok := stringLiteral(n.Args[1]); ok {
									vars[id.Name] = []string{symbol}
								}
							}
						}
					}
				case *ast.AssignStmt:
					for i, left := range n.Lhs {
						if i < len(n.Rhs) {
							if id, ok := left.(*ast.Ident); ok {
								assign(id.Name, n.Rhs[i])
							}
						}
					}
				case *ast.ValueSpec:
					for i, id := range n.Names {
						if i < len(n.Values) {
							assign(id.Name, n.Values[i])
						}
					}
				}
				return true
			})
			for _, decl := range f.Decls {
				if fn, ok := decl.(*ast.FuncDecl); ok {
					funcs[receiver(fn)+fn.Name.Name] = fn
				}
			}
		}
		var varNames []string
		for name := range vars {
			varNames = append(varNames, name)
		}
		sort.Strings(varNames)
		for _, name := range varNames {
			list := vars[name]
			out[pkg+".@binding:"+name] = append([]string(nil), list...)
			raw := strings.TrimPrefix(name, "sym")
			if raw == name {
				raw = strings.TrimPrefix(name, "fn")
			}
			if raw != name && raw != "" {
				out[pkg+"."+strings.ToUpper(raw[:1])+raw[1:]] = append([]string(nil), list...)
			}
		}
		for name, list := range chains {
			out[pkg+".@chain:"+name] = append([]string(nil), list...)
		}
		var collect func(string, map[string]bool, map[string]bool)
		collect = func(name string, seen, set map[string]bool) {
			if seen[name] {
				return
			}
			seen[name] = true
			fn := funcs[name]
			if fn == nil {
				return
			}
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				if id, ok := n.(*ast.Ident); ok {
					for _, s := range vars[id.Name] {
						set[s] = true
					}
				}
				if call, ok := n.(*ast.CallExpr); ok {
					if sel, ok := call.Fun.(*ast.SelectorExpr); ok {
						if id, ok := sel.X.(*ast.Ident); ok && fn.Recv != nil && len(fn.Recv.List) > 0 {
							for _, recv := range fn.Recv.List[0].Names {
								if id.Name == recv.Name {
									collect(receiver(fn)+sel.Sel.Name, seen, set)
								}
							}
						}
					}
					if id, ok := call.Fun.(*ast.Ident); ok {
						switch id.Name {
						case "checkLib", "loadLocked", "Load", "load", "registerSym", "registerSymChain", "probeSymbol", "ffiCall":
						default:
							collect(id.Name, seen, set)
						}
					}
				}
				return true
			})
		}
		var funcNames []string
		for name := range funcs {
			funcNames = append(funcNames, name)
		}
		sort.Strings(funcNames)
		methodAliases := map[string][][]string{}
		methodSignatures := map[string][]string{}
		for _, name := range funcNames {
			out[pkg+".@signature:"+name] = []string{normalizedSignature(funcs[name])}
			set := map[string]bool{}
			collect(name, map[string]bool{}, set)
			if len(set) == 0 {
				continue
			}
			var list []string
			for s := range set {
				list = append(list, s)
			}
			sort.Strings(list)
			if _, exists := out[pkg+"."+name]; exists {
				out[pkg+".@wrapper:"+name] = list
			} else {
				out[pkg+"."+name] = list
			}
			if recv, method, ok := strings.Cut(name, "."); ok && recv != "" {
				methodAliases[method] = append(methodAliases[method], list)
				methodSignatures[method] = append(methodSignatures[method], normalizedSignature(funcs[name]))
			}
			if !strings.Contains(name, ".") && name != "" && !ast.IsExported(name) {
				canonical := strings.ToUpper(name[:1]) + name[1:]
				if _, exists := out[pkg+"."+canonical]; !exists {
					out[pkg+"."+canonical] = append([]string(nil), list...)
				}
			}
		}
		for name, lists := range methodAliases {
			if len(lists) == 1 {
				if _, exists := out[pkg+".@wrapper:"+name]; !exists {
					out[pkg+".@wrapper:"+name] = lists[0]
					out[pkg+".@signature:"+name] = methodSignatures[name]
				}
				if _, exists := out[pkg+"."+name]; !exists {
					out[pkg+"."+name] = lists[0]
				}
			}
		}
	}
	return out, nil
}
func contains(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}
func compareBindings(oldRoot, nextRoot string) ([]string, []string, error) {
	return compareBindingsWithDecisions(oldRoot, nextRoot, nil)
}
func actualBindingKey(key string, table map[string][]string) string {
	pkg, name, ok := strings.Cut(key, ".")
	if !ok || name == "" {
		return key
	}
	if len(table[pkg+".@wrapper:"+name]) > 0 {
		return pkg + ".@wrapper:" + name
	}
	candidate := pkg + "." + strings.ToLower(name[:1]) + name[1:]
	if len(table[candidate]) > 0 {
		return candidate
	}
	return key
}
func actualBinding(key string, table map[string][]string) []string {
	return table[actualBindingKey(key, table)]
}
func wrapperSignature(key string, table map[string][]string) string {
	actual := actualBindingKey(key, table)
	pkg, name, _ := strings.Cut(actual, ".")
	name = strings.TrimPrefix(name, "@wrapper:")
	sig := table[pkg+".@signature:"+name]
	if len(sig) > 0 {
		return sig[0]
	}
	return ""
}
func normalizedSignature(fn *ast.FuncDecl) string {
	cloneList := func(list *ast.FieldList) *ast.FieldList {
		if list == nil {
			return nil
		}
		out := *list
		out.List = nil
		for _, f := range list.List {
			copy := *f
			copy.Names = nil
			out.List = append(out.List, &copy)
		}
		return &out
	}
	typ := *fn.Type
	typ.Params = cloneList(fn.Type.Params)
	typ.Results = cloneList(fn.Type.Results)
	var b bytes.Buffer
	printer.Fprint(&b, token.NewFileSet(), &typ)
	return receiver(fn) + fn.Name.Name + " " + b.String()
}
func redirectProof(key string, old, next []string) string {
	return sum([]byte(key + "\n" + strings.Join(old, ",") + "\n" + strings.Join(next, ",") + "\n"))
}
func compareBindingsWithDecisions(oldRoot, nextRoot string, approved map[string]redirectDecision) ([]string, []string, error) {
	data, e := os.ReadFile(filepath.Join(nextRoot, "upstream.json"))
	if e != nil {
		return nil, nil, e
	}
	var manifest struct {
		Packages map[string]any `json:"packages"`
	}
	if e = json.Unmarshal(data, &manifest); e != nil {
		return nil, nil, e
	}
	if len(manifest.Packages) == 0 {
		return nil, nil, fmt.Errorf("empty frozen package inventory")
	}
	for pkg := range manifest.Packages {
		if _, e = os.Stat(filepath.Join(nextRoot, pkg, "frozennames.txt")); e != nil {
			return nil, nil, fmt.Errorf("missing frozen map for %s", pkg)
		}
	}
	old, e := frozen(oldRoot)
	if e != nil {
		return nil, nil, e
	}
	next, e := frozen(nextRoot)
	if e != nil {
		return nil, nil, e
	}
	before, e := symbols(oldRoot)
	if e != nil {
		return nil, nil, e
	}
	after, e := symbols(nextRoot)
	if e != nil {
		return nil, nil, e
	}
	var additions, moves, problems []string
	used := map[string]bool{}
	for key, value := range old {
		a, b := actualBinding(key, before), actualBinding(key, after)
		if contains(a, value) && !contains(b, value) {
			proof := redirectProof(key, a, b)
			d := approved[key]
			if d.SHA256 == proof && d.OldWrapperSignature == wrapperSignature(key, before) && d.NewWrapperSignature == wrapperSignature(key, after) && d.OldWrapperSignature != "" && d.NewWrapperSignature != "" {
				used[key] = true
				moves = append(moves, "reviewed frozen wrapper redirect: "+key+" sha256="+proof)
			} else {
				problems = append(problems, "frozen wrapper target moved: "+key+" redirect-proof="+proof)
			}
		}
		if next[key] != value {
			problems = append(problems, "frozen mapping removed or changed: "+key)
		}
		if len(before[key]) > 0 && contains(before[key], value) && !contains(after[key], value) {
			problems = append(problems, "frozen binding moved: "+key)
		}
	}
	for key, value := range next {
		if !contains(after[key], value) {
			problems = append(problems, "frozen target is not registered: "+key)
		}
		if _, ok := old[key]; !ok {
			additions = append(additions, key+" "+value)
		}
	}
	for key, a := range before {
		b := after[key]
		if strings.Join(a, ",") != strings.Join(b, ",") {
			moves = append(moves, key+": "+strings.Join(a, ",")+" -> "+strings.Join(b, ","))
		}
	}
	for key, b := range after {
		if _, ok := before[key]; !ok {
			moves = append(moves, key+": added "+strings.Join(b, ","))
		}
	}
	for key := range approved {
		if !used[key] {
			problems = append(problems, "unused or stale binding redirect decision: "+key)
		}
	}
	sort.Strings(additions)
	sort.Strings(moves)
	sort.Strings(problems)
	if len(problems) > 0 {
		return additions, moves, fmt.Errorf("%s", strings.Join(problems, "; "))
	}
	return additions, moves, nil
}

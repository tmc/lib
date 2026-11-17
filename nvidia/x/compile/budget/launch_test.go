package budget

import (
	"fmt"
	"go/ast"
	"go/token"
	"strconv"
	"strings"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

// A kernel's smem is what the code that launches it requests. Where that
// code is Go, the inventory reads the request from the launch itself, as
// source text, and evaluates only what that text names: a dropped
// SharedMem, or a launch literal with no smem, is then a request of 0,
// which the test refuses for a kernel that declares dynamic shared memory.
// The helpers here find the request in a Go function's body.

// launchSmem returns the dynamic shared memory request, as source text, of
// the launches of kernel in function fn, in file of p: each call chain that
// starts from cudalaunch.Kernel(kernel), cudalaunch.OwnedKernel(kernel) or
// a local function of kernel alone, such as launcher(kernel), and the
// argument of the SharedMem in it, or "" for a chain with none. The
// launches must agree, and there must be one.
func launchSmem(p *goPackage, file, fn, kernel string) (string, error) {
	body, err := p.funcBody(file, fn)
	if err != nil {
		return "", err
	}
	var exprs []string
	var stack []ast.Node
	ast.Inspect(body, func(n ast.Node) bool {
		if n == nil {
			stack = stack[:len(stack)-1]
			return true
		}
		stack = append(stack, n)
		call, ok := n.(*ast.CallExpr)
		if !ok || !launchRoot(call, kernel) {
			return true
		}
		smem := ""
		var cur ast.Node = call
		for i := len(stack) - 2; i >= 1; i -= 2 {
			sel, ok := stack[i].(*ast.SelectorExpr)
			if !ok || sel.X != cur {
				break
			}
			c, ok := stack[i-1].(*ast.CallExpr)
			if !ok || c.Fun != sel {
				break
			}
			if sel.Sel.Name == "SharedMem" && len(c.Args) == 1 {
				smem = exprString(c.Args[0])
			}
			cur = c
		}
		exprs = append(exprs, smem)
		return true
	})
	return agree(exprs, fmt.Sprintf("%s/%s %s: launches of %s", p.dir, file, fn, kernel))
}

// launchRoot reports whether call starts a launch chain of kernel.
func launchRoot(call *ast.CallExpr, kernel string) bool {
	if len(call.Args) != 1 || exprString(call.Args[0]) != kernel {
		return false
	}
	switch f := call.Fun.(type) {
	case *ast.Ident:
		return true // a local launcher, such as launcher(kernel) or k(kernel)
	case *ast.SelectorExpr:
		if name, ok := selector(f, "cudalaunch"); ok {
			return name == "Kernel" || name == "OwnedKernel"
		}
		name, ok := selector(f, "cuda")
		return ok && (name == "RawKernel" || name == "OwnedKernel")
	}
	return false
}

// callSmem returns the argument, as source text, at index smemArg of each
// call of callee (its source text, "r.launch") in function fn, in file of
// p, whose argument at index kernelArg is kernel, or of every call if
// kernelArg is negative: a launch that takes its dynamic shared memory as
// a positional argument. The calls must agree, and there must be one.
func callSmem(p *goPackage, file, fn, callee string, kernelArg int, kernel string, smemArg int) (string, error) {
	body, err := p.funcBody(file, fn)
	if err != nil {
		return "", err
	}
	var exprs []string
	ast.Inspect(body, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok || exprString(call.Fun) != callee || len(call.Args) <= max(kernelArg, smemArg) {
			return true
		}
		if kernelArg < 0 || exprString(call.Args[kernelArg]) == kernel {
			exprs = append(exprs, exprString(call.Args[smemArg]))
		}
		return true
	})
	return agree(exprs, fmt.Sprintf("%s/%s %s: calls of %s", p.dir, file, fn, callee))
}

// agree returns the one value of exprs, which must not be empty.
func agree(exprs []string, what string) (string, error) {
	if len(exprs) == 0 {
		return "", fmt.Errorf("%s: none", what)
	}
	for _, e := range exprs[1:] {
		if e != exprs[0] {
			return "", fmt.Errorf("%s: dynamic shared memory %q and %q differ", what, exprs[0], e)
		}
	}
	return exprs[0], nil
}

// egraphLaunchSmem returns the smem field, as source text, of the
// egraphLaunch literals in function fn, in file of p, whose fn field is
// fnExpr: "" if they set none. A literal whose type the slice literal
// around it gives counts. The literals must agree, and there must be one.
func egraphLaunchSmem(p *goPackage, file, fn, fnExpr string) (string, error) {
	body, err := p.funcBody(file, fn)
	if err != nil {
		return "", err
	}
	var exprs []string
	visit := func(lit *ast.CompositeLit) {
		var smem ast.Expr
		match := false
		for _, e := range lit.Elts {
			kv, ok := e.(*ast.KeyValueExpr)
			if !ok {
				continue
			}
			switch key, _ := kv.Key.(*ast.Ident); {
			case key == nil:
			case key.Name == "fn":
				match = exprString(kv.Value) == fnExpr
			case key.Name == "smem":
				smem = kv.Value
			}
		}
		if !match {
			return
		}
		if smem == nil {
			exprs = append(exprs, "")
		} else {
			exprs = append(exprs, exprString(smem))
		}
	}
	isLaunch := func(e ast.Expr) bool {
		id, ok := e.(*ast.Ident)
		return ok && id.Name == "egraphLaunch"
	}
	ast.Inspect(body, func(n ast.Node) bool {
		lit, ok := n.(*ast.CompositeLit)
		if !ok {
			return true
		}
		switch t := lit.Type.(type) {
		case *ast.Ident:
			if isLaunch(t) {
				visit(lit)
			}
		case *ast.ArrayType:
			if isLaunch(t.Elt) {
				for _, e := range lit.Elts {
					if el, ok := e.(*ast.CompositeLit); ok && el.Type == nil {
						visit(el)
					}
				}
			}
		}
		return true
	})
	return agree(exprs, fmt.Sprintf("%s/%s %s: egraphLaunch literals of %s", p.dir, file, fn, fnExpr))
}

// llamaInferBind is the function that binds llama-infer's e-graph plan
// launches, for every plan the decoder and prefill run.
const llamaInferBind = "egraphDecoder.bind"

// egraphBindSmem returns the dynamic shared memory llama-infer's
// egraphDecoder.bind (egraph_gpu.go) requests for each kind of plan
// kernel, as source text: by the PlanKernel field its switch case tests
// ("GEMM", "Tile", ...; "default" for the rest), and "mega" for the launch
// of a megakernel in place of a plan. A kind it sets no smem for is "".
func egraphBindSmem() (map[string]string, error) {
	const file = "egraph_gpu.go"
	body, err := llamaInferPackage.funcBody(file, llamaInferBind)
	if err != nil {
		return nil, err
	}
	m := make(map[string]string)
	var errs []string
	ast.Inspect(body, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.IfStmt:
			init, ok := n.Init.(*ast.AssignStmt)
			if !ok || len(init.Rhs) != 1 || !strings.HasPrefix(exprString(init.Rhs[0]), "eg.megas[") {
				return true
			}
			m["mega"] = ""
			ast.Inspect(n.Body, func(n ast.Node) bool {
				if lit, ok := n.(*ast.CompositeLit); ok {
					for _, e := range lit.Elts {
						if kv, ok := e.(*ast.KeyValueExpr); ok && exprString(kv.Key) == "smem" {
							m["mega"] = exprString(kv.Value)
						}
					}
				}
				return true
			})
			return false
		case *ast.CaseClause:
			kind := "default"
			if len(n.List) > 0 {
				k, ok := kindTest(n.List)
				if !ok {
					errs = append(errs, "case "+exprString(n.List[0])+": not k.Kind != nil")
					return false
				}
				kind = k
			}
			m[kind] = ""
			for _, s := range n.Body {
				if a, ok := s.(*ast.AssignStmt); ok && len(a.Lhs) == 1 && exprString(a.Lhs[0]) == "l.smem" {
					m[kind] = exprString(a.Rhs[0])
				}
			}
			return false
		case *ast.AssignStmt:
			if len(n.Lhs) == 1 && exprString(n.Lhs[0]) == "l.smem" {
				errs = append(errs, "l.smem set outside a switch case")
			}
		}
		return true
	})
	if errs != nil {
		return nil, fmt.Errorf("%s/%s %s: %s", llamaInfer, file, llamaInferBind, strings.Join(errs, "; "))
	}
	if _, ok := m["mega"]; !ok {
		return nil, fmt.Errorf("%s/%s %s: no megakernel launch", llamaInfer, file, llamaInferBind)
	}
	return m, nil
}

// kindTest returns Kind for a case list that is the one test k.Kind != nil.
func kindTest(list []ast.Expr) (string, bool) {
	if len(list) != 1 {
		return "", false
	}
	b, ok := list[0].(*ast.BinaryExpr)
	if !ok || b.Op != token.NEQ || exprString(b.Y) != "nil" {
		return "", false
	}
	sel, ok := b.X.(*ast.SelectorExpr)
	if !ok || exprString(sel.X) != "k" {
		return "", false
	}
	return sel.Sel.Name, true
}

// planKernel returns the bind kind, name and emitter's dynamic shared
// memory size of a plan kernel.
func planKernel(k cudalower.PlanKernel) (kind, name string, size func() int, err error) {
	switch {
	case k.GEMM != nil:
		return "GEMM", k.GEMM.Name, nil, nil
	case k.Tile != nil:
		return "Tile", k.Tile.Name, k.Tile.SharedBytes, nil
	case k.MMA != nil:
		return "MMA", k.MMA.Name, k.MMA.SharedBytes, nil
	case k.UMMA != nil:
		return "UMMA", k.UMMA.Name, k.UMMA.SharedBytes, nil
	case k.Quant != nil:
		return "Quant", k.Quant.Name, nil, nil
	case k.Row != nil:
		return "default", k.Row.Name, nil, nil
	}
	return "", "", nil, fmt.Errorf("plan kernel %+v: bind launches no other kind", k)
}

// bindRequest returns the dynamic shared memory egraphDecoder.bind
// requests for each kernel of p, by name, from what it requests by kind
// (egraphBindSmem): uint32(k.<Kind>.SharedBytes()) is the emitter's size,
// and no smem is 0. Anything else is an error, for the inventory to model.
func bindRequest(p *cudalower.Plan, kinds map[string]string) (map[string]int, error) {
	m := make(map[string]int)
	for _, k := range p.Kernels {
		kind, name, size, err := planKernel(k)
		if err != nil {
			return nil, err
		}
		expr, ok := kinds[kind]
		switch {
		case !ok:
			return nil, fmt.Errorf("%s: %s binds no %s kernel", name, llamaInferBind, kind)
		case expr == "":
			m[name] = 0
		case size != nil && expr == "uint32(k."+kind+".SharedBytes())":
			m[name] = size()
		default:
			return nil, fmt.Errorf("%s: %s requests %s for a %s kernel; update the inventory", name, llamaInferBind, expr, kind)
		}
	}
	return m, nil
}

// bindMegaRequest returns the dynamic shared memory egraphDecoder.bind
// requests for megakernel m.
func bindMegaRequest(m cudalower.Megakernel, kinds map[string]string) (int, error) {
	switch expr := kinds["mega"]; expr {
	case "":
		return 0, nil
	case "uint32(m.SharedBytes())":
		return m.SharedBytes(), nil
	default:
		return 0, fmt.Errorf("%s: %s requests %s for a megakernel; update the inventory", m.Name, llamaInferBind, expr)
	}
}

// egraphLiteralRequests returns the request of the egraphLaunch literals of
// fnExpr in each of the llama-infer functions at, "file function": 0 for a
// literal with no smem. Any smem is an error, for the inventory to model.
func egraphLiteralRequests(fnExpr string, at ...string) (int, error) {
	for _, a := range at {
		file, fn, _ := strings.Cut(a, " ")
		expr, err := egraphLaunchSmem(llamaInferPackage, file, fn, fnExpr)
		if err != nil {
			return 0, err
		}
		if expr != "" {
			return 0, fmt.Errorf("%s/%s %s launches %s with smem %s; update the inventory", llamaInfer, file, fn, fnExpr, expr)
		}
	}
	return 0, nil
}

// request returns the dynamic shared memory the launches of kernel in
// function fn, in file of p, request (launchSmem): 0 if they set none, and
// value if the request is the text want, which the inventory evaluates as
// value. Any other request panics, as a constant the package no longer
// declares does (see goPackage.int), so that a changed launch fails rather
// than going unmodeled.
func (p *goPackage) request(file, fn, kernel, want string, value int) int {
	expr, err := launchSmem(p, file, fn, kernel)
	if err != nil {
		panic(err.Error())
	}
	return requestOf(expr, want, value, fmt.Sprintf("%s/%s %s launches %s", p.dir, file, fn, kernel))
}

// callRequest is request for a launch that takes its dynamic shared
// memory as a positional argument (callSmem).
func (p *goPackage) callRequest(file, fn, callee string, kernelArg int, kernel string, smemArg int, want string, value int) int {
	expr, err := callSmem(p, file, fn, callee, kernelArg, kernel, smemArg)
	if err != nil {
		panic(err.Error())
	}
	return requestOf(expr, want, value, fmt.Sprintf("%s/%s %s calls %s", p.dir, file, fn, callee))
}

// requestOf returns 0 for an empty request expr, and value for want.
func requestOf(expr, want string, value int, where string) int {
	switch expr {
	case "":
		return 0
	case want:
		return value
	}
	panic(fmt.Sprintf("%s with dynamic shared memory %s, the inventory models %s; update the inventory", where, expr, want))
}

// localInt returns the integer constant name declared in function fn, in
// file of p, by a const declaration with a literal value.
func (p *goPackage) localInt(file, fn, name string) int {
	body, err := p.funcBody(file, fn)
	if err != nil {
		panic(err.Error())
	}
	n, found := 0, 0
	ast.Inspect(body, func(x ast.Node) bool {
		g, ok := x.(*ast.GenDecl)
		if !ok || g.Tok != token.CONST {
			return true
		}
		for _, s := range g.Specs {
			vs := s.(*ast.ValueSpec)
			for i, id := range vs.Names {
				if id.Name != name || i >= len(vs.Values) {
					continue
				}
				if lit, ok := vs.Values[i].(*ast.BasicLit); ok && lit.Kind == token.INT {
					v, err := strconv.ParseInt(lit.Value, 0, 64)
					if err == nil {
						n = int(v)
						found++
					}
				}
			}
		}
		return true
	})
	if found != 1 {
		panic(fmt.Sprintf("%s/%s %s: %d integer literal constants %s, want 1", p.dir, file, fn, found, name))
	}
	return n
}

// evalInt evaluates e as an integer: a literal, an integer constant of p,
// a conversion of one, or their sum, difference, product or quotient.
func (p *goPackage) evalInt(e ast.Expr) (int, bool) {
	switch e := e.(type) {
	case *ast.BasicLit:
		if e.Kind != token.INT {
			return 0, false
		}
		n, err := strconv.ParseInt(e.Value, 0, 64)
		return int(n), err == nil
	case *ast.Ident:
		n, err := p.intConst(e.Name)
		return n, err == nil
	case *ast.ParenExpr:
		return p.evalInt(e.X)
	case *ast.CallExpr:
		if id, ok := e.Fun.(*ast.Ident); ok && len(e.Args) == 1 && strings.HasPrefix(strings.TrimPrefix(id.Name, "u"), "int") {
			return p.evalInt(e.Args[0])
		}
	case *ast.BinaryExpr:
		x, ok1 := p.evalInt(e.X)
		y, ok2 := p.evalInt(e.Y)
		if !ok1 || !ok2 {
			return 0, false
		}
		switch e.Op {
		case token.ADD:
			return x + y, true
		case token.SUB:
			return x - y, true
		case token.MUL:
			return x * y, true
		case token.QUO:
			return x / y, y != 0
		}
	}
	return 0, false
}

// switchField returns the field, as an expression, of the composite
// literal returned in the case of function fn, in file of p, whose list
// holds the string literal value: nil if the literal sets no such field.
func (p *goPackage) switchField(file, fn, value, field string) (ast.Expr, error) {
	body, err := p.funcBody(file, fn)
	if err != nil {
		return nil, err
	}
	want := strconv.Quote(value)
	var cases []*ast.CaseClause
	ast.Inspect(body, func(n ast.Node) bool {
		if c, ok := n.(*ast.CaseClause); ok {
			for _, e := range c.List {
				if exprString(e) == want {
					cases = append(cases, c)
				}
			}
		}
		return true
	})
	if len(cases) != 1 {
		return nil, fmt.Errorf("%s/%s %s: %d cases of %s, want 1", p.dir, file, fn, len(cases), want)
	}
	var got ast.Expr
	lits := 0
	for _, s := range cases[0].Body {
		ast.Inspect(s, func(n ast.Node) bool {
			lit, ok := n.(*ast.CompositeLit)
			if !ok || lit.Type == nil {
				return true
			}
			lits++
			for _, e := range lit.Elts {
				if kv, ok := e.(*ast.KeyValueExpr); ok && exprString(kv.Key) == field {
					got = kv.Value
				}
			}
			return false
		})
	}
	if lits != 1 {
		return nil, fmt.Errorf("%s/%s %s: case %s returns %d literals, want 1", p.dir, file, fn, want, lits)
	}
	return got, nil
}

package launchgo

import (
	"go/ast"
	"go/token"
	"go/types"
)

func compileInput(fn *types.Func) int {
	switch {
	case function(fn, "x/compile/nvrtc", "Compile"):
		return 0
	case function(fn, "x/compile/nvrtc", "CompileContext"):
		return 1
	}
	return -1
}

// wrapperCall binds a direct call to a local function whose only return
// forwards another call. The source expression is evaluated separately and
// may use only constants or arguments that are unchanged in the wrapper.
func (r *Resolver) wrapperCall(call *ast.CallExpr) (*ast.CallExpr, map[types.Object]ast.Expr) {
	fn := r.callee(call)
	d := r.funcs[fn]
	if d == nil || len(d.Body.List) == 0 {
		return nil, nil
	}
	body := d.Body.List
	ret, ok := body[len(body)-1].(*ast.ReturnStmt)
	if !ok || len(ret.Results) != 1 {
		return nil, nil
	}
	inner, ok := ast.Unparen(ret.Results[0]).(*ast.CallExpr)
	if !ok {
		return nil, nil
	}
	sig := fn.Type().(*types.Signature)
	n := sig.Params().Len()
	if sig.Variadic() {
		n--
	}
	if len(call.Args) < n {
		return nil, nil
	}
	// A compiler wrapper may append options before its return. Refuse other
	// statements, including control flow and all writes to source arguments.
	for _, stmt := range body[:len(body)-1] {
		if compileInput(r.callee(inner)) < 0 || !sig.Variadic() || !r.appendHeader(stmt, sig.Params().At(n)) {
			return nil, nil
		}
	}
	params := make(map[types.Object]ast.Expr, n)
	for i := 0; i < n; i++ {
		v := sig.Params().At(i)
		if r.bindings[v].writes == 0 {
			params[v] = call.Args[i]
		}
	}
	return inner, params
}

func (r *Resolver) appendHeader(stmt ast.Stmt, options *types.Var) bool {
	as, ok := stmt.(*ast.AssignStmt)
	if !ok || as.Tok != token.ASSIGN || len(as.Lhs) != 1 || len(as.Rhs) != 1 {
		return false
	}
	lhs, ok := as.Lhs[0].(*ast.Ident)
	if !ok || r.info.ObjectOf(lhs) != options {
		return false
	}
	appendCall, ok := ast.Unparen(as.Rhs[0]).(*ast.CallExpr)
	if !ok || len(appendCall.Args) != 2 {
		return false
	}
	builtin, ok := ast.Unparen(appendCall.Fun).(*ast.Ident)
	if !ok || r.info.ObjectOf(builtin) != types.Universe.Lookup("append") {
		return false
	}
	base, ok := ast.Unparen(appendCall.Args[0]).(*ast.Ident)
	if !ok || r.info.ObjectOf(base) != options {
		return false
	}
	header, ok := ast.Unparen(appendCall.Args[1]).(*ast.CallExpr)
	return ok && function(r.callee(header), "x/compile/nvrtc", "WithHeader") &&
		len(header.Args) == 2 && r.stringValue(header.Args[0]) != "" && r.stringValue(header.Args[1]) != ""
}

func (r *Resolver) wrapperString(e ast.Expr, before token.Pos, params map[types.Object]ast.Expr, depth int) (src, path string) {
	if depth > 64 {
		return "", ""
	}
	e = ast.Unparen(e)
	if value := r.stringValue(e); value != "" {
		return value, ""
	}
	switch e := e.(type) {
	case *ast.Ident:
		actual := params[r.info.ObjectOf(e)]
		return r.compileSource(actual, before, 0)
	case *ast.BinaryExpr:
		if e.Op == token.ADD {
			left, _ := r.wrapperString(e.X, before, params, depth+1)
			right, _ := r.wrapperString(e.Y, before, params, depth+1)
			if left != "" && right != "" {
				return left + right, ""
			}
		}
	}
	return "", ""
}

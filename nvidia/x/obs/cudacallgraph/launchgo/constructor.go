package launchgo

import (
	"go/ast"
	"go/constant"
	"go/token"
	"go/types"
)

type fieldWrite struct {
	owner ast.Expr
	value ast.Expr
	pos   token.Pos
}

// constructorTargets finds fields whose only nonzero producer is a typed
// module or function lookup on a freshly allocated, local owner. Zero stores
// (including Close) can invalidate a handle but cannot select another kernel.
func (r *Resolver) constructorTargets(files []*ast.File) {
	writes := make(map[*types.Var][]fieldWrite)
	blocked := make(map[*types.Var]bool)
	for _, file := range files {
		if ast.IsGenerated(file) {
			// The normal source index omits generated assignments and embeds.
			return
		}
		ast.Inspect(file, func(n ast.Node) bool {
			switch x := n.(type) {
			case *ast.AssignStmt:
				for i, expr := range x.Lhs {
					field, owner := r.handleField(expr)
					if field == nil {
						continue
					}
					var rhs ast.Expr
					switch {
					case len(x.Rhs) == len(x.Lhs):
						rhs = x.Rhs[i]
					case i == 0 && len(x.Rhs) == 1:
						rhs = x.Rhs[0]
					}
					if x.Tok != token.ASSIGN || rhs == nil {
						blocked[field] = true
					} else if !r.isZero(rhs) {
						writes[field] = append(writes[field], fieldWrite{owner, rhs, x.Pos()})
					}
				}
			case *ast.RangeStmt:
				if x.Tok == token.ASSIGN {
					for _, expr := range []ast.Expr{x.Key, x.Value} {
						if field, _ := r.handleField(expr); field != nil {
							blocked[field] = true
						}
					}
				}
			case *ast.IncDecStmt:
				if field, _ := r.handleField(x.X); field != nil {
					blocked[field] = true
				}
			case *ast.UnaryExpr:
				if x.Op == token.AND {
					if field, _ := r.handleField(x.X); field != nil {
						blocked[field] = true
					}
				}
			case *ast.SelectorExpr:
				if sel := r.info.Selections[x]; sel != nil && sel.Kind() == types.MethodVal {
					if field, _ := r.handleField(x.X); field != nil {
						fn, _ := sel.Obj().(*types.Func)
						// The driver Close method only unloads and zeros a Module.
						if !method(fn, "driver", "Module", "Close") {
							if _, pointer := fn.Type().(*types.Signature).Recv().Type().(*types.Pointer); pointer {
								blocked[field] = true
							}
						}
					}
				}
			case *ast.CompositeLit:
				if st := r.ownerStruct(r.info.TypeOf(x)); st != nil {
					for i, element := range x.Elts {
						if kv, ok := element.(*ast.KeyValueExpr); ok {
							if id, ok := kv.Key.(*ast.Ident); ok {
								field, _ := r.info.ObjectOf(id).(*types.Var)
								if field != nil && !r.isZero(kv.Value) {
									blocked[field] = true
								}
							}
						} else if i < st.NumFields() && !r.isZero(element) {
							blocked[st.Field(i)] = true
						}
					}
				}
			case *ast.CallExpr:
				if r.info.Types[x.Fun].IsType() && len(x.Args) == 1 {
					// A conversion can populate fields without naming them.
					for _, t := range []types.Type{r.info.TypeOf(x), r.info.TypeOf(x.Args[0])} {
						if st := r.ownerStruct(t); st != nil {
							for i := range st.NumFields() {
								blocked[st.Field(i)] = true
							}
						}
					}
				}
			}
			return true
		})
	}
	for field, definitions := range writes {
		if blocked[field] || len(definitions) != 1 || !namedType(field.Type(), "driver", "Function") {
			continue
		}
		f := definitions[0]
		call, ok := ast.Unparen(f.value).(*ast.CallExpr)
		if !ok || len(call.Args) != 1 || !method(r.callee(call), "driver", "Module", "Function") {
			continue
		}
		module, owner := r.handleField(receiver(call))
		if module == nil || blocked[module] || len(writes[module]) != 1 {
			continue
		}
		m := writes[module][0]
		if m.pos >= f.pos || !r.sameFreshOwner(m.owner, owner, m.pos) || !r.sameFreshOwner(f.owner, owner, m.pos) {
			continue
		}
		symbol := r.stringValue(call.Args[0])
		if symbol == "" {
			continue
		}
		t := r.module(m.value, m.pos, 0)
		if t.Kind == "" {
			continue
		}
		t.Symbol = symbol
		t.Provenance += " via constructor field"
		r.constructed[field] = t
	}
}

func (r *Resolver) isZero(e ast.Expr) bool {
	v := r.info.Types[e].Value
	return v != nil && v.Kind() == constant.Int && constant.Sign(v) == 0
}

func (r *Resolver) ownerStruct(t types.Type) *types.Struct {
	if t == nil {
		return nil
	}
	t = types.Unalias(t)
	if p, ok := t.(*types.Pointer); ok {
		t = types.Unalias(p.Elem())
	}
	n, ok := t.(*types.Named)
	if !ok || n.Obj().Exported() {
		return nil
	}
	st, _ := n.Underlying().(*types.Struct)
	return st
}

func (r *Resolver) handleField(e ast.Expr) (*types.Var, ast.Expr) {
	x, ok := ast.Unparen(e).(*ast.SelectorExpr)
	if !ok {
		return nil, nil
	}
	sel := r.info.Selections[x]
	if sel == nil || sel.Kind() != types.FieldVal {
		return nil, nil
	}
	f := sel.Obj().(*types.Var)
	if f.Exported() || (!namedType(f.Type(), "driver", "Module") && !namedType(f.Type(), "driver", "Function")) {
		return nil, nil
	}
	if len(sel.Index()) == 1 && r.ownerStruct(sel.Recv()) != nil {
		return f, x.X
	}
	return f, nil
}

func (r *Resolver) sameFreshOwner(a, b ast.Expr, before token.Pos) bool {
	if a == nil || b == nil {
		return false
	}
	x, ok := ast.Unparen(a).(*ast.Ident)
	y, yok := ast.Unparen(b).(*ast.Ident)
	if !ok || !yok || r.info.ObjectOf(x) != r.info.ObjectOf(y) {
		return false
	}
	addr, ok := r.value(x, before).(*ast.UnaryExpr)
	if !ok || addr.Op != token.AND {
		return false
	}
	_, ok = ast.Unparen(addr.X).(*ast.CompositeLit)
	return ok
}

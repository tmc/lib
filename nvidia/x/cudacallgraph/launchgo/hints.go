package launchgo

import (
	"go/ast"
	"go/types"
)

type fieldHint struct {
	symbol   string
	conflict bool
}

func (r *Resolver) recordFieldHint(field *types.Var, symbol string) {
	h := r.hints[field]
	if symbol == "" || h.symbol != "" && h.symbol != symbol {
		h.conflict = true
	}
	if h.symbol == "" {
		h.symbol = symbol
	}
	r.hints[field] = h
}

func (r *Resolver) indexFieldWrite(lhs, value ast.Expr) {
	sel, ok := ast.Unparen(lhs).(*ast.SelectorExpr)
	if !ok {
		return
	}
	selection := r.info.Selections[sel]
	if selection == nil || selection.Kind() != types.FieldVal {
		return
	}
	field, ok := selection.Obj().(*types.Var)
	if !ok || !namedType(field.Type(), "driver", "Function") && !namedType(field.Type(), "x/cuda", "Kernel") {
		return
	}
	symbol := ""
	if value != nil {
		if call, ok := ast.Unparen(value).(*ast.CallExpr); ok && len(call.Args) == 1 {
			fn := r.callee(call)
			if method(fn, "driver", "Module", "Function") || method(fn, "x/cuda", "Module", "Function") {
				symbol = r.stringValue(call.Args[0])
			}
		}
	}
	r.recordFieldHint(field, symbol)
}

// sameLauncher reports a self-assignment through methods that configure a
// launcher without changing its kernel.
func (r *Resolver) sameLauncher(lhs, rhs ast.Expr) bool {
	id, ok := ast.Unparen(lhs).(*ast.Ident)
	if !ok || rhs == nil {
		return false
	}
	c, ok := ast.Unparen(rhs).(*ast.CallExpr)
	if !ok {
		return false
	}
	fn := r.callee(c)
	if fn == nil || !method(fn, "x/cuda", "Launcher", fn.Name()) {
		return false
	}
	recv, ok := ast.Unparen(receiver(c)).(*ast.Ident)
	if !ok || r.info.ObjectOf(id) != r.info.ObjectOf(recv) {
		return false
	}
	switch fn.Name() {
	case "Block", "Config", "Count", "Grid", "On", "SharedMem", "WithAttrs", "WithCheck", "WithClusterDim", "WithCooperative", "WithDeviceUpdatable", "WithProgrammaticStreamSerialization", "WithSignature":
		return true
	}
	return false
}

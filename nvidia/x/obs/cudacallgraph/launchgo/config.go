package launchgo

import (
	"go/ast"
	"go/constant"
	"go/token"
)

func (r *Resolver) launchConfig(c *ast.CallExpr, form Form) (grid, block [3]ConstInt, smem ConstInt) {
	before := c.Pos()
	switch form {
	case Kernel:
		block = [3]ConstInt{{1, true}, {1, true}, {1, true}}
		smem = ConstInt{0, true}
		if len(c.Args) == 0 {
			grid = block
		}
	case Launcher, GraphLauncher:
		e := receiver(c)
		if form == GraphLauncher {
			if len(c.Args) == 0 {
				return
			}
			e = c.Args[0]
		}
		return r.launcherChainConfig(e, before, form == Launcher && len(c.Args) == 0)
	case KernelRaw:
		if len(c.Args) >= 3 {
			grid, block, smem = r.array3Dims(c.Args[0], before), r.array3Dims(c.Args[1], before), r.constInt(c.Args[2], before, 0)
		}
	case DriverKernel:
		if len(c.Args) >= 3 && namedType(r.info.TypeOf(c.Args[0]), "driver", "Dim3") {
			grid, block, smem = r.dim3(c.Args[0], before), r.dim3(c.Args[1], before), r.constInt(c.Args[2], before, 0)
		}
	case KernelEx, DriverKernelEx:
		if len(c.Args) >= 1 {
			return r.launchConfigStruct(c.Args[0], before)
		}
	}
	return grid, block, smem
}

func (r *Resolver) constInt3(args []ast.Expr, before token.Pos) [3]ConstInt {
	if len(args) != 3 {
		return [3]ConstInt{}
	}
	return [3]ConstInt{r.constInt(args[0], before, 0), r.constInt(args[1], before, 0), r.constInt(args[2], before, 0)}
}

func (r *Resolver) launcherChainConfig(e ast.Expr, before token.Pos, zeroArgs bool) (grid, block [3]ConstInt, smem ConstInt) {
	var steps []*ast.CallExpr
	freshBase := false
	for depth, cur := 0, e; depth < 64 && cur != nil; depth++ {
		if v := r.value(cur, before); v != cur {
			cur = v
			continue
		}
		call, ok := ast.Unparen(cur).(*ast.CallExpr)
		if !ok {
			freshBase = namedType(r.info.TypeOf(cur), "x/cuda", "Kernel")
			break
		}
		fn := r.callee(call)
		if function(fn, "x/cuda", "RawKernel") || function(fn, "x/cuda", "OwnedKernel") {
			freshBase = true
			break
		}
		if fn != nil && method(fn, "x/cuda", "Kernel", fn.Name()) && fn.Name() != "Function" {
			steps, freshBase = append(steps, call), true
			break
		}
		if fn != nil && method(fn, "x/cuda", "Launcher", fn.Name()) {
			steps, cur = append(steps, call), receiver(call)
			continue
		}
		break
	}

	if freshBase {
		block, smem = [3]ConstInt{{1, true}, {1, true}, {1, true}}, ConstInt{0, true}
		if zeroArgs {
			grid = block
		}
	}

	for i := len(steps) - 1; i >= 0; i-- {
		call := steps[i]
		pos, fn := call.Pos(), r.callee(call)
		if fn == nil {
			continue
		}
		switch fn.Name() {
		case "Block":
			block = r.constInt3(call.Args, pos)
		case "Grid":
			grid = r.constInt3(call.Args, pos)
		case "SharedMem":
			if len(call.Args) == 1 {
				smem = r.constInt(call.Args[0], pos, 0)
			} else {
				smem = ConstInt{}
			}
		case "Config":
			if len(call.Args) == 1 {
				r.applyConfigStruct(call.Args[0], pos, &grid, &block, &smem, false)
			} else {
				grid, block, smem = [3]ConstInt{}, [3]ConstInt{}, ConstInt{}
			}
		case "On", "Count", "WithAttrs", "WithCheck", "WithClusterDim", "WithCooperative", "WithDeviceUpdatable", "WithProgrammaticStreamSerialization", "WithSignature":
		default:
			grid, block, smem = [3]ConstInt{}, [3]ConstInt{}, ConstInt{}
		}
	}
	return grid, block, smem
}

func (r *Resolver) launchConfigStruct(e ast.Expr, before token.Pos) (grid, block [3]ConstInt, smem ConstInt) {
	v := ast.Unparen(r.value(e, before))
	if u, ok := v.(*ast.UnaryExpr); ok && u.Op == token.AND {
		v = ast.Unparen(u.X)
	}
	if _, ok := v.(*ast.CompositeLit); !ok {
		return
	}
	smem = ConstInt{0, true}
	r.applyConfigStruct(v, before, &grid, &block, &smem, true)
	return grid, block, smem
}

func (r *Resolver) applyConfigStruct(e ast.Expr, before token.Pos, grid, block *[3]ConstInt, smem *ConstInt, ex bool) {
	lit, ok := ast.Unparen(r.value(e, before)).(*ast.CompositeLit)
	if !ok {
		*grid, *block, *smem = [3]ConstInt{}, [3]ConstInt{}, ConstInt{}
		return
	}
	for _, elt := range lit.Elts {
		kv, ok := elt.(*ast.KeyValueExpr)
		if !ok {
			*grid, *block, *smem = [3]ConstInt{}, [3]ConstInt{}, ConstInt{}
			return
		}
		key, ok := kv.Key.(*ast.Ident)
		if !ok {
			continue
		}
		switch key.Name {
		case "Grid", "GridDim":
			*grid = r.dim3(kv.Value, before)
		case "Block", "BlockDim":
			*block = r.dim3(kv.Value, before)
		case "SharedMemBytes":
			*smem = r.constInt(kv.Value, before, 0)
		case "SharedMem":
			c := r.constInt(kv.Value, before, 0)
			if !c.Known || ex || c.Value > 0 {
				*smem = c
			}
		}
	}
}

func (r *Resolver) dim3(e ast.Expr, before token.Pos) [3]ConstInt {
	switch x := ast.Unparen(r.value(e, before)).(type) {
	case *ast.CallExpr:
		fn := r.callee(x)
		if function(fn, "driver", "Dims") || function(fn, "x/host/shape", "NewGrid3D") {
			return r.constInt3(x.Args, before)
		}
	case *ast.CompositeLit:
		if len(x.Elts) == 0 {
			return [3]ConstInt{{0, true}, {0, true}, {0, true}}
		}
		if _, ok := x.Elts[0].(*ast.KeyValueExpr); !ok {
			return r.constInt3(x.Elts, before)
		}
		out := [3]ConstInt{{0, true}, {0, true}, {0, true}}
		for _, elt := range x.Elts {
			kv, ok := elt.(*ast.KeyValueExpr)
			if !ok {
				return [3]ConstInt{}
			}
			if key, ok := kv.Key.(*ast.Ident); ok {
				switch key.Name {
				case "X":
					out[0] = r.constInt(kv.Value, before, 0)
				case "Y":
					out[1] = r.constInt(kv.Value, before, 0)
				case "Z":
					out[2] = r.constInt(kv.Value, before, 0)
				}
			}
		}
		return out
	}
	return [3]ConstInt{}
}

func (r *Resolver) array3Dims(e ast.Expr, before token.Pos) [3]ConstInt {
	lit, ok := ast.Unparen(r.value(e, before)).(*ast.CompositeLit)
	if !ok || len(lit.Elts) != 3 {
		return [3]ConstInt{}
	}
	for _, elt := range lit.Elts {
		if _, ok := elt.(*ast.KeyValueExpr); ok {
			return [3]ConstInt{}
		}
	}
	return r.constInt3(lit.Elts, before)
}

func (r *Resolver) constInt(e ast.Expr, before token.Pos, depth int) ConstInt {
	if depth > 16 || e == nil {
		return ConstInt{}
	}
	e = ast.Unparen(e)
	if tv := r.info.Types[e]; tv.Value != nil && tv.Value.Kind() == constant.Int {
		if n, ok := constant.Int64Val(tv.Value); ok && n >= 0 {
			return ConstInt{Value: n, Known: true}
		}
		return ConstInt{}
	}
	switch x := e.(type) {
	case *ast.CallExpr:
		if len(x.Args) == 1 && r.info.Types[x.Fun].IsType() {
			return r.constInt(x.Args[0], before, depth+1)
		}
	case *ast.Ident:
		if v := r.value(x, before); v != x {
			return r.constInt(v, v.Pos(), depth+1)
		}
	case *ast.BinaryExpr:
		left, right := r.constInt(x.X, before, depth+1), r.constInt(x.Y, before, depth+1)
		if !left.Known || !right.Known {
			return ConstInt{}
		}
		var n int64
		switch x.Op {
		case token.ADD:
			n = left.Value + right.Value
		case token.SUB:
			n = left.Value - right.Value
		case token.MUL:
			n = left.Value * right.Value
		case token.QUO:
			if right.Value == 0 {
				return ConstInt{}
			}
			n = left.Value / right.Value
		case token.REM:
			if right.Value == 0 {
				return ConstInt{}
			}
			n = left.Value % right.Value
		case token.SHL:
			if right.Value < 0 || right.Value >= 63 {
				return ConstInt{}
			}
			n = left.Value << uint(right.Value)
		case token.SHR:
			if right.Value < 0 || right.Value >= 63 {
				return ConstInt{}
			}
			n = left.Value >> uint(right.Value)
		default:
			return ConstInt{}
		}
		if n >= 0 {
			return ConstInt{Value: n, Known: true}
		}
	}
	return ConstInt{}
}

package lower

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

type tileBuilder struct {
	ops    []*tileir.Operation
	nextID int
}

func (b *tileBuilder) ssa(prefix string) string {
	id := b.nextID
	b.nextID++
	return fmt.Sprintf("%%%s_%d", prefix, id)
}

// emit appends an operation built from its fields. Its text is printed
// from the same fields ([tileir.Operation.String]), so text and bytecode
// cannot disagree.
func (b *tileBuilder) emit(results []string, opCode string, operands []string, attrStr string, ty tileir.Type) *tileir.Operation {
	if !strings.HasPrefix(opCode, "cuda_tile.") {
		opCode = "cuda_tile." + opCode
	}
	op := &tileir.Operation{
		Results:    results,
		OpCode:     opCode,
		Operands:   operands,
		Attributes: attrStr,
		TypeVal:    ty,
	}
	if ty != nil {
		op.Type = ty.String()
	}
	b.ops = append(b.ops, op)
	return op
}

func (b *tileBuilder) constF32(prefix string, val float32, shape []int64) string {
	res := b.ssa(prefix)
	ty := tileir.NewTile(shape, tileir.Float32)
	valStr := strconv.FormatFloat(float64(val), 'e', 8, 32)
	if val == float32(int32(val)) && math.Abs(float64(val)) < 1e6 {
		valStr = fmt.Sprintf("%.1f", val)
	}
	tileAttr := fmt.Sprintf("{value = %s}", valStr)
	b.emit([]string{res}, "constant", nil, tileAttr, ty)
	return res
}

func (b *tileBuilder) constF64(prefix string, val float64, shape []int64) string {
	res := b.ssa(prefix)
	ty := tileir.NewTile(shape, tileir.Float64)
	valStr := fmt.Sprintf("%.1f", val)
	tileAttr := fmt.Sprintf("{value = %s}", valStr)
	b.emit([]string{res}, "constant", nil, tileAttr, ty)
	return res
}

func (b *tileBuilder) constI32(prefix string, val int, shape []int64) string {
	res := b.ssa(prefix)
	ty := tileir.NewTile(shape, tileir.Int32)
	tileAttr := fmt.Sprintf("{value = %d}", val)
	b.emit([]string{res}, "constant", nil, tileAttr, ty)
	return res
}

func (b *tileBuilder) constI64(prefix string, val int64, shape []int64) string {
	res := b.ssa(prefix)
	b.emit([]string{res}, "constant", nil, fmt.Sprintf("{value = %d}", val), tileir.NewTile(shape, tileir.Int64))
	return res
}

func (b *tileBuilder) binOpF(opCode, lhs, rhs string, ty tileir.Type) string {
	res := b.ssa(opCode)
	b.emit([]string{res}, opCode, []string{lhs, rhs}, "{rounding_mode = nearest_even}", ty)
	return res
}

func (b *tileBuilder) binOpI(opCode, lhs, rhs string, ty tileir.Type) string {
	res := b.ssa(opCode)
	b.emit([]string{res}, opCode, []string{lhs, rhs}, "{overflow = no_signed_wrap}", ty)
	return res
}

func (b *tileBuilder) negF(x string, ty tileir.Type) string {
	res := b.ssa("negf")
	b.emit([]string{res}, "negf", []string{x}, "", ty)
	return res
}

func (b *tileBuilder) absF(x string, ty tileir.Type) string {
	res := b.ssa("absf")
	b.emit([]string{res}, "absf", []string{x}, "", ty)
	return res
}

func (b *tileBuilder) maxF(lhs, rhs string, ty tileir.Type) string {
	res := b.ssa("maxf")
	b.emit([]string{res}, "maxf", []string{lhs, rhs}, "", ty)
	return res
}

func (b *tileBuilder) minF(lhs, rhs string, ty tileir.Type) string {
	res := b.ssa("minf")
	b.emit([]string{res}, "minf", []string{lhs, rhs}, "", ty)
	return res
}

func (b *tileBuilder) cmpF(pred, lhs, rhs string, shape []int64) string {
	res := b.ssa("cmpf")
	ty := tileir.NewTile(shape, tileir.Int1)
	tileAttr := fmt.Sprintf("{comparison_predicate = %s, comparison_ordering = ordered}", pred)
	b.emit([]string{res}, "cmpf", []string{lhs, rhs}, tileAttr, ty)
	return res
}

func (b *tileBuilder) selectF(cond, tVal, fVal string, ty tileir.Type) string {
	res := b.ssa("sel")
	b.emit([]string{res}, "select", []string{cond, tVal, fVal}, "", ty)
	return res
}

// combineF32 emits combine ("addf" or "maxf") of lhs and rhs.
func (b *tileBuilder) combineF32(combine, lhs, rhs string, ty tileir.Type) string {
	if combine == "maxf" {
		return b.maxF(lhs, rhs, ty)
	}
	return b.binOpF(combine, lhs, rhs, ty)
}

// reduceF32 emits a cuda_tile.reduce of the rank-one f32 tile x over its
// one dimension to a tile<f32>. Its region folds with combine from
// identity, the reduction's identities attribute ("0e+00 : f32").
func (b *tileBuilder) reduceF32(x, combine, identity string) string {
	scalar := tileir.NewTile(nil, tileir.Float32)
	lhs, rhs := b.ssa("acc"), b.ssa("elem")
	outer := b.ops
	b.ops = nil
	r := b.combineF32(combine, lhs, rhs, scalar)
	b.emit(nil, "yield", []string{r}, "", nil)
	body := &tileir.RegionBlock{
		Args: []*tileir.Param{
			{Name: lhs, Type: scalar.String(), TypeVal: scalar},
			{Name: rhs, Type: scalar.String(), TypeVal: scalar},
		},
		Operations: b.ops,
	}
	b.ops = outer
	res := b.ssa("reduce")
	op := b.emit([]string{res}, "reduce", []string{x}, fmt.Sprintf("{dim = 0, identities = [%s]}", identity), scalar)
	op.Regions = []*tileir.Region{{Blocks: []*tileir.RegionBlock{body}}}
	return res
}

// forLoop emits a cuda_tile.for over 0, step, ... below n, as tile<i64>,
// whose iteration values start as init and have the given types. body
// emits one iteration, given the induction variable and the iteration
// values, and returns the values to continue with. forLoop returns the
// loop's results, one per iteration tileValue.
func (b *tileBuilder) forLoop(n, step int64, init []string, types []tileir.Type, body func(iv string, carried []string) []string) []string {
	i64 := tileir.NewTile(nil, tileir.Int64)
	lo, hi, st := b.constI64("lo", 0, nil), b.constI64("hi", n, nil), b.constI64("step", step, nil)
	iv := b.ssa("k0")
	args := []*tileir.Param{{Name: iv, Type: i64.String(), TypeVal: i64}}
	var carried, results []string
	for _, t := range types {
		v := b.ssa("iter")
		carried = append(carried, v)
		args = append(args, &tileir.Param{Name: v, Type: t.String(), TypeVal: t})
		results = append(results, b.ssa("for"))
	}
	outer := b.ops
	b.ops = nil
	b.emit(nil, "continue", body(iv, carried), "", nil)
	blk := &tileir.RegionBlock{Args: args, Operations: b.ops}
	b.ops = outer
	var ty tileir.Type = tileir.NewFunction(nil, types)
	if len(types) == 1 {
		ty = types[0]
	}
	op := b.emit(results, "for", append([]string{lo, hi, st}, init...), "", ty)
	op.Regions = []*tileir.Region{{Blocks: []*tileir.RegionBlock{blk}}}
	return results
}

func (b *tileBuilder) reshape(x string, dstTy tileir.Type) string {
	res := b.ssa("reshape")
	b.emit([]string{res}, "reshape", []string{x}, "", dstTy)
	return res
}

func (b *tileBuilder) broadcast(x string, dstTy tileir.Type) string {
	res := b.ssa("bcast")
	b.emit([]string{res}, "broadcast", []string{x}, "", dstTy)
	return res
}

func (b *tileBuilder) extiU64(x string, shape []int64) string {
	res := b.ssa("exti")
	ty := tileir.NewTile(shape, tileir.Int64)
	b.emit([]string{res}, "exti", []string{x}, "{signedness = unsigned}", ty)
	return res
}

func (b *tileBuilder) offsetPtr(basePtr, idxI64 string, shape []int64) string {
	ptrTileTy := tileir.NewTile(shape, tileir.NewPointer(tileir.Float32))
	baseTile := basePtr
	if len(shape) > 0 {
		if len(shape) == 1 && shape[0] == 1 {
			baseTile = b.reshape(basePtr, ptrTileTy)
		} else {
			r1 := b.reshape(basePtr, tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float32)))
			baseTile = b.broadcast(r1, ptrTileTy)
		}
	}
	res := b.ssa("ptr")
	b.emit([]string{res}, "offset", []string{baseTile, idxI64}, "", ptrTileTy)
	return res
}

func (b *tileBuilder) loadTile(ptrTile, tokIn string, shape []int64) (string, string) {
	val := b.ssa("ld")
	tokOut := b.ssa("tok")
	ty := tileir.NewTile(shape, tileir.Float32)
	tupleTy := tileir.NewFunction(nil, []tileir.Type{ty, tileir.Token})
	b.emit([]string{val, tokOut}, "load_ptr_tko", []string{ptrTile, tokIn}, "{memory_ordering_semantics = weak}", tupleTy)
	return val, tokOut
}

func (b *tileBuilder) storeTile(ptrTile, val, tokIn string, shape []int64) string {
	tokOut := b.ssa("tok")
	_ = shape
	b.emit([]string{tokOut}, "store_ptr_tko", []string{ptrTile, val, tokIn}, "{memory_ordering_semantics = weak}", tileir.Token)
	return tokOut
}

// loadMasked loads the lanes of ptrTile where mask is set and pad elsewhere.
func (b *tileBuilder) loadMasked(ptrTile, mask, pad, tokIn string, shape []int64) (string, string) {
	val := b.ssa("ld")
	tokOut := b.ssa("tok")
	ty := tileir.NewTile(shape, tileir.Float32)
	tupleTy := tileir.NewFunction(nil, []tileir.Type{ty, tileir.Token})
	b.emit([]string{val, tokOut}, "load_ptr_tko", []string{ptrTile, mask, pad, tokIn}, "{memory_ordering_semantics = weak}", tupleTy)
	return val, tokOut
}

// storeMasked stores the lanes of val where mask is set.
func (b *tileBuilder) storeMasked(ptrTile, val, mask, tokIn string) string {
	tokOut := b.ssa("tok")
	b.emit([]string{tokOut}, "store_ptr_tko", []string{ptrTile, val, mask, tokIn}, "{memory_ordering_semantics = weak}", tileir.Token)
	return tokOut
}

// emitExp emits cuda_tile.exp with full rounding.
func (b *tileBuilder) emitExp(x string, shape []int64) string {
	res := b.ssa("exp")
	b.emit([]string{res}, "exp", []string{x}, "{rounding_mode = full}", tileir.NewTile(shape, tileir.Float32))
	return res
}

// emitRsqrt emits cuda_tile.rsqrt.
func (b *tileBuilder) emitRsqrt(x string, shape []int64) string {
	res := b.ssa("rsqrt")
	b.emit([]string{res}, "rsqrt", []string{x}, "", tileir.NewTile(shape, tileir.Float32))
	return res
}

func (b *tileBuilder) emitSigmoid(x string, shape []int64) string {
	ty := tileir.NewTile(shape, tileir.Float32)
	nx := b.negF(x, ty)
	ex := b.emitExp(nx, shape)
	cOne := b.constF32("one", 1.0, shape)
	den := b.binOpF("addf", cOne, ex, ty)
	return b.binOpF("divf", cOne, den, ty)
}

func (b *tileBuilder) emitSiLU(x string, shape []int64) string {
	ty := tileir.NewTile(shape, tileir.Float32)
	sig := b.emitSigmoid(x, shape)
	return b.binOpF("mulf", x, sig, ty)
}

func (b *tileBuilder) emitLambda(l lambda, args []string, shape []int64) (string, error) {
	if l.root == nil {
		if len(args) == 0 {
			return b.constF32("zero", 0, shape), nil
		}
		return args[0], nil
	}
	ty := tileir.NewTile(shape, tileir.Float32)
	var walk func(n *tileLambdaNode) (string, error)
	walk = func(n *tileLambdaNode) (string, error) {
		switch n.op {
		case "$":
			if n.arg < 0 || n.arg >= len(args) {
				return "", fmt.Errorf("tileirlower: lambda arg $%d out of range (have %d)", n.arg, len(args))
			}
			return args[n.arg], nil
		case "#":
			return b.constF32("lit", n.tileValue, shape), nil
		}
		var kids []string
		for _, k := range n.kids {
			kv, err := walk(k)
			if err != nil {
				return "", err
			}
			kids = append(kids, kv)
		}
		switch n.op {
		case "add":
			return b.binOpF("addf", kids[0], kids[1], ty), nil
		case "sub":
			return b.binOpF("subf", kids[0], kids[1], ty), nil
		case "mul":
			return b.binOpF("mulf", kids[0], kids[1], ty), nil
		case "div":
			return b.binOpF("divf", kids[0], kids[1], ty), nil
		case "max":
			return b.maxF(kids[0], kids[1], ty), nil
		case "min":
			return b.minF(kids[0], kids[1], ty), nil
		case "neg":
			return b.negF(kids[0], ty), nil
		case "abs":
			return b.absF(kids[0], ty), nil
		case "recip":
			one := b.constF32("one", 1.0, shape)
			return b.binOpF("divf", one, kids[0], ty), nil
		case "rsqrt":
			return b.emitRsqrt(kids[0], shape), nil
		case "sqrt":
			rs := b.emitRsqrt(kids[0], shape)
			return b.binOpF("mulf", kids[0], rs, ty), nil
		case "exp":
			return b.emitExp(kids[0], shape), nil
		case "sigmoid":
			return b.emitSigmoid(kids[0], shape), nil
		case "silu":
			return b.emitSiLU(kids[0], shape), nil
		default:
			return "", fmt.Errorf("tileirlower: unsupported lambda op %q in TileIR lowering", n.op)
		}
	}
	return walk(l.root)
}

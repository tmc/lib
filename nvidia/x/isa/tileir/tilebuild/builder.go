package tilebuild

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// A Builder accumulates the operations of one function body.
// The zero value is an empty builder ready to use.
type Builder struct {
	ops  []*tileir.Operation
	next int
}

// Ops returns the operations emitted so far, in order.
func (b *Builder) Ops() []*tileir.Operation { return b.ops }

// Len returns the number of operations emitted so far, not counting those
// inside regions.
func (b *Builder) Len() int { return len(b.ops) }

// Param returns a function parameter named name, which must start with %.
func Param(name string, ty tileir.Type) *tileir.Param {
	return &tileir.Param{Name: name, Type: ty.String(), TypeVal: ty}
}

// MakeToken emits cuda_tile.make_token and returns the token, the start
// of a function's memory ordering.
func (b *Builder) MakeToken() string {
	tok := b.Name("tok")
	b.Emit([]string{tok}, "make_token", nil, "", tileir.Token)
	return tok
}

// BlockID emits cuda_tile.get_tile_block_id and returns the three scalar
// i32 coordinates of the running tile block in the launch grid.
func (b *Builder) BlockID() (x, y, z string) {
	i32 := tileir.NewTile(nil, tileir.Int32)
	x, y, z = b.Name("bx"), b.Name("by"), b.Name("bz")
	b.Emit([]string{x, y, z}, "get_tile_block_id", nil, "", tileir.NewFunction(nil, []tileir.Type{i32, i32, i32}))
	return x, y, z
}

// Iota emits cuda_tile.iota: the i64 tile 0, 1, ..., n-1.
func (b *Builder) Iota(n int64) string {
	res := b.Name("iota")
	b.Emit([]string{res}, "iota", nil, "", tileir.NewTile([]int64{n}, tileir.Int64))
	return res
}

// Return emits cuda_tile.return, which ends a function body.
func (b *Builder) Return() {
	b.Emit(nil, "return", nil, "", nil)
}

// Name returns a new SSA value name, such as %prefix_3, unique in b.
func (b *Builder) Name(prefix string) string {
	id := b.next
	b.next++
	return fmt.Sprintf("%%%s_%d", prefix, id)
}

// Emit appends an operation built from its fields, adding the cuda_tile.
// prefix to opCode if it has none. Its text is printed
// from the same fields ([tileir.Operation.String]), so text and bytecode
// cannot disagree.
func (b *Builder) Emit(results []string, opCode string, operands []string, attrStr string, ty tileir.Type) *tileir.Operation {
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

// ConstF32 emits an f32 constant tile of the given shape, every element val.
func (b *Builder) ConstF32(prefix string, val float32, shape []int64) string {
	res := b.Name(prefix)
	ty := tileir.NewTile(shape, tileir.Float32)
	valStr := strconv.FormatFloat(float64(val), 'e', 8, 32)
	if val == float32(int32(val)) && math.Abs(float64(val)) < 1e6 {
		valStr = fmt.Sprintf("%.1f", val)
	}
	attr := fmt.Sprintf("{value = %s}", valStr)
	b.Emit([]string{res}, "constant", nil, attr, ty)
	return res
}

// ConstF64 emits an f64 constant tile of the given shape, every element val.
func (b *Builder) ConstF64(prefix string, val float64, shape []int64) string {
	res := b.Name(prefix)
	ty := tileir.NewTile(shape, tileir.Float64)
	valStr := fmt.Sprintf("%.1f", val)
	attr := fmt.Sprintf("{value = %s}", valStr)
	b.Emit([]string{res}, "constant", nil, attr, ty)
	return res
}

// ConstI32 emits an i32 constant tile of the given shape, every element val.
func (b *Builder) ConstI32(prefix string, val int, shape []int64) string {
	res := b.Name(prefix)
	ty := tileir.NewTile(shape, tileir.Int32)
	attr := fmt.Sprintf("{value = %d}", val)
	b.Emit([]string{res}, "constant", nil, attr, ty)
	return res
}

// ConstI64 emits an i64 constant tile of the given shape, every element val.
func (b *Builder) ConstI64(prefix string, val int64, shape []int64) string {
	res := b.Name(prefix)
	b.Emit([]string{res}, "constant", nil, fmt.Sprintf("{value = %d}", val), tileir.NewTile(shape, tileir.Int64))
	return res
}

// BinaryF emits the floating-point binary operation opCode, such as
// "addf", "subf", "mulf" or "divf", rounding to nearest even.
func (b *Builder) BinaryF(opCode, lhs, rhs string, ty tileir.Type) string {
	res := b.Name(opCode)
	b.Emit([]string{res}, opCode, []string{lhs, rhs}, "{rounding_mode = nearest_even}", ty)
	return res
}

// BinaryI emits the integer binary operation opCode, such as "addi" or
// "muli", asserting no signed wrap.
func (b *Builder) BinaryI(opCode, lhs, rhs string, ty tileir.Type) string {
	res := b.Name(opCode)
	b.Emit([]string{res}, opCode, []string{lhs, rhs}, "{overflow = no_signed_wrap}", ty)
	return res
}

// NegF emits cuda_tile.negf.
func (b *Builder) NegF(x string, ty tileir.Type) string {
	res := b.Name("negf")
	b.Emit([]string{res}, "negf", []string{x}, "", ty)
	return res
}

// AbsF emits cuda_tile.absf.
func (b *Builder) AbsF(x string, ty tileir.Type) string {
	res := b.Name("absf")
	b.Emit([]string{res}, "absf", []string{x}, "", ty)
	return res
}

// MaxF emits cuda_tile.maxf.
func (b *Builder) MaxF(lhs, rhs string, ty tileir.Type) string {
	res := b.Name("maxf")
	b.Emit([]string{res}, "maxf", []string{lhs, rhs}, "", ty)
	return res
}

// MinF emits cuda_tile.minf.
func (b *Builder) MinF(lhs, rhs string, ty tileir.Type) string {
	res := b.Name("minf")
	b.Emit([]string{res}, "minf", []string{lhs, rhs}, "", ty)
	return res
}

// CmpF emits an ordered cuda_tile.cmpf with predicate pred, such as
// "less_than", producing an i1 tile of the given shape.
func (b *Builder) CmpF(pred, lhs, rhs string, shape []int64) string {
	res := b.Name("cmpf")
	ty := tileir.NewTile(shape, tileir.Int1)
	attr := fmt.Sprintf("{comparison_predicate = %s, comparison_ordering = ordered}", pred)
	b.Emit([]string{res}, "cmpf", []string{lhs, rhs}, attr, ty)
	return res
}

// Select emits cuda_tile.select: tVal where cond is set and fVal elsewhere.
func (b *Builder) Select(cond, tVal, fVal string, ty tileir.Type) string {
	res := b.Name("sel")
	b.Emit([]string{res}, "select", []string{cond, tVal, fVal}, "", ty)
	return res
}

// CombineF32 emits combine ("addf" or "maxf") of lhs and rhs.
func (b *Builder) CombineF32(combine, lhs, rhs string, ty tileir.Type) string {
	if combine == "maxf" {
		return b.MaxF(lhs, rhs, ty)
	}
	return b.BinaryF(combine, lhs, rhs, ty)
}

// ReduceF32 emits a cuda_tile.reduce of the rank-one f32 tile x over its
// one dimension to a tile<f32>. Its region folds with combine from
// identity, the reduction's identities attribute ("0e+00 : f32").
func (b *Builder) ReduceF32(x, combine, identity string) string {
	scalar := tileir.NewTile(nil, tileir.Float32)
	lhs, rhs := b.Name("acc"), b.Name("elem")
	outer := b.ops
	b.ops = nil
	r := b.CombineF32(combine, lhs, rhs, scalar)
	b.Emit(nil, "yield", []string{r}, "", nil)
	body := &tileir.RegionBlock{
		Args: []*tileir.Param{
			{Name: lhs, Type: scalar.String(), TypeVal: scalar},
			{Name: rhs, Type: scalar.String(), TypeVal: scalar},
		},
		Operations: b.ops,
	}
	b.ops = outer
	res := b.Name("reduce")
	op := b.Emit([]string{res}, "reduce", []string{x}, fmt.Sprintf("{dim = 0, identities = [%s]}", identity), scalar)
	op.Regions = []*tileir.Region{{Blocks: []*tileir.RegionBlock{body}}}
	return res
}

// For emits a cuda_tile.for over 0, step, ... below n, as tile<i64>,
// whose iteration values start as init and have the given types. body
// emits one iteration, given the induction variable and the iteration
// values, and returns the values to continue with. forLoop returns the
// loop's results, one per iteration value.
func (b *Builder) For(n, step int64, init []string, types []tileir.Type, body func(iv string, carried []string) []string) []string {
	i64 := tileir.NewTile(nil, tileir.Int64)
	lo, hi, st := b.ConstI64("lo", 0, nil), b.ConstI64("hi", n, nil), b.ConstI64("step", step, nil)
	iv := b.Name("k0")
	args := []*tileir.Param{{Name: iv, Type: i64.String(), TypeVal: i64}}
	var carried, results []string
	for _, t := range types {
		v := b.Name("iter")
		carried = append(carried, v)
		args = append(args, &tileir.Param{Name: v, Type: t.String(), TypeVal: t})
		results = append(results, b.Name("for"))
	}
	outer := b.ops
	b.ops = nil
	b.Emit(nil, "continue", body(iv, carried), "", nil)
	blk := &tileir.RegionBlock{Args: args, Operations: b.ops}
	b.ops = outer
	var ty tileir.Type = tileir.NewFunction(nil, types)
	if len(types) == 1 {
		ty = types[0]
	}
	op := b.Emit(results, "for", append([]string{lo, hi, st}, init...), "", ty)
	op.Regions = []*tileir.Region{{Blocks: []*tileir.RegionBlock{blk}}}
	return results
}

// Reshape emits cuda_tile.reshape of x to dstTy.
func (b *Builder) Reshape(x string, dstTy tileir.Type) string {
	res := b.Name("reshape")
	b.Emit([]string{res}, "reshape", []string{x}, "", dstTy)
	return res
}

// Broadcast emits cuda_tile.broadcast of x to dstTy.
func (b *Builder) Broadcast(x string, dstTy tileir.Type) string {
	res := b.Name("bcast")
	b.Emit([]string{res}, "broadcast", []string{x}, "", dstTy)
	return res
}

// ExtendU64 emits cuda_tile.exti zero-extending the integer tile x to i64.
func (b *Builder) ExtendU64(x string, shape []int64) string {
	res := b.Name("exti")
	ty := tileir.NewTile(shape, tileir.Int64)
	b.Emit([]string{res}, "exti", []string{x}, "{signedness = unsigned}", ty)
	return res
}

// OffsetPtr emits the pointers basePtr+idxI64 as a tile of the given
// shape. basePtr is a scalar pointer to f32, reshaped and broadcast to
// shape first; idxI64 is an i64 tile of that shape counting elements.
func (b *Builder) OffsetPtr(basePtr, idxI64 string, shape []int64) string {
	ptrTileTy := tileir.NewTile(shape, tileir.NewPointer(tileir.Float32))
	baseTile := basePtr
	if len(shape) > 0 {
		if len(shape) == 1 && shape[0] == 1 {
			baseTile = b.Reshape(basePtr, ptrTileTy)
		} else {
			r1 := b.Reshape(basePtr, tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float32)))
			baseTile = b.Broadcast(r1, ptrTileTy)
		}
	}
	res := b.Name("ptr")
	b.Emit([]string{res}, "offset", []string{baseTile, idxI64}, "", ptrTileTy)
	return res
}

// Load emits cuda_tile.load_ptr_tko of an f32 tile of the given shape
// through ptrTile, ordered after tokIn. It returns the tile and the new
// token.
func (b *Builder) Load(ptrTile, tokIn string, shape []int64) (string, string) {
	val := b.Name("ld")
	tokOut := b.Name("tok")
	ty := tileir.NewTile(shape, tileir.Float32)
	tupleTy := tileir.NewFunction(nil, []tileir.Type{ty, tileir.Token})
	b.Emit([]string{val, tokOut}, "load_ptr_tko", []string{ptrTile, tokIn}, "{memory_ordering_semantics = weak}", tupleTy)
	return val, tokOut
}

// Store emits cuda_tile.store_ptr_tko of val through ptrTile, ordered
// after tokIn, and returns the new token.
func (b *Builder) Store(ptrTile, val, tokIn string) string {
	tokOut := b.Name("tok")
	b.Emit([]string{tokOut}, "store_ptr_tko", []string{ptrTile, val, tokIn}, "{memory_ordering_semantics = weak}", tileir.Token)
	return tokOut
}

// LoadMasked loads the lanes of ptrTile where mask is set and pad elsewhere.
func (b *Builder) LoadMasked(ptrTile, mask, pad, tokIn string, shape []int64) (string, string) {
	val := b.Name("ld")
	tokOut := b.Name("tok")
	ty := tileir.NewTile(shape, tileir.Float32)
	tupleTy := tileir.NewFunction(nil, []tileir.Type{ty, tileir.Token})
	b.Emit([]string{val, tokOut}, "load_ptr_tko", []string{ptrTile, mask, pad, tokIn}, "{memory_ordering_semantics = weak}", tupleTy)
	return val, tokOut
}

// StoreMasked stores the lanes of val where mask is set.
func (b *Builder) StoreMasked(ptrTile, val, mask, tokIn string) string {
	tokOut := b.Name("tok")
	b.Emit([]string{tokOut}, "store_ptr_tko", []string{ptrTile, val, mask, tokIn}, "{memory_ordering_semantics = weak}", tileir.Token)
	return tokOut
}

// Exp emits cuda_tile.exp with full rounding.
func (b *Builder) Exp(x string, shape []int64) string {
	res := b.Name("exp")
	b.Emit([]string{res}, "exp", []string{x}, "{rounding_mode = full}", tileir.NewTile(shape, tileir.Float32))
	return res
}

// Rsqrt emits cuda_tile.rsqrt.
func (b *Builder) Rsqrt(x string, shape []int64) string {
	res := b.Name("rsqrt")
	b.Emit([]string{res}, "rsqrt", []string{x}, "", tileir.NewTile(shape, tileir.Float32))
	return res
}

// Sigmoid emits 1/(1+exp(-x)).
func (b *Builder) Sigmoid(x string, shape []int64) string {
	ty := tileir.NewTile(shape, tileir.Float32)
	nx := b.NegF(x, ty)
	ex := b.Exp(nx, shape)
	cOne := b.ConstF32("one", 1.0, shape)
	den := b.BinaryF("addf", cOne, ex, ty)
	return b.BinaryF("divf", cOne, den, ty)
}

// SiLU emits x*sigmoid(x).
func (b *Builder) SiLU(x string, shape []int64) string {
	ty := tileir.NewTile(shape, tileir.Float32)
	sig := b.Sigmoid(x, shape)
	return b.BinaryF("mulf", x, sig, ty)
}

package lower

import (
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// stripComments returns a copy of mod built from its structured fields only:
// no comments, no debug locations, no block lists and no Operation.Raw text,
// which the printer prefers to the fields the encoder reads. Every check in
// this package sees the stripped module, so nothing but operations can
// carry meaning into a verdict.
func stripComments(mod *tileir.Module) (*tileir.Module, error) {
	if mod == nil {
		return nil, errors.New("tileirlower: nil tileir module")
	}
	out := &tileir.Module{Name: mod.Name, Producer: mod.Producer}
	for _, fn := range mod.Functions {
		if fn == nil {
			return nil, errors.New("tileirlower: nil function")
		}
		c := &tileir.Function{Name: fn.Name, Entry: fn.Entry, Returns: slices.Clone(fn.Returns)}
		for _, p := range fn.Params {
			cp := *p
			c.Params = append(c.Params, &cp)
		}
		for _, op := range fn.Operations {
			sop, err := stripOp(op)
			if err != nil {
				return nil, err
			}
			c.Operations = append(c.Operations, sop)
		}
		out.Functions = append(out.Functions, c)
	}
	return out, nil
}

// evalModule runs the first function of mod once per block of grid.
//
// It strips comments, encodes the module to bytecode (the encoder checks
// it against the cuda-tile operation table, [tileir.Module.CheckOpTable]),
// decodes the bytecode and interprets the decoded operations. It therefore sees exactly the operations tileiras
// would be given, and nothing else: no comment, tileValue name or Go-side
// description of the kernel. bufs maps parameter names, without the leading
// %, to FP32 buffers; stores write into them. A scalar f32 parameter takes
// its value from a one-element buffer. evalBuffers is the same for
// buffers of any element type.
//
// The interpreter is a debugging aid and a check of the module against an
// independent reference. It is not itself a reference.
func evalModule(mod *tileir.Module, grid [3]int, bufs map[string][]float32) error {
	typed := make(map[string]any, len(bufs))
	for name, buf := range bufs {
		typed[name] = buf
	}
	return evalBuffers(mod, grid, typed)
}

// evalBuffers is evalModule for buffers of any element type; see
// [EvalBuffers] and newBuffer.
func evalBuffers(mod *tileir.Module, grid [3]int, bufs map[string]any) error {
	stripped, err := stripComments(mod)
	if err != nil {
		return err
	}
	if len(stripped.Functions) == 0 {
		return errors.New("tileirlower: module has no functions")
	}
	params := stripped.Functions[0].Params
	data, err := stripped.EncodeBytecode()
	if err != nil {
		return fmt.Errorf("tileirlower: encode: %w", err)
	}
	bm, err := tileir.DecodeBytecodeBytes(data)
	if err != nil {
		return fmt.Errorf("tileirlower: decode: %w", err)
	}
	if len(bm.Functions) == 0 {
		return errors.New("tileirlower: decoded module has no functions")
	}
	fn := bm.Functions[0]
	if fn.BodyDecodeError != nil {
		return fmt.Errorf("tileirlower: decode body: %w", fn.BodyDecodeError)
	}
	sig, ok := fn.Signature.(*tileir.FunctionType)
	if !ok || len(sig.Inputs) != len(params) {
		return errors.New("tileirlower: decoded signature disagrees with parameters")
	}
	in := &interp{}
	for i, p := range params {
		name := strings.TrimPrefix(p.Name, "%")
		data, ok := bufs[name]
		if !ok {
			return fmt.Errorf("tileirlower: no buffer for parameter %s", p.Name)
		}
		tt, ok := sig.Inputs[i].(*tileir.TileType)
		if !ok || len(tt.Shape) != 0 {
			return fmt.Errorf("tileirlower: parameter %s is not a scalar", p.Name)
		}
		elem := tt.ElementType
		pt, pointer := elem.(*tileir.PointerType)
		if pointer {
			elem = pt.Pointee
		}
		buf, err := newBuffer(data, elem.Kind())
		if err != nil {
			return fmt.Errorf("tileirlower: parameter %s: %w", p.Name, err)
		}
		in.bufs = append(in.bufs, buf)
		if pointer {
			in.params = append(in.params, &tileValue{typ: tt, ptr: []ptrRef{{buf: i}}})
			continue
		}
		// A scalar parameter takes its value from a one-element buffer.
		if buf.len() != 1 {
			return fmt.Errorf("tileirlower: scalar parameter %s needs a one-element buffer, got %d", p.Name, buf.len())
		}
		v := newValue(tt)
		buf.load(v, 0, 0)
		in.params = append(in.params, v)
	}
	for z := 0; z < grid[2]; z++ {
		for y := 0; y < grid[1]; y++ {
			for x := 0; x < grid[0]; x++ {
				if err := in.run(fn.Operations, [3]int{x, y, z}); err != nil {
					return fmt.Errorf("tileirlower: block (%d,%d,%d): %w", x, y, z, err)
				}
			}
		}
	}
	return nil
}

type ptrRef struct {
	buf int
	off int64
}

// A tileValue is a tile. Exactly one of f, i and ptr holds its elements, chosen
// by the element type; a token has none.
type tileValue struct {
	typ *tileir.TileType // nil for a token
	f   []float64
	i   []int64
	ptr []ptrRef
}

func (v *tileValue) kind() tileir.TypeKind {
	if v.typ == nil {
		return tileir.KindToken
	}
	return v.typ.ElementType.Kind()
}

type interp struct {
	params []*tileValue
	bufs   []*buffer
}

func elements(t *tileir.TileType) int {
	n := 1
	for _, d := range t.Shape {
		n *= int(d)
	}
	return n
}

func isFloat(k tileir.TypeKind) bool {
	switch k {
	case tileir.KindFloat16, tileir.KindBFloat16, tileir.KindFloat32, tileir.KindFloat64:
		return true
	}
	return false
}

func intBits(k tileir.TypeKind) uint {
	switch k {
	case tileir.KindInt1:
		return 1
	case tileir.KindInt8:
		return 8
	case tileir.KindInt16:
		return 16
	case tileir.KindInt32:
		return 32
	case tileir.KindInt64:
		return 64
	}
	return 0
}

// wrap reduces v to a signed integer of the given width.
func wrap(v int64, bits uint) int64 {
	if bits == 64 {
		return v
	}
	if bits == 1 {
		return v & 1
	}
	shift := 64 - bits
	return v << shift >> shift
}

func unsigned(v int64, bits uint) uint64 {
	if bits == 64 {
		return uint64(v)
	}
	return uint64(v) & (1<<bits - 1)
}

// round returns f rounded to nearest even in the floating-point type k.
func round(k tileir.TypeKind, f float64) float64 {
	switch k {
	case tileir.KindFloat32:
		return float64(float32(f))
	case tileir.KindFloat16:
		return float64(cuda.F16frombits(cuda.F16bits(oddFloat32(f))))
	case tileir.KindBFloat16:
		return float64(cuda.BF16frombits(cuda.BF16bits(oddFloat32(f))))
	}
	return f
}

func tileAttr(op *tileir.Operation, name string) string {
	a := strings.TrimSpace(op.Attributes)
	a = strings.TrimSuffix(strings.TrimPrefix(a, "{"), "}")
	for _, field := range tileir.SplitOperands(a) {
		k, v, ok := strings.Cut(field, "=")
		if !ok {
			if strings.TrimSpace(field) == name {
				return "unit"
			}
			continue
		}
		if strings.TrimSpace(k) == name {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

func resultTypes(op *tileir.Operation) []tileir.Type {
	if ft, ok := op.TypeVal.(*tileir.FunctionType); ok {
		return ft.Results
	}
	if op.TypeVal == nil {
		return nil
	}
	return []tileir.Type{op.TypeVal}
}

func (in *interp) run(ops []*tileir.Operation, block [3]int) error {
	env := make(map[string]*tileValue)
	for i, p := range in.params {
		env[fmt.Sprintf("%%arg%d", i)] = p
	}
	for idx, op := range ops {
		args := make([]*tileValue, len(op.Operands))
		for i, name := range op.Operands {
			v, ok := env[name]
			if !ok {
				return fmt.Errorf("op %d %s: undefined operand %s", idx, op.OpCode, name)
			}
			args[i] = v
		}
		types := resultTypes(op)
		results, err := in.apply(op, args, types, env, block)
		if err != nil {
			return fmt.Errorf("op %d %s: %w", idx, op.OpCode, err)
		}
		if strings.TrimPrefix(op.OpCode, "cuda_tile.") == "return" {
			return nil
		}
		if len(results) != len(op.Results) {
			return fmt.Errorf("op %d %s: %d results, want %d", idx, op.OpCode, len(results), len(op.Results))
		}
		for i, r := range op.Results {
			env[r] = results[i]
		}
	}
	return errors.New("function has no return")
}

func tileOf(t tileir.Type) (*tileir.TileType, error) {
	tt, ok := t.(*tileir.TileType)
	if !ok || tt == nil {
		return nil, fmt.Errorf("result type %v is not a tile", t)
	}
	return tt, nil
}

func newValue(t *tileir.TileType) *tileValue {
	v := &tileValue{typ: t}
	n := elements(t)
	switch k := t.ElementType.Kind(); {
	case k == tileir.KindPointer:
		v.ptr = make([]ptrRef, n)
	case isFloat(k):
		v.f = make([]float64, n)
	default:
		v.i = make([]int64, n)
	}
	return v
}

func (in *interp) step(op *tileir.Operation, args []*tileValue, types []tileir.Type, block [3]int) ([]*tileValue, error) {
	name := strings.TrimPrefix(op.OpCode, "cuda_tile.")
	switch name {
	case "return":
		return nil, nil
	case "make_token", "join_tokens":
		return []*tileValue{{}}, nil
	case "get_tile_block_id":
		var out []*tileValue
		for i, t := range types {
			tt, err := tileOf(t)
			if err != nil {
				return nil, err
			}
			v := newValue(tt)
			v.i[0] = int64(block[i])
			out = append(out, v)
		}
		return out, nil
	}
	if len(types) == 0 {
		return nil, fmt.Errorf("operation %s has no result type", name)
	}
	rt, err := tileOf(types[0])
	if err != nil && name != "store_ptr_tko" {
		return nil, err
	}
	switch name {
	case "constant":
		return one(constant(op, rt))
	case "iota":
		v := newValue(rt)
		for i := range v.i {
			v.i[i] = int64(i)
		}
		return []*tileValue{v}, nil
	case "reshape":
		if elements(rt) != elements(args[0].typ) {
			return nil, fmt.Errorf("reshape changes element count")
		}
		v := *args[0]
		v.typ = rt
		return []*tileValue{&v}, nil
	case "broadcast":
		return one(broadcast(args[0], rt))
	case "exti":
		v := newValue(rt)
		bits := intBits(args[0].kind())
		signed := tileAttr(op, "signedness") == "signed"
		for i, x := range args[0].i {
			switch {
			case !signed:
				v.i[i] = int64(unsigned(x, bits))
			case bits == 1:
				v.i[i] = -x // an i1 is held as 0 or 1
			default:
				v.i[i] = x
			}
		}
		return []*tileValue{v}, nil
	case "trunci", "divi", "maxi", "mini", "negi", "absi", "itof", "ftoi", "bitcast":
		return one(typedStep(name, op, args, rt))
	case "addi", "subi", "muli":
		v := newValue(rt)
		bits := intBits(rt.ElementType.Kind())
		noSignedWrap := strings.Contains(tileAttr(op, "overflow"), "signed_wrap") || tileAttr(op, "overflow") == "no_wrap"
		for i := range v.i {
			a, b := args[0].i[i], args[1].i[i]
			var r int64
			switch name {
			case "addi":
				r = a + b
			case "subi":
				r = a - b
			case "muli":
				r = a * b
			}
			w := wrap(r, bits)
			if noSignedWrap && w != r {
				return nil, fmt.Errorf("signed overflow in %s: %d", name, r)
			}
			v.i[i] = w
		}
		return []*tileValue{v}, nil
	case "andi", "ori", "xori":
		v := newValue(rt)
		bits := intBits(rt.ElementType.Kind())
		for i := range v.i {
			a, b := unsigned(args[0].i[i], bits), unsigned(args[1].i[i], bits)
			var r uint64
			switch name {
			case "andi":
				r = a & b
			case "ori":
				r = a | b
			case "xori":
				r = a ^ b
			}
			v.i[i] = int64(r)
		}
		return []*tileValue{v}, nil
	case "cmpi":
		v := newValue(rt)
		bits := intBits(args[0].kind())
		pred, sign := tileAttr(op, "comparison_predicate"), tileAttr(op, "signedness")
		for i := range v.i {
			a, b := args[0].i[i], args[1].i[i]
			var lt, eq bool
			if sign == "unsigned" {
				ua, ub := unsigned(a, bits), unsigned(b, bits)
				lt, eq = ua < ub, ua == ub
			} else {
				lt, eq = a < b, a == b
			}
			r, err := compare(pred, lt, eq)
			if err != nil {
				return nil, err
			}
			v.i[i] = b2i(r)
		}
		return []*tileValue{v}, nil
	case "cmpf":
		v := newValue(rt)
		pred, ordered := tileAttr(op, "comparison_predicate"), tileAttr(op, "comparison_ordering") == "ordered"
		for i := range v.i {
			a, b := args[0].f[i], args[1].f[i]
			if math.IsNaN(a) || math.IsNaN(b) {
				v.i[i] = b2i(!ordered)
				continue
			}
			r, err := compare(pred, a < b, a == b)
			if err != nil {
				return nil, err
			}
			v.i[i] = b2i(r)
		}
		return []*tileValue{v}, nil
	case "select":
		c, t, f := args[0], args[1], args[2]
		v := newValue(rt)
		for i := range c.i {
			pick := f
			if c.i[i] != 0 {
				pick = t
			}
			switch {
			case v.f != nil:
				v.f[i] = pick.f[i]
			case v.ptr != nil:
				v.ptr[i] = pick.ptr[i]
			default:
				v.i[i] = pick.i[i]
			}
		}
		return []*tileValue{v}, nil
	case "offset":
		v := newValue(rt)
		for i := range v.ptr {
			v.ptr[i] = ptrRef{buf: args[0].ptr[i].buf, off: args[0].ptr[i].off + args[1].i[i]}
		}
		return []*tileValue{v}, nil
	case "load_ptr_tko":
		return in.load(args, rt)
	case "store_ptr_tko":
		return in.store(args)
	case "addf", "subf", "mulf", "divf", "maxf", "minf":
		v := newValue(rt)
		k := rt.ElementType.Kind()
		nanProp := tileAttr(op, "propagate_nan") != ""
		for i := range v.f {
			a, b := args[0].f[i], args[1].f[i]
			var r float64
			switch name {
			case "addf":
				r = a + b
			case "subf":
				r = a - b
			case "mulf":
				r = a * b
			case "divf":
				r = a / b
			case "maxf", "minf":
				switch {
				case math.IsNaN(a) || math.IsNaN(b):
					r = math.NaN()
					if !nanProp && !math.IsNaN(a) {
						r = a
					} else if !nanProp && !math.IsNaN(b) {
						r = b
					}
				case name == "maxf":
					r = math.Max(a, b)
				default:
					r = math.Min(a, b)
				}
			}
			v.f[i] = round(k, r)
		}
		return []*tileValue{v}, nil
	case "negf", "absf", "exp", "rsqrt":
		v := newValue(rt)
		k := rt.ElementType.Kind()
		for i, a := range args[0].f {
			var r float64
			switch name {
			case "negf":
				r = -a
			case "absf":
				r = math.Abs(a)
			case "exp":
				r = math.Exp(a)
			case "rsqrt":
				r = 1 / math.Sqrt(a)
			}
			v.f[i] = round(k, r)
		}
		return []*tileValue{v}, nil
	case "ftof":
		v := newValue(rt)
		k := rt.ElementType.Kind()
		for i, a := range args[0].f {
			v.f[i] = round(k, a)
		}
		return []*tileValue{v}, nil
	case "mmaf":
		return one(mmaf(args[0], args[1], args[2], rt))
	}
	return nil, fmt.Errorf("no interpretation for %s", op.OpCode)
}

func one(v *tileValue, err error) ([]*tileValue, error) {
	if err != nil {
		return nil, err
	}
	return []*tileValue{v}, nil
}

func b2i(b bool) int64 {
	if b {
		return 1
	}
	return 0
}

func compare(pred string, lt, eq bool) (bool, error) {
	switch pred {
	case "equal":
		return eq, nil
	case "not_equal":
		return !eq, nil
	case "less_than":
		return lt, nil
	case "less_than_or_equal":
		return lt || eq, nil
	case "greater_than":
		return !lt && !eq, nil
	case "greater_than_or_equal":
		return !lt, nil
	}
	return false, fmt.Errorf("unknown comparison predicate %q", pred)
}

// constant decodes the dense payload that the bytecode decoder prints:
// tileValue = dense<"0x...">, either one element (a splat) or every element.
func constant(op *tileir.Operation, t *tileir.TileType) (*tileValue, error) {
	text := tileAttr(op, "value")
	if !strings.HasPrefix(text, `dense<"0x`) || !strings.HasSuffix(text, `">`) {
		return nil, fmt.Errorf("constant payload %q is not dense hexadecimal", text)
	}
	raw, err := hex.DecodeString(text[len(`dense<"0x`) : len(text)-2])
	if err != nil {
		return nil, fmt.Errorf("constant payload: %v", err)
	}
	v := newValue(t)
	n := elements(t)
	k := t.ElementType.Kind()
	if k == tileir.KindInt1 {
		for i := range n {
			switch {
			case len(raw) == 1 && (raw[0] == 0 || raw[0] == 0xff):
				v.i[i] = int64(raw[0] & 1)
			case i/8 < len(raw):
				v.i[i] = int64(raw[i/8] >> (i % 8) & 1)
			default:
				return nil, errors.New("short i1 constant")
			}
		}
		return v, nil
	}
	width := int(elemBits(k)) / 8
	if width == 0 {
		return nil, fmt.Errorf("constant element type %v", t.ElementType)
	}
	if len(raw) != width && len(raw) != n*width {
		return nil, errors.New("constant payload length disagrees with its type")
	}
	for i := range n {
		b := raw
		if len(raw) != width {
			b = raw[i*width:]
		}
		var bits [8]byte
		copy(bits[:], b[:width])
		v.setBits(i, binary.LittleEndian.Uint64(bits[:]))
	}
	return v, nil
}

// broadcast expands the extent-one dimensions of src to the shape of t.
// Source and result have the same rank.
func broadcast(src *tileValue, t *tileir.TileType) (*tileValue, error) {
	if len(src.typ.Shape) != len(t.Shape) {
		return nil, fmt.Errorf("broadcast changes rank from %d to %d", len(src.typ.Shape), len(t.Shape))
	}
	for i, d := range src.typ.Shape {
		if d != 1 && d != t.Shape[i] {
			return nil, fmt.Errorf("broadcast of extent %d to %d", d, t.Shape[i])
		}
	}
	v := newValue(t)
	n := elements(t)
	idx := make([]int64, len(t.Shape))
	for e := range n {
		rem := int64(e)
		for d := len(t.Shape) - 1; d >= 0; d-- {
			idx[d] = rem % t.Shape[d]
			rem /= t.Shape[d]
		}
		s := int64(0)
		for d, ext := range src.typ.Shape {
			c := idx[d]
			if ext == 1 {
				c = 0
			}
			s = s*ext + c
		}
		switch {
		case v.f != nil:
			v.f[e] = src.f[s]
		case v.ptr != nil:
			v.ptr[e] = src.ptr[s]
		default:
			v.i[e] = src.i[s]
		}
	}
	return v, nil
}

func mmaf(a, b, c *tileValue, t *tileir.TileType) (*tileValue, error) {
	if len(a.typ.Shape) != 2 || len(b.typ.Shape) != 2 || len(t.Shape) != 2 {
		return nil, errors.New("mmaf needs rank-two tiles")
	}
	m, k, n := a.typ.Shape[0], a.typ.Shape[1], b.typ.Shape[1]
	if b.typ.Shape[0] != k || t.Shape[0] != m || t.Shape[1] != n {
		return nil, errors.New("mmaf shape mismatch")
	}
	v := newValue(t)
	rk := t.ElementType.Kind()
	for i := range m {
		for j := range n {
			acc := c.f[i*n+j]
			for l := range k {
				acc = round(rk, acc+round(rk, a.f[i*k+l]*b.f[l*n+j]))
			}
			v.f[i*n+j] = acc
		}
	}
	return v, nil
}

// load reads the pointer tile args[0]. Optional operands follow in table
// order: an i1 mask, a padding tile and a token, recognized by type.
func (in *interp) load(args []*tileValue, t *tileir.TileType) ([]*tileValue, error) {
	ptr := args[0]
	var mask, pad *tileValue
	for _, a := range args[1:] {
		switch {
		case a.typ == nil:
		case a.kind() == tileir.KindInt1:
			mask = a
		default:
			pad = a
		}
	}
	v := newValue(t)
	for i, p := range ptr.ptr {
		if mask != nil && mask.i[i] == 0 {
			switch {
			case pad != nil && v.f != nil:
				v.f[i] = pad.f[i]
			case pad != nil:
				v.i[i] = pad.i[i]
			case v.f != nil:
				v.f[i] = math.NaN()
			}
			continue
		}
		buf := in.bufs[p.buf]
		if p.off < 0 || p.off >= int64(buf.len()) {
			return nil, fmt.Errorf("load of element %d out of bounds [0,%d)", p.off, buf.len())
		}
		buf.load(v, i, int(p.off))
	}
	return []*tileValue{v, {}}, nil
}

func (in *interp) store(args []*tileValue) ([]*tileValue, error) {
	ptr, val := args[0], args[1]
	var mask *tileValue
	for _, a := range args[2:] {
		if a.typ != nil && a.kind() == tileir.KindInt1 {
			mask = a
		}
	}
	for i, p := range ptr.ptr {
		if mask != nil && mask.i[i] == 0 {
			continue
		}
		buf := in.bufs[p.buf]
		if p.off < 0 || p.off >= int64(buf.len()) {
			return nil, fmt.Errorf("store of element %d out of bounds [0,%d)", p.off, buf.len())
		}
		buf.store(val, i, int(p.off))
	}
	return []*tileValue{{}}, nil
}

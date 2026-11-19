package lower

import (
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// atomicSteps returns the atomic operations on tiles of pointers and
// the reduction into the tile of a view. The
// interpreter runs one block at a time and the elements of a tile in
// order, so each is its plain sequence of a load, a computation and a
// store: one of the orders a device may run them in.
func atomicSteps() []stepOp {
	return []stepOp{
		{name: "atomic_rmw_tko", step: atomicRMW},
		{name: "atomic_cas_tko", step: atomicCAS},
		{name: "atomic_red_view_tko", step: atomicRedView, result: someResult},
	}
}

// atomicMask returns the mask among the operands after the first plain
// ones of an atomic operation, or nil if it has none. The other optional
// operand is a token.
func atomicMask(args []*tileValue, plain int) *tileValue {
	for _, a := range args[plain:] {
		if a.typ != nil && a.kind() == tileir.KindInt1 {
			return a
		}
	}
	return nil
}

// element returns the buffer and the element of it that p points to.
func (in *interp) element(p ptrRef) (*buffer, int, error) {
	buf := in.bufs[p.buf]
	if p.off < 0 || p.off >= int64(buf.len()) {
		return nil, 0, fmt.Errorf("atomic update of element %d out of bounds [0,%d)", p.off, buf.len())
	}
	if buf.constant {
		return nil, 0, fmt.Errorf("atomic update of a constant global")
	}
	return buf, int(p.off), nil
}

// atomicRMW interprets atomic_rmw_tko: each element of memory becomes
// mode(element, arg) and the result is the element before. A masked-out
// lane touches no memory. Tile IR leaves its result to the
// implementation; here it is a NaN or all ones, which a module must not
// use.
func atomicRMW(c *call) ([]*tileValue, error) {
	if len(c.args) < 2 {
		return nil, fmt.Errorf("atomic_rmw_tko has %d operands", len(c.args))
	}
	ptr, arg, mask := c.args[0], c.args[1], atomicMask(c.args, 2)
	mode := tileAttr(c.op, "mode")
	old := newValue(c.rt)
	for i, p := range ptr.ptr {
		if mask != nil && mask.i[i] == 0 {
			if old.f != nil {
				old.f[i] = math.NaN()
			} else {
				old.i[i] = -1
			}
			continue
		}
		buf, off, err := c.in.element(p)
		if err != nil {
			return nil, err
		}
		buf.load(old, i, off)
		next := newValue(c.rt)
		if err := tileUpdate("atomic_rmw_tko", mode, old, arg, next, i); err != nil {
			return nil, err
		}
		buf.store(next, i, off)
	}
	return []*tileValue{old, {}}, nil
}

// atomicCAS interprets atomic_cas_tko: an element of memory whose
// encoding is that of cmp becomes val, and the result is the element
// before. The result of a masked-out lane is cmp.
func atomicCAS(c *call) ([]*tileValue, error) {
	if len(c.args) < 3 {
		return nil, fmt.Errorf("atomic_cas_tko has %d operands", len(c.args))
	}
	ptr, cmp, val, mask := c.args[0], c.args[1], c.args[2], atomicMask(c.args, 3)
	old := newValue(c.rt)
	for i, p := range ptr.ptr {
		if mask != nil && mask.i[i] == 0 {
			old.setBits(i, cmp.bits(i))
			continue
		}
		buf, off, err := c.in.element(p)
		if err != nil {
			return nil, err
		}
		buf.load(old, i, off)
		if old.bits(i) == cmp.bits(i) {
			buf.store(val, i, off)
		}
	}
	return []*tileValue{old, {}}, nil
}

// update sets element i of next to mode(old, arg), the update of the
// atomic operation op.
func tileUpdate(op, mode string, old, arg, next *tileValue, i int) error {
	k := next.typ.ElementType.Kind()
	switch {
	case mode == "xchg" && old.f != nil:
		move(next, i, arg, i)
	case mode == "addf" && old.f != nil:
		next.setFloat(i, round(k, old.f[i]+arg.f[i]))
	case old.f != nil:
		return fmt.Errorf("%s mode %s of a floating-point tile", op, mode)
	default:
		width := intBits(k)
		a, b := old.i[i], arg.i[i]
		ua, ub := unsigned(a, width), unsigned(b, width)
		switch mode {
		case "and":
			a &= b
		case "or":
			a |= b
		case "xor":
			a ^= b
		case "add":
			a += b
		case "max":
			a = max(a, b)
		case "min":
			a = min(a, b)
		case "umax":
			a = int64(max(ua, ub))
		case "umin":
			a = int64(min(ua, ub))
		case "xchg":
			a = b
		default:
			return fmt.Errorf("%s mode %q of an integer tile", op, mode)
		}
		next.i[i] = wrap(a, width)
	}
	return nil
}

// atomicRedView interprets atomic_red_view_tko: each element of the tile
// of a view at an index inside the tensor becomes mode(element, the
// element of the value). An addf of f32 flushes a subnormal operand or
// sum to a zero of its sign, as the vendor's implementation does.
func atomicRedView(c *call) ([]*tileValue, error) {
	if len(c.args) < 3 {
		return nil, fmt.Errorf("atomic_red_view_tko has %d operands", len(c.args))
	}
	view, val := c.args[0], c.args[len(c.args)-2]
	index := c.args[1 : len(c.args)-2]
	if val.typ == nil {
		// No token: the value is the last operand.
		val, index = c.args[len(c.args)-1], c.args[1:len(c.args)-1]
	}
	a, err := c.access(view, index)
	if err != nil {
		return nil, err
	}
	if !sameTile(val.typ, a.v.tileType()) {
		return nil, fmt.Errorf("atomic_red_view_tko of %s into %s", val.typ, a.v)
	}
	buf := c.in.bufs[a.v.base.buf]
	mode := tileAttr(c.op, "mode")
	ftz := mode == "addf" && val.kind() == tileir.KindFloat32
	arg := val
	if ftz {
		arg = &tileValue{typ: val.typ, f: slices.Clone(val.f)}
		for i, f := range arg.f {
			arg.f[i] = flush(f)
		}
	}
	old, next := newValue(val.typ), newValue(val.typ)
	err = a.each(c.in, "atomic update", func(i, off int, inside bool) error {
		if !inside {
			return nil
		}
		buf.load(old, i, off)
		if ftz {
			old.setFloat(i, flush(old.f[i]))
		}
		if err := tileUpdate("atomic_red_view_tko", mode, old, arg, next, i); err != nil {
			return err
		}
		if ftz {
			next.setFloat(i, flush(next.f[i]))
		}
		buf.store(next, i, off)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return []*tileValue{{}}, nil
}

// flush returns f, an f32, or a zero of its sign if it is subnormal.
func flush(f float64) float64 {
	if f != 0 && math.Abs(f) < 0x1p-126 {
		return math.Copysign(0, f)
	}
	return f
}

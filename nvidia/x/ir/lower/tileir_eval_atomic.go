package lower

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// atomicSteps returns the atomic operations on tiles of pointers. The
// interpreter runs one block at a time and the elements of a tile in
// order, so each is its plain sequence of a load, a computation and a
// store: one of the orders a device may run them in.
func atomicSteps() []stepOp {
	return []stepOp{
		{name: "atomic_rmw_tko", step: atomicRMW},
		{name: "atomic_cas_tko", step: atomicCAS},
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
	k := c.rt.ElementType.Kind()
	width := intBits(k)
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
		switch {
		case mode == "xchg" && old.f != nil:
			next.f[i] = arg.f[i]
		case mode == "addf" && old.f != nil:
			next.f[i] = round(k, old.f[i]+arg.f[i])
		case old.f != nil:
			return nil, fmt.Errorf("atomic_rmw_tko mode %s of a floating-point tile", mode)
		default:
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
				return nil, fmt.Errorf("atomic_rmw_tko mode %q of an integer tile", mode)
			}
			next.i[i] = wrap(a, width)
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

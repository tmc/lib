package lower

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// memorySteps returns the token, pointer, view, load and store operations.
func memorySteps() []stepOp {
	return append(viewSteps(), []stepOp{
		{name: "make_token", step: tileToken, result: anyResults},
		{name: "join_tokens", step: tileToken, result: anyResults},
		// The interpreter runs the blocks of a grid one after the other,
		// and a launch after the one it follows has completed, so there
		// is nothing for a grid dependency operation to wait for or to
		// start early. It yields a token as join_tokens does.
		{name: "gdc_wait_tko", step: tileToken, result: anyResults},
		{name: "gdc_launch_dependents_tko", step: tileToken, result: anyResults},
		{name: "offset", step: offset},
		{name: "load_ptr_tko", step: func(c *call) ([]*tileValue, error) { return c.in.load(c.args, c.rt) }},
		{name: "store_ptr_tko", step: func(c *call) ([]*tileValue, error) { return c.in.store(c.args) }, result: someResult},
	}...)
}

func tileToken(c *call) ([]*tileValue, error) {
	return []*tileValue{{}}, nil
}

func offset(c *call) ([]*tileValue, error) {
	v := newValue(c.rt)
	for i := range v.ptr {
		v.ptr[i] = ptrRef{buf: c.args[0].ptr[i].buf, off: c.args[0].ptr[i].off + c.args[1].i[i]}
	}
	return []*tileValue{v}, nil
}

// load reads the pointer tile args[0]. Optional operands follow in table
// order: an i1 mask, a padding tile, which only a masked load has, and a
// token. The mask is the first operand with a type: the padding of a
// load of i1 is an i1 tile too.
func (in *interp) load(args []*tileValue, t *tileir.TileType) ([]*tileValue, error) {
	ptr := args[0]
	var mask, pad *tileValue
	for _, a := range args[1:] {
		switch {
		case a.typ == nil:
		case mask == nil && a.kind() == tileir.KindInt1:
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

// store writes the tile args[1] through the pointer tile args[0], under
// the optional i1 mask. Tile IR does not say which value an element
// holds after two lanes of one store write it, so that is an error: the
// lanes of a store are not ordered.
func (in *interp) store(args []*tileValue) ([]*tileValue, error) {
	ptr, val := args[0], args[1]
	var mask *tileValue
	for _, a := range args[2:] {
		if a.typ != nil && a.kind() == tileir.KindInt1 {
			mask = a
		}
	}
	var stored map[ptrRef]bool
	if len(ptr.ptr) > 1 {
		stored = make(map[ptrRef]bool, len(ptr.ptr))
	}
	for i, p := range ptr.ptr {
		if mask != nil && mask.i[i] == 0 {
			continue
		}
		buf := in.bufs[p.buf]
		if p.off < 0 || p.off >= int64(buf.len()) {
			return nil, fmt.Errorf("store of element %d out of bounds [0,%d)", p.off, buf.len())
		}
		if stored[p] {
			return nil, fmt.Errorf("store of element %d by two lanes of one store", p.off)
		}
		if stored != nil {
			stored[p] = true
		}
		buf.store(val, i, int(p.off))
	}
	return []*tileValue{{}}, nil
}

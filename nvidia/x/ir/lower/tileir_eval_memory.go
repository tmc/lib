package lower

import (
	"fmt"
	"math"
	"reflect"
	"strconv"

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
		{name: "alloca", step: func(c *call) ([]*tileValue, error) { return c.in.alloca(c.op, c.rt) }},
		{name: "get_global", step: func(c *call) ([]*tileValue, error) { return c.in.getGlobal(c.op, c.rt) }},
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

// alloca makes a buffer of the num_elem elements that op asks for, of
// the element type that t, a scalar pointer, points to, and returns the
// pointer to its first element. Tile IR leaves the elements undefined;
// here they are zero. The buffer outlives the block alloca is in, which
// a kernel cannot observe: no pointer to it leaves that block.
func (in *interp) alloca(op *tileir.Operation, t *tileir.TileType) ([]*tileValue, error) {
	n, err := strconv.Atoi(tileAttr(op, "num_elem"))
	if err != nil || n < 1 {
		return nil, fmt.Errorf("alloca of %q elements", tileAttr(op, "num_elem"))
	}
	pt, ok := t.ElementType.(*tileir.PointerType)
	if !ok || len(t.Shape) != 0 {
		return nil, fmt.Errorf("alloca returns %s, not a scalar pointer", t)
	}
	slice, ok := allocaSlices[pt.Pointee.Kind()]
	if !ok {
		return nil, fmt.Errorf("alloca of %s elements", pt.Pointee)
	}
	buf, err := newBuffer(reflect.MakeSlice(slice, n, n).Interface(), pt.Pointee.Kind())
	if err != nil {
		return nil, err
	}
	in.bufs = append(in.bufs, buf)
	v := newValue(t)
	v.ptr[0] = ptrRef{buf: len(in.bufs) - 1}
	return []*tileValue{v}, nil
}

// addGlobals makes a buffer of the elements of each global, as loading
// the module does, once for the launch.
func (in *interp) addGlobals(globals []*tileir.BytecodeGlobal) error {
	in.globals = make(map[string]int, len(globals))
	for _, g := range globals {
		t, ok := g.Type.(*tileir.TileType)
		if !ok {
			return fmt.Errorf("global @%s of type %s", g.SymbolName, g.Type)
		}
		v, err := constant(&tileir.Operation{Attributes: "{value = " + g.Value + "}"}, t)
		if err != nil {
			return fmt.Errorf("global @%s: %w", g.SymbolName, err)
		}
		slice, ok := allocaSlices[t.ElementType.Kind()]
		if !ok {
			return fmt.Errorf("global @%s of %s elements", g.SymbolName, t.ElementType)
		}
		n := elements(t)
		buf, err := newBuffer(reflect.MakeSlice(slice, n, n).Interface(), t.ElementType.Kind())
		if err != nil {
			return err
		}
		for i := range n {
			buf.store(v, i, i)
		}
		buf.constant = g.Constant
		in.bufs = append(in.bufs, buf)
		in.globals["@"+g.SymbolName] = len(in.bufs) - 1
	}
	return nil
}

// getGlobal returns the pointer, of type t, to the first element of the
// global op names.
func (in *interp) getGlobal(op *tileir.Operation, t *tileir.TileType) ([]*tileValue, error) {
	name := tileAttr(op, "name")
	buf, ok := in.globals[name]
	if !ok {
		return nil, fmt.Errorf("get_global %s names no global", name)
	}
	v := newValue(t)
	v.ptr[0] = ptrRef{buf: buf}
	return []*tileValue{v}, nil
}

// allocaSlices holds the type of slice that holds the elements of each
// type alloca makes memory for, as newBuffer takes them.
var allocaSlices = map[tileir.TypeKind]reflect.Type{
	tileir.KindInt1:       reflect.TypeFor[[]bool](),
	tileir.KindInt8:       reflect.TypeFor[[]int8](),
	tileir.KindInt16:      reflect.TypeFor[[]int16](),
	tileir.KindInt32:      reflect.TypeFor[[]int32](),
	tileir.KindInt64:      reflect.TypeFor[[]int64](),
	tileir.KindFloat8E4M3: reflect.TypeFor[[]uint8](),
	tileir.KindFloat8E5M2: reflect.TypeFor[[]uint8](),
	tileir.KindFloat8E8M0: reflect.TypeFor[[]uint8](),
	tileir.KindFloat16:    reflect.TypeFor[[]uint16](),
	tileir.KindBFloat16:   reflect.TypeFor[[]uint16](),
	tileir.KindFloat32:    reflect.TypeFor[[]float32](),
	tileir.KindFloat64:    reflect.TypeFor[[]float64](),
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
			case pad != nil:
				move(v, i, pad, i)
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
		if buf.constant {
			return nil, fmt.Errorf("store to a constant global")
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

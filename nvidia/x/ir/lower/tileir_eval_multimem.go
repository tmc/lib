package lower

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// Replicas is the buffer of a parameter that is a multicast pointer:
// the copy of the memory on each device that maps it, each a slice as
// [EvalBuffers] takes for an ordinary pointer, all of one length. The
// multimem operations reach every copy; nothing else may reach any.
type Replicas []any

// addReplicas adds the buffers of data, a Replicas, of elements of kind
// k, and returns the first of them.
func (in *interp) addReplicas(data any, k tileir.TypeKind) (int, error) {
	r, ok := data.(Replicas)
	if !ok || len(r) == 0 {
		return 0, fmt.Errorf("a multicast pointer needs a Replicas of at least one buffer, got %T", data)
	}
	first := len(in.bufs)
	var all []int
	for j, d := range r {
		buf, err := newBuffer(d, k)
		if err != nil {
			return 0, fmt.Errorf("replica %d: %w", j, err)
		}
		if j > 0 && buf.len() != in.bufs[first].len() {
			return 0, fmt.Errorf("replica %d has %d elements, replica 0 %d", j, buf.len(), in.bufs[first].len())
		}
		all = append(all, len(in.bufs))
		in.bufs = append(in.bufs, buf)
	}
	if in.replicas == nil {
		in.replicas = make(map[int][]int)
	}
	in.replicas[first] = all
	return first, nil
}

// multimemSteps returns the multimem operations. A view of multicast
// memory reaches every replica of it; the interpreter runs one block at
// a time, the elements of a tile in order and the replicas in order, so
// each reduction is the plain sequence of its combinations: one of the
// orders a fabric may run them in. Nothing here models an ordering or a
// scope between devices.
func multimemSteps() []stepOp {
	return []stepOp{
		{name: "multimem_load_reduce_view_tko", step: multimemLoadReduce},
		{name: "multimem_reduce_view_tko", step: multimemReduce, result: someResult},
		{name: "multimem_store_view_tko", step: multimemStore, result: someResult},
	}
}

// multimemAccess returns the access of the multimem operation c to the
// tile of the view at index, and the buffers of the replicas the view
// reaches.
func (c *call) multimemAccess(view *tileValue, index []*tileValue) (*tileAccess, []*buffer, error) {
	a, err := c.access(view, index)
	if err != nil {
		return nil, nil, err
	}
	all, ok := c.in.replicas[a.v.base.buf]
	if !ok {
		return nil, nil, fmt.Errorf("%s through memory that is not multicast", c.name)
	}
	bufs := make([]*buffer, len(all))
	for j, b := range all {
		bufs[j] = c.in.bufs[b]
	}
	return a, bufs, nil
}

// combine sets element i of next to reduction(old, arg).
func combine(op, reduction string, old, arg, next *tileValue, i int) error {
	if old.f == nil {
		return tileUpdate(op, reduction, old, arg, next, i)
	}
	k := next.typ.ElementType.Kind()
	switch reduction {
	case "add":
		next.setFloat(i, round(k, old.f[i]+arg.f[i]))
	case "min":
		next.setFloat(i, math.Min(old.f[i], arg.f[i]))
	case "max":
		next.setFloat(i, math.Max(old.f[i], arg.f[i]))
	default:
		return fmt.Errorf("%s reduction %s of a floating-point tile", op, reduction)
	}
	return nil
}

// multimemLoadReduce interprets multimem_load_reduce_view_tko: each
// element of the tile is the reduction of the element on every replica,
// the first replica's combined with the second's, that with the third's,
// and so on. An element outside the tensor is its padding value.
func multimemLoadReduce(c *call) ([]*tileValue, error) {
	if len(c.args) < 2 {
		return nil, fmt.Errorf("multimem_load_reduce_view_tko has %d operands", len(c.args))
	}
	a, bufs, err := c.multimemAccess(c.args[0], c.args[1:len(c.args)-1])
	if err != nil {
		return nil, err
	}
	if !sameTile(c.rt, a.v.tileType()) {
		return nil, fmt.Errorf("multimem_load_reduce_view_tko of %s through %s", c.rt, a.v)
	}
	_, padding := a.v.tile()
	reduction := tileAttr(c.op, "reduction")
	v, x := newValue(c.rt), newValue(c.rt)
	err = a.each(c.in, "load", func(i, off int, inside bool) error {
		if !inside {
			return v.pad(i, padding)
		}
		bufs[0].load(v, i, off)
		for _, b := range bufs[1:] {
			b.load(x, i, off)
			if err := combine("multimem_load_reduce_view_tko", reduction, v, x, v, i); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return []*tileValue{v, {}}, nil
}

// multimemReduce interprets multimem_reduce_view_tko: each element of
// the tile on every replica becomes reduction(element, the element of
// the value).
func multimemReduce(c *call) ([]*tileValue, error) {
	if len(c.args) < 3 {
		return nil, fmt.Errorf("multimem_reduce_view_tko has %d operands", len(c.args))
	}
	val := c.args[1]
	a, bufs, err := c.multimemAccess(c.args[0], c.args[2:len(c.args)-1])
	if err != nil {
		return nil, err
	}
	if !sameTile(val.typ, a.v.tileType()) {
		return nil, fmt.Errorf("multimem_reduce_view_tko of %s into %s", val.typ, a.v)
	}
	reduction := tileAttr(c.op, "reduction")
	old, next := newValue(val.typ), newValue(val.typ)
	err = a.each(c.in, "atomic update", func(i, off int, inside bool) error {
		if !inside {
			return nil
		}
		for _, b := range bufs {
			b.load(old, i, off)
			if err := combine("multimem_reduce_view_tko", reduction, old, val, next, i); err != nil {
				return err
			}
			b.store(next, i, off)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return []*tileValue{{}}, nil
}

// multimemStore interprets multimem_store_view_tko: the tile is stored
// to every replica.
func multimemStore(c *call) ([]*tileValue, error) {
	if len(c.args) < 3 {
		return nil, fmt.Errorf("multimem_store_view_tko has %d operands", len(c.args))
	}
	val := c.args[1]
	a, bufs, err := c.multimemAccess(c.args[0], c.args[2:len(c.args)-1])
	if err != nil {
		return nil, err
	}
	if !sameTile(val.typ, a.v.tileType()) {
		return nil, fmt.Errorf("multimem_store_view_tko of %s through %s", val.typ, a.v)
	}
	return []*tileValue{{}}, a.each(c.in, "store", func(i, off int, inside bool) error {
		if inside {
			for _, b := range bufs {
				b.store(val, i, off)
			}
		}
		return nil
	})
}

package lower

import (
	"fmt"
	"math"
)

// compareSteps returns the comparisons and the selection by their result.
func compareSteps() []stepOp {
	return []stepOp{
		{name: "cmpi", step: cmpi},
		{name: "cmpf", step: cmpf},
		{name: "select", step: selectStep},
	}
}

func cmpi(c *call) ([]*tileValue, error) {
	v := newValue(c.rt)
	bits := intBits(c.args[0].kind())
	pred, sign := tileAttr(c.op, "comparison_predicate"), tileAttr(c.op, "signedness")
	for i := range v.i {
		a, b := c.args[0].i[i], c.args[1].i[i]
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
}

func cmpf(c *call) ([]*tileValue, error) {
	v := newValue(c.rt)
	pred, ordered := tileAttr(c.op, "comparison_predicate"), tileAttr(c.op, "comparison_ordering") == "ordered"
	for i := range v.i {
		a, b := c.args[0].f[i], c.args[1].f[i]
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
}

func selectStep(c *call) ([]*tileValue, error) {
	cond, t, f := c.args[0], c.args[1], c.args[2]
	v := newValue(c.rt)
	for i := range cond.i {
		pick := f
		if cond.i[i] != 0 {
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

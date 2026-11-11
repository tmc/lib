package lower

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// controlSteps returns the region-free control flow operations.
func controlSteps() []stepOp {
	return []stepOp{
		{name: "return", step: func(*call) ([]*tileValue, error) { return nil, nil }, result: anyResults},
	}
}

// controlRegions returns the control flow operations with regions.
func controlRegions() []regionOp {
	return []regionOp{
		{name: "cuda_tile.for", run: (*interp).forLoop},
	}
}

// forLoop runs body for iv = lb, lb+step, ... while iv < ub, compared as
// signed integers unless the unsignedCmp attribute is present, carrying
// the iteration values from each continue to the next iteration
// (Ops.td:2048-2108). It returns the final iteration values.
func (in *interp) forLoop(op *tileir.Operation, args []*tileValue, types []tileir.Type, body *tileir.RegionBlock, env map[string]*tileValue, block [3]int) ([]*tileValue, error) {
	if len(args) < 3 {
		return nil, errors.New("for needs bounds and a step")
	}
	bits := intBits(args[0].kind())
	lb, ub, step := args[0].i[0], args[1].i[0], args[2].i[0]
	if step <= 0 {
		return nil, fmt.Errorf("for step %d is not positive", step)
	}
	less := func(a, b int64) bool { return a < b }
	if tileAttr(op, "unsignedCmp") == "unit" {
		less = func(a, b int64) bool { return unsigned(a, bits) < unsigned(b, bits) }
	}
	carried := args[3:]
	for iv := lb; less(iv, ub); {
		ivv := &tileValue{typ: args[0].typ, i: []int64{iv}}
		out, err := in.runBlock(body, env, append([]*tileValue{ivv}, carried...), block)
		if err != nil {
			return nil, err
		}
		if len(out) != len(carried) {
			return nil, fmt.Errorf("continue carries %d values, want %d", len(out), len(carried))
		}
		carried = out
		next := wrap(iv+step, bits)
		if !less(iv, next) {
			break // the induction variable wrapped past the end of its type
		}
		iv = next
	}
	return carried, nil
}

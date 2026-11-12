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
		{name: "cuda_tile.loop", flow: (*interp).loop},
		{name: "cuda_tile.if", flow: (*interp).branch},
	}
}

// forLoop runs body for iv = lb, lb+step, ... while iv < ub, compared as
// signed integers unless the unsignedCmp attribute is present, carrying
// the iteration values from each continue to the next iteration
// (Ops.td:2048-2108). It returns the final iteration values. A for
// cannot end early (Ops.td:2102): a break or a return inside it is an
// error of runBlock.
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

// maxLoopIterations is the number of iterations after which the
// interpreter gives up on a cuda_tile.loop. A loop ends only at a break
// or a return (Ops.td:3239-3260), so one that reaches neither never
// ends; the interpreter reports it instead. It is a variable for the
// tests.
var maxLoopIterations = 1 << 24

// loop runs body, carrying the iteration values from each continue to
// the next iteration, until a break, whose operands are the results, or
// a return, which ends the function (Ops.td:3239-3340).
func (in *interp) loop(op *tileir.Operation, args []*tileValue, types []tileir.Type, env map[string]*tileValue, block [3]int) ([]*tileValue, *exit, error) {
	if len(op.Regions) != 1 || op.Regions[0] == nil || len(op.Regions[0].Blocks) != 1 {
		return nil, nil, errors.New("loop needs one single-block region")
	}
	blk := op.Regions[0].Blocks[0]
	carried := args
	for range maxLoopIterations {
		out, err := in.exitBlock(blk, env, carried, block)
		if err != nil {
			return nil, nil, err
		}
		switch out.term {
		case "cuda_tile.continue":
			if len(out.vals) != len(args) {
				return nil, nil, fmt.Errorf("continue carries %d values, want %d", len(out.vals), len(args))
			}
			carried = out.vals
		case "cuda_tile.break":
			if len(out.vals) != len(types) {
				return nil, nil, fmt.Errorf("break carries %d values, want %d", len(out.vals), len(types))
			}
			return out.vals, nil, nil
		case "cuda_tile.return":
			return nil, out, nil
		default:
			return nil, nil, fmt.Errorf("loop block ends in %s", out.term)
		}
	}
	return nil, nil, fmt.Errorf("loop did not end in %d iterations", maxLoopIterations)
}

// branch runs the first region of an if whose condition is set and the
// second, if there is one, otherwise. A branch that ends in yield gives
// the results; one that ends in anything else leaves the if for the loop
// or the function around it (Ops.td:2632-2660).
func (in *interp) branch(op *tileir.Operation, args []*tileValue, types []tileir.Type, env map[string]*tileValue, block [3]int) ([]*tileValue, *exit, error) {
	if len(args) != 1 || len(args[0].i) != 1 {
		return nil, nil, errors.New("if needs a scalar condition")
	}
	if len(op.Regions) != 2 {
		return nil, nil, fmt.Errorf("if has %d regions, want 2", len(op.Regions))
	}
	r := op.Regions[1]
	if args[0].i[0]&1 != 0 {
		r = op.Regions[0]
	}
	if r == nil || len(r.Blocks) != 1 {
		if r == op.Regions[1] && r != nil && len(r.Blocks) == 0 && len(types) == 0 {
			return nil, nil, nil // no else branch
		}
		return nil, nil, errors.New("if needs single-block regions")
	}
	out, err := in.exitBlock(r.Blocks[0], env, nil, block)
	if err != nil {
		return nil, nil, err
	}
	if out.term != "cuda_tile.yield" {
		return nil, out, nil
	}
	if len(out.vals) != len(types) {
		return nil, nil, fmt.Errorf("yield carries %d values, want %d", len(out.vals), len(types))
	}
	return out.vals, nil, nil
}

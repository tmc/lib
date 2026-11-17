package lower

import (
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// stripOp copies the structured fields of op and of every operation in its
// regions; see stripComments.
func stripOp(op *tileir.Operation) (*tileir.Operation, error) {
	if op == nil {
		return nil, errors.New("tileirlower: nil operation")
	}
	c := &tileir.Operation{
		Results:    slices.Clone(op.Results),
		OpCode:     op.OpCode,
		Operands:   slices.Clone(op.Operands),
		Type:       op.Type,
		TypeVal:    op.TypeVal,
		Attributes: op.Attributes,
	}
	for _, r := range op.Regions {
		if r == nil {
			return nil, errors.New("tileirlower: nil region")
		}
		cr := &tileir.Region{}
		for _, b := range r.Blocks {
			if b == nil {
				return nil, errors.New("tileirlower: nil block")
			}
			cb := &tileir.RegionBlock{}
			for _, a := range b.Args {
				if a == nil {
					return nil, errors.New("tileirlower: nil block argument")
				}
				ca := *a
				cb.Args = append(cb.Args, &ca)
			}
			for _, inner := range b.Operations {
				ci, err := stripOp(inner)
				if err != nil {
					return nil, err
				}
				cb.Operations = append(cb.Operations, ci)
			}
			cr.Blocks = append(cr.Blocks, cb)
		}
		c.Regions = append(c.Regions, cr)
	}
	return c, nil
}

// apply computes the results of op, running its regions if it has any.
func (in *interp) apply(op *tileir.Operation, args []*tileValue, types []tileir.Type, env map[string]*tileValue, block [3]int) ([]*tileValue, error) {
	if len(op.Regions) == 0 {
		return in.step(op, args, types, block)
	}
	if len(op.Regions) != 1 || op.Regions[0] == nil || len(op.Regions[0].Blocks) != 1 {
		return nil, fmt.Errorf("%s needs one single-block region", op.OpCode)
	}
	body := op.Regions[0].Blocks[0]
	switch op.OpCode {
	case "cuda_tile.for":
		return in.forLoop(op, args, body, env, block)
	case "cuda_tile.reduce":
		return in.reduce(op, args, types, body, env, block)
	}
	return nil, fmt.Errorf("no interpretation for %s", op.OpCode)
}

// runBlock executes blk in a scope that sees env, with its arguments bound to
// args, and returns the operands of its terminator.
func (in *interp) runBlock(blk *tileir.RegionBlock, env map[string]*tileValue, args []*tileValue, block [3]int) ([]*tileValue, error) {
	if len(blk.Args) != len(args) {
		return nil, fmt.Errorf("block has %d arguments, given %d", len(blk.Args), len(args))
	}
	scope := maps.Clone(env)
	for i, a := range blk.Args {
		scope[a.Name] = args[i]
	}
	for idx, op := range blk.Operations {
		operands := make([]*tileValue, len(op.Operands))
		for i, name := range op.Operands {
			v, ok := scope[name]
			if !ok {
				return nil, fmt.Errorf("block op %d %s: undefined operand %s", idx, op.OpCode, name)
			}
			operands[i] = v
		}
		switch op.OpCode {
		case "cuda_tile.yield", "cuda_tile.continue":
			if idx != len(blk.Operations)-1 {
				return nil, fmt.Errorf("block op %d: %s before the end of the block", idx, op.OpCode)
			}
			return operands, nil
		}
		results, err := in.apply(op, operands, resultTypes(op), scope, block)
		if err != nil {
			return nil, fmt.Errorf("block op %d %s: %w", idx, op.OpCode, err)
		}
		if len(results) != len(op.Results) {
			return nil, fmt.Errorf("block op %d %s: %d results, want %d", idx, op.OpCode, len(results), len(op.Results))
		}
		for i, r := range op.Results {
			scope[r] = results[i]
		}
	}
	return nil, errors.New("block has no terminator")
}

// forLoop runs body for iv = lb, lb+step, ... while iv < ub, compared as
// signed integers unless the unsignedCmp attribute is present, carrying
// the iteration values from each continue to the next iteration
// (Ops.td:2048-2108). It returns the final iteration values.
func (in *interp) forLoop(op *tileir.Operation, args []*tileValue, body *tileir.RegionBlock, env map[string]*tileValue, block [3]int) ([]*tileValue, error) {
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

// reduce folds body over dimension dim of each operand, in index order,
// starting from each operand's identity. The block takes
// [acc_0, x_0, acc_1, x_1, ...] and yields the new accumulators
// (Ops.td:4308-4352). Each result drops dim from the operand shape.
func (in *interp) reduce(op *tileir.Operation, args []*tileValue, types []tileir.Type, body *tileir.RegionBlock, env map[string]*tileValue, block [3]int) ([]*tileValue, error) {
	if len(args) == 0 || len(types) != len(args) {
		return nil, errors.New("reduce needs one result per operand")
	}
	dim, err := strconv.Atoi(tileAttr(op, "dim"))
	shape := args[0].typ.Shape
	if err != nil || dim < 0 || dim >= len(shape) {
		return nil, fmt.Errorf("reduce dim %q out of range", tileAttr(op, "dim"))
	}
	ids, err := identities(tileAttr(op, "identities"), args)
	if err != nil {
		return nil, err
	}
	var results []*tileValue
	for _, t := range types {
		rt, err := tileOf(t)
		if err != nil {
			return nil, err
		}
		results = append(results, newValue(rt))
	}
	// Split the operand shape around dim: outer x extent x inner.
	outer, extent, inner := 1, int(shape[dim]), 1
	for d, n := range shape {
		switch {
		case d < dim:
			outer *= int(n)
		case d > dim:
			inner *= int(n)
		}
	}
	for o := range outer {
		for p := range inner {
			acc := slices.Clone(ids)
			for k := range extent {
				src := (o*extent+k)*inner + p
				var blockArgs []*tileValue
				for i, a := range args {
					blockArgs = append(blockArgs, acc[i], scalarAt(a, src))
				}
				if acc, err = in.runBlock(body, env, blockArgs, block); err != nil {
					return nil, err
				}
				if len(acc) != len(args) {
					return nil, fmt.Errorf("yield carries %d values, want %d", len(acc), len(args))
				}
			}
			for i, r := range results {
				switch {
				case r.f != nil:
					r.f[o*inner+p] = acc[i].f[0]
				default:
					r.i[o*inner+p] = acc[i].i[0]
				}
			}
		}
	}
	return results, nil
}

// scalarAt returns element e of v as a rank-0 tile.
func scalarAt(v *tileValue, e int) *tileValue {
	s := &tileValue{typ: tileir.NewTile(nil, v.typ.ElementType)}
	if v.f != nil {
		s.f = []float64{v.f[e]}
	} else {
		s.i = []int64{v.i[e]}
	}
	return s
}

// identities parses the identities attribute printed by the decoder,
// "[v : type, ...]", into one rank-0 tile per operand.
func identities(text string, args []*tileValue) ([]*tileValue, error) {
	if !strings.HasPrefix(text, "[") || !strings.HasSuffix(text, "]") {
		return nil, fmt.Errorf("reduce identities %q", text)
	}
	parts := tileir.SplitOperands(text[1 : len(text)-1])
	if len(parts) != len(args) {
		return nil, fmt.Errorf("reduce has %d identities, want %d", len(parts), len(args))
	}
	var ids []*tileValue
	for i, part := range parts {
		lit, _, _ := strings.Cut(part, ":")
		lit = strings.TrimSpace(lit)
		k := args[i].kind()
		s := &tileValue{typ: tileir.NewTile(nil, args[i].typ.ElementType)}
		switch {
		case isFloat(k):
			var f float64
			if strings.HasPrefix(lit, "0x") {
				bits, err := strconv.ParseUint(lit[2:], 16, 64)
				if err != nil {
					return nil, fmt.Errorf("reduce identity %q: %v", lit, err)
				}
				f = math.Float64frombits(bits)
				if k == tileir.KindFloat32 {
					f = float64(math.Float32frombits(uint32(bits)))
				}
			} else {
				var err error
				if f, err = strconv.ParseFloat(lit, 64); err != nil {
					return nil, fmt.Errorf("reduce identity %q: %v", lit, err)
				}
			}
			s.f = []float64{round(k, f)}
		default:
			v, err := strconv.ParseInt(lit, 10, 64)
			if err != nil {
				return nil, fmt.Errorf("reduce identity %q: %v", lit, err)
			}
			s.i = []int64{v}
		}
		ids = append(ids, s)
	}
	return ids, nil
}

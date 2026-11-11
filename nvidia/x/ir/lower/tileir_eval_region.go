package lower

import (
	"errors"
	"fmt"
	"maps"
	"slices"
	"sync"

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
	if r, ok := lookupRegion(op.OpCode); ok {
		return r.run(in, op, args, types, body, env, block)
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
		if terminator(op.OpCode) {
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

// A regionOp is the interpretation of one operation with a single-block
// region.
type regionOp struct {
	name string // with the dialect prefix
	run  func(in *interp, op *tileir.Operation, args []*tileValue, types []tileir.Type, body *tileir.RegionBlock, env map[string]*tileValue, block [3]int) ([]*tileValue, error)
}

// regionOps returns the operations with regions the interpreter runs.
// Each category of operation lists its own in its own file.
func regionOps() []regionOp {
	return slices.Concat(
		controlRegions(),
		reduceRegions(),
	)
}

// regionIndex is regionOps by name. It is built on first use rather than
// by an initializer: forLoop and reduce run blocks, which look up
// operations, so an initializer would be an initialization cycle.
var regionIndex struct {
	once sync.Once
	ops  map[string]regionOp
}

func lookupRegion(name string) (regionOp, bool) {
	regionIndex.once.Do(func() {
		regionIndex.ops = make(map[string]regionOp)
		for _, r := range regionOps() {
			regionIndex.ops[r.name] = r
		}
	})
	r, ok := regionIndex.ops[name]
	return r, ok
}

// terminator reports whether opcode ends a region block, handing its
// operands back to the operation that owns the region.
func terminator(opcode string) bool {
	return opcode == "cuda_tile.yield" || opcode == "cuda_tile.continue"
}

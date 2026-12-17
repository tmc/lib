package tileir

import (
	"fmt"
	"regexp"
	"strings"
)

// A Region is the body of an operation such as cuda_tile.for or
// cuda_tile.reduce, or a branch of a cuda_tile.if. Every region operation
// in cuda-tile v13.5.0 has single-block regions (Ops.td, "let regions":
// SizedRegion<1>), but for the else branch of an if, which may have no
// block (MaxSizedRegion<1>).
type Region struct {
	Blocks []*RegionBlock
}

// A RegionBlock is one block of a [Region]: its arguments, then its
// operations, the last of which is a terminator such as cuda_tile.yield or
// cuda_tile.continue.
type RegionBlock struct {
	Args       []*Param
	Operations []*Operation
}

// terminatorOps are the operations Ops.td gives the Terminator trait.
var terminatorOps = map[string]bool{
	"cuda_tile.break":    true,
	"cuda_tile.continue": true,
	"cuda_tile.return":   true,
	"cuda_tile.yield":    true,
}

// regionString prints an operation with regions in the generic form the
// parser reads back: the operation's fields as on one line, then " {", then
// each block as a header line "^bbN(%arg: type, ...):" followed by its
// operations indented by two spaces, with "} {" between regions and "}"
// after the last. Operation.Raw is never used for such an operation.
func (op *Operation) regionString(scope string) string {
	var b strings.Builder
	b.WriteString(op.statement())
	b.WriteString(" {")
	for i, r := range op.Regions {
		if i > 0 {
			b.WriteString("\n} {")
		}
		if r == nil {
			continue
		}
		for j, blk := range r.Blocks {
			if blk == nil {
				continue
			}
			var args []string
			for _, a := range blk.Args {
				if a == nil {
					continue
				}
				typ := a.Type
				if typ == "" && a.TypeVal != nil {
					typ = a.TypeVal.String()
				}
				args = append(args, a.Name+": "+typ)
			}
			fmt.Fprintf(&b, "\n^bb%d", j)
			if len(args) > 0 {
				b.WriteString("(" + strings.Join(args, ", ") + ")")
			}
			b.WriteString(":")
			for _, inner := range blk.Operations {
				b.WriteString("\n  ")
				b.WriteString(strings.ReplaceAll(inner.text(scope), "\n", "\n  "))
			}
		}
	}
	b.WriteString("\n}")
	b.WriteString(locationSuffix(op.LocRef, op.Loc, scope))
	return b.String()
}

var blockHeaderRe = regexp.MustCompile(`^\^[A-Za-z0-9_]+(?:\((.*)\))?\s*:$`)

// regionParser tracks the regions open while parsing a function body.
type regionParser struct {
	stack []*regionFrame
}

type regionFrame struct {
	op    *Operation
	block *RegionBlock
}

// line consumes one trimmed line of a function body if it opens, continues
// or closes a region, adding operations to fn (and fnBlock) or to the open
// block. It reports whether it consumed the line.
func (p *regionParser) line(fn *Function, fnBlock *Block, trimmed, raw string, lineNum int) bool {
	opens := strings.HasSuffix(trimmed, "{")
	if len(p.stack) == 0 && !opens {
		return false
	}
	if len(p.stack) > 0 {
		top := p.stack[len(p.stack)-1]
		switch {
		case trimmed == "}":
			p.stack = p.stack[:len(p.stack)-1]
			return true
		case trimmed == "} {":
			top.op.Regions = append(top.op.Regions, &Region{})
			top.block = nil
			return true
		}
		if m := blockHeaderRe.FindStringSubmatch(trimmed); m != nil {
			top.block = &RegionBlock{Args: parseParams(m[1])}
			r := top.op.Regions[len(top.op.Regions)-1]
			r.Blocks = append(r.Blocks, top.block)
			return true
		}
	}
	stmt := trimmed
	if opens {
		stmt = strings.TrimSpace(strings.TrimSuffix(trimmed, "{"))
	}
	op := parseOperation(stmt, lineNum)
	if !opens {
		op.Raw = raw
	}
	if len(p.stack) == 0 {
		fn.Operations = append(fn.Operations, op)
		if fnBlock != nil {
			fnBlock.Operations = append(fnBlock.Operations, op)
		}
	} else {
		top := p.stack[len(p.stack)-1]
		if top.block == nil {
			top.block = &RegionBlock{}
			r := top.op.Regions[len(top.op.Regions)-1]
			r.Blocks = append(r.Blocks, top.block)
		}
		top.block.Operations = append(top.block.Operations, op)
	}
	if opens {
		op.Regions = append(op.Regions, &Region{})
		p.stack = append(p.stack, &regionFrame{op: op})
	}
	return true
}

// checkRegions checks the regions of op, if it has any, against the
// operation table: the region count, one nonempty block per region ending
// in a terminator and containing no other, every nested operation, and the
// block argument and terminator operand counts of cuda_tile.for and
// cuda_tile.reduce. An operation written without regions is left to the
// encoder, which refuses it.
func checkRegions(op *Operation, spec opSpec, v BytecodeVersion) error {
	if len(op.Regions) == 0 {
		return nil
	}
	if len(op.Regions) != spec.NumRegions {
		return fmt.Errorf("%s has %d regions, want %d", op.OpCode, len(op.Regions), spec.NumRegions)
	}
	for i, r := range op.Regions {
		if r != nil && len(r.Blocks) == 0 && i == 1 && op.OpCode == "cuda_tile.if" {
			// An if with no results may leave out its else branch
			// (Ops.td:2686, MaxSizedRegion<1>).
			if len(op.Results) != 0 {
				return fmt.Errorf("%s has results and no else branch", op.OpCode)
			}
			continue
		}
		if r == nil || len(r.Blocks) != 1 {
			n := 0
			if r != nil {
				n = len(r.Blocks)
			}
			return fmt.Errorf("%s region %d has %d blocks, want 1", op.OpCode, i, n)
		}
		blk := r.Blocks[0]
		if blk == nil || len(blk.Operations) == 0 {
			return fmt.Errorf("%s region %d has an empty block", op.OpCode, i)
		}
		for _, a := range blk.Args {
			if a == nil {
				return fmt.Errorf("%s region %d has a nil block argument", op.OpCode, i)
			}
			if a.TypeVal == nil {
				if _, err := ParseType(a.Type); err != nil {
					return fmt.Errorf("%s region %d argument %s type %q: %v", op.OpCode, i, a.Name, a.Type, err)
				}
			}
		}
		last := len(blk.Operations) - 1
		for j, inner := range blk.Operations {
			if err := checkOpTable(inner, v); err != nil {
				return fmt.Errorf("%s region %d op %d: %v", op.OpCode, i, j, err)
			}
			switch {
			case j == last && !terminatorOps[inner.OpCode]:
				return fmt.Errorf("%s region %d does not end in a terminator", op.OpCode, i)
			case j != last && terminatorOps[inner.OpCode]:
				return fmt.Errorf("%s region %d has %s before its end", op.OpCode, i, inner.OpCode)
			}
		}
	}
	return checkRegionArity(op)
}

// checkRegionArity checks the counts Ops.td and CudaTile.cpp tie together.
// for: results, iteration values and continue operands all equal the init
// values, and the block takes the induction variable first
// (ForOp::verifyRegions, CudaTile.cpp:3206-3225). reduce: one result and
// one yield operand per operand, and two block arguments per operand,
// [op_0_lhs, op_0_rhs, op_1_lhs, ...] (Ops.td:4345-4350;
// verifyAggregateOpRegions, CudaTile.cpp:5921-6025). loop: one block
// argument per init value (verifyLoopIterValues, CudaTile.cpp:5051). if:
// the condition alone, and blocks without arguments (Ops.td:2632-2690).
// What a terminator other than the operation's own carries depends on the
// operations around it, which the encoder checks.
func checkRegionArity(op *Operation) error {
	blk := op.Regions[0].Blocks[0]
	term := blk.Operations[len(blk.Operations)-1]
	var carried, args int
	var want string
	switch op.OpCode {
	case "cuda_tile.for":
		carried = len(op.Operands) - 3
		args, want = 1+carried, "cuda_tile.continue"
	case "cuda_tile.reduce", "cuda_tile.scan":
		carried = len(op.Operands)
		args, want = 2*carried, "cuda_tile.yield"
	case "cuda_tile.loop":
		if len(blk.Args) != len(op.Operands) {
			return fmt.Errorf("%s block has %d arguments, want %d", op.OpCode, len(blk.Args), len(op.Operands))
		}
		if term.OpCode == "cuda_tile.yield" {
			return fmt.Errorf("%s region ends in %s", op.OpCode, term.OpCode)
		}
		return nil
	case "cuda_tile.if":
		if len(op.Operands) != 1 {
			return fmt.Errorf("%s has %d operands, want 1", op.OpCode, len(op.Operands))
		}
		for i, r := range op.Regions {
			if len(r.Blocks) == 0 {
				continue
			}
			blk := r.Blocks[0]
			if len(blk.Args) != 0 {
				return fmt.Errorf("%s block has %d arguments, want 0", op.OpCode, len(blk.Args))
			}
			if term := blk.Operations[len(blk.Operations)-1]; term.OpCode == "cuda_tile.yield" && len(term.Operands) != len(op.Results) {
				return fmt.Errorf("%s in %s region %d has %d operands, want %d", term.OpCode, op.OpCode, i, len(term.Operands), len(op.Results))
			}
		}
		return nil
	default:
		return nil
	}
	switch {
	case len(op.Results) != carried:
		return fmt.Errorf("%s has %d results, want %d", op.OpCode, len(op.Results), carried)
	case len(blk.Args) != args:
		return fmt.Errorf("%s block has %d arguments, want %d", op.OpCode, len(blk.Args), args)
	case term.OpCode != want:
		return fmt.Errorf("%s region ends in %s, want %s", op.OpCode, term.OpCode, want)
	case len(term.Operands) != carried:
		return fmt.Errorf("%s in %s has %d operands, want %d", term.OpCode, op.OpCode, len(term.Operands), carried)
	}
	return nil
}

package tilebuild

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// A Builder accumulates the operations of one function body.
// The zero value is an empty builder ready to use.
type Builder struct {
	// Loc, if not the zero Location, is the source location given to
	// each operation emitted while it is set.
	Loc tileir.Location

	ops  []*tileir.Operation
	next int
}

// Ops returns the operations emitted so far, in order.
func (b *Builder) Ops() []*tileir.Operation { return b.ops }

// Len returns the number of operations emitted so far, not counting those
// inside regions.
func (b *Builder) Len() int { return len(b.ops) }

// Param returns a function parameter named name, which must start with %.
func Param(name string, ty tileir.Type) *tileir.Param {
	return &tileir.Param{Name: name, Type: ty.String(), TypeVal: ty}
}

// Name returns a new SSA value name, such as %prefix_3, unique in b.
func (b *Builder) Name(prefix string) string {
	id := b.next
	b.next++
	return fmt.Sprintf("%%%s_%d", prefix, id)
}

// Emit appends an operation built from its fields, adding the cuda_tile.
// prefix to opCode if it has none. Its text is printed
// from the same fields ([tileir.Operation.String]), so text and bytecode
// cannot disagree.
func (b *Builder) Emit(results []string, opCode string, operands []string, attrStr string, ty tileir.Type) *tileir.Operation {
	if !strings.HasPrefix(opCode, "cuda_tile.") {
		opCode = "cuda_tile." + opCode
	}
	op := &tileir.Operation{
		Results:    results,
		OpCode:     opCode,
		Operands:   operands,
		Attributes: attrStr,
		TypeVal:    ty,
		Loc:        b.Loc,
	}
	if ty != nil {
		op.Type = ty.String()
	}
	b.ops = append(b.ops, op)
	return op
}

package lower

import (
	"context"
	"errors"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// TestEvalChecksOpTable checks that EvalTileIR and VerifyTileIRModule refuse a module
// that breaks the cuda-tile operation table with the op-table error, so
// the check on the path from a lowering to a verdict cannot be removed
// without a test failing. The encoder's own checks would refuse each of
// these modules too, with a different error.
func TestEvalChecksOpTable(t *testing.T) {
	k := rmsNormKernel("rmsnorm", 64, 1e-5)
	mod, err := LowerTileIR(rowKernel(k, 1))
	if err != nil {
		t.Fatal(err)
	}
	firstAddf := func(m *tileir.Module) *tileir.Operation {
		i := slices.IndexFunc(m.Functions[0].Operations, func(op *tileir.Operation) bool { return op.OpCode == "cuda_tile.addf" })
		if i < 0 {
			t.Fatal("no addf")
		}
		return m.Functions[0].Operations[i]
	}
	mutants := map[string]func(*tileir.Operation){
		"unknown op":       func(op *tileir.Operation) { op.OpCode = "cuda_tile.reduce_sum" },
		"three operands":   func(op *tileir.Operation) { op.Operands = append(op.Operands, op.Operands[0]) },
		"no rounding mode": func(op *tileir.Operation) { op.Attributes = "" },
	}
	ctx := context.Background()
	for name, mutate := range mutants {
		t.Run(name, func(t *testing.T) {
			m := cloneModule(mod)
			mutate(firstAddf(m))
			in := randomInputs(k, 1, 1)
			if _, err := evalOutput(m, k, in, 1); !errors.Is(err, tileir.ErrOpTable) {
				t.Errorf("EvalTileIR = %v, want tileir.ErrOpTable", err)
			}
			if _, err := VerifyTileIRModule(ctx, rowKernel(k, 1), m); !errors.Is(err, tileir.ErrOpTable) {
				t.Errorf("VerifyTileIRModule = %v, want tileir.ErrOpTable", err)
			}
		})
	}
}

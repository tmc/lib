package hoppertileir

import (
	"context"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/tileir"
)

// binOpKernel returns an elementwise kernel of width d computing body over
// two row inputs, a and b.
func binOpKernel(name, body string, d int) cudalower.RowKernel {
	return cudalower.RowKernel{
		Name: name,
		D:    d,
		Inputs: []cudalower.RowTensor{
			{Name: "a", DType: cudalower.F32, Kind: cudalower.RowData},
			{Name: "b", DType: cudalower.F32, Kind: cudalower.RowData},
		},
		Values:  []cudalower.RowValue{{Name: "y", Body: cudalower.MustLambda(body), Args: []string{"a", "b"}}},
		Outputs: []cudalower.RowTensor{{Name: "out", DType: cudalower.F32, Kind: cudalower.RowData, Value: "y"}},
	}
}

// TestVerifyBinaryOps runs Verify on kernels built around divf, maxf and
// minf, then checks that VerifyModule rejects mutants of each: the
// operation replaced by its opposite, its operands swapped, and the
// operation dropped (its uses read its first operand). The divisor is
// kept at least 1 in magnitude so the reference is well conditioned.
func TestVerifyBinaryOps(t *testing.T) {
	swap := func(op *tileir.Operation) { op.Operands[0], op.Operands[1] = op.Operands[1], op.Operands[0] }
	rename := func(code string) func(*tileir.Operation) {
		return func(op *tileir.Operation) { op.OpCode = code }
	}
	tests := []struct {
		name    string
		body    string
		op      string
		mutants map[string]func(*tileir.Operation)
	}{
		{"div", "(div $0 (add (abs $1) 1))", "cuda_tile.divf", map[string]func(*tileir.Operation){
			"mulf":    rename("cuda_tile.mulf"),
			"swapped": swap,
		}},
		{"max", "(max $0 $1)", "cuda_tile.maxf", map[string]func(*tileir.Operation){
			"minf": rename("cuda_tile.minf"),
		}},
		{"min", "(min $0 $1)", "cuda_tile.minf", map[string]func(*tileir.Operation){
			"maxf": rename("cuda_tile.maxf"),
		}},
	}
	ctx := context.Background()
	const d, rows = 64, 4
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			k := binOpKernel("binop_"+tt.name, tt.body, d)
			step := rowKernel(k, rows)
			mod, err := Lower(step)
			if err != nil {
				t.Fatal(err)
			}
			rep, err := VerifyModule(ctx, step, mod)
			skipNoCompiler(t, err)
			if err != nil {
				t.Fatal(err)
			}
			if rep.Elements != rows*d || !(rep.ToleranceUsed <= 1) {
				t.Fatalf("compared %d elements (want %d), tolerance used %g", rep.Elements, rows*d, rep.ToleranceUsed)
			}
			if n := countOps(mod, tt.op); n != 1 {
				t.Fatalf("module has %d %s, want 1", n, tt.op)
			}
			tt.mutants["dropped"] = nil
			for name, mutate := range tt.mutants {
				t.Run(name, func(t *testing.T) {
					m := cloneModule(mod)
					if mutate == nil {
						m = dropOp(t, m, tt.op)
					} else {
						for _, op := range m.Functions[0].Operations {
							if op.OpCode == tt.op {
								mutate(op)
							}
						}
					}
					rep, err := VerifyModule(ctx, step, m)
					if err == nil {
						t.Fatalf("VerifyModule accepted the mutant (max |tileir-ref| %g)", rep.TileIRMaxAbsDiff)
					}
					// The rejection must be the Tile IR output's, with
					// the CUDA side still agreeing.
					if rep == nil || rep.CUDAMaxAbsDiff > agreeAbs+agreeRel || rep.TileIRMaxAbsDiff <= agreeAbs || !(rep.ToleranceUsed > 1) {
						t.Fatalf("rejected for another reason: %v", err)
					}
					t.Logf("rejected: max |tileir-ref| %.3g", rep.TileIRMaxAbsDiff)
				})
			}
		})
	}
}

func countOps(m *tileir.Module, code string) int {
	n := 0
	for _, op := range m.Functions[0].Operations {
		if op.OpCode == code {
			n++
		}
	}
	return n
}

// dropOp removes the one operation spelled code from m; its uses read its
// first operand instead.
func dropOp(t *testing.T, m *tileir.Module, code string) *tileir.Module {
	t.Helper()
	fn := m.Functions[0]
	var kept []*tileir.Operation
	var from, to string
	for _, op := range fn.Operations {
		if op.OpCode == code {
			from, to = op.Results[0], op.Operands[0]
			continue
		}
		kept = append(kept, op)
	}
	if from == "" {
		t.Fatalf("no %s to drop", code)
	}
	for _, op := range kept {
		for i, o := range op.Operands {
			if o == from {
				op.Operands[i] = to
			}
		}
	}
	fn.Operations = kept
	return m
}

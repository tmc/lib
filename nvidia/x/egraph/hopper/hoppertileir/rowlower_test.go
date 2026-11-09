package hoppertileir

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/egraph/hopper"
	"github.com/tmc/lib/nvidia/x/tileir"
	"github.com/tmc/lib/nvidia/x/tileirdisasm"
)

func softmaxKernel(d int) hopper.RowKernel {
	return hopper.RowKernel{
		Name:   fmt.Sprintf("softmax_%d", d),
		D:      d,
		Inputs: []hopper.RowTensor{{Name: "x", DType: hopper.F32, Kind: hopper.RowData}},
		Values: []hopper.RowValue{
			{Name: "m", Reduce: "max", Body: hopper.MustLambda("$0"), Args: []string{"x"}},
			{Name: "e", Body: hopper.MustLambda("(exp (sub $0 $1))"), Args: []string{"x", "m"}},
			{Name: "s", Reduce: "sum", Body: hopper.MustLambda("$0"), Args: []string{"e"}},
			{Name: "y", Body: hopper.MustLambda("(div $0 $1)"), Args: []string{"e", "s"}},
		},
		Outputs: []hopper.RowTensor{{Name: "out", DType: hopper.F32, Kind: hopper.RowData, Value: "y"}},
	}
}

func layerNormKernel(d int) hopper.RowKernel {
	return hopper.RowKernel{
		Name: fmt.Sprintf("layernorm_%d", d),
		D:    d,
		Inputs: []hopper.RowTensor{
			{Name: "x", DType: hopper.F32, Kind: hopper.RowData},
			{Name: "weight", DType: hopper.F32, Kind: hopper.ColVector},
			{Name: "bias", DType: hopper.F32, Kind: hopper.ColVector},
		},
		Values: []hopper.RowValue{
			{Name: "s", Reduce: "sum", Body: hopper.MustLambda("$0"), Args: []string{"x"}},
			{Name: "xc", Body: hopper.MustLambda(fmt.Sprintf("(sub $0 (div $1 %d))", d)), Args: []string{"x", "s"}},
			{Name: "v", Reduce: "sum", Body: hopper.MustLambda("(mul $0 $0)"), Args: []string{"xc"}},
			{Name: "y", Body: hopper.MustLambda(fmt.Sprintf("(add (mul (mul $0 (rsqrt (add (div $1 %d) 1e-5))) $2) $3)", d)), Args: []string{"xc", "v", "weight", "bias"}},
		},
		Outputs: []hopper.RowTensor{{Name: "out", DType: hopper.F32, Kind: hopper.RowData, Value: "y"}},
	}
}

func rowKernels() []hopper.RowKernel {
	var ks []hopper.RowKernel
	for _, d := range []int{2048, 4096, 2047, 7} {
		ks = append(ks, rmsNormKernel(fmt.Sprintf("rmsnorm_%d", d), d, 1e-5))
	}
	return append(ks,
		residualRMSNormKernel("residual_rmsnorm_2048", 2048, 1e-5),
		softmaxKernel(2048),
		softmaxKernel(1023),
		layerNormKernel(2048),
		layerNormKernel(333),
		swiGLUKernel("swiglu_2048", 2048),
	)
}

func randomInputs(k hopper.RowKernel, rows int, seed uint64) map[string][]float32 {
	rng := rand.New(rand.NewPCG(seed, seed+1))
	in := make(map[string][]float32)
	for _, t := range k.Inputs {
		n := rows * k.D
		if t.Kind == hopper.ColVector {
			n = k.D
		}
		b := make([]float32, n)
		for i := range b {
			b[i] = rng.Float32()*4 - 2
		}
		in[t.BufferName()] = b
	}
	return in
}

// evalRows interprets mod for rows rows and compares it with the float64
// reference of k.
func evalRows(t *testing.T, k hopper.RowKernel, mod *tileir.Module, rows int) (float64, error) {
	t.Helper()
	in := randomInputs(k, rows, 7)
	refs, err := referenceRow(k, in, rows)
	if err != nil {
		t.Fatal(err)
	}
	ref := refs[k.Outputs[0].Name]
	got, err := evalOutput(mod, k, in, rows)
	if err != nil {
		return 0, err
	}
	return compareToReference(ref, got)
}

// evalOutput runs mod with Eval on in for rows rows and returns k's first
// output.
func evalOutput(mod *tileir.Module, k hopper.RowKernel, in map[string][]float32, rows int) ([]float32, error) {
	bufs := maps.Clone(in)
	out := make([]float32, rows*k.D)
	for i := range out {
		out[i] = float32(math.NaN())
	}
	bufs[k.Outputs[0].Name] = out
	if err := Eval(mod, rowKernel(k, rows), bufs); err != nil {
		return nil, err
	}
	return out, nil
}

// TestRowReductionsMatchReference interprets the stripped, encoded and
// decoded module of every row kernel and compares it with the float64
// reference, which never sees the module.
func TestRowReductionsMatchReference(t *testing.T) {
	for _, k := range rowKernels() {
		t.Run(k.Name, func(t *testing.T) {
			mod, err := Lower(hopper.PlanKernel{Row: &k})
			if err != nil {
				t.Fatal(err)
			}
			if err := mod.CheckOpTable(); err != nil {
				t.Fatal(err)
			}
			if len(mod.Comments) != 0 {
				t.Fatalf("module has comments: %q", mod.Comments)
			}
			diff, err := evalRows(t, k, mod, 3)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("D=%d: %d ops, max |tileir-ref| = %.3g", k.D, len(mod.Functions[0].Operations), diff)
		})
	}
}

// TestModuleMeaningIsItsOperations checks that comments, Operation.Raw and
// SSA names change nothing: each variant must evaluate bit for bit like the
// module Lower returned.
func TestModuleMeaningIsItsOperations(t *testing.T) {
	k := rmsNormKernel("rmsnorm_2048", 2048, 1e-5)
	mod, err := Lower(hopper.PlanKernel{Row: &k})
	if err != nil {
		t.Fatal(err)
	}
	in := randomInputs(k, 2, 3)
	want, err := evalOutput(mod, k, in, 2)
	if err != nil {
		t.Fatal(err)
	}

	commented := cloneModule(mod)
	commented.Comments = []string{"// hopper.reduce: %ld_1=sum", "// hopper.d: 1", "// hopper.epilogue: (neg $0)"}
	raw := cloneModule(mod)
	for _, op := range raw.Functions[0].Operations {
		op.Raw = "%garbage = cuda_tile.reduce_sum %x : tile<f32>"
	}
	renamed := cloneModule(mod)
	rename := func(s string) string { return "%renamed_" + strings.TrimPrefix(s, "%") }
	fn := renamed.Functions[0]
	for _, op := range fn.Operations {
		for i := range op.Results {
			op.Results[i] = rename(op.Results[i])
		}
		for i := range op.Operands {
			if !slices.ContainsFunc(fn.Params, func(p *tileir.Param) bool { return p.Name == op.Operands[i] }) {
				op.Operands[i] = rename(op.Operands[i])
			}
		}
	}
	for name, m := range map[string]*tileir.Module{"comments": commented, "raw": raw, "renamed": renamed} {
		got, err := evalOutput(m, k, in, 2)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if !slices.Equal(got, want) {
			t.Errorf("%s: output changed", name)
		}
	}
}

func cloneModule(m *tileir.Module) *tileir.Module {
	c, err := stripComments(m)
	if err != nil {
		panic(err)
	}
	return c
}

// rmsNormMutants returns mutated copies of the RMSNorm module mod at width d,
// each a defect a check must reject.
func rmsNormMutants(t *testing.T, d int) map[string]*tileir.Module {
	t.Helper()
	k := rmsNormKernel("rmsnorm", d, 1e-5)
	mod, err := Lower(hopper.PlanKernel{Row: &k})
	if err != nil {
		t.Fatal(err)
	}
	ops := mod.Functions[0].Operations
	// The sum of squares is a chain of FP64 addf ops, one per column after
	// the first.
	var chain []*tileir.Operation
	for _, op := range ops {
		if op.OpCode == "cuda_tile.addf" && strings.Contains(op.Type, "f64") {
			chain = append(chain, op)
		}
	}
	if len(chain) != d-1 {
		t.Fatalf("found %d accumulation ops, want %d", len(chain), d-1)
	}
	mutants := make(map[string]*tileir.Module)

	// The cmp3 defect: the reduction is an elementwise add of zero, and a
	// comment names the sum the interpreter used to substitute.
	old := k
	old.Values = slices.Clone(k.Values)
	old.Values[0] = hopper.RowValue{Name: "ss", Body: hopper.MustLambda("(add (mul $0 $0) 0)"), Args: []string{"x"}}
	m, err := Lower(hopper.PlanKernel{Row: &old})
	if err != nil {
		t.Fatal(err)
	}
	for _, op := range m.Functions[0].Operations {
		if op.OpCode == "cuda_tile.addf" {
			m.Comments = append(m.Comments, "// hopper.reduce: "+op.Results[0]+"=sum")
		}
	}
	mutants["elementwise add of zero"] = m

	// A reduction over half the row: the final conversion reads the
	// accumulator after d/2 columns.
	m = cloneModule(mod)
	half := chain[d/2-2].Results[0]
	for _, op := range m.Functions[0].Operations {
		if op.OpCode == "cuda_tile.ftof" && slices.Contains(op.Operands, chain[len(chain)-1].Results[0]) {
			op.Operands = []string{half}
		}
	}
	mutants["half width"] = m

	// One accumulation op dropped: its uses read its first operand.
	m = cloneModule(mod)
	drop := chain[d/3]
	var kept []*tileir.Operation
	for _, op := range m.Functions[0].Operations {
		if slices.Equal(op.Results, drop.Results) {
			continue
		}
		for i, o := range op.Operands {
			if o == drop.Results[0] {
				op.Operands[i] = drop.Operands[0]
			}
		}
		kept = append(kept, op)
	}
	m.Functions[0].Operations = kept
	mutants["dropped op"] = m

	// sum/D becomes D/sum.
	m = cloneModule(mod)
	swapped := false
	for _, op := range m.Functions[0].Operations {
		if op.OpCode == "cuda_tile.divf" {
			op.Operands[0], op.Operands[1] = op.Operands[1], op.Operands[0]
			swapped = true
		}
	}
	if !swapped {
		t.Fatal("no divf to swap")
	}
	mutants["swapped operand"] = m
	return mutants
}

// TestInterpreterRejectsMutants checks that the reference comparison
// rejects each defect, including the cmp3 one with its comment in place.
func TestInterpreterRejectsMutants(t *testing.T) {
	for _, d := range []int{2048, 4096, 2047} {
		k := rmsNormKernel("rmsnorm", d, 1e-5)
		for name, m := range rmsNormMutants(t, d) {
			t.Run(fmt.Sprint(d, "/", name), func(t *testing.T) {
				diff, err := evalRows(t, k, m, 2)
				if err == nil {
					t.Fatalf("mutant agrees with the reference (max |diff| %g)", diff)
				}
				t.Logf("rejected: max |tileir-ref| = %.3g", diff)
			})
		}
	}
}

// TestVerifyModuleRejectsMutants runs the dual-target gate itself, with
// CUDA under cudahostemu, on the unmutated module and on each mutant.
func TestVerifyModuleRejectsMutants(t *testing.T) {
	ctx := context.Background()
	k := rmsNormKernel("rmsnorm", 2048, 1e-5)
	step := rowKernel(k, 2)
	rep, err := Verify(ctx, step)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if rep.Elements != 2*2048 {
		t.Fatalf("compared %d elements, want %d", rep.Elements, 2*2048)
	}
	t.Logf("unmutated: max |cuda-ref| %.3g, max |tileir-ref| %.3g", rep.CUDAMaxAbsDiff, rep.TileIRMaxAbsDiff)
	for name, m := range rmsNormMutants(t, 2048) {
		t.Run(name, func(t *testing.T) {
			rep, err := VerifyModule(ctx, step, m)
			if err == nil {
				t.Fatalf("VerifyModule accepted the mutant: %+v", rep)
			}
			t.Logf("rejected: max |tileir-ref| %.3g", rep.TileIRMaxAbsDiff)
		})
	}
}

// TestVerifyRowReductions runs the dual-target gate on one kernel of each
// kind of reduction.
func TestVerifyRowReductions(t *testing.T) {
	ctx := context.Background()
	for _, k := range []hopper.RowKernel{softmaxKernel(1024), layerNormKernel(2048), residualRMSNormKernel("residual_rmsnorm_4096", 4096, 1e-5)} {
		t.Run(k.Name, func(t *testing.T) {
			rep, err := Verify(ctx, rowKernel(k, 2))
			if errors.Is(err, cudahostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("max |cuda-ref| %.3g, max |tileir-ref| %.3g over %d elements", rep.CUDAMaxAbsDiff, rep.TileIRMaxAbsDiff, rep.Elements)
		})
	}
}

func TestLowerRowRefuses(t *testing.T) {
	bf16 := rmsNormKernel("bf16_out", 64, 1e-5)
	bf16.Outputs[0].DType = hopper.BF16
	round := rmsNormKernel("round", 64, 1e-5)
	round.Values[1].Body = hopper.MustLambda("(bf16 $0)")
	round.Values[1].Args = []string{"x"}
	for _, k := range []hopper.RowKernel{bf16, round} {
		if _, err := Lower(hopper.PlanKernel{Row: &k}); err == nil {
			t.Errorf("%s: Lower succeeded", k.Name)
		}
	}
	if _, err := Lower(hopper.PlanKernel{Row: &bf16}); !errors.Is(err, ErrUnsupported) {
		t.Errorf("bf16 output: %v, want ErrUnsupported", err)
	}

}

// TestRowModuleRoundTrips checks that each row module's text parses with
// tileirdisasm's parser and encodes to the same bytecode, and that the
// bytecode decodes to the same number of operations.
func TestRowModuleRoundTrips(t *testing.T) {
	for _, k := range rowKernels() {
		t.Run(k.Name, func(t *testing.T) {
			mod, err := Lower(hopper.PlanKernel{Row: &k})
			if err != nil {
				t.Fatal(err)
			}
			want, err := mod.EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			parsed, err := tileirdisasm.ParseString(mod.String())
			if err != nil {
				t.Fatal(err)
			}
			got, err := parsed.EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, want) {
				t.Fatalf("bytecode of the reparsed text differs (%d vs %d bytes)", len(got), len(want))
			}
			bm, err := tileir.DecodeBytecodeBytes(want)
			if err != nil {
				t.Fatal(err)
			}
			dec := bm.ToModule()
			if n, m := len(dec.Functions[0].Operations), len(mod.Functions[0].Operations); n != m {
				t.Fatalf("decoded %d operations, want %d", n, m)
			}
		})
	}
}

// TestVerifyModuleChecksEveryOutput mutates only the second of two outputs.
func TestVerifyModuleChecksEveryOutput(t *testing.T) {
	k := residualRMSNormKernel("residual_rmsnorm_two_out", 256, 1e-5)
	k.Outputs = append(k.Outputs, hopper.RowTensor{Name: "h_out", DType: hopper.F32, Kind: hopper.RowData, Value: "h"})
	step := rowKernel(k, 2)
	mod, err := Lower(hopper.PlanKernel{Row: &k})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	rep, err := VerifyModule(ctx, step, mod)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if rep.Elements != 2*2*256 {
		t.Fatalf("compared %d elements, want %d", rep.Elements, 2*2*256)
	}

	// Store h_out from the wrong value: x instead of x + residual.
	bad := cloneModule(mod)
	ops := bad.Functions[0].Operations
	var x string
	for _, op := range ops {
		if op.OpCode == "cuda_tile.load_ptr_tko" && x == "" && strings.Contains(op.Type, "256x") {
			x = op.Results[0]
		}
	}
	var stores []*tileir.Operation
	for _, op := range ops {
		if op.OpCode == "cuda_tile.store_ptr_tko" {
			stores = append(stores, op)
		}
	}
	if x == "" || len(stores) != 2 {
		t.Fatalf("found load %q and %d stores", x, len(stores))
	}
	stores[1].Operands[1] = x
	if _, err := VerifyModule(ctx, step, bad); err == nil {
		t.Fatal("VerifyModule accepted a module whose second output is wrong")
	}
}

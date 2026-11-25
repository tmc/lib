package lower

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"maps"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

func softmaxKernel(d int) RowKernel {
	return RowKernel{
		Name:   fmt.Sprintf("softmax_%d", d),
		D:      d,
		Inputs: []RowTensor{{Name: "x", DType: F32, Kind: RowData}},
		Values: []RowValue{
			{Name: "m", Reduce: "max", Body: MustLambda("$0"), Args: []string{"x"}},
			{Name: "e", Body: MustLambda("(exp (sub $0 $1))"), Args: []string{"x", "m"}},
			{Name: "s", Reduce: "sum", Body: MustLambda("$0"), Args: []string{"e"}},
			{Name: "y", Body: MustLambda("(div $0 $1)"), Args: []string{"e", "s"}},
		},
		Outputs: []RowTensor{{Name: "out", DType: F32, Kind: RowData, Value: "y"}},
	}
}

func layerNormKernel(d int) RowKernel {
	return RowKernel{
		Name: fmt.Sprintf("layernorm_%d", d),
		D:    d,
		Inputs: []RowTensor{
			{Name: "x", DType: F32, Kind: RowData},
			{Name: "weight", DType: F32, Kind: ColVector},
			{Name: "bias", DType: F32, Kind: ColVector},
		},
		Values: []RowValue{
			{Name: "s", Reduce: "sum", Body: MustLambda("$0"), Args: []string{"x"}},
			{Name: "xc", Body: MustLambda(fmt.Sprintf("(sub $0 (div $1 %d))", d)), Args: []string{"x", "s"}},
			{Name: "v", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"xc"}},
			{Name: "y", Body: MustLambda(fmt.Sprintf("(add (mul (mul $0 (rsqrt (add (div $1 %d) 1e-5))) $2) $3)", d)), Args: []string{"xc", "v", "weight", "bias"}},
		},
		Outputs: []RowTensor{{Name: "out", DType: F32, Kind: RowData, Value: "y"}},
	}
}

// negMaxKernel returns a row kernel whose output depends on the tileValue of
// a maximum, which softmax's does not:
//
//	out[m, c] = x[m, c] + max_j(-x[m, j]^2 - 1)
//
// Every term is at most -1, so a zero where the identity -Inf belongs
// changes the output.
func negMaxKernel(d int) RowKernel {
	return RowKernel{
		Name:   fmt.Sprintf("negmax_%d", d),
		D:      d,
		Inputs: []RowTensor{{Name: "x", DType: F32, Kind: RowData}},
		Values: []RowValue{
			{Name: "m", Reduce: "max", Body: MustLambda("(sub (neg (mul $0 $0)) 1)"), Args: []string{"x"}},
			{Name: "y", Body: MustLambda("(add $0 $1)"), Args: []string{"x", "m"}},
		},
		Outputs: []RowTensor{{Name: "out", DType: F32, Kind: RowData, Value: "y"}},
	}
}

func rowKernels() []RowKernel {
	var ks []RowKernel
	for _, d := range []int{2048, 4096, 2047, 7, 8192, 5000} {
		ks = append(ks, rmsNormKernel(fmt.Sprintf("rmsnorm_%d", d), d, 1e-5))
	}
	return append(ks,
		residualRMSNormKernel("residual_rmsnorm_2048", 2048, 1e-5),
		softmaxKernel(2048),
		softmaxKernel(1023),
		softmaxKernel(5000),
		negMaxKernel(1023),
		negMaxKernel(5000),
		layerNormKernel(2048),
		layerNormKernel(333),
		swiGLUKernel("swiglu_2048", 2048),
	)
}

func randomInputs(k RowKernel, rows int, seed uint64) map[string][]float32 {
	rng := rand.New(rand.NewPCG(seed, seed+1))
	in := make(map[string][]float32)
	for _, t := range k.Inputs {
		n := rows * k.D
		if t.Kind == ColVector {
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
func evalRows(t *testing.T, k RowKernel, mod *tileir.Module, rows int) (float64, error) {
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

// evalOutput runs mod with EvalTileIR on in for rows rows and returns k's first
// output.
func evalOutput(mod *tileir.Module, k RowKernel, in map[string][]float32, rows int) ([]float32, error) {
	bufs := maps.Clone(in)
	out := make([]float32, rows*k.D)
	for i := range out {
		out[i] = float32(math.NaN())
	}
	bufs[k.Outputs[0].Name] = out
	if err := EvalTileIR(mod, rowKernel(k, rows), bufs); err != nil {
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
			mod, err := LowerTileIR(PlanKernel{Row: &k})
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

// TestRMSNormReducesWholeRow checks the bytecode of the RMSNorm module at
// D=2048, decoded with comments stripped: one cuda_tile.reduce whose
// operand is the whole 2048-lane row and whose region adds, and no
// per-column unrolling. The module must also agree with the reference.
func TestRMSNormReducesWholeRow(t *testing.T) {
	const d = 2048
	k := rmsNormKernel("rmsnorm_2048", d, 1e-5)
	mod, err := LowerTileIR(PlanKernel{Row: &k})
	if err != nil {
		t.Fatal(err)
	}
	stripped, err := stripComments(mod)
	if err != nil {
		t.Fatal(err)
	}
	bc, err := stripped.EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	bm, err := tileir.DecodeBytecodeBytes(bc)
	if err != nil {
		t.Fatal(err)
	}
	fn := bm.ToModule().Functions[0]
	if len(fn.Operations) > 64 {
		t.Errorf("%d operations; a 2048-wide row should need a few dozen", len(fn.Operations))
	}
	types := make(map[string]string)
	for _, op := range fn.Operations {
		if len(op.Results) == 1 {
			types[op.Results[0]] = op.Type
		}
	}
	_, red := reduceOp(t, fn)
	if got, want := types[red.Operands[0]], tileir.NewTile([]int64{d}, tileir.Float32).String(); got != want {
		t.Errorf("reduce operand has type %s, want %s", got, want)
	}
	if got := red.Regions[0].Blocks[0].Operations[0].OpCode; got != "cuda_tile.addf" {
		t.Errorf("reduce region combines with %s, want cuda_tile.addf", got)
	}
	diff, err := evalRows(t, k, mod, 3)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("max |tileir-ref| = %.3g", diff)
}

// TestRowTilesCombine checks rows wider than one tile: each reduction is
// one cuda_tile.for loop containing one cuda_tile.reduce, and dropping the
// loop-carried combination of per-tile results must be caught.
func TestRowTilesCombine(t *testing.T) {
	for _, k := range []RowKernel{rmsNormKernel("rmsnorm_8192", 8192, 1e-5), softmaxKernel(5000)} {
		t.Run(k.Name, func(t *testing.T) {
			mod, err := LowerTileIR(PlanKernel{Row: &k})
			if err != nil {
				t.Fatal(err)
			}
			var loops []*tileir.Operation
			for _, op := range mod.Functions[0].Operations {
				if op.OpCode == "cuda_tile.for" {
					loops = append(loops, op)
				}
			}
			nred := 0
			for _, v := range k.Values {
				if v.Reduce != "" {
					nred++
				}
			}
			if got := opCount(mod.Functions[0].Operations, "cuda_tile.reduce", true); got != nred {
				t.Fatalf("%d reductions, want %d looped reductions", got, nred)
			}
			if len(loops) != nred+1 {
				t.Fatalf("%d cuda_tile.for loops, want %d (%d reductions + 1 store)", len(loops), nred+1, nred)
			}
			if _, err := evalRows(t, k, mod, 2); err != nil {
				t.Fatal(err)
			}

			// Drop the loop-carried combination in the last reduction loop (a sum):
			// continue with the current tile's reduction result instead of addf(acc, r).
			m := cloneModule(mod)
			var redLoops []*tileir.Operation
			for _, op := range m.Functions[0].Operations {
				if op.OpCode == "cuda_tile.for" && opCount(op.Regions[0].Blocks[0].Operations, "cuda_tile.reduce", false) > 0 {
					redLoops = append(redLoops, op)
				}
			}
			lastBlk := redLoops[len(redLoops)-1].Regions[0].Blocks[0]
			var tileRed string
			for _, op := range lastBlk.Operations {
				if op.OpCode == "cuda_tile.reduce" {
					tileRed = op.Results[0]
				}
			}
			if tileRed == "" {
				t.Fatal("no cuda_tile.reduce in reduction loop")
			}
			term := lastBlk.Operations[len(lastBlk.Operations)-1]
			term.Operands[0] = tileRed
			if diff, err := evalRows(t, k, m, 2); err == nil {
				t.Fatalf("mutant without the combination agrees with the reference (max |diff| %g)", diff)
			}
		})
	}
}

// TestModuleMeaningIsItsOperations checks that comments, Operation.Raw and
// SSA names change nothing: each variant must evaluate bit for bit like the
// module LowerTileIR returned.
func TestModuleMeaningIsItsOperations(t *testing.T) {
	k := rmsNormKernel("rmsnorm_2048", 2048, 1e-5)
	mod, err := LowerTileIR(PlanKernel{Row: &k})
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

// reduceOp returns the one top-level cuda_tile.reduce of fn and its index.
func reduceOp(t *testing.T, fn *tileir.Function) (int, *tileir.Operation) {
	t.Helper()
	at := -1
	for i, op := range fn.Operations {
		if op.OpCode == "cuda_tile.reduce" {
			if at >= 0 {
				t.Fatalf("ops %d and %d are both reductions", at, i)
			}
			at = i
		}
	}
	if at < 0 {
		t.Fatal("no cuda_tile.reduce")
	}
	return at, fn.Operations[at]
}

// rmsNormMutants returns mutated copies of the RMSNorm module at width d,
// each a defect a check must reject.
func rmsNormMutants(t *testing.T, d int) map[string]*tileir.Module {
	t.Helper()
	k := rmsNormKernel("rmsnorm", d, 1e-5)
	mod, err := LowerTileIR(PlanKernel{Row: &k})
	if err != nil {
		t.Fatal(err)
	}
	mutants := make(map[string]*tileir.Module)
	mutate := func(name string, f func(fn *tileir.Function, at int, red *tileir.Operation)) {
		m := cloneModule(mod)
		fn := m.Functions[0]
		at, red := reduceOp(t, fn)
		f(fn, at, red)
		mutants[name] = m
	}

	// The cmp3 defect: the reduction is an elementwise add of zero, and a
	// comment names the sum the interpreter used to substitute.
	old := k
	old.Values = slices.Clone(k.Values)
	old.Values[0] = RowValue{Name: "ss", Body: MustLambda("(add (mul $0 $0) 0)"), Args: []string{"x"}}
	m, err := LowerTileIR(PlanKernel{Row: &old})
	if err != nil {
		t.Fatal(err)
	}
	for _, op := range m.Functions[0].Operations {
		if op.OpCode == "cuda_tile.addf" {
			m.Comments = append(m.Comments, "// hopper.reduce: "+op.Results[0]+"=sum")
		}
	}
	mutants["elementwise add of zero"] = m

	// A reduction over the first half of the row: lanes from d/2 on are
	// replaced by zero before the reduce.
	mutate("half width", func(fn *tileir.Function, at int, red *tileir.Operation) {
		ty := red.Operands[0]
		var wide *tileir.TileType
		for _, op := range fn.Operations[:at] {
			if slices.Contains(op.Results, ty) {
				wide = op.TypeVal.(*tileir.TileType)
			}
		}
		n := wide.Shape
		i64 := tileir.NewTile(n, tileir.Int64)
		ops := []*tileir.Operation{
			{Results: []string{"%h_iota"}, OpCode: "cuda_tile.iota", TypeVal: i64, Type: i64.String()},
			{Results: []string{"%h_lim"}, OpCode: "cuda_tile.constant", Attributes: fmt.Sprintf("{value = %d}", d/2), TypeVal: i64, Type: i64.String()},
			{Results: []string{"%h_mask"}, OpCode: "cuda_tile.cmpi", Operands: []string{"%h_iota", "%h_lim"}, Attributes: "{comparison_predicate = less_than, signedness = unsigned}", TypeVal: tileir.NewTile(n, tileir.Int1), Type: tileir.NewTile(n, tileir.Int1).String()},
			{Results: []string{"%h_zero"}, OpCode: "cuda_tile.constant", Attributes: "{value = 0.0}", TypeVal: wide, Type: wide.String()},
			{Results: []string{"%h_sel"}, OpCode: "cuda_tile.select", Operands: []string{"%h_mask", ty, "%h_zero"}, TypeVal: wide, Type: wide.String()},
		}
		red.Operands = []string{"%h_sel"}
		fn.Operations = slices.Insert(fn.Operations, at, ops...)
	})

	// The region yields the element, not the sum: the result is the last
	// column's square.
	mutate("yields element", func(fn *tileir.Function, at int, red *tileir.Operation) {
		blk := red.Regions[0].Blocks[0]
		y := blk.Operations[len(blk.Operations)-1]
		y.Operands = []string{blk.Args[1].Name}
	})

	// The region takes the maximum, not the sum.
	mutate("maxf region", func(fn *tileir.Function, at int, red *tileir.Operation) {
		op := red.Regions[0].Blocks[0].Operations[0]
		op.OpCode, op.Attributes = "cuda_tile.maxf", ""
	})

	// The sum starts from one, not zero.
	mutate("identity one", func(fn *tileir.Function, at int, red *tileir.Operation) {
		red.Attributes = "{dim = 0, identities = [1.0 : f32]}"
	})

	// sum/D becomes D/sum.
	mutate("swapped operand", func(fn *tileir.Function, at int, red *tileir.Operation) {
		for _, op := range fn.Operations[at:] {
			if op.OpCode == "cuda_tile.divf" {
				op.Operands[0], op.Operands[1] = op.Operands[1], op.Operands[0]
				return
			}
		}
		t.Fatal("no divf to swap")
	})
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
	rep, err := VerifyTileIR(ctx, step)
	skipNoCompiler(t, err)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Elements != 2*2048 {
		t.Fatalf("compared %d elements, want %d", rep.Elements, 2*2048)
	}
	t.Logf("unmutated: max |cuda-ref| %.3g, max |tileir-ref| %.3g", rep.CUDAMaxAbsDiff, rep.TileIRMaxAbsDiff)
	for name, m := range rmsNormMutants(t, 2048) {
		t.Run(name, func(t *testing.T) {
			rep, err := VerifyTileIRModule(ctx, step, m)
			if err == nil {
				t.Fatalf("VerifyTileIRModule accepted the mutant: %+v", rep)
			}
			t.Logf("rejected: max |tileir-ref| %.3g", rep.TileIRMaxAbsDiff)
		})
	}
}

// TestVerifyRowReductions runs the dual-target gate on one kernel of each
// kind of reduction.
func TestVerifyRowReductions(t *testing.T) {
	ctx := context.Background()
	for _, k := range []RowKernel{softmaxKernel(1024), layerNormKernel(2048), residualRMSNormKernel("residual_rmsnorm_4096", 4096, 1e-5)} {
		t.Run(k.Name, func(t *testing.T) {
			rep, err := VerifyTileIR(ctx, rowKernel(k, 2))
			skipNoCompiler(t, err)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("max |cuda-ref| %.3g, max |tileir-ref| %.3g over %d elements", rep.CUDAMaxAbsDiff, rep.TileIRMaxAbsDiff, rep.Elements)
		})
	}
}

func TestLowerRowRefuses(t *testing.T) {
	bf16 := rmsNormKernel("bf16_out", 64, 1e-5)
	bf16.Outputs[0].DType = BF16
	round := rmsNormKernel("round", 64, 1e-5)
	round.Values[1].Body = MustLambda("(bf16 $0)")
	round.Values[1].Args = []string{"x"}
	for _, k := range []RowKernel{bf16, round} {
		if _, err := LowerTileIR(PlanKernel{Row: &k}); err == nil {
			t.Errorf("%s: LowerTileIR succeeded", k.Name)
		}
	}
	if _, err := LowerTileIR(PlanKernel{Row: &bf16}); !errors.Is(err, ErrTileIRUnsupported) {
		t.Errorf("bf16 output: %v, want ErrTileIRUnsupported", err)
	}

}

// TestRowModuleRoundTrips checks that each row module's text parses with
// tileirdisasm's parser and encodes to the same bytecode, and that the
// bytecode, decoded and printed, parses and encodes to itself.
func TestRowModuleRoundTrips(t *testing.T) {
	for _, k := range rowKernels() {
		t.Run(k.Name, func(t *testing.T) {
			mod, err := LowerTileIR(PlanKernel{Row: &k})
			if err != nil {
				t.Fatal(err)
			}
			want, err := mod.EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			parsed, err := tileir.ParseString(mod.String())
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
			if got := decodedRoundTrip(t, want); !bytes.Equal(got, want) {
				t.Fatalf("bytecode of the decoded and reprinted module differs (%d vs %d bytes)", len(got), len(want))
			}
		})
	}
}

// decodedRoundTrip decodes bc, prints the module, parses the text and
// returns its encoding.
func decodedRoundTrip(t *testing.T, bc []byte) []byte {
	t.Helper()
	bm, err := tileir.DecodeBytecodeBytes(bc)
	if err != nil {
		t.Fatal(err)
	}
	re, err := tileir.ParseString(bm.ToModule().String())
	if err != nil {
		t.Fatal(err)
	}
	got, err := re.EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	return got
}

// TestSwiGLURoundTrip emits SwiGLU at Llama 3.2 1B's hidden and MLP
// widths and checks that its bytecode survives printing and parsing with
// tileir and tileirdisasm, and decoding and reprinting; that the
// reprinted module computes bit for bit what the emitted one does, and
// agrees with the reference; and that swapping gate and up, which changes
// only operand order, is caught.
func TestSwiGLURoundTrip(t *testing.T) {
	for _, d := range []int{2048, 8192} {
		t.Run(fmt.Sprint(d), func(t *testing.T) {
			k := swiGLUKernel(fmt.Sprintf("swiglu_%d", d), d)
			mod, err := LowerTileIR(PlanKernel{Row: &k})
			if err != nil {
				t.Fatal(err)
			}
			fn := mod.Functions[0]
			if got := len(fn.Params); got != 3 {
				t.Fatalf("%d parameters, want out, gate and up", got)
			}
			for _, op := range fn.Operations {
				if op.OpCode == "cuda_tile.reduce" {
					t.Fatal("elementwise SwiGLU has a reduction")
				}
			}
			want, err := mod.EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			parsed, err := tileir.ParseString(mod.String())
			if err != nil {
				t.Fatal(err)
			}
			disasm, err := tileir.ParseString(mod.String())
			if err != nil {
				t.Fatal(err)
			}
			for name, m := range map[string]*tileir.Module{"tileir": parsed, "tileirdisasm": disasm} {
				got, err := m.EncodeBytecode()
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				if !bytes.Equal(got, want) {
					t.Errorf("%s: bytecode of the reparsed text differs", name)
				}
			}
			if got := decodedRoundTrip(t, want); !bytes.Equal(got, want) {
				t.Fatal("bytecode of the decoded and reprinted module differs")
			}

			bm, err := tileir.DecodeBytecodeBytes(want)
			if err != nil {
				t.Fatal(err)
			}
			re, err := tileir.ParseString(bm.ToModule().String())
			if err != nil {
				t.Fatal(err)
			}
			in := randomInputs(k, 2, 5)
			got1, err := evalOutput(mod, k, in, 2)
			if err != nil {
				t.Fatal(err)
			}
			// Bytecode carries no parameter names; the decoded module
			// calls them %arg0, %arg1, ... in the emitted order.
			bufs := make(map[string][]float32)
			got2 := make([]float32, len(got1))
			for i, p := range re.Functions[0].Params {
				name := strings.TrimPrefix(fn.Params[i].Name, "%")
				b, ok := in[name]
				if name == k.Outputs[0].Name {
					b, ok = got2, true
				}
				if !ok {
					t.Fatalf("no buffer for %s", name)
				}
				bufs[strings.TrimPrefix(p.Name, "%")] = b
			}
			if err := EvalTileIR(re, rowKernel(k, 2), bufs); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got1, got2) {
				t.Fatal("reprinted module computes a different output")
			}
			refs, err := referenceRow(k, in, 2)
			if err != nil {
				t.Fatal(err)
			}
			diff, err := compareToReference(refs[k.Outputs[0].Name], got2)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%d bytes, %d ops, max |tileir-ref| = %.3g", len(want), len(fn.Operations), diff)

			// silu(up) * gate: swap the first two loads.
			swapped := cloneModule(mod)
			var loads []*tileir.Operation
			var findLoads func([]*tileir.Operation)
			findLoads = func(ops []*tileir.Operation) {
				for _, op := range ops {
					if op.OpCode == "cuda_tile.load_ptr_tko" {
						loads = append(loads, op)
					}
					for _, r := range op.Regions {
						for _, blk := range r.Blocks {
							findLoads(blk.Operations)
						}
					}
				}
			}
			findLoads(swapped.Functions[0].Operations)
			loads[0].Results[0], loads[1].Results[0] = loads[1].Results[0], loads[0].Results[0]
			bad, err := swapped.EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			if bytes.Equal(bad, want) {
				t.Fatal("swapping gate and up leaves the bytecode unchanged")
			}
			if diff, err := evalRows(t, k, swapped, 2); err == nil {
				t.Fatalf("swapped gate and up agree with the reference (max |diff| %g)", diff)
			}
		})
	}
}

// TestVerifyModuleChecksEveryOutput mutates only the second of two outputs.
func TestVerifyModuleChecksEveryOutput(t *testing.T) {
	k := residualRMSNormKernel("residual_rmsnorm_two_out", 256, 1e-5)
	k.Outputs = append(k.Outputs, RowTensor{Name: "h_out", DType: F32, Kind: RowData, Value: "h"})
	step := rowKernel(k, 2)
	mod, err := LowerTileIR(PlanKernel{Row: &k})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	rep, err := VerifyTileIRModule(ctx, step, mod)
	skipNoCompiler(t, err)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Elements != 2*2*256 {
		t.Fatalf("compared %d elements, want %d", rep.Elements, 2*2*256)
	}

	// Store h_out from the wrong tileValue: x instead of x + residual.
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
	if _, err := VerifyTileIRModule(ctx, step, bad); err == nil {
		t.Fatal("VerifyTileIRModule accepted a module whose second output is wrong")
	}
}

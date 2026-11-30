package kernelcheck_test

import (
	"fmt"
	"log"
	"time"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

func Example() {
	lp := kernelcheck.DefaultLaunchParams()
	lc := lp.LaunchContract()
	dims, err := lc.Grid.GridDims(1024)
	if err != nil {
		panic(err)
	}
	a, b := kernelcheck.GenerateVectorAddInputs(4, 1)
	fmt.Println(dims, lc.Block, a[0]+b[0])
	// Output:
	// [2 1 1] [128 1 1] -1.25
}

func ExampleCheckStaticFiles() {
	const cubinPath = "../../../isa/sass/testdata/roundtrip/sm121a-roundtrip.cubin.hex"
	lp := kernelcheck.DefaultLaunchParams()
	_, res, err := kernelcheck.CheckStaticFiles(cubinPath, "", "addk", lp.LaunchContract())
	if err != nil {
		panic(err)
	}
	fmt.Println(res.Kernel, res.Target, res.Facts.EncodingsVerified, res.Facts.ContractComplete, res.Facts.LaunchOK)
	// Output:
	// addk sm_121a true true true
}

func ExampleChecker() {
	const cubinPath = "../../../isa/sass/testdata/roundtrip/sm121a-roundtrip.cubin.hex"
	// A Checker bounds the disassembler it may run; the zero Checker uses
	// the default budget.
	c := kernelcheck.Checker{Disassembler: sass.Disassembler{MaxOutputBytes: 64 << 20, Timeout: time.Minute}}
	_, res, err := c.CheckStaticFiles(cubinPath, "", "addk", kernelcheck.DefaultLaunchParams().LaunchContract())
	if err != nil {
		panic(err)
	}
	fmt.Println(res.Kernel, res.Facts.ContractComplete)
	// Output:
	// addk true
}

func ExampleCheckOutputs() {
	atol, rtol := 1e-3, 0.0
	c, vs, err := kernelcheck.CheckOutputs(&kernelcheck.OutputCheck{
		Workload:  "rmsnorm_f32",
		Reference: "fp64",
		Probe:     "unaligned",
		Input:     receipt.InputSpec{Generator: "normal", Seed: 1, DType: "f32"},
		Tolerance: receipt.Tolerance{Mode: receipt.ToleranceAbsRel, ATol: &atol, RTol: &rtol},
		Outputs: []kernelcheck.Output{
			{Name: "out", Got: []float32{1, 2.004, 3}, Want: []float32{1, 2, 3}},
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(c.Verdict, c.Mismatches)
	fmt.Println(vs[0].Output, vs[0].Index)
	fmt.Println(c.Detail)
	// Output:
	// FAIL 1
	// out 1
	// probe unaligned: 1 of 3 elements outside abs_rel tolerance; worst out[1] got 2.004 want 2 |diff| 0.004 (×4)
}

func ExampleBoundOutputs() {
	// Bound a row sum, then judge a kernel's FP32 result against it.
	g := errbound.NewGraph()
	x := g.Input("x", 2, 4)
	g.Output(x.Sum(-1))
	b, err := g.Bound(errbound.FP32, [][]float64{{1, 2, 3, 4, 0.5, 0.25, 0.125, 0.0625}})
	if err != nil {
		log.Fatal(err)
	}
	got := []float32{10, 0.9375}
	outs, tol, err := kernelcheck.BoundOutputs(b, got)
	if err != nil {
		log.Fatal(err)
	}
	c, _, err := kernelcheck.CheckOutputs(&kernelcheck.OutputCheck{
		Workload: "rowsum", Reference: "errbound", Tolerance: tol, Outputs: outs,
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(c.Verdict, c.Tolerance.Bound.Algorithm, c.Tolerance.Bound.Certified)
	// Output: PASS errbound/v1 2
}

// A program that builds or verifies receipts calls RunChild before anything
// else, so the child processes kernelcheck starts are served by the same
// binary. Outside a child, RunChild returns at once.
func ExampleRunChild() {
	kernelcheck.RunChild()
	fmt.Println("not a child")
	// Output:
	// not a child
}

func ExampleCheckPTX() {
	const ptx = ".entry init() { .shared .align 16 .b8 data[16]; st.bulk.weak.shared::cta [data], 16, 0; bar.sync 0; ret; }"
	fmt.Println(kernelcheck.CheckPTX([]byte(ptx), "init"))
	// Output: <nil>
}

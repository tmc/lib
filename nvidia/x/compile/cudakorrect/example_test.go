package cudakorrect_test

import (
	"context"
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
)

func ExampleCompareSlices() {
	want := []float32{1.0, 2.0, 3.0, 4.0}
	got := []float32{1.0, 2.0, 3.5, 4.0}
	res := cudakorrect.CompareSlices("out", want, got, cudakorrect.SliceTolerance{MaxAbs: 1e-3})
	fmt.Printf("passed=%v first_mismatch=%d max_abs=%.1f exact=%d/%d\n",
		res.Passed, res.FirstMismatchIndex, res.MaxAbs, res.ExactCount, res.Elements)
	// Output:
	// passed=false first_mismatch=2 max_abs=0.5 exact=3/4
}

func ExampleCompareRouteSets() {
	res := cudakorrect.CompareRouteSets([]int32{7, 2, 5, 1}, []int32{1, 5, 2, 7})
	fmt.Printf("passed=%v missing=%v extra=%v\n", res.Passed, res.Missing, res.Extra)
	// Output:
	// passed=true missing=[] extra=[]
}

func ExampleFormatTxtar() {
	data := cudakorrect.FormatTxtar("# example bundle", []cudakorrect.BundleFile{
		{Name: "kernel/k.cu", Data: []byte("__global__ void k() {}\n")},
	})
	fmt.Print(string(data))
	// Output:
	// # example bundle
	// -- kernel/k.cu --
	// __global__ void k() {}
}

func ExampleRunner_Evaluate() {
	r := &cudakorrect.Runner{
		Oracle: func(ctx context.Context, c cudakorrect.Candidate) (cudakorrect.Verdict, error) {
			return cudakorrect.Verdict{
				Pass:    true,
				Stage:   cudakorrect.StageOracle,
				Outcome: hotswap.OutcomeOK,
			}, nil
		},
	}
	v, err := r.Evaluate(context.Background(), cudakorrect.Candidate{
		Name:   "k",
		Source: "__global__ void k() {}\n",
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("pass=%v outcome=%s unmeasured=%v\n", v.Pass, v.Outcome, v.Unmeasured)
	// Output:
	// pass=true outcome=ok unmeasured=[device timing throughput]
}

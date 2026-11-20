package errboundcuda_test

import (
	"context"
	"fmt"
	"log"
	"os"

	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound/errboundcuda"
)

func ExampleLaunch_Host() {
	// The reference: y = exp(x) over 128 elements.
	g := errbound.NewGraph()
	x := g.Input("x", 128)
	g.Output(x.Exp())

	l := &errboundcuda.Launch{
		Source: `extern "C" __global__ void expk(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __expf(x[i]);
}`,
		Entry: "expk",
		Grid:  [3]int{1},
		Block: [3]int{128},
		Args:  []errboundcuda.Arg{errboundcuda.Input(0), errboundcuda.Output(0), errboundcuda.Int(128)},
	}
	dir, err := os.MkdirTemp("", "errboundcuda")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	k, err := l.Host(context.Background(), dir, g)
	if err != nil {
		log.Fatal(err)
	}
	rep, err := errbound.Check(context.Background(), errbound.Task{Name: "exp", Graph: g, Precision: errbound.FP32}, k, nil)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(rep.Verdict)
	// Output: accept
}

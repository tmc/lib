package cudatest_test

import (
	"errors"
	"fmt"
	"log"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
)

func ExampleCertifyCUDAOutputFP32() {
	g := errbound.NewGraph()
	x := g.Input("x", 4)
	g.Output(x.Exp())
	in := []float64{-1, 0, 0.5, 2}
	b, err := g.Bound(errbound.FP32, [][]float64{in})
	if err != nil {
		log.Fatal(err)
	}
	got := make([]float32, len(in))
	for i, v := range in {
		got[i] = float32(math.Exp(v))
	}
	fmt.Println(cudatest.CertifyCUDAOutputFP32(b, got))

	got[3] *= 1.001 // off by 0.1%, far outside FP32 rounding
	var v *cudatest.CUDABoundViolation
	err = cudatest.CertifyCUDAOutputFP32(b, got)
	fmt.Println(errors.As(err, &v), v.Certificate.Worst.Index)
	// Output:
	// <nil>
	// true 3
}

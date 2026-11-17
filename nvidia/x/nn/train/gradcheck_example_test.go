package train_test

import (
	"fmt"

	nntrain "github.com/tmc/lib/nvidia/x/nn/train"
)

func ExampleCheckGrad() {
	x := []float64{-1, 0.5, 2}
	dy := []float64{1, -2, 0.5}
	// In a kernel test, grad would be copied back from the device.
	grad := nntrain.GELUBackward(x, dy)

	f := func(x []float64) float64 { return nntrain.Dot(nntrain.GELU(x), dy) }
	_, err := nntrain.CheckGrad(f, x, grad, nntrain.GradOptions{})
	fmt.Println("gradient ok:", err == nil)

	grad[1] += 0.01
	r, err := nntrain.CheckGrad(f, x, grad, nntrain.GradOptions{})
	fmt.Println("perturbed:", err != nil, "worst element", r.Index)
	// Output:
	// gradient ok: true
	// perturbed: true worst element 1
}

func ExampleCompare() {
	want := []float64{1.0, 2.0, 3.0}
	got := []float32{1.0001, 1.9999, 3.0002} // TF32-sized errors
	tol := nntrain.Accumulated(nntrain.TF32Roundoff, 64, 1)
	_, err := nntrain.Compare(got, want, tol)
	fmt.Println("tf32 ok:", err == nil)
	_, err = nntrain.Compare(got, want, nntrain.Accumulated(nntrain.Float32Roundoff, 64, 1))
	fmt.Println("float32 ok:", err == nil)
	// Output:
	// tf32 ok: true
	// float32 ok: false
}

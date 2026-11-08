package cudaoptim_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaoptim"
)

func ExampleStepAdamWMasterToBF16() {
	w32 := []float32{1.0, -2.0}
	grad := []float32{0.5, -0.5}
	m := make([]float32, 2)
	v := make([]float32, 2)
	wBF16 := make([]uint16, 2)

	cfg := cudaoptim.Config{
		LR:          0.1,
		Beta1:       0.9,
		Beta2:       0.999,
		Eps:         1e-8,
		WeightDecay: 0.01,
		MaxNorm:     1.0,
	}
	if err := cudaoptim.StepAdamWMasterToBF16(w32, grad, m, v, wBF16, 1, cfg); err != nil {
		panic(err)
	}
	fmt.Printf("w32=[%.4f %.4f] wBF16=[0x%04x 0x%04x] decoded=[%.4f %.4f]\n",
		w32[0], w32[1],
		wBF16[0], wBF16[1],
		cudaoptim.DecodeBF16(wBF16[0]), cudaoptim.DecodeBF16(wBF16[1]))
	// Output:
	// w32=[0.8990 -1.8980] wBF16=[0x3f66 0xbff3] decoded=[0.8984 -1.8984]
}

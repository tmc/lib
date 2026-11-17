package rope_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/shape/rope"
)

// Example builds the inverse frequencies of Llama-3.2-1B.
func Example() {
	inv, err := rope.InvFreq(500000, 64)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("default %.6g %.6g %.6g\n", inv[8], inv[16], inv[31])
	s := rope.Scaling{Type: "llama3", Factor: 32, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPositionEmbeddings: 8192}
	if err := s.Apply(inv); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("scaled  %.6g %.6g %.6g\n", inv[8], inv[16], inv[31])
	// Output:
	// default 0.037606 0.00141421 3.01386e-06
	// scaled  0.037606 0.000429557 9.41831e-08
}

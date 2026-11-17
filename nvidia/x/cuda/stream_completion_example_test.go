package cuda_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func ExampleNewStreamCompletion() {
	c, err := cuda.NewStreamCompletion(nil)
	fmt.Println(c == nil, err != nil)
	// Output: true true
}

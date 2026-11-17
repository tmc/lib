package cuda_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func ExampleSlice_Device() {
	var s cuda.Slice[float32]
	fmt.Println(s.Device() == nil)
	// Output: true
}

func ExampleSlice_Borrow() {
	var s cuda.Slice[float32]
	_, err := s.Borrow(nil)
	fmt.Println(err != nil)
	// Output: true
}

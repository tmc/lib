package sample_test

import (
	"fmt"
	nnsample "github.com/tmc/lib/nvidia/x/nn/sample"
)

func ExampleSampleArgmaxCPU() {
	logits := []float32{-2, 4, 4, 1}
	fmt.Println(nnsample.SampleArgmaxCPU(logits))
	fmt.Println(nnsample.SampleArgmaxCPU(nil))
	// Output:
	// 1
	// -1
}

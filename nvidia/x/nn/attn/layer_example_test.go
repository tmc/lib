package attn_test

import (
	"fmt"
	nnattn "github.com/tmc/lib/nvidia/x/nn/attn"
)

func ExampleProjectionNormConfig() {
	config := nnattn.ProjectionNormConfig{Dim: 4096, Threads: 256, Epsilon: 1e-5}
	bytes, err := config.SharedMemoryBytes()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(bytes)
	// Output: 1024
}

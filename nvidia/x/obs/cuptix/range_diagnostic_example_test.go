package cuptix_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func ExampleLaunchTrace() {
	trace := cuptix.LaunchTrace{Launches: []cuptix.ObservedLaunch{{API: "cuLaunchKernel", Symbol: "vector_add"}}}
	fmt.Println(len(trace.Launches), trace.CompletedPasses)
	// Output: 1 0
}

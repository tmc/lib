package cudagreen_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudagreen"
)

func ExampleComputePlan() {
	g, err := cudagreen.DefaultGranularity("sm_100a")
	if err != nil {
		panic(err)
	}
	plan, err := cudagreen.ComputePlan("sm_100a", 160, g, cudagreen.DecodeHeavy())
	if err != nil {
		panic(err)
	}
	if err := cudagreen.VerifyPlan(plan); err != nil {
		panic(err)
	}
	for _, p := range plan.Partitions {
		fmt.Printf("%-11v SMs %3d-%3d\n", p.Spec.Role, p.First, p.First+p.SMs-1)
	}
	// Output:
	// compute     SMs   0- 31
	// decode      SMs  32-143
	// fabric      SMs 144-151
	// maintenance SMs 152-159
}

func ExampleCheckSMSpread() {
	// Eight probe blocks on a 4-SM partition that held, then the same
	// partition's work reported from six SMs.
	_, err := cudagreen.CheckSMSpread([]uint32{8, 9, 10, 11, 8, 9, 10, 11}, 4)
	fmt.Println(err)
	_, err = cudagreen.CheckSMSpread([]uint32{8, 9, 10, 11, 0, 1, 10, 11}, 4)
	fmt.Println(err)
	// Output:
	// <nil>
	// cudagreen: work ran outside its partition: 8 blocks ran on 6 SMs, partition holds 4
}

func ExampleCheckSMSpreadIn() {
	// A partition of SMs 8 to 11 whose work ran on four SMs, one of them SM
	// 24: the count is within the partition, the set is not.
	allowed := []int{8, 9, 10, 11}
	_, err := cudagreen.CheckSMSpread([]uint32{8, 9, 10, 24}, len(allowed))
	fmt.Println(err)
	_, err = cudagreen.CheckSMSpreadIn([]uint32{8, 9, 10, 24}, allowed)
	fmt.Println(err)
	// Output:
	// <nil>
	// cudagreen: work ran outside its partition: 4 blocks ran on SMs [24], outside the 4 allowed
}

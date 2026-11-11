package streamread_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaroofline/streamread"
)

func ExampleConfig_BytesInFlightPerSM() {
	for _, c := range []streamread.Config{
		{Block: 256, BlocksPerSM: 4, Unroll: 1},
		{Block: 256, BlocksPerSM: 8, Unroll: 8},
	} {
		fmt.Printf("%s x%d/SM: %d KiB in flight per SM\n", streamread.KernelName(c.Unroll), c.BlocksPerSM, c.BytesInFlightPerSM()>>10)
	}
	// Output:
	// stream_read_u1 x4/SM: 16 KiB in flight per SM
	// stream_read_u8 x8/SM: 256 KiB in flight per SM
}

func ExampleSMCounts() {
	// A GB10: 48 SMs, which the driver splits into 4 groups of 8.
	ks, err := streamread.SMCounts(48, 8, 4)
	if err != nil {
		panic(err)
	}
	fmt.Println(ks)
	// Output: [8 16 24 32 48]
}

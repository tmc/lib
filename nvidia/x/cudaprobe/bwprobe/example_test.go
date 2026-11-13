package bwprobe_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaprobe/bwprobe"
)

// The arms on a device of 48 SMs that the driver splits into 6 groups of 8.
func ExamplePlan() {
	arms, err := bwprobe.Plan(48, 8, 6)
	if err != nil {
		panic(err)
	}
	for _, i := range []int{0, 9, 15, 25, 26, 40, 41, 43, 51} {
		fmt.Println(arms[i].Name)
	}
	fmt.Println(len(arms), "arms")
	// Output:
	// alone/grid/dram/1
	// alone/green/dram/8
	// alone/green/l2/8
	// aa/grid/dram/48
	// pair/dram+dram/8+40
	// pair/fma+dram/40+8
	// streams/dram/48
	// streams/dram/32+16
	// streams/dram/8+8+8+8+8+8
	// 52 arms
}

// Two blocks, on SMs 3 and 7, each counted 500 chunks in the last
// millisecond before a deadline at 10 ms.
func ExampleDecode() {
	const window = 1_000_000
	var words []uint64
	for _, sm := range []uint64{3, 7} {
		words = append(words, sm+1, sm+1, 8_500_000, 10_000_100, 500, 9_000_000, 10_000_000, 10_000_000)
	}
	l, why := bwprobe.Decode(words, window)
	per, unit := bwprobe.PerUnit(bwprobe.WorkDRAM)
	fmt.Printf("discard %q, SMs %v, %.3g %s\n", why, l.SMs, l.Rate(per), unit)
	// Output: discard "", SMs [3 7], 8.19e+09 bytes per second
}

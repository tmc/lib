package cudatimer_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/cudatimer"
)

// A reader that samples faster than the counter moves sees repeats, so
// its steps resolve the tick.
func ExampleSteps_Tick() {
	var s cudatimer.Steps
	s.Add([]uint64{1024, 1056, 1056, 1088, 1152, 1184})
	tick, err := s.Tick()
	fmt.Println(tick, err)
	// Output: 32 <nil>
}

func ExampleEstimateOffset() {
	// The peer reads 5,300 between the reference's 5,000 and 5,400.
	o, _ := cudatimer.EstimateOffset([]cudatimer.Exchange{{T1: 5000, T2: 5300, T3: 5400}}, 32)
	fmt.Printf("offset %.0f ns +- %.0f, contains 0: %v\n", o.Offset, o.Bound, o.Contains(0))
	// Output: offset 100 ns +- 232, contains 0: true
}

package timing_test

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

func Example_corun() {
	for _, block := range []float64{2, 50} { // background block lifetime, µs
		f := newFake(1)
		f.block = block
		r, err := timing.RunCorun(context.Background(), timing.CorunPlan{Steps: 25, Blocks: 8}, f.gpu("g0"))
		if err != nil {
			fmt.Println(err)
			return
		}
		g := r.GPUs[0]
		fmt.Printf("%2.0f µs blocks: p50 %+.0f%%, attainment %.2f, worth %.2f\n", block, 100*g.P50.Value, g.Attainment.Value, g.Worth.Value)
	}
	// Output:
	//  2 µs blocks: p50 +2%, attainment 1.00, worth 0.25
	// 50 µs blocks: p50 +36%, attainment 0.00, worth 0.25
}

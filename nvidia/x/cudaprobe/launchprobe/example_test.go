package launchprobe_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaprobe/launchprobe"
)

func ExampleAnalyze() {
	// Two pieces on one block: land, start, code, end, SM+1, polls.
	stamps := []uint64{
		1000, 1000, 1000, 81000, 8, 0,
		86000, 86000, 86000, 166000, 8, 0,
	}
	c, err := launchprobe.Analyze(stamps, 2, 1)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(c.Gaps, c.Span, c.Sum, c.Idle(), c.Landings[0].SM, c.Landings[0].NS)
	// Output: [5000] 165000 160000 5000 7 5000
}

func ExampleControl() {
	fmt.Println(launchprobe.Control("gap:gpdl-late/all/fill/small/80"))
	// Output: gap:stream/all/fill/small/80
}

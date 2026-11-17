package mega_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func ExampleBackgroundKernelSource() {
	src := mega.BackgroundKernelSource()
	fmt.Println(mega.BackgroundKernelEntry)
	fmt.Println(strings.Contains(src, "cudamega_load_acquire_yield(yield)"))
	// Output:
	// cudamega_background_tile
	// true
}

func ExampleYieldPaused() {
	w := uint32(0)
	for _, step := range []string{"pause", "resume", "pause", "leave"} {
		if step == "leave" {
			w |= mega.YieldLeave
		} else {
			w += mega.YieldEpoch
		}
		fmt.Printf("%-6s %2d paused=%v\n", step, w, mega.YieldPaused(w))
	}
	// Output:
	// pause   2 paused=true
	// resume  4 paused=false
	// pause   6 paused=true
	// leave   7 paused=false
}

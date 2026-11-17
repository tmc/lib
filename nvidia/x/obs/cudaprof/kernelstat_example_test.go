package cudaprof_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func Example_kernelstat() {
	var acts []timeline.Activity
	for step := int64(0); step < 4; step++ {
		for layer := int64(0); layer < 2; layer++ {
			start := 1000*step + 100*layer
			acts = append(acts, timeline.Activity{Subtype: "kernel", Name: "attention", Start: start, End: start + 30 + step})
		}
	}
	stats, err := cudaprof.Kernels(acts, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	s := stats[0]
	per, err := s.PerStep(4)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("%s: %d launches, sum %d ns, mean %.1f, median %d, min %d, max %d\n",
		s.Kernel, s.Launches, s.SumNanos, s.MeanNanos(), s.MedianNanos, s.MinNanos, s.MaxNanos)
	fmt.Printf("per step: %.0f launches, %.0f ns\n", per.Launches, per.SumNanos)
	// Output:
	// attention: 8 launches, sum 252 ns, mean 31.5, median 31, min 30, max 33
	// per step: 2 launches, 63 ns
}

func ExampleReplays() {
	node := func(corr uint32, start, end int64) timeline.Activity {
		return timeline.Activity{Subtype: "kernel", Name: "node", GraphID: 1, Correlation: corr, Start: start, End: end}
	}
	// Two dependent launches of one replay overlap on the device.
	replays, err := cudaprof.Replays([]timeline.Activity{node(7, 100, 200), node(7, 150, 200)}, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	r := replays[0]
	fmt.Printf("device span %d ns, sum of kernel durations %d ns\n", r.SpanNanos, r.KernelSumNanos)
	// Output: device span 100 ns, sum of kernel durations 150 ns
}

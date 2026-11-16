package peerprobe_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/diag/peerprobe"
)

func ExampleSummarize() {
	// Round trips in %globaltimer ns: the first is a warmup.
	times := []uint64{5000, 1800, 1700, 1900}
	s, err := peerprobe.Summarize(times, 1, 10400)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("median %.0f ns, one way about %.0f ns, mean over span %.0f ns\n", s.MedianNs, s.OneWayNs, s.MeanNs)
	// Output: median 1800 ns, one way about 900 ns, mean over span 2600 ns
}

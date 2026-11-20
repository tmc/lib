package llmbench_test

import (
	"fmt"
	"time"

	"github.com/tmc/lib/examples/internal/llmbench"
)

func ms(xs ...float64) []time.Duration {
	d := make([]time.Duration, len(xs))
	for i, x := range xs {
		d[i] = time.Duration(x * float64(time.Millisecond))
	}
	return d
}

// process returns one engine process whose single warm run emits three
// tokens tpot milliseconds apart.
func process(tpot float64) *llmbench.Process {
	return &llmbench.Process{Warm: []llmbench.Run{{
		Emissions: ms(500, 500+tpot, 500+2*tpot),
		Tokens:    []int{9, 8, 7},
	}}}
}

func Example() {
	// Processes were started in the order llmbench.Schedule(6), "ABBA" six
	// times: llmbench.MinBlocks blocks, the fewest whose interval can
	// reach 95% coverage.
	var baseline, candidate []*llmbench.Process
	for i := range 2 * llmbench.MinBlocks {
		d := float64(i%3) - 1
		baseline = append(baseline, process(230+d))
		candidate = append(candidate, process(150-d))
	}
	r, err := llmbench.Compare(baseline, candidate, (*llmbench.Process).TPOT)
	if err != nil {
		fmt.Println(err)
		return
	}
	floor := 0.02 // from an A/A comparison, via llmbench.Floor
	fmt.Printf("TPOT speedup %.2f, %d of %d blocks won, beats floor: %v\n", r.Ratio, r.Wins, r.Blocks, r.Beats(floor))
	// Output:
	// TPOT speedup 1.53, 6 of 6 blocks won, beats floor: true
}

func ExampleCompareLogits() {
	ref := [][]float32{{1.0, -2.0, 30.0}}
	got := [][]float32{{1.004, -2.0, 30.03}}
	rep, _ := llmbench.CompareLogits(ref, got, llmbench.LuminalTolerance)
	fmt.Printf("ok %v, first failure %v, max abs %.3f\n", rep.OK(), rep.FirstFail, rep.MaxAbs)
	// Output:
	// ok false, first failure [0 2], max abs 0.030
}

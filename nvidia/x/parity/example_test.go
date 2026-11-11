package parity_test

import (
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/parity"
)

func Example() {
	// 16 requests of 4 tokens each.
	ref := make([][]int32, 16)
	for i := range ref {
		ref[i] = []int32{1, 2, 3, int32(i)}
	}
	// differ returns ref with the last token of n requests changed.
	differ := func(n int) [][]int32 {
		out := make([][]int32, len(ref))
		for i := range ref {
			out[i] = slices.Clone(ref[i])
			if i < n {
				out[i][3] = -1
			}
		}
		return out
	}

	// Eight runs of the reference arm, one of which disagrees with the
	// others on one request.
	floor, err := parity.FloorOf([][][]int32{ref, ref, ref, ref, ref, ref, ref, differ(1)})
	if err != nil {
		panic(err)
	}
	fmt.Println(floor.AA.Differing, "of", floor.AA.Requests, "A/A")

	// A candidate that differs on one request cannot be told from the
	// floor; one that differs on half of them can.
	for _, n := range []int{0, 1, 8} {
		r, err := parity.Exact(ref, differ(n), floor)
		if err != nil {
			panic(err)
		}
		fmt.Println(r.Verdict, r.Comparison.Differing, "of", r.Comparison.Requests)
	}
	// Output:
	// 1 of 64 A/A
	// pass 0 of 16
	// below-floor 1 of 16
	// fail 8 of 16
}

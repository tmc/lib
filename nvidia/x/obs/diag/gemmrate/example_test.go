package gemmrate_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/diag/gemmrate"
)

func ExampleSummarize() {
	median, min, max, err := gemmrate.Summarize([]float64{87.9, 88.4, 86.1, 88.2})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("median %.2f min %.2f max %.2f\n", median, min, max)
	// Output: median 88.05 min 86.10 max 88.40
}

package samplestat_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/samplestat"
)

func ExampleQuantile() {
	launchUS := []float64{4.1, 4.2, 4.2, 4.3, 4.4, 4.6, 4.9, 5.0, 5.8, 9.7}
	for _, m := range []samplestat.Method{samplestat.NearestRank, samplestat.Linear} {
		fmt.Printf("%s: p50=%.2f p90=%.2f\n", m, samplestat.Quantile(launchUS, 0.5, m), samplestat.Quantile(launchUS, 0.9, m))
	}
	// Output:
	// nearest_rank: p50=4.40 p90=5.80
	// linear: p50=4.50 p90=6.19
}

func ExampleRank() {
	gapsNS := []int64{1, 2, 3, 4, 100}
	fmt.Println(samplestat.Rank(gapsNS, 0.5), samplestat.Rank(gapsNS, 0.99))
	// Output: 3 100
}

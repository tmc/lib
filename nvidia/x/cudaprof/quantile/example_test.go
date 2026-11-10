package quantile_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaprof/quantile"
)

func ExampleNearestRank() {
	launchUS := []float64{4.1, 4.2, 4.2, 4.3, 4.4, 4.6, 4.9, 5.0, 5.8, 9.7}
	fmt.Println(quantile.NearestRank(launchUS, 10), quantile.NearestRank(launchUS, 50), quantile.NearestRank(launchUS, 90))
	// Output: 4.1 4.4 5.8
}

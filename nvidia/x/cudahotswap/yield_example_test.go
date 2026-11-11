package cudahotswap_test

import (
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/cudahotswap"
)

func ExampleDeriveYield() {
	// Background tile kernels compiled by nvcc 13.5; parameter 3 is the
	// yield flag.
	ptx, err := os.ReadFile("../cudaptx/testdata/yield.sm121a.ptx")
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, k := range []string{"tile_counted", "tile_two_stops", "tile_no_flag"} {
		y, err := cudahotswap.DeriveYield(string(ptx), k, 3)
		if err != nil {
			fmt.Printf("%s: refused\n", k)
			continue
		}
		fmt.Printf("%s: %d stop points, at most %d instructions between them\n", k, y.StopPoints, y.MaxRun)
	}
	// Output:
	// tile_counted: 1 stop points, at most 10015 instructions between them
	// tile_two_stops: 2 stop points, at most 5012 instructions between them
	// tile_no_flag: refused
}

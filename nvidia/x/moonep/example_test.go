//go:build !windows

package moonep_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/moonep"
)

// Example derives the symmetric buffer layout for a mixture-of-experts
// dispatch. The granularities normally come from nvlshm.Granularity and
// nvlshm.MulticastGranularity; they are fixed here so the sizes are stable.
// NumSMs must be the grid size the loaded MoonEP cubins were built for.
func Example() {
	cfg := moonep.Config{S: 128, H: 4096, K: 8, E: 64, R: 8, NumSMs: 32}
	l, err := moonep.NewLayout(cfg, 2<<20, 2<<20)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(l.N, l.NvSCapacity)
	// Output: 1024 1024
}

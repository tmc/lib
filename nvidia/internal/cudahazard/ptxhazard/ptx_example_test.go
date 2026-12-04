package ptxhazard_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
)

func ExampleCheckPTX() {
	src := []byte(`.version 8.0
.target sm_90
.address_size 64
.entry cluster_sync() {
    barrier.cluster.arrive;
    ret;
}
`)
	findings, err := ptxhazard.CheckPTX(src)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, f := range findings {
		fmt.Printf("%s:%d: %s: %s\n", f.Function, f.Line, f.Severity, f.Rule)
	}
	// Output:
	// cluster_sync:5: error: cluster-barrier
}

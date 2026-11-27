package cudaprof_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func ExampleCompletionMarker() {
	binarySHA := strings.Repeat("0", 64)
	fmt.Println(cudaprof.CompletionMarker("capture", binarySHA))
	// Output: cudaprof:device-complete:3f1ab8d62c4bba09b68a3c1e8dd28b59757ce087a11f3d2903bed8a196aa5ff7
}

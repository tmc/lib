package cudacallgraph_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
)

func Example() {
	g, err := cudacallgraph.Read("scale.cu", strings.NewReader("__global__ void scale(float *x) { x[0] *= 2; }"))
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(g.Kernels[0].Name, g.Kernels[0].Entry)
	// Output: scale true
}

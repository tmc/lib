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

func ExampleNewReachIndex() {
	src := `
__global__ void active_k(float *x) { x[0] = 1; }
__global__ void dead_k(float *x) { x[0] = 0; }
void decode(float *x) { active_k<<<4, 256, 4096>>>(x); }
`
	g, err := cudacallgraph.Read("decode.cu", strings.NewReader(src))
	if err != nil {
		fmt.Println(err)
		return
	}
	idx := cudacallgraph.NewReachIndex(g, []string{"decode"})
	kc := idx.Lookup("", "active_k")
	dead := idx.Lookup("", "dead_k")
	fmt.Println(kc.Status, kc.Block[0].Value, kc.DynSmemMin.Value, dead.Status)
	// Output: active 256 4096 linked-only
}

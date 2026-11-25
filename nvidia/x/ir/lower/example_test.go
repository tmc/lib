package lower_test

import (
	"fmt"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
	cudafuse "github.com/tmc/lib/nvidia/x/ir/lower"
	"strings"
)

func Example() {
	g := cudair.NewGraph()
	x := g.AddInput("x", []int{256}, cudair.Float32)
	y := g.AddInput("y", []int{256}, cudair.Float32)
	sum := g.AddBinary("add", x, y)
	_ = g.AddUnary("relu", sum)

	src, err := cudafuse.Fuse(g, "fused_add_relu")
	if err != nil {
		fmt.Printf("err: %v\n", err)
		return
	}
	fmt.Println(strings.Contains(src, "fused_add_relu"))
	fmt.Println(strings.Contains(src, "v_x + v_y"))
	// Output:
	// true
	// true
}

func ExampleSelectMatmulSchedule() {
	mm := cudafuse.SelectMatmulSchedule("bf16", 1, 960, 3840, 152)
	fmt.Printf("tile=%dx%dx%d swapAB=%v splitK=%d\n", mm.BM, mm.BN, mm.BK, mm.SwapAB, mm.SplitK)
	// Output:
	// tile=64x32x128 swapAB=true splitK=10
}

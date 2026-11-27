package tcgen05_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
)

func ExampleBlockFP8GEMM() {
	g := tcgen05.BlockFP8GEMM{Name: "project_fp8", N: 128, K: 256}
	src, err := g.CUDA()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(strings.Contains(src, "kind::mxf8f6f4.block_scale"), g.SharedBytes())
	// Output: true 26624
}

func ExampleBlockNVFP4GEMM() {
	g := tcgen05.BlockNVFP4GEMM{Name: "project_nvfp4", N: 128, K: 256}
	src, err := g.CUDA()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(strings.Contains(src, "kind::mxf4nvf4.block_scale"), g.SharedBytes())
	// Output: true 83968
}

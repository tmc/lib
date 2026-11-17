package layout_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleTopKConfig_Extents() {
	c := layout.TopKConfig{Rows: 2, Width: 33, RowStride: 40, K: 32}
	e, err := c.Extents()
	fmt.Println(e.Input, e.Results, e.ScratchBytes, err)
	// Output: 73 64 272 <nil>
}

func ExampleCheckTopKStatus() {
	fmt.Println(layout.CheckTopKStatus([]int32{0, 0}))
	fmt.Println(layout.CheckTopKStatus([]int32{0, int32(layout.TopKNaN)}))
	// Output:
	// <nil>
	// cudablock: topk row 1 device status 1
}

func ExampleTopKSchema() {
	s, err := layout.TopKSchema()
	fmt.Println(len(s.Params), s.TotalParamBytes, err)
	// Output: 12 80 <nil>
}

func ExampleCompileTopK() {
	// Validate before attempting to compile or use a device.
	_, err := layout.CompileTopK(nil, layout.TopKConfig{Rows: 1, Width: 33, RowStride: 33, K: 33})
	fmt.Println(err)
	// Output: cudablock: unsupported topk configuration
}

func ExampleTopK_Execute() {
	var selection *layout.TopK
	fmt.Println(selection.Execute(nil, layout.TopKBuffers{}))
	// Output: cudablock: closed topk
}

func ExampleTopK_Close() {
	var selection *layout.TopK
	fmt.Println(selection.Close())
	// Output: <nil>
}

func ExampleTopK_Artifact() {
	var selection *layout.TopK
	fmt.Println(selection.Artifact() == nil)
	// Output: true
}

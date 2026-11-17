package layout_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleCompileTopKBF16() {
	_, err := layout.CompileTopKBF16(nil, layout.TopKConfig{})
	fmt.Println(err)
	// Output: cudablock: unsupported topk configuration
}

func ExampleTopKBF16_Artifact() {
	var selection layout.TopKBF16
	fmt.Println(selection.Artifact() == nil)
	// Output: true
}

func ExampleTopKBF16_Close() {
	var selection layout.TopKBF16
	fmt.Println(selection.Close())
	// Output: <nil>
}

func ExampleTopKBF16_Execute() {
	var selection layout.TopKBF16
	fmt.Println(selection.Execute(nil, layout.TopKBF16Buffers{}))
	// Output: cudablock: closed topk bf16
}

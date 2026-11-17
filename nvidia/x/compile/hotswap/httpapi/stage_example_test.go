package httpapi

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
)

func ExampleStageService() {
	// The real service implements the optional extension without adding
	// stage methods to kernel-only transport implementations.
	var service StageService = (*hotswap.Service)(nil)
	fmt.Printf("%T\n", service)
	// Output: *hotswap.Service
}

func ExampleStageBinding() {
	// Supply the application's retained Builder before passing this binding
	// to New. A host-only C stage has no buffers, functions or CUDA stream.
	binding := StageBinding{Schema: hotswap.StageSpec{HostOnly: true}}
	fmt.Println(binding.Schema.HostOnly, len(binding.BufferNames), binding.CUDA)
	// Output: true 0 false
}

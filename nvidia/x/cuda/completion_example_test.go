package cuda_test

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func ExampleCompletion() {
	var completion cuda.Completion // An empty transfer is already complete.
	fmt.Println(completion.Close())
	// Output: <nil>
}

func ExampleCompletion_Wait() {
	var completion cuda.Completion
	fmt.Println(completion.Wait(context.Background()))
	// Output: <nil>
}

func ExampleCompletion_Close() {
	var completion cuda.Completion
	fmt.Println(completion.Close(), completion.Close())
	// Output: <nil> <nil>
}

func ExampleSlice_CopyFromPinnedAsync() {
	var dst cuda.Slice[float32]
	var src cuda.HostAllocation[float32]
	_, err := dst.CopyFromPinnedAsync(src, nil)
	fmt.Println(err)
	// Output: cudamem: nil transfer stream
}

func ExampleSlice_CopyPrefixFromPinnedAsync() {
	var dst cuda.Slice[byte]
	var src cuda.HostAllocation[byte]
	_, err := dst.CopyPrefixFromPinnedAsync(src, 1, nil)
	fmt.Println(err)
	_, err = dst.CopyPrefixFromPinnedAsync(src, 0, nil)
	fmt.Println(err)
	// Output:
	// cudamem: pinned prefix of 1 elements is outside a source of 0
	// cudamem: nil transfer stream
}

func ExampleSlice_CopyToPinnedAsync() {
	var src cuda.Slice[float32]
	var dst cuda.HostAllocation[float32]
	_, err := src.CopyToPinnedAsync(dst, nil)
	fmt.Println(err)
	// Output: cudamem: nil transfer stream
}

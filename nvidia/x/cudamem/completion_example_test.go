package cudamem_test

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudamem"
)

func ExampleCompletion() {
	var completion cudamem.Completion // An empty transfer is already complete.
	fmt.Println(completion.Close())
	// Output: <nil>
}

func ExampleCompletion_Wait() {
	var completion cudamem.Completion
	fmt.Println(completion.Wait(context.Background()))
	// Output: <nil>
}

func ExampleCompletion_Close() {
	var completion cudamem.Completion
	fmt.Println(completion.Close(), completion.Close())
	// Output: <nil> <nil>
}

func ExampleSlice_CopyFromPinnedAsync() {
	var dst cudamem.Slice[float32]
	var src cudamem.HostAllocation[float32]
	_, err := dst.CopyFromPinnedAsync(src, nil)
	fmt.Println(err)
	// Output: cudamem: nil transfer stream
}

func ExampleSlice_CopyPrefixFromPinnedAsync() {
	var dst cudamem.Slice[byte]
	var src cudamem.HostAllocation[byte]
	_, err := dst.CopyPrefixFromPinnedAsync(src, 1, nil)
	fmt.Println(err)
	_, err = dst.CopyPrefixFromPinnedAsync(src, 0, nil)
	fmt.Println(err)
	// Output:
	// cudamem: pinned prefix of 1 elements is outside a source of 0
	// cudamem: nil transfer stream
}

func ExampleSlice_CopyToPinnedAsync() {
	var src cudamem.Slice[float32]
	var dst cudamem.HostAllocation[float32]
	_, err := src.CopyToPinnedAsync(dst, nil)
	fmt.Println(err)
	// Output: cudamem: nil transfer stream
}

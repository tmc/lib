package kv_test

import (
	"fmt"

	nnkv "github.com/tmc/lib/nvidia/x/nn/kv"
)

func ExampleNewDeviceCommandRing() {
	ring, err := nnkv.NewDeviceCommandRing(2, 7)
	if err != nil {
		fmt.Println(err)
		return
	}
	if err := ring.Publish(nnkv.Descriptor{SeqID: 42, Generation: 7, PromptToken: 9}); err != nil {
		fmt.Println(err)
		return
	}
	ring.Close()
	desc, ok := ring.Consume()
	fmt.Println(desc.SeqID, desc.Generation, desc.PromptToken, ok, ring.Len())
	// Output: 42 7 9 true 0
}

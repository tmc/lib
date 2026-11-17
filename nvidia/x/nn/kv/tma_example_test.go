package kv_test

import (
	"fmt"

	nnkv "github.com/tmc/lib/nvidia/x/nn/kv"
)

func ExampleEmitTMABlockRetarget() {
	ptx, err := nnkv.EmitTMABlockRetarget("%rd1", "%rd2")
	if err != nil {
		panic(err)
	}
	fmt.Println(ptx)
	// Output:
	// tensormap.replace.tile.global_address.alloc_same.shared::cta.b1024.b64 [%rd1], %rd2;
}

func ExampleEmitTMABlockRetargetForPool() {
	ptxSmall, err := nnkv.EmitTMABlockRetargetForPool("%rd1", "%rd2", 1<<30)
	if err != nil {
		panic(err)
	}
	ptxLarge, err := nnkv.EmitTMABlockRetargetForPool("%rd1", "%rd2", 8<<30)
	if err != nil {
		panic(err)
	}
	fmt.Println(ptxSmall)
	fmt.Println(ptxLarge)
	// Output:
	// tensormap.replace.tile.global_address.alloc_same.shared::cta.b1024.b64 [%rd1], %rd2;
	// tensormap.replace.tile.global_address.alloc_large.shared::cta.b1024.b64 [%rd1], %rd2;
}

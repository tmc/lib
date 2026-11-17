package cuptix_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func ExampleOptimizations_String() {
	fmt.Println(cuptix.OptNone)
	fmt.Println(cuptix.OptTransfer)
	// Output:
	// None
	// Transfer
}

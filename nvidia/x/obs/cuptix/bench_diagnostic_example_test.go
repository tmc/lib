package cuptix_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func ExampleDiagnostics() {
	d := cuptix.Diagnostics{Image: []byte{1, 2}}
	fmt.Println(len(d.Image), d.Trace == nil)
	// Output: 2 true
}

package bpfload_test

import (
	"fmt"
	"github.com/tmc/lib/ebpfhost/bpfload"
)

func ExampleObject_Delete() {
	// Map operations require a live descriptor on a supported platform.
	var object bpfload.Object
	fmt.Println(object.Delete(make([]byte, 8)) != nil)
	// Output: true
}

func ExampleObject_NextKey() {
	// A nil current key starts iteration on a live map descriptor.
	var object bpfload.Object
	next := make([]byte, 8)
	fmt.Println(object.NextKey(nil, next) != nil)
	// Output: true
}

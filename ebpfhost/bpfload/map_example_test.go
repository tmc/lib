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

func ExampleCreateTaskStorage() {
	// Creation requires kernel BPF privileges; entries must be bounded by the
	// owner. The function returns an owned map descriptor on supported kernels.
	create := bpfload.CreateTaskStorage
	fmt.Println(create != nil)
	// Output: true
}
func ExampleObject_InsertTaskStorage() {
	var object bpfload.Object
	fmt.Println(object.InsertTaskStorage(-1, 0) != nil)
	// Output: true
}
func ExampleObject_DeleteTaskStorage() {
	var object bpfload.Object
	fmt.Println(object.DeleteTaskStorage(-1) != nil)
	// Output: true
}

func ExampleObject_LookupTaskStorage() {
	var object bpfload.Object
	_, err := object.LookupTaskStorage(-1)
	fmt.Println(err != nil)
	// Output: true
}

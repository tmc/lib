package lock_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

func ExampleWithNoReclaim() {
	// Pass this option to Acquire with a bounded context. A contended lock is
	// retained even if its owner is dead or its metadata is unavailable.
	option := lock.WithNoReclaim()
	fmt.Println(option != nil)
	// Output: true
}

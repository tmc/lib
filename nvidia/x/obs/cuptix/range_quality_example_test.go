package cuptix_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func ExampleCollectionQuality() {
	var q cuptix.CollectionQuality
	if !q.Decoded {
		fmt.Println("range loss not observed")
	}
	// Output: range loss not observed
}

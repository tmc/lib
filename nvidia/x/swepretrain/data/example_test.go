// Copyright 2026 The Authors. All rights reserved.

package data_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/swepretrain/data"
)

func ExampleNewWindowPerm() {
	p, err := data.NewWindowPerm(5, 3, 1)
	if err != nil {
		panic(err)
	}
	for i := int64(0); i < 5; i++ {
		fmt.Printf("%d ", p.Index(i))
	}
	fmt.Println()
	// Output:
	// 1 4 2 0 3
}

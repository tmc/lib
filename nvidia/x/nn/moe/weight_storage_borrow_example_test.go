package moe_test

import (
	"fmt"
	nnmoe "github.com/tmc/lib/nvidia/x/nn/moe"
)

func ExampleMoEWeightView_Borrow() {
	var view *nnmoe.MoEWeightView
	_, release, err := view.Borrow(nil)
	fmt.Println(release == nil, err != nil)
	// Output: true true
}

// Copyright 2026 The Authors. All rights reserved.

package ckpt_test

import (
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/swepretrain/ckpt"
)

func ExampleSaveFloat32() {
	dir, err := os.MkdirTemp("", "ckpt-example-*")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)

	tensors := map[string]ckpt.Float32Tensor{
		"norm": {Shape: []int{3}, Data: []float32{1, 1, 1}},
	}
	if _, err := ckpt.SaveFloat32(dir, "weights.bin", tensors, nil); err != nil {
		panic(err)
	}
	loaded, _, err := ckpt.LoadFloat32(dir)
	if err != nil {
		panic(err)
	}
	fmt.Println(loaded["norm"].Shape, loaded["norm"].Data)
	// Output:
	// [3] [1 1 1]
}

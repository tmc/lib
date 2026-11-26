//go:build darwin || tpu

package qwen35

import "errors"

func NewPackedM7(_ *Engine, _ string, _ func(int32) bool) (PackedM7, error) {
	return nil, errors.New("qwen35: packed M7 requires the CUDA engine")
}

package sample

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/nn/ref"
)

func init() {
	if err := kernel.RegisterSpec(kernel.KernelSpec{
		Name:    "sample/argmax",
		Op:      "argmax_sample",
		Pattern: "(argmax ?logits)",
		Entry: func(cfg any) (string, error) {
			if ac, ok := cfg.(ArgmaxConfig); ok && ac.Rows > 0 {
				return "ArgmaxLogitsRows", nil
			}
			return "ArgmaxLogits", nil
		},
		Source: func(cfg any) (string, error) {
			if ac, ok := cfg.(ArgmaxConfig); ok {
				return ArgmaxSource(ac)
			}
			return ArgmaxSource(ArgmaxConfig{})
		},
		Geometry: func(cfg any) (kernel.LaunchGeometry, error) {
			vocab := 32000
			rows := uint32(1)
			switch v := cfg.(type) {
			case int:
				if v > 0 {
					vocab = v
				}
			case ArgmaxConfig:
				if v.Rows > 0 {
					rows = uint32(v.Rows)
				}
			}
			return kernel.LaunchGeometry{
				Grid:  [3]uint32{ArgmaxBlocks(vocab), rows, 1},
				Block: [3]uint32{ArgmaxBlockDim, 1, 1},
			}, nil
		},
		Budget: func(cfg any) kernel.SpecBudget {
			return kernel.SpecBudget{MinSM: 80}
		},
		Reference: func(cfg any, inputs ...[]float64) ([]float64, error) {
			if len(inputs) == 0 || len(inputs[0]) == 0 {
				return nil, fmt.Errorf("sample/argmax: empty logits")
			}
			ids, _ := ref.RowTopKSoftmaxFloat64(inputs[0], nil, 1, len(inputs[0]), 1, false, 0, 1.0)
			return []float64{float64(ids[0])}, nil
		},
	}); err != nil {
		panic(err)
	}
}

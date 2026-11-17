package moe

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/nn/ref"
)

func init() {
	if err := kernel.RegisterSpec(kernel.KernelSpec{
		Name:    "moe/gather",
		Op:      "moe_gather",
		Pattern: "(moe_gather ?x ?ids)",
		Entry:   func(cfg any) (string, error) { return "moe_gather", nil },
		Source: func(cfg any) (string, error) {
			width := 16
			if w, ok := cfg.(int); ok && w > 0 {
				width = w
			}
			return GatherSource(width)
		},
		Geometry: func(cfg any) (kernel.LaunchGeometry, error) {
			return kernel.LaunchGeometry{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{256, 1, 1}}, nil
		},
		Budget: func(cfg any) kernel.SpecBudget {
			return kernel.SpecBudget{MinSM: 80}
		},
		Reference: func(cfg any, inputs ...[]float64) ([]float64, error) {
			if len(inputs) == 0 {
				return nil, fmt.Errorf("moe/gather: missing scores slice")
			}
			_, weights := ref.RowTopKSoftmaxFloat64(inputs[0], nil, 1, len(inputs[0]), min(2, len(inputs[0])), true, 0, 1.0)
			return weights, nil
		},
	}); err != nil {
		panic(err)
	}
}

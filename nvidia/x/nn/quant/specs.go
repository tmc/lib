package quant

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/nn/ref"
)

func init() {
	mustRegisterQuantSpec(kernel.KernelSpec{
		Name:    "quant/rmsnorm_q8_1",
		Op:      "rmsnorm_q8_1",
		Pattern: "(rmsnorm_q8_1 ?x ?w)",
		Entry:   func(cfg any) (string, error) { return "rmsnorm_q8_1", nil },
		Source: func(cfg any) (string, error) {
			return RMSNormQ8_1Source(), nil
		},
		Geometry: func(cfg any) (kernel.LaunchGeometry, error) {
			return kernel.LaunchGeometry{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{256, 1, 1}}, nil
		},
		Budget: func(cfg any) kernel.SpecBudget {
			return kernel.SpecBudget{MinSM: 80}
		},
		Reference: func(cfg any, inputs ...[]float64) ([]float64, error) {
			if len(inputs) == 0 || len(inputs[0])%32 != 0 {
				return nil, fmt.Errorf("quant/rmsnorm_q8_1: input length must be a positive multiple of 32")
			}
			f32 := make([]float32, len(inputs[0]))
			for i, v := range inputs[0] {
				f32[i] = float32(v)
			}
			blks, err := ref.RMSNormQ8_1ScaledSum(f32, nil, 1, len(f32), 1e-5, false)
			if err != nil {
				return nil, err
			}
			out := make([]float64, len(f32))
			for b, blk := range blks {
				d := float64(ref.Float16BitsToFloat32(blk.D))
				for i, q := range blk.Quants {
					out[b*32+i] = d * float64(q)
				}
			}
			return out, nil
		},
	})

	mustRegisterQuantSpec(kernel.KernelSpec{
		Name:    "quant/scaled_fp8_gemv",
		Op:      "scaled_fp8_gemv",
		Pattern: "(scaled_fp8_gemv ?x ?w ?scale)",
		Entry:   func(cfg any) (string, error) { return "ScaledFP8GEMV", nil },
		Source: func(cfg any) (string, error) {
			return GenerateFP8CUDA("ScaledFP8GEMV"), nil
		},
		Geometry: func(cfg any) (kernel.LaunchGeometry, error) {
			return kernel.LaunchGeometry{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{128, 1, 1}}, nil
		},
		Budget: func(cfg any) kernel.SpecBudget {
			return kernel.SpecBudget{MinSM: 89}
		},
	})
}

func mustRegisterQuantSpec(s kernel.KernelSpec) {
	if err := kernel.RegisterSpec(s); err != nil {
		panic(err)
	}
}

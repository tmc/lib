package attn

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/nn/ref"
)

func init() {
	mustRegisterSpec(kernel.KernelSpec{
		Name:    "attn/rmsnorm_gemv",
		Op:      "fused_rmsnorm_gemv",
		Pattern: "(fused_rmsnorm_gemv ?x ?w ?proj)",
		Entry: func(cfg any) (string, error) {
			if name, ok := cfg.(string); ok && name != "" {
				return name, nil
			}
			return "fused_rmsnorm_gemv", nil
		},
		Source: func(cfg any) (string, error) {
			name := "fused_rmsnorm_gemv"
			if s, ok := cfg.(string); ok && s != "" {
				name = s
			}
			return EmitEGraphRMSNormGEMV(name, "float", "eps", "EG_TO_F32(weight[i])"), nil
		},
		Geometry: func(cfg any) (kernel.LaunchGeometry, error) {
			return kernel.LaunchGeometry{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{256, 1, 1}}, nil
		},
		Budget: func(cfg any) kernel.SpecBudget {
			return kernel.SpecBudget{MinSM: 80}
		},
		Reference: func(cfg any, inputs ...[]float64) ([]float64, error) {
			if len(inputs) < 2 {
				return nil, fmt.Errorf("attn/rmsnorm_gemv: need x and weight slices")
			}
			return ref.RMSNormFloat64(inputs[0], inputs[1], len(inputs[1]), 1e-5), nil
		},
	})

	mustRegisterSpec(kernel.KernelSpec{
		Name:    "attn/causal_flash",
		Op:      "paged_attention",
		Pattern: "(paged_attention ?q ?k ?v)",
		Entry:   func(cfg any) (string, error) { return "causal_flash_attention", nil },
		Source: func(cfg any) (string, error) {
			return CausalFlashAttentionTemplate, nil
		},
		Geometry: func(cfg any) (kernel.LaunchGeometry, error) {
			return kernel.LaunchGeometry{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{128, 1, 1}}, nil
		},
		Budget: func(cfg any) kernel.SpecBudget {
			return kernel.SpecBudget{MinSM: 80}
		},
		Reference: func(cfg any, inputs ...[]float64) ([]float64, error) {
			if len(inputs) < 3 {
				return nil, fmt.Errorf("attn/causal_flash: need q, k, v slices")
			}
			d := len(inputs[0])
			a := ref.Attention{HeadDim: d, Scale: 1.0 / math.Sqrt(float64(d)), Mask: ref.CausalMask(0)}
			return a.Forward(inputs[0], inputs[1], inputs[2])
		},
	})
}

func mustRegisterSpec(s kernel.KernelSpec) {
	if err := kernel.RegisterSpec(s); err != nil {
		panic(err)
	}
}

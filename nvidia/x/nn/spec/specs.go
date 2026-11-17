package spec

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/nn/ref"
)

func init() {
	if err := kernel.RegisterSpec(kernel.KernelSpec{
		Name:    "spec/mtp_paged_attention",
		Op:      "mtp_paged_attention",
		Pattern: "(mtp_paged_attention ?q ?k_pages ?v_pages ?mask)",
		Entry: func(cfg any) (string, error) {
			if a, ok := cfg.(MTPPagedAttention); ok {
				n, err := a.Norm()
				if err != nil {
					return "", err
				}
				return n.Name, nil
			}
			return "mtp_paged_attention", nil
		},
		Source: func(cfg any) (string, error) {
			a, ok := cfg.(MTPPagedAttention)
			if !ok {
				a = MTPPagedAttention{
					Name:          "mtp_paged_attention",
					NumHeads:      4,
					KVHeads:       1,
					HeadDim:       64,
					PageSize:      16,
					MaxPages:      4,
					QTokensPerSeq: 4,
				}
			}
			return a.Source()
		},
		Geometry: func(cfg any) (kernel.LaunchGeometry, error) {
			return kernel.LaunchGeometry{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{128, 1, 1}}, nil
		},
		Budget: func(cfg any) kernel.SpecBudget {
			if a, ok := cfg.(MTPPagedAttention); ok && a.WGMMA {
				return kernel.SpecBudget{MinSM: 90, ArchFamilyOnly: true}
			}
			return kernel.SpecBudget{MinSM: 80}
		},
		Reference: func(cfg any, inputs ...[]float64) ([]float64, error) {
			if len(inputs) < 3 {
				return nil, fmt.Errorf("spec/mtp_paged_attention: need q, k, v slices")
			}
			q32 := make([]float32, len(inputs[0]))
			k32 := make([]float32, len(inputs[1]))
			v32 := make([]float32, len(inputs[2]))
			for i := range q32 {
				q32[i] = float32(inputs[0][i])
			}
			for i := range k32 {
				k32[i] = float32(inputs[1][i])
			}
			for i := range v32 {
				v32[i] = float32(inputs[2][i])
			}
			scale := float32(1.0)
			if len(q32) > 0 {
				scale = float32(1.0 / math.Sqrt(float64(len(q32))))
			}
			out32, err := ref.TreeAttentionReference(q32, k32, v32, []uint64{1}, 1, 1, len(q32), scale)
			if err != nil {
				return nil, err
			}
			out := make([]float64, len(out32))
			for i, v := range out32 {
				out[i] = float64(v)
			}
			return out, nil
		},
	}); err != nil {
		panic(err)
	}
}

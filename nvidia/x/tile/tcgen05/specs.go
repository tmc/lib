package tcgen05

import (
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func init() {
	if err := kernel.RegisterSpec(kernel.KernelSpec{
		Name:    "tcgen05/gemm",
		Op:      "tcgen05_mma",
		Pattern: "(tcgen05_mma ?a ?b)",
		Entry: func(cfg any) (string, error) {
			if g, ok := cfg.(TCGen05GEMM); ok && g.Name != "" {
				return g.Name, nil
			}
			return "tcgen05_gemm", nil
		},
		Source: func(cfg any) (string, error) {
			g, ok := cfg.(TCGen05GEMM)
			if !ok {
				g = TCGen05GEMM{
					Name:   "tcgen05_gemm",
					N:      128,
					K:      64,
					BM:     128,
					BN:     128,
					BK:     64,
					Weight: WeightBF16,
					Out:    cuda.BF16,
				}
			}
			return g.Source()
		},
		Geometry: func(cfg any) (kernel.LaunchGeometry, error) {
			g, ok := cfg.(TCGen05GEMM)
			if !ok {
				g = TCGen05GEMM{Name: "tcgen05_gemm", N: 128, K: 64, BM: 128, BN: 128, BK: 64, Weight: WeightBF16, Out: cuda.BF16}
			}
			grid, block := g.Grid(128)
			return kernel.LaunchGeometry{
				Grid:      [3]uint32{uint32(grid[0]), uint32(grid[1]), uint32(grid[2])},
				Block:     [3]uint32{uint32(block[0]), uint32(block[1]), uint32(block[2])},
				SharedMem: uint32(g.SharedBytes()),
			}, nil
		},
		Budget: func(cfg any) kernel.SpecBudget {
			return kernel.SpecBudget{MinSM: 100, ArchFamilyOnly: true}
		},
	}); err != nil {
		panic(err)
	}
}

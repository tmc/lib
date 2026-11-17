package mxfp8gemm

import "github.com/tmc/lib/nvidia/x/cuda/kernel"

func defaultGroupedGEMM(cfg any) GroupedGEMM {
	if g, ok := cfg.(GroupedGEMM); ok {
		return g
	}
	return GroupedGEMM{Name: "mxg_down_t128", N: 1920, K: 1920, Tile: 128, Out: F32}
}

func init() {
	if err := kernel.RegisterSpec(kernel.KernelSpec{
		Name:    "moe/mxfp8_grouped_gemm",
		Op:      "mxfp8_grouped_gemm",
		Pattern: "(mxfp8_grouped_gemm ?x ?w ?offsets)",
		Entry: func(cfg any) (string, error) {
			g, err := defaultGroupedGEMM(cfg).norm()
			if err != nil {
				return "", err
			}
			return g.Name, nil
		},
		Source: func(cfg any) (string, error) {
			return defaultGroupedGEMM(cfg).Source()
		},
		Geometry: func(cfg any) (kernel.LaunchGeometry, error) {
			g := defaultGroupedGEMM(cfg)
			grid, block, err := g.Grid(128, 1)
			if err != nil {
				return kernel.LaunchGeometry{}, err
			}
			smem, err := g.SharedBytes()
			if err != nil {
				return kernel.LaunchGeometry{}, err
			}
			return kernel.LaunchGeometry{
				Grid:      [3]uint32{uint32(grid[0]), uint32(grid[1]), uint32(grid[2])},
				Block:     [3]uint32{uint32(block[0]), uint32(block[1]), uint32(block[2])},
				SharedMem: uint32(smem),
			}, nil
		},
		Budget: func(cfg any) kernel.SpecBudget {
			return kernel.SpecBudget{
				MinSM:          100,
				ArchFamilyOnly: true,
				MaxRegisters:   64,
			}
		},
	}); err != nil {
		panic(err)
	}
}

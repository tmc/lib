package kv

import "github.com/tmc/lib/nvidia/x/cuda/kernel"

func init() {
	if err := kernel.RegisterSpec(kernel.KernelSpec{
		Name:    "kv/fused_index_store",
		Op:      "kv_append",
		Pattern: "(kv_append ?k ?scale ?page_table ?pos)",
		Entry:   func(cfg any) (string, error) { return "fused_index_kv_store", nil },
		Source: func(cfg any) (string, error) {
			if spec, ok := cfg.(FusedIndexKVStoreSpec); ok {
				return CompileFusedIndexKVStore(spec)
			}
			return CompileFusedIndexKVStore(FusedIndexKVStoreSpec{
				PageBlockSize: 16,
				HeadDim:       64,
			})
		},
		Geometry: func(cfg any) (kernel.LaunchGeometry, error) {
			return kernel.LaunchGeometry{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{128, 1, 1}}, nil
		},
		Budget: func(cfg any) kernel.SpecBudget {
			return kernel.SpecBudget{MinSM: 80}
		},
	}); err != nil {
		panic(err)
	}
}

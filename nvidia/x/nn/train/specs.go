package train

import "github.com/tmc/lib/nvidia/x/cuda/kernel"

func init() {
	if err := kernel.RegisterSpec(kernel.KernelSpec{
		Name:    "train/inline_adamw",
		Op:      "adamw_step",
		Pattern: "(adamw_step ?param ?grad ?m ?v)",
		Entry:   func(cfg any) (string, error) { return "inline_adamw_step", nil },
		Source: func(cfg any) (string, error) {
			if c, ok := cfg.(InlineAdamWTaskConfig); ok {
				return InlineAdamWTaskSource(c)
			}
			return InlineAdamWTaskSource(InlineAdamWTaskConfig{
				FuncName: "inline_adamw_step",
				LR:       1e-4,
				Beta1:    0.9,
				Beta2:    0.999,
				Eps:      1e-8,
			})
		},
		Geometry: func(cfg any) (kernel.LaunchGeometry, error) {
			return kernel.LaunchGeometry{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{Threads, 1, 1}}, nil
		},
		Budget: func(cfg any) kernel.SpecBudget {
			return kernel.SpecBudget{MinSM: 80}
		},
	}); err != nil {
		panic(err)
	}
}

package lower

import (
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	_ "github.com/tmc/lib/nvidia/x/nn/attn"
	_ "github.com/tmc/lib/nvidia/x/nn/kv"
	_ "github.com/tmc/lib/nvidia/x/nn/moe"
	_ "github.com/tmc/lib/nvidia/x/nn/quant"
	_ "github.com/tmc/lib/nvidia/x/nn/sample"
	_ "github.com/tmc/lib/nvidia/x/nn/spec"
	_ "github.com/tmc/lib/nvidia/x/nn/train"
	_ "github.com/tmc/lib/nvidia/x/tile/tcgen05"
)

// DiscoverKernelSpecs returns all registered [kernel.KernelSpec] candidates
// matching op (or all registered specs when op is empty) that support target
// under cfg (when target is non-empty).
func DiscoverKernelSpecs(op, target string, cfg any) []kernel.KernelSpec {
	var base []kernel.KernelSpec
	if op == "" {
		base = kernel.AllSpecs()
	} else {
		base = kernel.CandidateSpecs(op)
	}
	if target == "" {
		return base
	}
	out := make([]kernel.KernelSpec, 0, len(base))
	for _, s := range base {
		if s.SupportsTarget(cfg, target) {
			out = append(out, s)
		}
	}
	return out
}

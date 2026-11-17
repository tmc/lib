package lower

import "github.com/tmc/lib/nvidia/x/nn/attn"

type MHCPrePostConfig = attn.MHCPrePostConfig
type PreSplitMixesResult = attn.PreSplitMixesResult

var (
	PreSplitMixesCPU      = attn.PreSplitMixesCPU
	IdentityPreMix        = attn.IdentityPreMix
	ExecuteMHCPrePostCPU  = attn.ExecuteMHCPrePostCPU
	MHCPrePostFusedSource = attn.MHCPrePostFusedSource
)

package lower

import (
	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/nn/attn"
)

type (
	AttentionVariant  = attn.AttentionVariant
	AttentionFeatures = attn.AttentionFeatures
)

const (
	AttnWindow            = attn.AttnWindow
	AttnSoftcap           = attn.AttnSoftcap
	AttnSinks             = attn.AttnSinks
	AttentionVariantCDecl = attn.AttentionVariantCDecl
)

// AttentionVariantFor returns the attention variant of the layer l describes.
func AttentionVariantFor(l modelfacts.Layer) (AttentionVariant, error) {
	return attn.AttentionVariantFor(l)
}

func checkAttentionVariant(kernel string, has AttentionFeatures, v AttentionVariant, headDim int) error {
	return attn.CheckAttentionVariant(kernel, has, v, headDim)
}

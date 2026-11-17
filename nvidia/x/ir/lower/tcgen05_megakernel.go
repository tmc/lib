package lower

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
)

// ToHopperMegakernel lowers p into a persistent multi-stage [*Megakernel]
// fusing layer L's post-attention FFN (o_proj, residual RMSNorm, gate/up
// SwiGLU, down_proj, inter-layer bridge RMSNorm) with layer (L+1)'s QKV
// projection across the cross-layer boundary.
func LowerUMMAPipelineToMegakernel(p *tcgen05.TMEMMegakernelPlan) (*Megakernel, error) {
	if p == nil {
		return nil, fmt.Errorf("tcgen05 tmem megakernel: nil plan")
	}
	if err := p.VerifyLifecycle(); err != nil {
		return nil, err
	}

	// Lower using a decode-compatible token count M in 1..16 and K multiple of 256 for Hopper megakernel execution.
	m := min(max(p.Spec.Tokens, 1), 4)
	h := max((p.Spec.HiddenDim+255)/256*256, 256)
	qDim := max((p.Spec.QDim+255)/256*256, 256)
	kvDim := max((p.Spec.KVDim+63)/64*64, 64)
	inter := max((p.Spec.IntermediateDim+255)/256*256, 256)
	const eps = 1e-5

	bPost := NewBuilder()
	attn := bPost.Input("attn", BF16, m, qDim)
	x := bPost.Input("x", F32, m, h)
	wo := bPost.Input("w_o", BF16, h, qDim)
	hid := bPost.Map(MustLambda("(add $0 $1)"), bPost.MatMul(attn, wo), x)
	ffnNorm := bPost.Cast(BF16, bPost.RMSNorm(hid, bPost.Input("ffn_norm", F32, h), h, eps))
	act := bPost.SwiGLU(bPost.MatMul(ffnNorm, bPost.Input("w_gu", BF16, 2*inter, h)))
	down := bPost.Map(MustLambda("(add $0 $1)"), bPost.MatMul(act, bPost.Input("w_down", BF16, h, inter)), hid)
	xnOut := bPost.Cast(BF16, bPost.RMSNorm(down, bPost.Input("next_norm", F32, h), h, eps))

	postExpr, err := Optimize(bPost.G, xnOut)
	if err != nil {
		return nil, fmt.Errorf("tcgen05 tmem megakernel %s: optimize post: %w", p.Name, err)
	}
	postPlan, err := Compile(postExpr, "l0_tmem_post", BF16)
	if err != nil {
		return nil, fmt.Errorf("tcgen05 tmem megakernel %s: compile post: %w", p.Name, err)
	}

	bAttn := NewBuilder()
	xnIn := bAttn.Input("xn", BF16, m, h)
	wqkv := bAttn.Input("w_qkv", BF16, qDim+2*kvDim, h)
	qkv := bAttn.MatMul(xnIn, wqkv)
	attnExpr, err := Optimize(bAttn.G, qkv)
	if err != nil {
		return nil, fmt.Errorf("tcgen05 tmem megakernel %s: optimize next qkv: %w", p.Name, err)
	}
	nextAttnIn, err := Compile(attnExpr, "l1_tmem_qkv", F32)
	if err != nil {
		return nil, fmt.Errorf("tcgen05 tmem megakernel %s: compile next qkv: %w", p.Name, err)
	}

	_, mega, err := BuildCrossLayerMegakernel(postPlan, nextAttnIn, CrossLayerGlue{
		Name:               p.Name,
		LayerLPrefix:       "l0_",
		LayerNextPrefix:    "l1_",
		BridgeInput:        "xn",
		RetainBridgeOutput: true,
	})
	if err != nil {
		return nil, fmt.Errorf("tcgen05 tmem megakernel %s: build cudalower megakernel: %w", p.Name, err)
	}
	return &mega, nil
}

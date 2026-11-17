package main

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/examples/internal/llamaegraph"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

// buildCrossLayerDecodeMegakernel builds the persistent cross-layer decode
// megakernel fusing layerL's post-attention MLP + residual RMSNorm plan with
// layerNext's pre-attention QKV projection plan across the inter-layer
// boundary.
//
// In chained decode mode (chain = true), post[layerL] normalizes its output
// residual into the BF16 bridge activation "xn", and attnIn[layerNext] reads
// "xn" to compute the next layer's QKV projection. Fusing both plans into a
// single persistent [cudalower.Megakernel] synchronizes the inter-layer boundary
// with epoch-tagged device ready counters ([cudalower.ReadyPrelude]) rather than a
// host stream launch boundary.
//
// sms is the device's multiprocessor count, from which the skinny gemms
// choose their rows per block.
func buildCrossLayerDecodeMegakernel(cfg *ModelConfig, qkvBias bool, layerL, layerNext int, m int, target string, sms int) (*cudalower.Plan, cudalower.Megakernel, error) {
	if cfg == nil {
		return nil, cudalower.Megakernel{}, errors.New("cross-layer decode megakernel: nil model config")
	}
	if layerL < 0 || layerNext < 0 || layerL == layerNext {
		return nil, cudalower.Megakernel{}, fmt.Errorf("cross-layer decode megakernel: invalid layer pair (%d, %d)", layerL, layerNext)
	}
	if cfg.NumHiddenLayers > 0 && (layerL >= cfg.NumHiddenLayers || layerNext >= cfg.NumHiddenLayers) {
		return nil, cudalower.Megakernel{}, fmt.Errorf("cross-layer decode megakernel: layer pair (%d, %d) out of range [0, %d)",
			layerL, layerNext, cfg.NumHiddenLayers)
	}
	if m <= 0 {
		return nil, cudalower.Megakernel{}, fmt.Errorf("cross-layer decode megakernel: row count m=%d must be positive", m)
	}
	if sms < 1 {
		return nil, cudalower.Megakernel{}, fmt.Errorf("cross-layer decode megakernel: no SM count")
	}

	prefixL := fmt.Sprintf("l%d", layerL)
	prefixNext := fmt.Sprintf("l%d", layerNext)

	_, postL, err := llamaegraph.Layer(egraphDims(cfg, qkvBias), llamaegraph.LayerOptions{Prefix: prefixL, Rows: m, AttnDType: cudalower.F32, Target: target, Chain: true, SMs: sms})
	if err != nil {
		return nil, cudalower.Megakernel{}, fmt.Errorf("cross-layer decode megakernel layer %d post: %w", layerL, err)
	}
	attnInNext, _, err := llamaegraph.Layer(egraphDims(cfg, qkvBias), llamaegraph.LayerOptions{Prefix: prefixNext, Rows: m, AttnDType: cudalower.F32, Target: target, Chain: true, SMs: sms})
	if err != nil {
		return nil, cudalower.Megakernel{}, fmt.Errorf("cross-layer decode megakernel layer %d attnIn: %w", layerNext, err)
	}

	glue := cudalower.CrossLayerGlue{
		Name:               fmt.Sprintf("llama_cross_l%d_l%d", layerL, layerNext),
		LayerLPrefix:       prefixL + "_",
		LayerNextPrefix:    prefixNext + "_",
		BridgeInput:        "xn",
		RetainBridgeOutput: true,
	}
	return cudalower.BuildCrossLayerMegakernel(postL, attnInNext, glue)
}

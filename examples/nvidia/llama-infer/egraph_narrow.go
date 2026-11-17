package main

import (
	"slices"

	"github.com/tmc/lib/examples/internal/llamaegraph"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

// prefillNarrowRows is the most rows a [cudalower.SkinnyMMA] takes, and so
// the largest chunk the narrow prefill plans run.
const prefillNarrowRows = 32

// planNarrow builds pf's narrow plans: a decoder layer over
// prefillNarrowRows rows whose projections are [cudalower.SkinnyMMA]s, split
// along K to fill the device's sms multiprocessors, and attention over
// groups of one row. pf.attn must be set.
//
// Each warp of an [cudalower.MTPPagedAttention] CTA walks its query rows in
// turn, so a short chunk attends fastest one row per CTA: on GB10 a
// 21-row chunk's attention takes 7.7 us per layer that way, against 69
// us in groups of 15 rows.
func (pf *egraphPrefillPlans) planNarrow(cfg *ModelConfig, qkvBias bool, sms int, stageWeights bool) error {
	var err error
	pf.narrow = prefillNarrowRows
	if pf.narrowIn, pf.narrowPost, err = llamaegraph.Layer(egraphDims(cfg, qkvBias), llamaegraph.LayerOptions{Prefix: "llama_pfn", Rows: pf.narrow, Attn: true, AttnDType: cudalower.BF16}); err != nil {
		return err
	}
	if err := pf.narrowIn.UseSkinnyMMA(sms); err != nil {
		return err
	}
	if err := pf.narrowPost.UseSkinnyMMA(sms); err != nil {
		return err
	}
	if stageWeights {
		for _, p := range []*cudalower.Plan{pf.narrowIn, pf.narrowPost} {
			for i := range p.Kernels {
				k := &p.Kernels[i]
				// The output projection keeps its direct-load schedule:
				// shared staging was slower in the GB10 component sweep.
				if k.MMA != nil && !slices.Contains(k.Args, "w_o") {
					k.MMA.StageWeights = true
					k.MMA.KChunk = 0 // choose a legal chunk of at most 256 columns
				}
			}
		}
	}
	pf.narrowQTok = 1
	pf.narrowAttn = pf.attn
	pf.narrowAttn.Name = "llama_pfn_attn"
	pf.narrowAttn.QTokensPerSeq = pf.narrowQTok
	return nil
}

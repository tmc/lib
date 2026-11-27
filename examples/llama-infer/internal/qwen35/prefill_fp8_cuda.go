//go:build !darwin && !tpu

package qwen35

import (
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/tile/prefill"
)

func (e *Engine) prefillFP8MMA(w *GPUWeight, x, y cuda.Slice[float32], tokens int) error {
	groups := w.Cols / 128
	if err := e.k.prefillQuantFP8.Grid(uint32(groups), uint32((tokens+3)/4), 1).Block(128, 1, 1).On(e.stream).Launch(
		x.Ptr(), e.dPrefillXFP8.Ptr(), e.dPrefillXFP8Scale.Ptr(), int32(w.Cols), int32(tokens),
	); err != nil {
		return err
	}
	return e.prefillFP8MMAPrepared(w, y, tokens)
}

func (e *Engine) prefillSwiGLUFP8(w *GPUWeight, gate, up, y cuda.Slice[float32], tokens int) error {
	if err := e.k.prefillSwiGLUQuantFP8.Grid(uint32(w.Cols/128), uint32((tokens+3)/4), 1).Block(128, 1, 1).On(e.stream).Launch(
		gate.Ptr(), up.Ptr(), e.dPrefillXFP8.Ptr(), e.dPrefillXFP8Scale.Ptr(), int32(w.Cols), int32(tokens),
	); err != nil {
		return err
	}
	return e.prefillFP8MMAPrepared(w, y, tokens)
}

func (e *Engine) prefillFP8MMAPrepared(w *GPUWeight, y cuda.Slice[float32], tokens int) error {
	p := &e.cooperativeInputPrefill
	if wm := p.weightMap(w, tokens); wm != nil {
		return p.kernel.Grid(5, uint32(w.Rows/64), 1).Block(256, 1, 1).On(e.stream).Launch(
			wm, p.x, w.BlockScales, e.dPrefillXFP8Scale, y, int32(w.Rows),
		)
	}
	for _, p := range []*cooperativePrefill{&e.cooperativePrefill, &e.cooperativeDownPrefill, &e.cooperativeQKVPrefill, &e.cooperativeOutputPrefill} {
		if wm := p.weightMap(w, tokens); wm != nil {
			return p.kernel.Grid(5, uint32(p.shape.rows/64), 1).Block(256, 1, 1).On(e.stream).Launch(
				wm, p.x, w.BlockScales, e.dPrefillXFP8Scale, y,
			)
		}
	}
	if kernel := e.tilePrefill.kernel(w, tokens); kernel != nil {
		return kernel.LaunchTokens(e.stream, tokens, prefill.Buffers{
			Activations: e.dPrefillXFP8, Weights: w.Data,
			ActivationScales: e.dPrefillXFP8Scale, WeightScales: w.BlockScales, Output: y,
		})
	}
	// Neighboring token tiles reuse the same compressed weight rows from cache.
	return e.k.prefillMMAFP8.Grid(uint32((tokens+127)/128), uint32((w.Rows+15)/16), 1).Block(256, 1, 1).On(e.stream).Launch(
		w.Data.Ptr(), w.BlockScales.Ptr(), e.dPrefillXFP8.Ptr(), e.dPrefillXFP8Scale.Ptr(), y.Ptr(),
		int32(w.Rows), int32(w.Cols), int32(tokens),
	)
}

// prefillNormProjection makes both representations needed by the following
// projection group. Only its first weight consumes the new FP8 preparation
// here; subsequent projections keep the existing per-format dispatch.
func (e *Engine) prefillNormProjection(w *GPUWeight, gain, y cuda.Slice[float32], tokens int, addResidual bool) error {
	h := e.cfg.HiddenSize
	if e.opts.PrefillFP8Fuse && tokens == panelPrefillTokens && w.Cols == h && e.usesPrefillFP8(w, tokens) {
		var add int32
		if addResidual {
			add = 1
		}
		if err := e.k.prefillNormQuantFP8.Grid(uint32(tokens), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
			e.dPrefillHidden.Ptr(), gain.Ptr(), e.dPrefillMixOut.Ptr(), e.dPrefillNormed.Ptr(),
			e.dPrefillXBF16.Ptr(), e.dPrefillXFP8.Ptr(), e.dPrefillXFP8Scale.Ptr(),
			int32(h), int32(tokens), e.cfg.RMSNormEps, add,
		); err != nil {
			return err
		}
		return e.prefillFP8MMAPrepared(w, y, tokens)
	}
	if addResidual {
		length := tokens * h
		if err := e.k.residualAdd.Grid(uint32((length+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
			e.dPrefillHidden.Ptr(), e.dPrefillMixOut.Ptr(), int32(length),
		); err != nil {
			return err
		}
	}
	if err := e.k.rmsnormGemma.Grid(uint32(tokens), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dPrefillHidden.Ptr(), gain.Ptr(), e.dPrefillNormed.Ptr(), int32(h), e.cfg.RMSNormEps,
	); err != nil {
		return err
	}
	return e.prefillLinear(w, e.dPrefillNormed, y, tokens, false)
}

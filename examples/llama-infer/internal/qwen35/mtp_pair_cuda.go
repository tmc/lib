//go:build !darwin && !tpu

package qwen35

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda"
)

type mtpPairProjections struct {
	fp8, bf16, nvfp4, fp8Tensor *cuda.Kernel
}

func resolveMTPPairProjections(mod *cuda.Module) (mtpPairProjections, error) {
	fp8, err := mod.Function("qwen35_mtp_pair_fp8_block")
	if err != nil {
		return mtpPairProjections{}, err
	}
	bf16, err := mod.Function("qwen35_mtp_pair_bf16")
	if err != nil {
		return mtpPairProjections{}, err
	}
	return mtpPairProjections{fp8: fp8, bf16: bf16}, nil
}

// withModelOpt resolves the optional formats for mixed-target probes.
func (p mtpPairProjections) withModelOpt(mod *cuda.Module) (mtpPairProjections, error) {
	var err error
	if p.nvfp4, err = mod.Function("qwen35_mtp_pair_nvfp4"); err != nil {
		return mtpPairProjections{}, err
	}
	if p.fp8Tensor, err = mod.Function("qwen35_mtp_pair_fp8_tensor"); err != nil {
		return mtpPairProjections{}, err
	}
	return p, nil
}

func (p mtpPairProjections) project(stream *cuda.Stream, w *GPUWeight, in, out cuda.Slice[float32]) error {
	r, c := w.Rows, w.Cols
	if r <= 0 || c <= 0 || c > in.Len()/2 || r > out.Len()/2 {
		return fmt.Errorf("qwen35: invalid MTP pair projection dimensions %dx%d", r, c)
	}
	x0, x1 := in.Slice(0, c), in.Slice(c, 2*c)
	y0, y1 := out.Slice(0, r), out.Slice(r, 2*r)
	grid := uint32(ceilDiv(r, 4))
	switch w.Format {
	case QuantFP8Block:
		if p.fp8 == nil || c%16 != 0 || w.ScaleCols != ceilDiv(c, 128) {
			return fmt.Errorf("qwen35: unsupported block-FP8 MTP pair projection")
		}
		return p.fp8.Grid(grid, 1, 1).Block(128, 1, 1).On(stream).Launch(
			w.Data.Ptr(), w.BlockScales.Ptr(), x0.Ptr(), x1.Ptr(), y0.Ptr(), y1.Ptr(),
			int32(r), int32(c), int32(w.ScaleCols),
		)
	case QuantBF16:
		// The two input pointers must be aligned for float4 loads, and each
		// weight row must be aligned for its streaming 16-byte loads.
		if p.bf16 == nil || c%8 != 0 {
			return fmt.Errorf("qwen35: unsupported BF16 MTP pair projection")
		}
		return p.bf16.Grid(grid, 1, 1).Block(128, 1, 1).On(stream).Launch(
			w.Data.Ptr(), x0.Ptr(), x1.Ptr(), y0.Ptr(), y1.Ptr(), int32(r), int32(c),
		)
	case QuantNVFP4, QuantFP8Tensor:
		if !mtpNVPairLayout(w.Format, r, c, w.Data.Len(), w.FP4Scales.Len()) ||
			w.ScaleScalar <= 0 || math.IsNaN(float64(w.ScaleScalar)) || math.IsInf(float64(w.ScaleScalar), 0) {
			return fmt.Errorf("qwen35: invalid ModelOpt MTP pair projection %s", w.Format)
		}
		if w.Format == QuantNVFP4 && p.nvfp4 != nil {
			return p.nvfp4.Grid(grid, 1, 1).Block(128, 1, 1).On(stream).Launch(
				w.Data.Ptr(), w.FP4Scales.Ptr(), w.ScaleScalar,
				x0.Ptr(), x1.Ptr(), y0.Ptr(), y1.Ptr(), int32(r), int32(c),
			)
		}
		if w.Format == QuantFP8Tensor && p.fp8Tensor != nil {
			return p.fp8Tensor.Grid(grid, 1, 1).Block(128, 1, 1).On(stream).Launch(
				w.Data.Ptr(), w.ScaleScalar, x0.Ptr(), x1.Ptr(), y0.Ptr(), y1.Ptr(),
				int32(r), int32(c),
			)
		}
		return fmt.Errorf("qwen35: ModelOpt MTP pair projection %s is not bound", w.Format)
	default:
		return fmt.Errorf("qwen35: unsupported MTP pair projection format %v", w.Format)
	}
}

// mtpPairAttentionState identifies the tentative KV row of one attention
// layer. The caller owns the saved device slices and synchronizes the
// stream before publishing a token or discarding this state.
type mtpPairAttentionState struct {
	k, v           cuda.Slice[uint16]
	savedK, savedV cuda.Slice[uint16]
}

func (s mtpPairAttentionState) save(stream *cuda.Stream) error {
	if err := s.savedK.CopyDeviceToDeviceAsync(s.k, stream); err != nil {
		return err
	}
	return s.savedV.CopyDeviceToDeviceAsync(s.v, stream)
}

func (s mtpPairAttentionState) reject(stream *cuda.Stream) error {
	if err := s.k.CopyDeviceToDeviceAsync(s.savedK, stream); err != nil {
		return err
	}
	return s.v.CopyDeviceToDeviceAsync(s.savedV, stream)
}

// launchMTPPairAttention runs one dense full-attention target block over
// adjacent positions from the same slot. e.dHidden contains the two
// incoming residual rows and receives the two output rows. This prototype
// requires two-row scratch and does not apply to a routed or DeltaNet layer.
// Rejecting the proposal restores the saved second KV row. The caller has
// not committed any draft KV and must discard the second residual row.
func (e *Engine) launchMTPPairAttention(p mtpPairProjections, lw *GPULayerWeights, layer int,
	slot, first int32, savedK, savedV cuda.Slice[uint16],
) (mtpPairAttentionState, error) {
	var state mtpPairAttentionState
	c := e.cfg
	n := c.NumFullAttnLayers()
	width := c.NumKeyValueHeads * c.HeadDim
	if lw == nil || lw.IsLinear || lw.MoE != nil || !c.AttnOutputGate || c.HeadDim != 256 ||
		e.dTokenIDs.Len() < 2 || layer < 0 || layer >= n || slot < 0 || int(slot) >= e.opts.MaxBatch ||
		first < 0 || int(first) >= e.opts.MaxSeqLen-1 || savedK.Len() != width || savedV.Len() != width {
		return state, fmt.Errorf("qwen35: invalid full-attention MTP pair")
	}
	second := first + 1
	offset := ((int(slot)*n+layer)*e.opts.MaxSeqLen + int(second)) * width
	state.k, state.v = e.dKCache.Slice(offset, offset+width), e.dVCache.Slice(offset, offset+width)
	state.savedK, state.savedV = savedK, savedV
	if err := state.save(e.stream); err != nil {
		return mtpPairAttentionState{}, err
	}
	if err := e.dSlotIDs.Slice(0, 2).CopyFromHostAsync([]int32{slot, slot}, e.stream); err != nil {
		return state, err
	}
	if err := e.dPosIDs.Slice(0, 2).CopyFromHostAsync([]int32{first, second}, e.stream); err != nil {
		return state, err
	}
	if err := e.launchMTPPairAttentionBody(p, lw, n, layer); err != nil {
		return state, err
	}
	return state, nil
}

func (e *Engine) launchMTPPairAttentionBody(p mtpPairProjections, lw *GPULayerWeights, numFull, layer int) error {
	if err := e.launchMTPPairNorm(lw.InputNorm); err != nil {
		return err
	}
	for _, proj := range []struct {
		weight *GPUWeight
		out    cuda.Slice[float32]
	}{
		{&lw.QProj, e.dQKV}, {&lw.KProj, e.dK}, {&lw.VProj, e.dV},
	} {
		if err := p.project(e.stream, proj.weight, e.dNormed, proj.out); err != nil {
			return err
		}
	}
	// Both appended positions are written before their queries. Each
	// query uses the ordinary decode kernel's own causal position bound.
	if err := e.launchDecodeQKStore(lw, 2, numFull, layer, e.dKCache, e.dVCache); err != nil {
		return err
	}
	if err := e.launchDecodeAttentionMix(2, numFull, layer, e.dKCache, e.dVCache); err != nil {
		return err
	}
	if err := p.project(e.stream, &lw.OProj, e.dAttnOut, e.dMixOut); err != nil {
		return err
	}
	return e.launchMTPPairMLP(p, lw)
}

func (e *Engine) launchMTPPairNorm(gain cuda.Slice[float32]) error {
	return e.k.rmsnormGemma.Grid(2, 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dHidden.Ptr(), gain.Ptr(), e.dNormed.Ptr(), int32(e.cfg.HiddenSize), e.cfg.RMSNormEps,
	)
}

func (e *Engine) launchMTPPairResidual() error {
	n := 2 * e.cfg.HiddenSize
	return e.k.residualAdd.Grid(uint32(ceilDiv(n, 256)), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dHidden.Ptr(), e.dMixOut.Ptr(), int32(n),
	)
}

func (e *Engine) launchMTPPairMLP(p mtpPairProjections, lw *GPULayerWeights) error {
	if err := e.launchMTPPairResidual(); err != nil {
		return err
	}
	if err := e.launchMTPPairNorm(lw.PostNorm); err != nil {
		return err
	}
	if err := p.project(e.stream, &lw.GateProj, e.dNormed, e.dMLPGate); err != nil {
		return err
	}
	if err := p.project(e.stream, &lw.UpProj, e.dNormed, e.dMLPUp); err != nil {
		return err
	}
	n := 2 * e.cfg.IntermediateSize
	if err := e.k.swigluMul.Grid(uint32(ceilDiv(n, 256)), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dMLPGate.Ptr(), e.dMLPUp.Ptr(), e.dMLPGate.Ptr(), int32(n),
	); err != nil {
		return err
	}
	if err := p.project(e.stream, &lw.DownProj, e.dMLPGate, e.dMixOut); err != nil {
		return err
	}
	return e.launchMTPPairResidual()
}

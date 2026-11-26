//go:build !darwin && !tpu

package qwen35

import (
	"context"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nn/spec"
)

type cudaMTPPairedTarget struct {
	projections mtpPairProjections
	work        mtpPairWorkspace
}

func (p *cudaMTPPairedTarget) close() {
	if p != nil {
		p.work.close()
	}
}

func (e *Engine) initMTPPairedTarget() (*cudaMTPPairedTarget, error) {
	p, err := resolveMTPPairProjections(e.mod)
	if err != nil {
		return nil, err
	}
	if e.cfg.Quant.Method == "modelopt" {
		p, err = p.withModelOpt(e.mod)
		if err != nil {
			return nil, err
		}
	}
	w, err := e.allocMTPPairWorkspace()
	if err != nil {
		return nil, err
	}
	return &cudaMTPPairedTarget{projections: p, work: w}, nil
}

func validateMTPPairWeights(c *Config, w *GPUModelWeights) error {
	modelOpt := c.Quant.Method == "modelopt"
	type projection struct {
		role       string
		weight     *GPUWeight
		rows, cols int
		modelOpt   QuantFormat
	}
	check := func(p projection) error {
		r, col := p.weight.Rows, p.weight.Cols
		if r <= 0 || col <= 0 || r > math.MaxInt32 || col > math.MaxInt32 || r > math.MaxInt/2/col ||
			r != p.rows || col != p.cols {
			return fmt.Errorf("%s projection dimensions %dx%d, want %dx%d", p.role, r, col, p.rows, p.cols)
		}
		if modelOpt && p.weight.Format != p.modelOpt {
			return fmt.Errorf("%s projection format %s, want %s", p.role, p.weight.Format, p.modelOpt)
		}
		switch p.weight.Format {
		case QuantFP8Block:
			sc := ceilDiv(col, 128)
			if col%16 == 0 && p.weight.ScaleCols == sc && p.weight.Data.Len() == r*col &&
				p.weight.BlockScales.Len() == ceilDiv(r, 128)*sc {
				return nil
			}
		case QuantBF16:
			if col%8 == 0 && p.weight.Data.Len() == 2*r*col {
				return nil
			}
		case QuantNVFP4, QuantFP8Tensor:
			s := float64(p.weight.ScaleScalar)
			if modelOpt && mtpNVPairLayout(p.weight.Format, r, col, p.weight.Data.Len(), p.weight.FP4Scales.Len()) &&
				s > 0 && !math.IsNaN(s) && !math.IsInf(s, 0) {
				return nil
			}
		}
		return fmt.Errorf("incompatible %s %s projection %dx%d", p.role, p.weight.Format, r, col)
	}
	h, m := c.HiddenSize, c.IntermediateSize
	if err := check(projection{"head", &w.LMHead, c.VocabSize, h, QuantNVFP4}); err != nil {
		return fmt.Errorf("qwen35: MTP pair: %w", err)
	}
	q, kv := c.NumAttentionHeads*c.HeadDim, c.NumKeyValueHeads*c.HeadDim
	delta, value := c.LinearConvDim(), c.LinearValueDim()
	for i := range w.Layers {
		l := &w.Layers[i]
		if l.MoE != nil {
			return fmt.Errorf("qwen35: unsupported MTP pair routed layer %d", i)
		}
		proj := []projection{
			{"MLP gate", &l.GateProj, m, h, QuantNVFP4},
			{"MLP up", &l.UpProj, m, h, QuantNVFP4},
			{"MLP down", &l.DownProj, h, m, QuantNVFP4},
		}
		if l.IsLinear {
			proj = append(proj,
				projection{"DeltaNet QKV", &l.InProjQKV, delta, h, QuantFP8Tensor},
				projection{"DeltaNet Z", &l.InProjZ, value, h, QuantFP8Tensor},
				projection{"DeltaNet A", &l.InProjA, c.LinearNumValueHeads, h, QuantBF16},
				projection{"DeltaNet B", &l.InProjB, c.LinearNumValueHeads, h, QuantBF16},
				projection{"DeltaNet out", &l.OutProj, h, value, QuantFP8Tensor},
			)
		} else {
			proj = append(proj,
				projection{"attention Q", &l.QProj, 2 * q, h, QuantFP8Tensor},
				projection{"attention K", &l.KProj, kv, h, QuantFP8Tensor},
				projection{"attention V", &l.VProj, kv, h, QuantFP8Tensor},
				projection{"attention O", &l.OProj, h, q, QuantFP8Tensor},
			)
		}
		for _, p := range proj {
			if err := check(p); err != nil {
				return fmt.Errorf("qwen35: MTP pair target layer %d: %w", i, err)
			}
		}
	}
	return nil
}

// mtpPairWorkspace owns the device copies needed to retire a tentative
// target-token evaluation across all layers. It does not own target or
// draft state.
type mtpPairWorkspace struct {
	conv cuda.Slice[float32]
	ssm  cuda.Slice[byte]
	k, v cuda.Slice[uint16]
}

func (e *Engine) allocMTPPairWorkspace() (w mtpPairWorkspace, err error) {
	defer func() {
		if err != nil {
			w.close()
		}
	}()
	if w.conv, err = cuda.Alloc[float32](e.dev, e.convSlotStride); err != nil {
		return w, err
	}
	if w.ssm, err = cuda.Alloc[byte](e.dev, e.ssmSlotBytes); err != nil {
		return w, err
	}
	n := e.cfg.NumFullAttnLayers() * e.cfg.NumKeyValueHeads * e.cfg.HeadDim
	if w.k, err = cuda.Alloc[uint16](e.dev, n); err != nil {
		return w, err
	}
	if w.v, err = cuda.Alloc[uint16](e.dev, n); err != nil {
		return w, err
	}
	return w, nil
}

func (w mtpPairWorkspace) close() {
	_ = w.conv.Close()
	_ = w.ssm.Close()
	_ = w.k.Close()
	_ = w.v.Close()
}

// verifyMTPPairTargetLocked runs a dense target over the known input and
// tentative proposal in layer order. Only the known-token result is returned
// if the proposal fails the target comparison. An error requires resetting
// the slot. The caller holds the engine lock and has not advanced draft state
// past the known token. This internal path awaits native qualification.
func (e *Engine) verifyMTPPairTargetLocked(p mtpPairProjections, w mtpPairWorkspace,
	slot, pos int32, tokens [2]int32,
) ([]int32, error) {
	c := e.cfg
	if e.dTokenIDs.Len() < 2 || e.opts.BatchInvariant || c.IsMoE() ||
		slot < 0 || int(slot) >= e.opts.MaxBatch || pos < 0 || int(pos) >= e.opts.MaxSeqLen-1 ||
		e.weights == nil || len(e.weights.Layers) != c.NumHiddenLayers || len(c.LayerTypes) != c.NumHiddenLayers {
		return nil, fmt.Errorf("qwen35: invalid dense MTP target pair")
	}
	for i, lw := range e.weights.Layers {
		typ := c.LayerTypes[i]
		if (typ != "linear_attention" && typ != "full_attention") || lw.IsLinear != (typ == "linear_attention") {
			return nil, fmt.Errorf("qwen35: incompatible MTP target layer %d", i)
		}
	}
	for _, token := range tokens {
		if token < 0 || int(token) >= c.VocabSize {
			return nil, fmt.Errorf("qwen35: invalid MTP pair token %d", token)
		}
	}
	nLin, nFull := c.NumLinearAttnLayers(), c.NumFullAttnLayers()
	kvWidth := c.NumKeyValueHeads * c.HeadDim
	if w.conv.Len() != e.convSlotStride || w.ssm.Len() != e.ssmSlotBytes ||
		w.k.Len() != nFull*kvWidth || w.v.Len() != nFull*kvWidth {
		return nil, fmt.Errorf("qwen35: invalid MTP target pair workspace")
	}
	if err := e.dTokenIDs.Slice(0, 2).CopyFromHostAsync(tokens[:], e.stream); err != nil {
		return nil, err
	}
	h := c.HiddenSize
	if err := e.k.embedGather.Grid(uint32(ceilDiv(h, 256)), 2, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.weights.EmbedTokens.Ptr(), e.dTokenIDs.Ptr(), e.dHidden.Ptr(), int32(h), int32(2),
	); err != nil {
		return nil, err
	}

	deltaState := make([]mtpPairDeltaState, 0, nLin)
	attentionState := make([]mtpPairAttentionState, 0, nFull)
	for i := range e.weights.Layers {
		lw := &e.weights.Layers[i]
		if lw.IsLinear {
			lin := len(deltaState)
			cw, sw := e.convSlotStride/nLin, e.ssmSlotBytes/nLin
			s, err := e.launchMTPPairDelta(p, lw, lin, slot,
				w.conv.Slice(lin*cw, (lin+1)*cw), w.ssm.Slice(lin*sw, (lin+1)*sw))
			if err != nil {
				return nil, err
			}
			deltaState = append(deltaState, s)
		} else {
			full := len(attentionState)
			s, err := e.launchMTPPairAttention(p, lw, full, slot, pos,
				w.k.Slice(full*kvWidth, (full+1)*kvWidth), w.v.Slice(full*kvWidth, (full+1)*kvWidth))
			if err != nil {
				return nil, err
			}
			attentionState = append(attentionState, s)
		}
	}

	if err := e.launchMTPPairNorm(e.weights.FinalNorm); err != nil {
		return nil, err
	}
	if err := p.project(e.stream, &e.weights.LMHead, e.dNormed, e.dLogits); err != nil {
		return nil, err
	}
	if err := e.k.argmax.Grid(2, 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dLogits.Ptr(), e.dOutTokens.Ptr(), int32(c.VocabSize),
	); err != nil {
		return nil, err
	}
	var next [2]int32
	if err := e.dOutTokens.Slice(0, 2).CopyToHostAsync(next[:], e.stream); err != nil {
		return nil, err
	}
	if err := e.stream.Synchronize(context.Background()); err != nil {
		return nil, err
	}
	if spec.VerifyGreedy(next[:], tokens[1:]).AcceptedCount == 1 {
		return next[:], nil
	}
	for _, s := range deltaState {
		if err := s.reject(e.stream); err != nil {
			return nil, err
		}
	}
	for _, s := range attentionState {
		if err := s.reject(e.stream); err != nil {
			return nil, err
		}
	}
	if err := e.stream.Synchronize(context.Background()); err != nil {
		return nil, err
	}
	return next[:1], nil
}

// finishMTPPairedLocked verifies a draft proposal after the draft has
// already consumed the known input. Only acceptance appends the second
// draft row. It also retains the next context's target hidden row.
func (e *Engine) finishMTPPairedLocked(token, slot, position, guess int32) ([]int32, error) {
	p := e.mtpPair
	out, err := e.verifyMTPPairTargetLocked(p.projections, p.work, slot, position, [2]int32{token, guess})
	if err != nil {
		return nil, err
	}
	h := e.cfg.HiddenSize
	previous := e.mtp.previous
	if err := previous.CopyDeviceToDeviceAsync(e.dNormed.Slice(0, h), e.stream); err != nil {
		return nil, err
	}
	if len(out) == 2 {
		// Draft execution reuses the target scratch. Preserve token one's
		// verified hidden row until its draft cache append is complete.
		hidden := e.dPrefillNormed.Slice(0, h)
		if err := hidden.CopyDeviceToDeviceAsync(e.dNormed.Slice(h, h*2), e.stream); err != nil {
			return nil, err
		}
		if _, err := e.runMTPLocked(guess, position, false); err != nil {
			return nil, err
		}
		if err := previous.CopyDeviceToDeviceAsync(hidden, e.stream); err != nil {
			return nil, err
		}
	}
	if err := e.stream.Synchronize(context.Background()); err != nil {
		return nil, err
	}
	e.mtp.next = position + int32(len(out))
	return out, nil
}

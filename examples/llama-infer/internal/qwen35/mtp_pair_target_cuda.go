//go:build !darwin && !tpu

package qwen35

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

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
	if e.opts.MaxBatch < 2 || e.opts.BatchInvariant || c.IsMoE() ||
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
	if next[0] == tokens[1] {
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

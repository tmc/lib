//go:build linux && !tpu

package qwen35

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

type packedDraftCUDA struct {
	decoder                          *Engine
	layer                            GPULayerWeights
	fusion                           GPUWeight
	embedNorm, hiddenNorm, finalNorm cuda.Slice[float32]
	concat, previous, history        cuda.Slice[float32]
}

// advance appends the verified input to the draft cache. In prediction mode
// it also writes one proposal per row, using the target's shared vocabulary.
func (d *packedDraftCUDA) advance(tokens, slots, pos []int32, predict bool) error {
	draft, l := d.decoder, &d.layer
	c, stream := draft.cfg, draft.stream
	batch := len(tokens)
	if batch == 0 || batch > draft.opts.MaxBatch || len(pos) != batch || len(slots) != batch {
		return fmt.Errorf("invalid packed draft batch")
	}
	h, inter, vocab := c.HiddenSize, c.IntermediateSize, c.VocabSize
	var seen [8]bool
	for row, slot := range slots {
		if slot < 0 || int(slot) >= draft.opts.MaxBatch || int(slot) >= len(seen) || seen[slot] {
			return fmt.Errorf("invalid physical draft slot in row %d", row)
		}
		seen[slot] = true
		if tokens[row] < 0 || int(tokens[row]) >= vocab || pos[row] < 0 || int(pos[row]) >= draft.opts.MaxSeqLen {
			return fmt.Errorf("invalid draft token or position in row %d", row)
		}
	}
	if err := draft.dSlotIDs.Slice(0, batch).CopyFromHostAsync(slots, stream); err != nil {
		return err
	}
	if predict {
		for row, slot := range slots {
			pos := int(slot) * h
			if err := d.previous.Slice(row*h, (row+1)*h).CopyDeviceToDeviceAsync(d.history.Slice(pos, pos+h), stream); err != nil {
				return err
			}
		}
	}
	fusion := &d.fusion
	embedNorm, hiddenNorm, finalNorm := d.embedNorm, d.hiddenNorm, d.finalNorm
	concat, previous := d.concat, d.previous
	rms := func(in, gains, out cuda.Slice[float32], count uint32) error {
		return draft.k.rmsnormGemma.Grid(count, 1, 1).Block(256, 1, 1).On(stream).Launch(
			in.Ptr(), gains.Ptr(), out.Ptr(), int32(h), c.RMSNormEps)
	}
	residual := func() error {
		return draft.k.residualAdd.Grid((uint32(batch*h)+255)/256, 1, 1).Block(256, 1, 1).On(stream).Launch(
			draft.dHidden.Ptr(), draft.dMixOut.Ptr(), int32(batch*h))
	}

	if err := draft.dTokenIDs.Slice(0, batch).CopyFromHostAsync(tokens, stream); err != nil {
		return err
	}
	if err := draft.dPosIDs.Slice(0, batch).CopyFromHostAsync(pos, stream); err != nil {
		return err
	}
	if err := draft.k.embedGather.Grid((uint32(h)+255)/256, uint32(batch), 1).Block(256, 1, 1).On(stream).Launch(
		draft.weights.EmbedTokens.Ptr(), draft.dTokenIDs.Ptr(), draft.dHidden.Ptr(), int32(h), int32(batch)); err != nil {
		return err
	}
	for row := range batch {
		if err := rms(draft.dHidden.Slice(row*h, (row+1)*h), embedNorm, concat.Slice(2*row*h, (2*row+1)*h), 1); err != nil {
			return err
		}
		if err := rms(previous.Slice(row*h, (row+1)*h), hiddenNorm, concat.Slice((2*row+1)*h, (2*row+2)*h), 1); err != nil {
			return err
		}
	}
	if err := draft.launchLinear(fusion, concat, draft.dHidden, batch, false); err != nil {
		return err
	}
	if err := rms(draft.dHidden, l.InputNorm, draft.dNormed, uint32(batch)); err != nil {
		return err
	}
	if err := draft.launchLinear(&l.QProj, draft.dNormed, draft.dQKV, batch, false); err != nil {
		return err
	}
	if err := draft.launchLinear(&l.KProj, draft.dNormed, draft.dK, batch, true); err != nil {
		return err
	}
	if err := draft.launchLinear(&l.VProj, draft.dNormed, draft.dV, batch, true); err != nil {
		return err
	}
	if err := draft.k.attnQKNormRoPEKV.Grid(uint32(c.NumAttentionHeads+c.NumKeyValueHeads), uint32(batch), 1).Block(256, 1, 1).On(stream).Launch(
		draft.dQKV.Ptr(), draft.dK.Ptr(), draft.dV.Ptr(), l.QNorm.Ptr(), l.KNorm.Ptr(), draft.dQ.Ptr(), draft.dGate.Ptr(),
		draft.dKCache.Ptr(), draft.dVCache.Ptr(), draft.dSlotIDs.Ptr(), draft.dPosIDs.Ptr(),
		int32(c.NumAttentionHeads), int32(c.NumKeyValueHeads), int32(1), int32(0), int32(draft.opts.MaxSeqLen),
		int32(c.RotaryDim()), float32(c.RopeTheta), c.RMSNormEps); err != nil {
		return err
	}
	if !predict {
		return nil
	}
	if err := draft.k.attnDecodeGated.Grid(uint32(c.NumAttentionHeads), uint32(batch), 1).Block(256, 1, 1).On(stream).Launch(
		draft.dQ.Ptr(), draft.dGate.Ptr(), draft.dKCache.Ptr(), draft.dVCache.Ptr(), draft.dAttnOut.Ptr(), draft.dSlotIDs.Ptr(), draft.dPosIDs.Ptr(),
		int32(c.NumAttentionHeads), int32(c.NumKeyValueHeads), int32(1), int32(0), int32(draft.opts.MaxSeqLen)); err != nil {
		return err
	}
	if err := draft.launchLinear(&l.OProj, draft.dAttnOut, draft.dMixOut, batch, false); err != nil {
		return err
	}
	if err := residual(); err != nil {
		return err
	}
	if err := rms(draft.dHidden, l.PostNorm, draft.dNormed, uint32(batch)); err != nil {
		return err
	}
	if err := draft.launchLinear(&l.GateProj, draft.dNormed, draft.dMLPGate, batch, false); err != nil {
		return err
	}
	if err := draft.launchLinear(&l.UpProj, draft.dNormed, draft.dMLPUp, batch, true); err != nil {
		return err
	}
	if err := draft.launchSwiGLU(draft.dMLPGate, draft.dMLPUp, batch*inter); err != nil {
		return err
	}
	if err := draft.launchLinear(&l.DownProj, draft.dMLPGate, draft.dMixOut, batch, false); err != nil {
		return err
	}
	if err := residual(); err != nil {
		return err
	}
	if err := rms(draft.dHidden, finalNorm, draft.dNormed, uint32(batch)); err != nil {
		return err
	}
	if err := draft.launchDecodeLMHead(batch); err != nil {
		return err
	}
	if err := draft.k.argmax.Grid(uint32(batch), 1, 1).Block(256, 1, 1).On(stream).Launch(
		draft.dLogits.Ptr(), draft.dOutTokens.Ptr(), int32(vocab)); err != nil {
		return err
	}
	return nil
}

// remember publishes selected target hidden rows under their physical slot
// identity. Predict gathers them in its current lane order.
func (d *packedDraftCUDA) remember(slots []int32) error {
	h := d.decoder.cfg.HiddenSize
	for row, slot := range slots {
		pos := int(slot) * h
		if err := d.history.Slice(pos, pos+h).CopyDeviceToDeviceAsync(d.previous.Slice(row*h, (row+1)*h), d.decoder.stream); err != nil {
			return err
		}
	}
	return nil
}

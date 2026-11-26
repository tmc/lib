//go:build linux && !tpu

package qwen35

import (
	"context"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// launchPackedPair runs two layer-major waves. The callbacks either copy the
// first state to a distinct bank or snapshot it before shared-bank reuse.
func launchPackedPair(p0, p1 *Engine, fp8, head *cuda.Kernel, first, proposed, pos0, pos1 []int32,
	firstDelta, firstKV func(int) error,
) error {
	const batch = 7
	c, w, seq, stream := p0.cfg, p0.weights, p0.opts.MaxSeqLen, p0.stream
	h, inter, vocab := c.HiddenSize, c.IntermediateSize, c.VocabSize
	conv := c.LinearConvDim()
	nLin, nFull := c.NumLinearAttnLayers(), c.NumFullAttnLayers()
	input := func(e *Engine, ts, ps []int32) error {
		if err := e.dTokenIDs.Slice(0, batch).CopyFromHostAsync(ts, stream); err != nil {
			return err
		}
		return e.dPosIDs.Slice(0, batch).CopyFromHostAsync(ps, stream)
	}

	if err := input(p0, first, pos0); err != nil {
		return err
	}
	if err := input(p1, proposed, pos1); err != nil {
		return err
	}
	both := []*Engine{p0, p1}
	norm := func(e *Engine, w cuda.Slice[float32]) error {
		if err := e.k.rmsnormGemma.Grid(batch, 1, 1).Block(256, 1, 1).On(stream).Launch(
			e.dHidden.Ptr(), w.Ptr(), e.dNormed.Ptr(), int32(h), c.RMSNormEps); err != nil {
			return err
		}
		return nil
	}
	residual := func(e *Engine) error {
		if err := e.k.residualAdd.Grid((uint32(batch*h)+255)/256, 1, 1).Block(256, 1, 1).On(stream).Launch(
			e.dHidden.Ptr(), e.dMixOut.Ptr(), int32(batch*h)); err != nil {
			return err
		}
		return nil
	}
	dual := func(w *GPUWeight, src0, src1, dst0, dst1 cuda.Slice[float32], convert bool) error {
		if convert {
			if err := p0.convertXF32ToF16Pad8(src0, w.Cols, batch); err != nil {
				return err
			}
			if err := p1.convertXF32ToF16Pad8(src1, w.Cols, batch); err != nil {
				return err
			}
		}
		if err := fp8.Grid(uint32((w.Rows+31)/32), 1, 1).Block(64, 1, 1).On(stream).Launch(
			w.Data.Ptr(), w.BlockScales.Ptr(), p0.dXF16.Ptr(), p1.dXF16.Ptr(), dst0.Ptr(), dst1.Ptr(),
			int32(w.Rows), int32(w.Cols), int32(w.ScaleCols)); err != nil {
			return err
		}
		return nil
	}
	for _, e := range both {
		if err := e.k.embedGather.Grid((uint32(h)+255)/256, batch, 1).Block(256, 1, 1).On(stream).Launch(
			w.EmbedTokens.Ptr(), e.dTokenIDs.Ptr(), e.dHidden.Ptr(), int32(h), int32(batch)); err != nil {
			return err
		}
	}
	lin, full := 0, 0
	for i := range w.Layers {
		l := &w.Layers[i]
		for _, e := range both {
			if err := norm(e, l.InputNorm); err != nil {
				return err
			}
		}
		if l.IsLinear {
			if err := dual(&l.InProjQKV, p0.dNormed, p1.dNormed, p0.dQKV, p1.dQKV, true); err != nil {
				return err
			}
			if err := dual(&l.InProjZ, p0.dNormed, p1.dNormed, p0.dZ, p1.dZ, false); err != nil {
				return err
			}
			for _, e := range both {
				if err := e.launchDeltaProjections(l, batch); err != nil {
					return err
				}
				if err := e.k.gdnConv1DSiLU.Grid((uint32(conv)+255)/256, batch, 1).Block(256, 1, 1).On(stream).Launch(
					e.dQKV.Ptr(), e.dConvState.Ptr(), l.Conv1DW.Ptr(), e.dSlotIDs.Ptr(),
					int32(nLin), int32(lin), int32(conv), int32(batch)); err != nil {
					return err
				}
				if err := e.k.gdnRecurrenceNorm.Grid(uint32(c.LinearNumValueHeads), batch, 1).Block(128, 1, 1).On(stream).Launch(
					e.dQKV.Ptr(), e.dZ.Ptr(), e.dA.Ptr(), e.dB.Ptr(), l.ALog.Ptr(), l.DtBias.Ptr(), l.LinearNorm.Ptr(),
					e.dSSMState.Ptr(), e.dGDNOut.Ptr(), e.dSlotIDs.Ptr(), int32(nLin), int32(lin),
					int32(c.LinearNumKeyHeads), int32(c.LinearNumValueHeads), c.RMSNormEps); err != nil {
					return err
				}
				if e == p0 {
					if err := firstDelta(lin); err != nil {
						return err
					}
				}
			}
			if err := dual(&l.OutProj, p0.dGDNOut, p1.dGDNOut, p0.dMixOut, p1.dMixOut, true); err != nil {
				return err
			}
			lin++
		} else {
			if err := dual(&l.QProj, p0.dNormed, p1.dNormed, p0.dQKV, p1.dQKV, true); err != nil {
				return err
			}
			if err := dual(&l.KProj, p0.dNormed, p1.dNormed, p0.dK, p1.dK, false); err != nil {
				return err
			}
			if err := dual(&l.VProj, p0.dNormed, p1.dNormed, p0.dV, p1.dV, false); err != nil {
				return err
			}
			for _, e := range both {
				if err := e.k.attnQKNormRoPEKV.Grid(uint32(c.NumAttentionHeads+c.NumKeyValueHeads), batch, 1).Block(256, 1, 1).On(stream).Launch(
					e.dQKV.Ptr(), e.dK.Ptr(), e.dV.Ptr(), l.QNorm.Ptr(), l.KNorm.Ptr(), e.dQ.Ptr(), e.dGate.Ptr(),
					e.dKCache.Ptr(), e.dVCache.Ptr(), e.dSlotIDs.Ptr(), e.dPosIDs.Ptr(),
					int32(c.NumAttentionHeads), int32(c.NumKeyValueHeads), int32(nFull), int32(full), int32(seq),
					int32(c.RotaryDim()), float32(c.RopeTheta), c.RMSNormEps); err != nil {
					return err
				}
				if err := e.k.attnDecodeGated.Grid(uint32(c.NumAttentionHeads), batch, 1).Block(256, 1, 1).On(stream).Launch(
					e.dQ.Ptr(), e.dGate.Ptr(), e.dKCache.Ptr(), e.dVCache.Ptr(), e.dAttnOut.Ptr(), e.dSlotIDs.Ptr(), e.dPosIDs.Ptr(),
					int32(c.NumAttentionHeads), int32(c.NumKeyValueHeads), int32(nFull), int32(full), int32(seq)); err != nil {
					return err
				}
				if e == p0 {
					if err := firstKV(full); err != nil {
						return err
					}
				}
			}
			if err := dual(&l.OProj, p0.dAttnOut, p1.dAttnOut, p0.dMixOut, p1.dMixOut, true); err != nil {
				return err
			}
			full++
		}
		for _, e := range both {
			if err := residual(e); err != nil {
				return err
			}
			if err := norm(e, l.PostNorm); err != nil {
				return err
			}
		}
		if err := dual(&l.GateProj, p0.dNormed, p1.dNormed, p0.dMLPGate, p1.dMLPGate, true); err != nil {
			return err
		}
		if err := dual(&l.UpProj, p0.dNormed, p1.dNormed, p0.dMLPUp, p1.dMLPUp, false); err != nil {
			return err
		}
		for _, e := range both {
			if err := e.launchSwiGLU(e.dMLPGate, e.dMLPUp, batch*inter); err != nil {
				return err
			}
		}
		if err := dual(&l.DownProj, p0.dMLPGate, p1.dMLPGate, p0.dMixOut, p1.dMixOut, true); err != nil {
			return err
		}
		for _, e := range both {
			if err := residual(e); err != nil {
				return err
			}
		}
	}
	for _, e := range both {
		if err := norm(e, w.FinalNorm); err != nil {
			return err
		}
		n := batch * h
		if err := e.k.f32ToBF16.Grid(uint32((n+255)/256), 1, 1).Block(256, 1, 1).On(stream).Launch(
			e.dNormed.Ptr(), e.dXF16.Ptr(), int32(n)); err != nil {
			return err
		}
	}
	if err := head.Grid(uint32((vocab+31)/32), 1, 1).Block(64, 1, 1).On(stream).Launch(
		w.LMHead.Data.Ptr(), p0.dXF16.Ptr(), p1.dXF16.Ptr(), p0.dLogits.Ptr(), p1.dLogits.Ptr(), int32(vocab), int32(h)); err != nil {
		return err
	}
	for _, e := range both {
		if err := e.k.argmax.Grid(batch, 1, 1).Block(256, 1, 1).On(stream).Launch(e.dLogits.Ptr(), e.dOutTokens.Ptr(), int32(vocab)); err != nil {
			return err
		}
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		return err
	}
	return nil
}

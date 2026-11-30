//go:build linux

package main

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// The shared gate and up projections consume adjacent rows together.
const exactSharedPack = cudaWidth / 32 * 36

func (r *cudaRuntime) admitExactGroupedShared(n int) error {
	d, s := &r.batch.dense, &r.state.cudaTokenState
	if d.ffnPre.Len() < (n-1)*2*cudaWidth || d.q81FFN.Len() < n*exactSharedPack ||
		d.sharedGate.Len() < n*cudaSharedFFNWidth || d.sharedUp.Len() < n*cudaSharedFFNWidth ||
		s.ffnPre.Len() != 2*cudaWidth || s.ffnNorm.Len() != cudaWidth || s.q81Input.Len() != exactSharedPack ||
		s.sharedGate.Len() != cudaSharedFFNWidth || s.sharedUp.Len() != cudaSharedFFNWidth {
		return fmt.Errorf("cuda exact grouped shared: invalid scalar or grouped scratch")
	}
	planeBytes := denseQ8AlignedBytes(cudaSharedFFNWidth, cudaWidth)
	for i, l := range r.model.layers {
		a := &r.denseArtifacts[i]
		if !exactGroupedQ8Shape(l.sharedGate, cudaWidth, cudaSharedFFNWidth) || !exactGroupedQ8Shape(l.sharedUp, cudaWidth, cudaSharedFFNWidth) ||
			a.gate.Len() != planeBytes || a.up.Len() != planeBytes {
			return fmt.Errorf("cuda exact grouped shared: unsupported layer %d gate/up", i)
		}
	}
	return nil
}

func (r *cudaRuntime) prepareExactGroupedShared(h *cudaHC, row *cudaTokenState, state *cudaSessionLayer, index, token, position, i, n int, compressorProjected bool) error {
	heads, err := r.evalLayerAttention(row, state, index, position, compressorProjected, indexerRouteDecode)
	if err != nil {
		return err
	}
	return r.prepareExactGroupedSharedFFN(h, row, index, token, position, i, n, heads, false)
}

func (r *cudaRuntime) prepareExactGroupedSharedFFN(h *cudaHC, row *cudaTokenState, index, token, position, i, n int, heads cuda.Slice[float32], outAReady bool) error {
	d := &r.batch.dense
	packed := d.q81FFN.Slice(i*exactSharedPack, (i+1)*exactSharedPack)
	if i != n-1 {
		row.ffnPre = d.ffnPre.Slice(i*2*cudaWidth, (i+1)*2*cudaWidth)
		row.ffnNorm = row.ffnPre.Slice(cudaWidth, 2*cudaWidth)
		row.q81Input = packed
	}
	if err := r.evalLayerFFNPreWithAttnA(h, row, index, token, position, heads, false, outAReady, row.q81Input); err != nil {
		return err
	}
	if i == n-1 {
		// The last row also owns the persistent address used by scalar replay.
		return packed.CopyDeviceToDeviceAsync(row.q81Input, r.stream())
	}
	return nil
}

func (r *cudaRuntime) finishExactGroupedShared(rows []cudaTokenState, hc []cudaHC, tokens []int, index, pos int) error {
	d, a := &r.batch.dense, &r.denseArtifacts[index]
	n := len(rows)
	packed := d.q81FFN.Slice(0, n*exactSharedPack)
	gates := d.sharedGate.Slice(0, n*cudaSharedFFNWidth)
	ups := d.sharedUp.Slice(0, n*cudaSharedFFNWidth)
	if err := r.encodeExactGroupedQ81(a.gate, packed, gates, cudaWidth, cudaSharedFFNWidth, n); err != nil {
		return err
	}
	if err := r.encodeExactGroupedQ81(a.up, packed, ups, cudaWidth, cudaSharedFFNWidth, n); err != nil {
		return err
	}
	for i := range rows {
		row := &rows[i]
		lo, hi := i*cudaSharedFFNWidth, (i+1)*cudaSharedFFNWidth
		gate, up := gates.Slice(lo, hi), ups.Slice(lo, hi)
		if i == n-1 {
			if err := row.sharedGate.CopyDeviceToDeviceAsync(gate, r.stream()); err != nil {
				return err
			}
			if err := row.sharedUp.CopyDeviceToDeviceAsync(up, r.stream()); err != nil {
				return err
			}
		} else {
			row.sharedGate, row.sharedUp = gate, up
		}
		if err := r.evalLayerFFNRouter(row, index, tokens[i]); err != nil {
			return err
		}
		if err := r.evalLayerFFNPost(&hc[i], row, index, pos+i, false); err != nil {
			return err
		}
	}
	return nil
}

// Grouped OutA retains token-ordered causal attention and OutB/HC.
// The final row keeps its scalar scratch addresses.
const (
	exactAttnOutALow  = 8192
	exactAttnOutAPack = cudaAttentionHeads / 32 * 36
	exactAttnOutADiag = 8
)

func (r *cudaRuntime) admitExactGroupedAttnOutA(n int, batchShared bool) error {
	d, s := &r.batch.dense, &r.state.cudaTokenState
	if !batchShared || r.disableBlockDiagAttnOut ||
		d.attention.Len() < n*cudaAttentionStride || d.q80Heads.Len() < n*exactAttnOutAPack ||
		d.attnLow.Len() < n*exactAttnOutALow || s.attnLow.Len() != exactAttnOutALow ||
		s.q80Input.Len() < exactAttnOutAPack {
		return fmt.Errorf("cuda exact grouped OutA: requires shared batching and compatible attention scratch")
	}
	for i, layer := range r.model.layers {
		if !exactGroupedQ8Shape(layer.attnOutA, cudaAttentionHeads/exactAttnOutADiag, exactAttnOutALow) ||
			!exactGroupedQ8Shape(layer.attnOutB, exactAttnOutALow, cudaWidth) ||
			r.denseArtifacts[i].attnOutB.Len() != denseQ8AlignedBytes(cudaWidth, exactAttnOutALow) {
			return fmt.Errorf("cuda exact grouped OutA: unsupported projections at layer %d", i)
		}
	}
	return nil
}

func (r *cudaRuntime) collectExactGroupedAttnHeads(row *cudaTokenState, state *cudaSessionLayer, index, pos, i, n int, compressorProjected bool) error {
	d := &r.batch.dense
	slot := d.attention.Slice(i*cudaAttentionStride, (i+1)*cudaAttentionStride)
	if i != n-1 {
		row.rawOutput, row.mixedOutput = slot, slot
	}
	heads, err := r.evalLayerAttention(row, state, index, pos, compressorProjected, indexerRouteDecode)
	if err != nil {
		return err
	}
	if i == n-1 {
		return slot.Slice(cudaAttentionScratch, cudaAttentionStride).CopyDeviceToDeviceAsync(heads, r.stream())
	}
	return nil
}

func (r *cudaRuntime) projectExactGroupedAttnOutA(rows []cudaTokenState, index int) error {
	d, n := &r.batch.dense, len(rows)
	heads := d.attention.Slice(cudaAttentionScratch, n*cudaAttentionStride)
	packed := d.q80Heads.Slice(0, n*exactAttnOutAPack)
	low := d.attnLow.Slice(0, n*exactAttnOutALow)
	if err := r.encodeQuantQ80Strided(heads, packed, cudaAttentionHeads, cudaAttentionStride, n); err != nil {
		return err
	}
	if err := r.encodeQ80MatvecQuantizedBlockDiagBatch(r.model.layers[index].attnOutA, packed, low, exactAttnOutADiag, n); err != nil {
		return err
	}
	for i := 0; i < n-1; i++ {
		rows[i].attnLow = low.Slice(i*exactAttnOutALow, (i+1)*exactAttnOutALow)
	}
	last := n - 1
	if err := rows[last].attnLow.CopyDeviceToDeviceAsync(low.Slice(last*exactAttnOutALow, n*exactAttnOutALow), r.stream()); err != nil {
		return err
	}
	// Scalar OutB overwrites only the low prefix of its quantized scratch.
	return r.state.q80Input.Slice(0, exactAttnOutAPack).CopyDeviceToDeviceAsync(
		packed.Slice(last*exactAttnOutAPack, n*exactAttnOutAPack), r.stream())
}

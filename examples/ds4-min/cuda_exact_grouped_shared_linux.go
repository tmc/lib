//go:build linux

package main

import "fmt"

// The grouped shared path keeps the exact route's original per-row attention. Only
// the gate/up matrix products consume adjacent rows together.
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
	d := &r.batch.dense
	packed := d.q81FFN.Slice(i*exactSharedPack, (i+1)*exactSharedPack)
	if i != n-1 {
		row.ffnPre = d.ffnPre.Slice(i*2*cudaWidth, (i+1)*2*cudaWidth)
		row.ffnNorm = row.ffnPre.Slice(cudaWidth, 2*cudaWidth)
		row.q81Input = packed
	}
	if err := r.evalLayerFFNPre(h, row, index, token, position, heads, false, row.q81Input); err != nil {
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

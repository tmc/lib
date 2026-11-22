//go:build linux

package main

import (
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/cuda"
)

const exactGroupedMaxRows = 5

func (r *cudaRuntime) checkExactGroupedRoute() error {
	if r == nil || r.cudaFoundation == nil || r.major != 12 || r.minor != 1 ||
		r.resident.Len() == 0 || r.streamingExperts != nil ||
		r.phaseMark != nil || r.steering != nil || r.collectors != nil ||
		os.Getenv("DS4_HEAD_OBSERVER_PREFIX") != "" || !r.denseArtifactMatvecEnabled() {
		return fmt.Errorf("cuda exact grouped: requires resident GB10, aligned artifacts and no observers or steering")
	}
	return nil
}

// admitExactGrouped validates the complete ordered route before embedding.
// Failure aborts the transaction. It never selects ordinary grouped arithmetic.
func (r *cudaRuntime) admitExactGrouped(n, position int, batchShared bool) error {
	if err := r.checkExactGroupedRoute(); err != nil {
		return err
	}
	f := r.dspark
	if n < 2 || n > exactGroupedMaxRows || position != r.pos ||
		f == nil || !f.bound() || f.grouped == nil || f.grouped.start != position || len(f.grouped.tokens) != n ||
		r.model == nil || r.batch == nil || r.activeHCBatch() == nil {
		return fmt.Errorf("cuda exact grouped: missing captured frontier or compatible batch resources")
	}
	d := &r.batch.dense
	s := &r.state.cudaTokenState
	const attnPack = cudaWidth / 32 * 36
	const queryPack = cudaQLoraWidth / 32 * 36
	if r.batch.hcBatch.capacity < n || r.batch.hcBatch.split.Len() < n*24 ||
		d.hc[0].Len() < n*cudaHCWidth || d.hc[1].Len() < n*cudaHCWidth ||
		d.attnPre.Len() < n*2*cudaWidth || d.q81Attn.Len() < n*attnPack ||
		d.qLora.Len() < n*cudaQLoraWidth || d.qHeads.Len() < n*cudaAttentionHeads ||
		d.kvRaw.Len() < n*cudaKVWidth || d.kvCur.Len() < n*cudaKVWidth || d.q81QLora.Len() < n*queryPack ||
		s.qLora.Len() != cudaQLoraWidth || s.qHeads.Len() != cudaAttentionHeads ||
		s.kvRaw.Len() != cudaKVWidth || s.kvCur.Len() != cudaKVWidth || s.q80Input.Len() < queryPack ||
		s.outputMixed.Len() != 2*cudaWidth || s.logits.Len() != Flash.Vocab {
		return fmt.Errorf("cuda exact grouped: invalid HC, projection or output scratch")
	}
	if len(r.batch.rows) < n-1 {
		return fmt.Errorf("cuda exact grouped: missing target rows")
	}
	for _, row := range r.batch.rows[:n-1] {
		if row.outputMixed.Len() != 2*cudaWidth || row.logits.Len() != Flash.Vocab {
			return fmt.Errorf("cuda exact grouped: invalid row output scratch")
		}
	}
	for i, layer := range r.model.layers {
		if !exactGroupedQ8Shape(layer.attnQB, cudaQLoraWidth, cudaAttentionHeads) ||
			r.denseArtifacts[i].attnQB.Len() != denseQ8AlignedBytes(cudaAttentionHeads, cudaQLoraWidth) {
			return fmt.Errorf("cuda exact grouped: layer %d has no supported aligned Q-B projection", i)
		}
	}
	if !exactGroupedQ8Shape(r.model.output.weight, cudaWidth, Flash.Vocab) ||
		r.denseOutput.Len() != denseQ8AlignedBytes(Flash.Vocab, cudaWidth) {
		return fmt.Errorf("cuda exact grouped: no supported aligned output projection")
	}
	if batchShared {
		if err := r.admitExactGroupedShared(n); err != nil {
			return err
		}
	}
	if r.batch.headLogits.Len() == 0 {
		r.batch.headLogits = cuda.AllocIn[float32](r.batch.arena, "grouped-q81-head-logits", exactGroupedMaxRows*Flash.Vocab)
		if err := r.batch.arena.Err(); err != nil {
			return fmt.Errorf("cuda exact grouped: output projection allocation: %w", err)
		}
	}
	return nil
}

func exactGroupedQ8Shape(t cudaModelTensor, cols, rows int) bool {
	return t.typeID == 8 && len(t.dimensions) == 2 && t.dimensions[0] == uint64(cols) &&
		t.dimensions[1] == uint64(rows) && t.bytes == uint64(rows*(cols/32)*34)
}

// evalExactGroupedLayer keeps wide HC projection out of the verified route.
// Q-A, KV and paired RMS use the scalar kernels. The causal tail sees the
// original scalar scratch in token order and retains the final row there.
func (r *cudaRuntime) evalExactGroupedLayer(base []*cudaTokenState, index int, tokens []int, pos int, batchShared bool) error {
	defer beginTracedLayer(index).end()
	b, d := r.activeHCBatch(), &r.batch.dense
	l, state := &r.model.layers[index], &r.state.layers[index]
	n := len(tokens)
	pre := d.attnPre.Slice(0, n*2*cudaWidth)
	saved := r.disableLibraryGEMM
	r.disableLibraryGEMM = true
	err := b.pre(d.hc[0].Slice(0, n*cudaHCWidth), l.hcAttnFn, l.hcAttnScale, l.hcAttnBase, l.attnNorm, pre, n)
	r.disableLibraryGEMM = saved
	if err != nil {
		return err
	}
	b.ready = 0 // The split is consumed by the row-owned copies below.
	const attnPack = cudaWidth / 32 * 36
	q := d.q81Attn.Slice(0, n*attnPack)
	if err := r.encodeQuantQ81Batch(pre.Slice(cudaWidth, pre.Len()), q, cudaWidth, 2*cudaWidth, n); err != nil {
		return err
	}
	if err := r.encodeExactGroupedQueryB(index, n, q); err != nil {
		return err
	}
	var sharedRows [exactGroupedMaxRows]cudaTokenState
	var sharedHC [exactGroupedMaxRows]cudaHC
	for i, token := range tokens {
		row := r.state.cudaTokenState
		row.hc = base[i].hc
		row.attnPre = pre.Slice(i*2*cudaWidth, (i+1)*2*cudaWidth)
		row.attnNorm = row.attnPre.Slice(cudaWidth, 2*cudaWidth)
		local := *r.hcMath
		local.split = b.split.Slice(i*24, (i+1)*24)
		local.ready, local.residual = true, row.hc[0].Ptr()
		if err := r.restoreExactGroupedQueryBRow(&row, i); err != nil {
			return err
		}
		if err := r.encodeRMS(row.qHeads, cudaModelTensor{}, row.qHeads, 64, false); err != nil {
			return err
		}
		if batchShared {
			if err := r.prepareExactGroupedShared(&local, &row, state, index, token, pos+i, i, n); err != nil {
				return err
			}
			sharedRows[i], sharedHC[i] = row, local
			continue
		}
		if err := r.evalLayerProjected(&local, &row, state, index, token, pos+i, indexerRouteDecode); err != nil {
			return err
		}
	}
	if batchShared {
		return r.finishExactGroupedShared(sharedRows[:n], sharedHC[:n], tokens, index, pos)
	}
	return nil
}

func (r *cudaRuntime) encodeExactGroupedQueryB(index, n int, qAttn cuda.Slice[byte]) error {
	const attnPack = cudaWidth / 32 * 36
	const queryPack = cudaQLoraWidth / 32 * 36
	d := &r.batch.dense
	for i := range n {
		row := cudaTokenState{
			qLora: d.qLora.Slice(i*cudaQLoraWidth, (i+1)*cudaQLoraWidth),
			kvRaw: d.kvRaw.Slice(i*cudaKVWidth, (i+1)*cudaKVWidth),
			kvCur: d.kvCur.Slice(i*cudaKVWidth, (i+1)*cudaKVWidth),
		}
		if err := r.evalLayerQKVInputs(&row, index, qAttn.Slice(i*attnPack, (i+1)*attnPack)); err != nil {
			return fmt.Errorf("cuda exact grouped Q-B input row %d: %w", i, err)
		}
		if err := r.encodeQuantQ81(row.qLora, d.q81QLora.Slice(i*queryPack, (i+1)*queryPack), cudaQLoraWidth); err != nil {
			return err
		}
	}
	return r.encodeExactGroupedQ81(r.denseArtifacts[index].attnQB, d.q81QLora.Slice(0, n*queryPack),
		d.qHeads.Slice(0, n*cudaAttentionHeads), cudaQLoraWidth, cudaAttentionHeads, n)
}

func (r *cudaRuntime) restoreExactGroupedQueryBRow(s *cudaTokenState, i int) error {
	const queryPack = cudaQLoraWidth / 32 * 36
	d, stream := &r.batch.dense, r.stream()
	for _, v := range [...]struct{ dst, src cuda.Slice[float32] }{
		{s.qLora, d.qLora.Slice(i*cudaQLoraWidth, (i+1)*cudaQLoraWidth)},
		{s.kvRaw, d.kvRaw.Slice(i*cudaKVWidth, (i+1)*cudaKVWidth)},
		{s.kvCur, d.kvCur.Slice(i*cudaKVWidth, (i+1)*cudaKVWidth)},
		{s.qHeads, d.qHeads.Slice(i*cudaAttentionHeads, (i+1)*cudaAttentionHeads)},
	} {
		if err := v.dst.CopyDeviceToDeviceAsync(v.src, stream); err != nil {
			return err
		}
	}
	return s.q80Input.Slice(0, queryPack).CopyDeviceToDeviceAsync(d.q81QLora.Slice(i*queryPack, (i+1)*queryPack), stream)
}

func (r *cudaRuntime) encodeExactGroupedOutputHead(rows []*cudaTokenState) error {
	const pack = cudaWidth / 32 * 36
	input := r.batch.dense.q81Attn.Slice(0, len(rows)*pack)
	out := r.model.output
	for i, row := range rows {
		if err := r.hcMath.pre(row.hc[0], out.hcFn, out.hcScale, out.hcBase, out.norm, row.outputMixed, true); err != nil {
			return err
		}
		if err := r.encodeQuantQ81(row.outputMixed.Slice(cudaWidth, 2*cudaWidth),
			input.Slice(i*pack, (i+1)*pack), cudaWidth); err != nil {
			return err
		}
	}
	output := r.batch.headLogits.Slice(0, len(rows)*Flash.Vocab)
	if err := r.encodeExactGroupedQ81(r.denseOutput, input, output, cudaWidth, Flash.Vocab, len(rows)); err != nil {
		return err
	}
	for i, row := range rows {
		if err := row.logits.CopyDeviceToDeviceAsync(output.Slice(i*Flash.Vocab, (i+1)*Flash.Vocab), r.stream()); err != nil {
			return err
		}
	}
	return nil
}

func (r *cudaRuntime) encodeExactGroupedQ81(aligned, input cuda.Slice[byte], output cuda.Slice[float32], cols, rows, n int) error {
	dqBytes := (rows*(cols/32)*2 + 63) &^ 63
	return r.withContext(func() error {
		if err := r.loadMathKernels(); err != nil {
			return err
		}
		if err := cuda.RawKernel(r.q81MatvecGroupFn).
			Grid(uint32((rows+7)/8), 1, 1).Block(256, 1, 1).On(r.stream()).Launch(
			aligned.Slice(0, dqBytes), aligned.Slice(dqBytes, aligned.Len()), input, output,
			uint32(cols/32), uint32(rows), uint32(n)); err != nil {
			return fmt.Errorf("cuda exact grouped projection: %w", err)
		}
		return nil
	})
}

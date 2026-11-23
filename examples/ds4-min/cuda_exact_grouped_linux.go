//go:build linux

package main

import (
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/cuda"
)

const exactGroupedMaxRows = 5

type exactGroupedOptions struct {
	queryViews, projectQAKV, projectCompressor, projectAttnOutA bool
}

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
func (r *cudaRuntime) admitExactGrouped(n, position int, batchShared, batchQAKV bool) error {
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
		if batchQAKV && (!exactGroupedQ8Shape(layer.attnQA, cudaWidth, cudaQLoraWidth) ||
			!exactGroupedQ8Shape(layer.attnKV, cudaWidth, cudaKVWidth) ||
			r.denseArtifacts[i].attnQA.Len() != denseQ8AlignedBytes(cudaQLoraWidth, cudaWidth) ||
			r.denseArtifacts[i].attnKV.Len() != denseQ8AlignedBytes(cudaKVWidth, cudaWidth)) {
			return fmt.Errorf("cuda exact grouped: layer %d has no supported aligned Q-A or KV projection", i)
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
// Q-A, KV and paired RMS use the scalar kernels. The causal tail processes
// rows in token order and retains the final row in scalar scratch.
func (r *cudaRuntime) evalExactGroupedLayer(base []*cudaTokenState, index int, tokens []int, pos int, batchShared bool, opts exactGroupedOptions) error {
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
	if err := r.encodeExactGroupedQKV(index, n, q, opts.projectQAKV); err != nil {
		return err
	}
	// Each head has its own RMS reduction. Normalize the packed query
	// rows before binding the per-token views used by causal attention.
	qHeads := d.qHeads.Slice(0, n*cudaAttentionHeads)
	if err := r.encodeRMS(qHeads, cudaModelTensor{}, qHeads, n*64, false); err != nil {
		return err
	}
	compressorProjected := opts.projectCompressor && index >= 2
	if compressorProjected {
		if err := r.encodeExactGroupedCompressor(index, n, b.norm); err != nil {
			return err
		}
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
		if err := r.bindExactGroupedQueryBRow(&row, i, !opts.queryViews || i == n-1); err != nil {
			return err
		}
		if compressorProjected {
			if err := r.bindExactGroupedCompressorRow(&row, state, i, n); err != nil {
				return err
			}
		}
		if opts.projectAttnOutA {
			if err := r.collectExactGroupedAttnHeads(&row, state, index, pos+i, i, n, compressorProjected); err != nil {
				return err
			}
			sharedRows[i], sharedHC[i] = row, local
			continue
		}
		if batchShared {
			if err := r.prepareExactGroupedShared(&local, &row, state, index, token, pos+i, i, n, compressorProjected); err != nil {
				return err
			}
			sharedRows[i], sharedHC[i] = row, local
			continue
		}
		if err := r.evalLayerProjected(&local, &row, state, index, token, pos+i, compressorProjected, indexerRouteDecode); err != nil {
			return err
		}
	}
	if opts.projectAttnOutA {
		if err := r.projectExactGroupedAttnOutA(sharedRows[:n], index); err != nil {
			return err
		}
		for i, token := range tokens {
			if err := r.prepareExactGroupedSharedFFN(&sharedHC[i], &sharedRows[i], index, token, pos+i, i, n, cuda.Slice[float32]{}, true); err != nil {
				return err
			}
		}
	}
	if batchShared {
		return r.finishExactGroupedShared(sharedRows[:n], sharedHC[:n], tokens, index, pos)
	}
	return nil
}

// Only the projection reads packed attention norms from the whole group.
// The compressor and indexer still append and select in scalar token order.
func (r *cudaRuntime) encodeExactGroupedCompressor(index, n int, norms cuda.Slice[float32]) error {
	l, state, d := &r.model.layers[index], &r.state.layers[index], &r.batch.dense
	width := state.attn.width
	if norms.Len() < n*cudaWidth || width <= 0 ||
		d.compressorKV.Len() < n*width || d.compressorGate.Len() < n*width {
		return fmt.Errorf("cuda exact grouped: invalid compressor scratch")
	}
	input := norms.Slice(0, n*cudaWidth)
	if err := r.encodeF16PairOrderedBatch(l.attnCompressorKV, l.attnCompressorGate, input,
		d.compressorKV.Slice(0, n*width), d.compressorGate.Slice(0, n*width), n); err != nil {
		return fmt.Errorf("cuda exact grouped attention compressor: %w", err)
	}
	if state.indexer.cap == 0 {
		return nil
	}
	width = state.indexer.width
	if width <= 0 || d.indexerKV.Len() < n*width || d.indexerGate.Len() < n*width {
		return fmt.Errorf("cuda exact grouped: invalid indexer scratch")
	}
	if err := r.encodeF16PairOrderedBatch(l.indexerCompressorKV, l.indexerCompressorGate, input,
		d.indexerKV.Slice(0, n*width), d.indexerGate.Slice(0, n*width), n); err != nil {
		return fmt.Errorf("cuda exact grouped indexer compressor: %w", err)
	}
	return nil
}

func (r *cudaRuntime) bindExactGroupedCompressorRow(row *cudaTokenState, state *cudaSessionLayer, i, n int) error {
	d := &r.batch.dense
	w := state.attn.width
	views := [...]struct {
		dst *cuda.Slice[float32]
		src cuda.Slice[float32]
	}{
		{&row.compressorKV, d.compressorKV.Slice(i*w, (i+1)*w)},
		{&row.compressorGate, d.compressorGate.Slice(i*w, (i+1)*w)},
	}
	bind := func(dst *cuda.Slice[float32], src cuda.Slice[float32]) error {
		if i != n-1 {
			*dst = src
			return nil
		}
		// The terminal row keeps the original request buffers and their
		// addresses, which also belong to scalar decode and snapshots.
		if dst.Len() < src.Len() {
			return fmt.Errorf("cuda exact grouped: invalid scalar compressor scratch")
		}
		return dst.Slice(0, src.Len()).CopyDeviceToDeviceAsync(src, r.stream())
	}
	for _, view := range views {
		if err := bind(view.dst, view.src); err != nil {
			return err
		}
	}
	if state.indexer.cap == 0 {
		return nil
	}
	w = state.indexer.width
	if err := bind(&row.indexerKV, d.indexerKV.Slice(i*w, (i+1)*w)); err != nil {
		return err
	}
	return bind(&row.indexerGate, d.indexerGate.Slice(i*w, (i+1)*w))
}

func (r *cudaRuntime) encodeExactGroupedQKV(index, n int, qAttn cuda.Slice[byte], batchQAKV bool) error {
	const attnPack = cudaWidth / 32 * 36
	const queryPack = cudaQLoraWidth / 32 * 36
	d := &r.batch.dense
	l, a := &r.model.layers[index], &r.denseArtifacts[index]
	if batchQAKV {
		if err := r.encodeExactGroupedQ81(a.attnQA, qAttn, d.qLora.Slice(0, n*cudaQLoraWidth), cudaWidth, cudaQLoraWidth, n); err != nil {
			return fmt.Errorf("cuda exact grouped Q-A: %w", err)
		}
		if err := r.encodeExactGroupedQ81(a.attnKV, qAttn, d.kvRaw.Slice(0, n*cudaKVWidth), cudaWidth, cudaKVWidth, n); err != nil {
			return fmt.Errorf("cuda exact grouped KV: %w", err)
		}
	}
	for i := range n {
		row := cudaTokenState{
			qLora: d.qLora.Slice(i*cudaQLoraWidth, (i+1)*cudaQLoraWidth),
			kvRaw: d.kvRaw.Slice(i*cudaKVWidth, (i+1)*cudaKVWidth),
			kvCur: d.kvCur.Slice(i*cudaKVWidth, (i+1)*cudaKVWidth),
		}
		var err error
		if batchQAKV {
			err = r.encodeRMSPair(row.qLora, l.attnQANorm, row.qLora, row.kvRaw, l.attnKVNorm, row.kvCur)
		} else {
			err = r.evalLayerQKVInputs(&row, index, qAttn.Slice(i*attnPack, (i+1)*attnPack))
		}
		if err != nil {
			return fmt.Errorf("cuda exact grouped Q-B input row %d: %w", i, err)
		}
	}
	// The scalar quantizer maps one 32-value block to each CTA, so a
	// contiguous launch preserves the original row-local packing.
	packedQ := d.q81QLora.Slice(0, n*queryPack)
	if err := r.encodeQuantQ81(d.qLora.Slice(0, n*cudaQLoraWidth), packedQ, cudaQLoraWidth); err != nil {
		return err
	}
	return r.encodeExactGroupedQ81(a.attnQB, packedQ,
		d.qHeads.Slice(0, n*cudaAttentionHeads), cudaQLoraWidth, cudaAttentionHeads, n)
}

func (r *cudaRuntime) bindExactGroupedQueryBRow(s *cudaTokenState, i int, retainScalar bool) error {
	const queryPack = cudaQLoraWidth / 32 * 36
	d, stream := &r.batch.dense, r.stream()
	for _, v := range [...]struct {
		dst *cuda.Slice[float32]
		src cuda.Slice[float32]
	}{
		{&s.qLora, d.qLora.Slice(i*cudaQLoraWidth, (i+1)*cudaQLoraWidth)},
		{&s.kvRaw, d.kvRaw.Slice(i*cudaKVWidth, (i+1)*cudaKVWidth)},
		{&s.kvCur, d.kvCur.Slice(i*cudaKVWidth, (i+1)*cudaKVWidth)},
		{&s.qHeads, d.qHeads.Slice(i*cudaAttentionHeads, (i+1)*cudaAttentionHeads)},
	} {
		if !retainScalar {
			*v.dst = v.src
			continue
		}
		if err := v.dst.CopyDeviceToDeviceAsync(v.src, stream); err != nil {
			return err
		}
	}
	if !retainScalar {
		// Query B has consumed the packed LoRA input. Only the terminal
		// row needs to preserve the scalar scratch contents.
		return nil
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
	// Only the persistent terminal device buffer survives verification.
	// The earlier rows remain together for one host readback.
	last := len(rows) - 1
	return rows[last].logits.CopyDeviceToDeviceAsync(output.Slice(last*Flash.Vocab, (last+1)*Flash.Vocab), r.stream())
}

func (r *cudaRuntime) readExactGroupedLogits(n int) ([][]float32, error) {
	if n < 2 || n > exactGroupedMaxRows || n*Flash.Vocab > r.batch.headLogits.Len() {
		return nil, fmt.Errorf("cuda exact grouped: invalid output readback width %d", n)
	}
	packed := make([]float32, n*Flash.Vocab)
	if err := r.batch.headLogits.Slice(0, len(packed)).CopyToHost(packed); err != nil {
		return nil, err
	}
	return splitExactGroupedLogits(packed, n)
}

func splitExactGroupedLogits(packed []float32, n int) ([][]float32, error) {
	if n < 2 || n > exactGroupedMaxRows || len(packed) != n*Flash.Vocab {
		return nil, fmt.Errorf("cuda exact grouped: invalid packed vocabulary rows")
	}
	rows := make([][]float32, n)
	for i := range rows {
		end := (i + 1) * Flash.Vocab
		row := packed[i*Flash.Vocab : end : end]
		if err := checkFiniteLogits("cuda speculative row", row); err != nil {
			return nil, err
		}
		rows[i] = row
	}
	return rows, nil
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

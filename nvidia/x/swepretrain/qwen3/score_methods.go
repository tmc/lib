package qwen3

import (
	"context"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda"
)

const invLn2 = 1.4426950408889634074

// WindowBits computes per-token cross-entropy in bits
// (logsumexp(logits[posStart+k]) - logits[posStart+k, targets[k]]) / ln(2)
// for k in [0, len(targets)), without materializing full [T, V] logits.
// Matches the score.BitsScorer optional interface.
func (t *CPUTrainer) WindowBits(x []int32, posStart int, targets []int32) ([]float64, error) {
	T := len(x)
	if T == 0 {
		return nil, fmt.Errorf("qwen3: empty input x")
	}
	if posStart < 0 || posStart+len(targets) > T {
		return nil, fmt.Errorf("qwen3: invalid posStart=%d len(targets)=%d for T=%d", posStart, len(targets), T)
	}
	if len(targets) == 0 {
		return nil, nil
	}
	for i, id := range x {
		if id < 0 || int(id) >= t.cfg.Vocab {
			return nil, fmt.Errorf("qwen3: input id[%d]=%d out of range", i, id)
		}
	}
	for i, id := range targets {
		if id < 0 || int(id) >= t.cfg.Vocab {
			return nil, fmt.Errorf("qwen3: target id[%d]=%d out of range", i, id)
		}
	}
	D := t.cfg.Hidden
	V := t.cfg.Vocab
	t.ensureRoPE(T)
	cu, _ := DocBoundaries(x, 1, T, t.mut.DisableDocBoundaryReset)

	h := make([]float32, T*D)
	embedFwdCPU(h, t.w.Embed, x, D)
	for l := 0; l < t.cfg.Layers; l++ {
		h, _ = t.blockFwdCPU(l, h, 1, T, cu)
	}
	hNorm := make([]float32, T*D)
	rstd := make([]float32, T)
	rmsNormFwdCPU(hNorm, rstd, h, t.w.Norm, T, D, t.cfg.Eps)

	bits := make([]float64, len(targets))
	chunk := t.opt.CEChunk
	if chunk <= 0 || chunk > len(targets) {
		chunk = len(targets)
	}
	lgBuf := make([]float32, chunk*V)
	for i := 0; i < len(targets); i += chunk {
		end := min(i+chunk, len(targets))
		m := end - i
		hSlice := hNorm[(posStart+i)*D : (posStart+end)*D]
		lg := lgBuf[:m*V]
		matmulNTCPU(lg, hSlice, t.w.LMHead, m, V, D)
		for r := 0; r < m; r++ {
			row := lg[r*V : (r+1)*V]
			mx := float32(math.Inf(-1))
			for v := 0; v < V; v++ {
				val := row[v]
				if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
					return nil, fmt.Errorf("qwen3: non-finite logit at pos %d vocab %d", posStart+i+r, v)
				}
				if val > mx {
					mx = val
				}
			}
			var sumExp float64
			for v := 0; v < V; v++ {
				sumExp += math.Exp(float64(row[v] - mx))
			}
			lse := float64(mx) + math.Log(sumExp)
			bits[i+r] = (lse - float64(row[targets[i+r]])) * invLn2
		}
	}
	return bits, nil
}

// MaxLogitDiff computes max_{0 <= t < prefixLen, 0 <= v < V} |logits(x2)[t,v] - logits(x1)[t,v]|.
// Matches the score.CausalChecker optional interface.
func (t *CPUTrainer) MaxLogitDiff(x1, x2 []int32, prefixLen int) (float64, error) {
	if prefixLen <= 0 || prefixLen > len(x1) || prefixLen > len(x2) {
		return 0, fmt.Errorf("qwen3: invalid prefixLen=%d for len(x1)=%d len(x2)=%d", prefixLen, len(x1), len(x2))
	}
	l1, err := t.Logits(x1, 1, len(x1))
	if err != nil {
		return 0, err
	}
	l2, err := t.Logits(x2, 1, len(x2))
	if err != nil {
		return 0, err
	}
	V := t.cfg.Vocab
	var mx float64
	for i := 0; i < prefixLen*V; i++ {
		d := math.Abs(float64(l2[i]) - float64(l1[i]))
		if math.IsNaN(d) || math.IsInf(d, 0) {
			return math.Inf(1), nil
		}
		if d > mx {
			mx = d
		}
	}
	return mx, nil
}

// WindowBits computes per-token cross-entropy in bits on the GPU in chunks,
// copying only len(targets) float64 values to the host.
// Matches the score.BitsScorer optional interface.
func (t *CUDATrainer) WindowBits(x []int32, posStart int, targets []int32) ([]float64, error) {
	T := len(x)
	if T == 0 {
		return nil, fmt.Errorf("qwen3: empty input x")
	}
	if posStart < 0 || posStart+len(targets) > T {
		return nil, fmt.Errorf("qwen3: invalid posStart=%d len(targets)=%d for T=%d", posStart, len(targets), T)
	}
	if len(targets) == 0 {
		return nil, nil
	}
	if err := t.ensureRoPE(T); err != nil {
		return nil, err
	}
	if err := t.ensureScratch(1, T); err != nil {
		return nil, err
	}
	if err := t.uploadBatchMeta(x, 1, T); err != nil {
		return nil, err
	}
	if err := t.forwardHidden(1, T); err != nil {
		return nil, err
	}

	D := t.cfg.Hidden
	V := t.cfg.Vocab
	sc := t.scratch
	wHead := t.params["lm_head.weight"]
	chunk := t.opt.CEChunk
	if chunk > T {
		chunk = T
	}
	if chunk > len(targets) {
		chunk = len(targets)
	}

	dTargets, err := cuda.Alloc[int32](t.dev, chunk)
	if err != nil {
		return nil, err
	}
	defer dTargets.Close()
	dBits, err := cuda.Alloc[float64](t.dev, chunk)
	if err != nil {
		return nil, err
	}
	defer dBits.Close()
	dBad, err := cuda.Alloc[int32](t.dev, 1)
	if err != nil {
		return nil, err
	}
	defer dBad.Close()
	if err := dBad.MemsetAsync(0, t.stream); err != nil {
		return nil, err
	}

	bits := make([]float64, len(targets))
	for i := 0; i < len(targets); i += chunk {
		end := min(i+chunk, len(targets))
		m := end - i
		if err := dTargets.Slice(0, m).CopyFromHost(targets[i:end]); err != nil {
			return nil, err
		}
		hSlice := sc.hFinal.Slice((posStart+i)*D, (posStart+end)*D)
		lgSlice := sc.logits.Slice(0, m*V)
		if err := t.gemmNT(lgSlice.Ptr(), hSlice.Ptr(), wHead.Ptr(), m, V, D, 1.0, 0.0); err != nil {
			return nil, err
		}
		if err := t.launch1D("qwen3_row_bits_f32", uint32(m), 256,
			dBits.Ptr(), dBad.Ptr(), lgSlice.Ptr(), dTargets.Ptr(), int32(m), int32(V)); err != nil {
			return nil, err
		}
		if err := t.stream.Synchronize(context.Background()); err != nil {
			return nil, err
		}
		if err := dBits.Slice(0, m).CopyToHost(bits[i:end]); err != nil {
			return nil, err
		}
	}
	var bad [1]int32
	if err := dBad.CopyToHost(bad[:]); err != nil {
		return nil, err
	}
	if bad[0] != 0 {
		return nil, fmt.Errorf("qwen3: non-finite logit detected during WindowBits")
	}
	return bits, nil
}

// MaxLogitDiff computes max_{0 <= t < prefixLen, 0 <= v < V} |logits(x2)[t,v] - logits(x1)[t,v]|
// on the GPU in chunks, copying only 4 bytes back to the host.
// Matches the score.CausalChecker optional interface.
func (t *CUDATrainer) MaxLogitDiff(x1, x2 []int32, prefixLen int) (float64, error) {
	if prefixLen <= 0 || prefixLen > len(x1) || prefixLen > len(x2) {
		return 0, fmt.Errorf("qwen3: invalid prefixLen=%d for len(x1)=%d len(x2)=%d", prefixLen, len(x1), len(x2))
	}
	D := t.cfg.Hidden
	V := t.cfg.Vocab

	// Save h1[0:prefixLen, D] on GPU.
	h1Saved, err := cuda.Alloc[float32](t.dev, prefixLen*D)
	if err != nil {
		return 0, err
	}
	defer h1Saved.Close()

	if err := t.ensureRoPE(len(x1)); err != nil {
		return 0, err
	}
	if err := t.ensureScratch(1, len(x1)); err != nil {
		return 0, err
	}
	if err := t.uploadBatchMeta(x1, 1, len(x1)); err != nil {
		return 0, err
	}
	if err := t.forwardHidden(1, len(x1)); err != nil {
		return 0, err
	}
	if err := h1Saved.CopyDeviceToDeviceAsync(t.scratch.hFinal.Slice(0, prefixLen*D), t.stream); err != nil {
		return 0, err
	}
	if err := t.stream.Synchronize(context.Background()); err != nil {
		return 0, err
	}

	// Run forward on x2.
	if err := t.ensureRoPE(len(x2)); err != nil {
		return 0, err
	}
	if err := t.ensureScratch(1, len(x2)); err != nil {
		return 0, err
	}
	if err := t.uploadBatchMeta(x2, 1, len(x2)); err != nil {
		return 0, err
	}
	if err := t.forwardHidden(1, len(x2)); err != nil {
		return 0, err
	}

	dMaxBits, err := cuda.Alloc[uint32](t.dev, 1)
	if err != nil {
		return 0, err
	}
	defer dMaxBits.Close()
	if err := dMaxBits.MemsetAsync(0, t.stream); err != nil {
		return 0, err
	}

	sc := t.scratch
	wHead := t.params["lm_head.weight"]
	chunk := t.opt.CEChunk
	if chunk > len(x2) {
		chunk = len(x2)
	}
	if chunk > prefixLen {
		chunk = prefixLen
	}
	for i := 0; i < prefixLen; i += chunk {
		end := min(i+chunk, prefixLen)
		m := end - i
		lg1 := sc.logits.Slice(0, m*V)
		lg2 := sc.dlogits.Slice(0, m*V)
		if err := t.gemmNT(lg1.Ptr(), h1Saved.Slice(i*D, end*D).Ptr(), wHead.Ptr(), m, V, D, 1.0, 0.0); err != nil {
			return 0, err
		}
		if err := t.gemmNT(lg2.Ptr(), sc.hFinal.Slice(i*D, end*D).Ptr(), wHead.Ptr(), m, V, D, 1.0, 0.0); err != nil {
			return 0, err
		}
		n := m * V
		blocks := min(256, (n+255)/256)
		if err := t.launch1D("qwen3_max_abs_diff_f32", uint32(blocks), 256,
			dMaxBits.Ptr(), lg1.Ptr(), lg2.Ptr(), int32(n)); err != nil {
			return 0, err
		}
	}
	if err := t.stream.Synchronize(context.Background()); err != nil {
		return 0, err
	}
	var hostBits [1]uint32
	if err := dMaxBits.CopyToHost(hostBits[:]); err != nil {
		return 0, err
	}
	return float64(math.Float32frombits(hostBits[0])), nil
}

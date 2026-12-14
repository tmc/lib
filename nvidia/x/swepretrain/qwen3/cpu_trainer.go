package qwen3

import (
	"fmt"
	"math"
)

// CPUTrainer is a pure-Go FP32 reference implementation of Qwen3 forward,
// backward, and MuonH/AdamH/Adam optimization. It serves as both a host-runnable
// trainer for small configs and an independent oracle for [CUDATrainer].
type CPUTrainer struct {
	cfg Config
	opt OptimizerConfig
	mut Mutation
	w   *Weights

	// Optimizer state.
	step    int
	muonBuf map[string][]float32
	headMu  []float32
	headNu  []float32
	adamM   map[string][]float32
	adamV   map[string][]float32
	ropeCos []float32
	ropeSin []float32
	ropeLen int
}

// NewCPUTrainer constructs a host FP32 trainer using w (modified in place).
func NewCPUTrainer(cfg Config, opt OptimizerConfig, w *Weights, mut Mutation) (*CPUTrainer, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if w == nil {
		return nil, fmt.Errorf("qwen3: nil weights")
	}
	if w.Config != cfg {
		return nil, fmt.Errorf("qwen3: weights config mismatch")
	}
	if opt.NSSteps <= 0 {
		opt.NSSteps = 5
	}
	if opt.CEChunk <= 0 {
		opt.CEChunk = 4096
	}
	t := &CPUTrainer{
		cfg:     cfg,
		opt:     opt,
		mut:     mut,
		w:       w,
		muonBuf: make(map[string][]float32),
		headMu:  make([]float32, len(w.LMHead)),
		headNu:  make([]float32, len(w.LMHead)),
		adamM:   make(map[string][]float32),
		adamV:   make(map[string][]float32),
	}
	for _, spec := range TensorSpecs(cfg) {
		switch spec.Group {
		case GroupMuon:
			t.muonBuf[spec.Name] = make([]float32, spec.Numel())
		case GroupAdam:
			t.adamM[spec.Name] = make([]float32, spec.Numel())
			t.adamV[spec.Name] = make([]float32, spec.Numel())
		}
	}
	return t, nil
}

// Weights returns the trainer's live weight struct.
func (t *CPUTrainer) Weights() *Weights { return t.w }

func (t *CPUTrainer) ensureRoPE(seqLen int) {
	if t.ropeLen >= seqLen {
		return
	}
	t.ropeCos, t.ropeSin = RoPETables(seqLen, t.cfg.HeadDim, t.cfg.RoPETheta)
	t.ropeLen = seqLen
}

// layerCache holds activations saved for backward in one transformer block.
type layerCache struct {
	xIn     []float32 // [N, D]
	h1      []float32 // [N, D]
	h1Rstd  []float32 // [N]
	qRaw    []float32 // [N, H*hd]
	kRaw    []float32 // [N, KV*hd]
	v       []float32 // [N, KV*hd]
	qRstd   []float32 // [N*H]
	kRstd   []float32 // [N*KV]
	qNormed []float32 // [N, H*hd]
	kNormed []float32 // [N, KV*hd]
	qRot    []float32 // [N, H*hd]
	kRot    []float32 // [N, KV*hd]
	attnOut []float32 // [N, H*hd]
	attnLSE []float32 // [N*H]
	a       []float32 // [N, D]
	aRstd   []float32 // [N]
	x1      []float32 // [N, D]
	h2      []float32 // [N, D]
	h2Rstd  []float32 // [N]
	gate    []float32 // [N, I]
	up      []float32 // [N, I]
	act     []float32 // [N, I]
	m       []float32 // [N, D]
	mRstd   []float32 // [N]
}

// Logits computes FP32 next-token logits [B*T, Vocab] without modifying weights.
func (t *CPUTrainer) Logits(ids []int32, B, T int) ([]float32, error) {
	if B <= 0 || T <= 0 || len(ids) != B*T {
		return nil, fmt.Errorf("qwen3: invalid ids len %d for B=%d T=%d", len(ids), B, T)
	}
	for i, id := range ids {
		if id < 0 || int(id) >= t.cfg.Vocab {
			return nil, fmt.Errorf("qwen3: token id[%d]=%d out of range [0, %d)", i, id, t.cfg.Vocab)
		}
	}
	N := B * T
	D := t.cfg.Hidden
	t.ensureRoPE(T)
	cu, _ := DocBoundariesWithEOS(ids, B, T, t.cfg.EffectiveEOSID(), t.mut.DisableDocBoundaryReset)

	x := make([]float32, N*D)
	embedFwdCPU(x, t.w.Embed, ids, D)
	for l := 0; l < t.cfg.Layers; l++ {
		x, _ = t.blockFwdCPU(l, x, B, T, cu)
	}
	h := make([]float32, N*D)
	rstd := make([]float32, N)
	rmsNormFwdCPU(h, rstd, x, t.w.Norm, N, D, t.cfg.Eps)

	logits := make([]float32, N*t.cfg.Vocab)
	matmulNTCPU(logits, h, t.w.LMHead, N, t.cfg.Vocab, D)
	return logits, nil
}

// ForwardBackward computes the scalar cross-entropy loss and all parameter
// gradients without updating weights. Useful for finite-difference gradcheck.
func (t *CPUTrainer) ForwardBackward(ids []int32, B, T int) (float32, *Weights, error) {
	if B <= 0 || T <= 0 || len(ids) != B*T {
		return 0, nil, fmt.Errorf("qwen3: invalid ids len %d for B=%d T=%d", len(ids), B, T)
	}
	for i, id := range ids {
		if id < 0 || int(id) >= t.cfg.Vocab {
			return 0, nil, fmt.Errorf("qwen3: token id[%d]=%d out of range [0, %d)", i, id, t.cfg.Vocab)
		}
	}
	N := B * T
	D := t.cfg.Hidden
	V := t.cfg.Vocab
	t.ensureRoPE(T)
	cu, _ := DocBoundariesWithEOS(ids, B, T, t.cfg.EffectiveEOSID(), t.mut.DisableDocBoundaryReset)

	// Forward.
	x := make([]float32, N*D)
	embedFwdCPU(x, t.w.Embed, ids, D)

	caches := make([]layerCache, t.cfg.Layers)
	for l := 0; l < t.cfg.Layers; l++ {
		x, caches[l] = t.blockFwdCPU(l, x, B, T, cu)
	}
	xFinal := x
	h := make([]float32, N*D)
	finalRstd := make([]float32, N)
	rmsNormFwdCPU(h, finalRstd, xFinal, t.w.Norm, N, D, t.cfg.Eps)

	// Targets & window mask: w_mask[:, -1] = 0.
	tgt := make([]int32, N)
	wMask := make([]float32, N)
	var wSum float64
	for b := 0; b < B; b++ {
		base := b * T
		for pos := 0; pos < T; pos++ {
			if pos+1 < T {
				tgt[base+pos] = ids[base+pos+1]
				wMask[base+pos] = 1.0
				wSum += 1.0
			} else {
				tgt[base+pos] = ids[base]
				wMask[base+pos] = 0.0
			}
		}
	}
	if wSum < 1.0 {
		wSum = 1.0
	}
	invN := float32(1.0 / wSum)

	// Allocate zero gradients.
	grads, err := NewWeights(t.cfg)
	if err != nil {
		return 0, nil, err
	}
	zeroWeights(grads)

	// Chunked cross-entropy forward + backward.
	gh := make([]float32, N*D)
	var lossSum float64
	chunk := t.opt.CEChunk
	if chunk > N {
		chunk = N
	}
	logitsChunk := make([]float32, chunk*V)
	dlogitsChunk := make([]float32, chunk*V)
	for i := 0; i < N; i += chunk {
		end := i + chunk
		if end > N {
			end = N
		}
		m := end - i
		hSlice := h[i*D : end*D]
		lg := logitsChunk[:m*V]
		dl := dlogitsChunk[:m*V]
		matmulNTCPU(lg, hSlice, t.w.LMHead, m, V, D)

		for r := 0; r < m; r++ {
			row := lg[r*V : (r+1)*V]
			drow := dl[r*V : (r+1)*V]
			mx := float32(math.Inf(-1))
			for v := 0; v < V; v++ {
				if row[v] > mx {
					mx = row[v]
				}
			}
			var sumExp float64
			for v := 0; v < V; v++ {
				sumExp += math.Exp(float64(row[v] - mx))
			}
			lse := float64(mx) + math.Log(sumExp)
			ti := int(tgt[i+r])
			wi := float64(wMask[i+r])
			lossSum += (lse - float64(row[ti])) * wi
			scale := float32(wi) * invN
			for v := 0; v < V; v++ {
				p := float32(math.Exp(float64(row[v]) - lse))
				if v == ti {
					p -= 1.0
				}
				drow[v] = p * scale
			}
		}
		// gW += dl^T @ hSlice  ([V, m] @ [m, D] -> [V, D])
		matmulTNAddCPU(grads.LMHead, dl, hSlice, V, D, m)
		// gh[i:end] = dl @ W   ([m, V] @ [V, D] -> [m, D])
		matmulNNCPU(gh[i*D:end*D], dl, t.w.LMHead, m, D, V)
	}
	loss := float32(lossSum) * invN

	// Backward through final RMSNorm.
	dx := make([]float32, N*D)
	rmsNormBwdCPU(dx, grads.Norm, gh, xFinal, t.w.Norm, finalRstd, N, D)

	// Backward through layers in reverse.
	for l := t.cfg.Layers - 1; l >= 0; l-- {
		dx = t.blockBwdCPU(l, dx, &caches[l], &grads.Layers[l], B, T, cu)
	}

	// Backward through embedding.
	embedBwdCPU(grads.Embed, dx, ids, D)

	return loss, grads, nil
}

// Step runs one full forward + backward + MuonH/AdamH/Adam optimizer step.
func (t *CPUTrainer) Step(ids []int32, B, T int, lr, adamLR float32) (StepStats, error) {
	loss, grads, err := t.ForwardBackward(ids, B, T)
	if err != nil {
		return StepStats{}, err
	}
	t.step++
	stats := StepStats{
		Step:   t.step,
		Loss:   loss,
		LR:     lr,
		AdamLR: adamLR,
	}

	specs := TensorSpecs(t.cfg)
	// 1. MuonH on 2D block weights.
	var muonGrads [][]float32
	for _, s := range specs {
		if s.Group == GroupMuon {
			g, _ := grads.Tensor(s.Name)
			muonGrads = append(muonGrads, g)
		}
	}
	stats.GNormMuon = clipGroupCPU(muonGrads, t.opt.MaxGradNorm)
	nsSteps := t.opt.NSSteps
	if t.mut.NewtonSchulzSteps > 0 {
		nsSteps = t.mut.NewtonSchulzSteps
	}
	for _, s := range specs {
		if s.Group != GroupMuon {
			continue
		}
		p, _ := t.w.Tensor(s.Name)
		g, _ := grads.Tensor(s.Name)
		buf := t.muonBuf[s.Name]
		upd := make([]float32, len(g))
		for i := range g {
			buf[i] = t.opt.Momentum*buf[i] + g[i]
			upd[i] = g[i] + t.opt.Momentum*buf[i]
		}
		rows, cols := s.Rows, s.Cols
		trans := rows > cols
		var uMat, pMat []float32
		if trans {
			uMat = transposeCPU(upd, rows, cols)
			pMat = transposeCPU(p, rows, cols)
			rows, cols = cols, rows
		} else {
			uMat = upd
			pMat = p
		}
		ns := newtonSchulzCPU(uMat, rows, cols, nsSteps, t.opt.NSEps)
		newP := normPreservingCPU(pMat, ns, lr)
		if trans {
			copy(p, transposeCPU(newP, rows, cols))
		} else {
			copy(p, newP)
		}
	}

	// 2. AdamH on lm_head.weight.
	stats.GNormHead = clipGroupCPU([][]float32{grads.LMHead}, t.opt.MaxGradNorm)
	bc1 := float32(1.0 - math.Pow(float64(t.opt.Beta1), float64(t.step)))
	bc2 := float32(1.0 - math.Pow(float64(t.opt.Beta2), float64(t.step)))
	uHead := make([]float32, len(t.w.LMHead))
	for i, g := range grads.LMHead {
		t.headMu[i] = t.headMu[i] + (1.0-t.opt.Beta1)*(g-t.headMu[i])
		t.headNu[i] = t.opt.Beta2*t.headNu[i] + (1.0-t.opt.Beta2)*g*g
		uHead[i] = (t.headMu[i] / bc1) / (float32(math.Sqrt(float64(t.headNu[i]/bc2))) + t.opt.Eps)
	}
	copy(t.w.LMHead, normPreservingCPU(t.w.LMHead, uHead, lr))

	// 3. Adam on embed.weight + 1D norms.
	var adamGrads [][]float32
	for _, s := range specs {
		if s.Group == GroupAdam {
			g, _ := grads.Tensor(s.Name)
			adamGrads = append(adamGrads, g)
		}
	}
	stats.GNormAdam = clipGroupCPU(adamGrads, t.opt.MaxGradNorm)
	for _, s := range specs {
		if s.Group != GroupAdam {
			continue
		}
		p, _ := t.w.Tensor(s.Name)
		g, _ := grads.Tensor(s.Name)
		m := t.adamM[s.Name]
		v := t.adamV[s.Name]
		eps := t.opt.Eps
		if s.Name == "embed.weight" {
			eps = t.opt.EffectiveEmbedEps()
		}
		for i, gi := range g {
			m[i] = t.opt.Beta1*m[i] + (1.0-t.opt.Beta1)*gi
			v[i] = t.opt.Beta2*v[i] + (1.0-t.opt.Beta2)*gi*gi
			p[i] -= adamLR * (m[i] / bc1) / (float32(math.Sqrt(float64(v[i]/bc2))) + eps)
		}
	}

	return stats, nil
}

func (t *CPUTrainer) blockFwdCPU(l int, x []float32, B, T int, cu []int32) ([]float32, layerCache) {
	lw := &t.w.Layers[l]
	N := B * T
	D := t.cfg.Hidden
	I := t.cfg.Inter
	H := t.cfg.Heads
	KV := t.cfg.KVHeads
	hd := t.cfg.HeadDim
	qDim := H * hd
	kvDim := KV * hd

	c := layerCache{
		xIn:     x,
		h1:      make([]float32, N*D),
		h1Rstd:  make([]float32, N),
		qRaw:    make([]float32, N*qDim),
		kRaw:    make([]float32, N*kvDim),
		v:       make([]float32, N*kvDim),
		qRstd:   make([]float32, N*H),
		kRstd:   make([]float32, N*KV),
		qNormed: make([]float32, N*qDim),
		kNormed: make([]float32, N*kvDim),
		qRot:    make([]float32, N*qDim),
		kRot:    make([]float32, N*kvDim),
		attnOut: make([]float32, N*qDim),
		attnLSE: make([]float32, N*H),
		a:       make([]float32, N*D),
		aRstd:   make([]float32, N),
		x1:      make([]float32, N*D),
		h2:      make([]float32, N*D),
		h2Rstd:  make([]float32, N),
		gate:    make([]float32, N*I),
		up:      make([]float32, N*I),
		act:     make([]float32, N*I),
		m:       make([]float32, N*D),
		mRstd:   make([]float32, N),
	}

	rmsNormFwdCPU(c.h1, c.h1Rstd, x, lw.InputLayerNorm, N, D, t.cfg.Eps)
	matmulNTCPU(c.qRaw, c.h1, lw.QProj, N, qDim, D)
	matmulNTCPU(c.kRaw, c.h1, lw.KProj, N, kvDim, D)
	matmulNTCPU(c.v, c.h1, lw.VProj, N, kvDim, D)

	if t.mut.DisableQNorm {
		copy(c.qNormed, c.qRaw)
	} else {
		rmsNormFwdCPU(c.qNormed, c.qRstd, c.qRaw, lw.QNorm, N*H, hd, t.cfg.Eps)
	}
	rmsNormFwdCPU(c.kNormed, c.kRstd, c.kRaw, lw.KNorm, N*KV, hd, t.cfg.Eps)

	sign := float32(1.0)
	if t.mut.NegateRoPESin {
		sign = -1.0
	}
	applyRoPECPU(c.qRot, c.qNormed, t.ropeCos, t.ropeSin, B, T, H, hd, sign)
	applyRoPECPU(c.kRot, c.kNormed, t.ropeCos, t.ropeSin, B, T, KV, hd, sign)

	attnVarlenFwdCPU(c.attnOut, c.attnLSE, c.qRot, c.kRot, c.v, cu, H, KV, hd, t.cfg.WindowSize(l))

	matmulNTCPU(c.a, c.attnOut, lw.OProj, N, D, qDim)
	aNormed := make([]float32, N*D)
	rmsNormFwdCPU(aNormed, c.aRstd, c.a, lw.PostAttnLayerNorm, N, D, t.cfg.Eps)
	for i := range c.x1 {
		c.x1[i] = x[i] + aNormed[i]
	}

	rmsNormFwdCPU(c.h2, c.h2Rstd, c.x1, lw.PostAttentionNorm, N, D, t.cfg.Eps)
	matmulNTCPU(c.gate, c.h2, lw.GateProj, N, I, D)
	matmulNTCPU(c.up, c.h2, lw.UpProj, N, I, D)
	for i := range c.act {
		g := c.gate[i]
		sig := float32(1.0 / (1.0 + math.Exp(-float64(g))))
		c.act[i] = g * sig * c.up[i]
	}
	matmulNTCPU(c.m, c.act, lw.DownProj, N, D, I)
	mNormed := make([]float32, N*D)
	rmsNormFwdCPU(mNormed, c.mRstd, c.m, lw.PostMLPLayerNorm, N, D, t.cfg.Eps)

	xOut := make([]float32, N*D)
	for i := range xOut {
		xOut[i] = c.x1[i] + mNormed[i]
	}
	return xOut, c
}

func (t *CPUTrainer) blockBwdCPU(l int, dxOut []float32, c *layerCache, g *LayerWeights, B, T int, cu []int32) []float32 {
	lw := &t.w.Layers[l]
	N := B * T
	D := t.cfg.Hidden
	I := t.cfg.Inter
	H := t.cfg.Heads
	KV := t.cfg.KVHeads
	hd := t.cfg.HeadDim
	qDim := H * hd
	kvDim := KV * hd

	// xOut = x1 + rms_norm(m, post_mlp_layernorm)
	dm := make([]float32, N*D)
	rmsNormBwdCPU(dm, g.PostMLPLayerNorm, dxOut, c.m, lw.PostMLPLayerNorm, c.mRstd, N, D)

	// m = act @ down_proj^T
	matmulTNAddCPU(g.DownProj, dm, c.act, D, I, N)
	dact := make([]float32, N*I)
	matmulNNCPU(dact, dm, lw.DownProj, N, I, D)

	// act = silu(gate) * up
	dgate := make([]float32, N*I)
	dup := make([]float32, N*I)
	for i := range dact {
		gv := float64(c.gate[i])
		sig := 1.0 / (1.0 + math.Exp(-gv))
		silu := gv * sig
		dsilu := sig * (1.0 + gv*(1.0-sig))
		dup[i] = float32(float64(dact[i]) * silu)
		dgate[i] = float32(float64(dact[i]) * float64(c.up[i]) * dsilu)
	}

	// gate = h2 @ gate_proj^T, up = h2 @ up_proj^T
	matmulTNAddCPU(g.GateProj, dgate, c.h2, I, D, N)
	matmulTNAddCPU(g.UpProj, dup, c.h2, I, D, N)
	dh2 := make([]float32, N*D)
	matmulNNCPU(dh2, dgate, lw.GateProj, N, D, I)
	matmulNNAddCPU(dh2, dup, lw.UpProj, N, D, I)

	// h2 = rms_norm(x1, post_attention_layernorm)
	dx1 := make([]float32, N*D)
	rmsNormBwdCPU(dx1, g.PostAttentionNorm, dh2, c.x1, lw.PostAttentionNorm, c.h2Rstd, N, D)
	for i := range dx1 {
		dx1[i] += dxOut[i]
	}

	// x1 = x + rms_norm(a, post_attn_layernorm)
	da := make([]float32, N*D)
	rmsNormBwdCPU(da, g.PostAttnLayerNorm, dx1, c.a, lw.PostAttnLayerNorm, c.aRstd, N, D)

	// a = attnOut @ o_proj^T
	matmulTNAddCPU(g.OProj, da, c.attnOut, D, qDim, N)
	dAttnOut := make([]float32, N*qDim)
	matmulNNCPU(dAttnOut, da, lw.OProj, N, qDim, D)

	// Per-doc causal GQA attention backward.
	dqRot := make([]float32, N*qDim)
	dkRot := make([]float32, N*kvDim)
	dv := make([]float32, N*kvDim)
	attnVarlenBwdCPU(dqRot, dkRot, dv, dAttnOut, c.qRot, c.kRot, c.v, c.attnOut, c.attnLSE, cu, H, KV, hd, t.cfg.WindowSize(l))

	// RoPE backward (inverse rotation = negate sin).
	sign := float32(-1.0)
	if t.mut.NegateRoPESin {
		sign = 1.0
	}
	dqNormed := make([]float32, N*qDim)
	dkNormed := make([]float32, N*kvDim)
	applyRoPECPU(dqNormed, dqRot, t.ropeCos, t.ropeSin, B, T, H, hd, sign)
	applyRoPECPU(dkNormed, dkRot, t.ropeCos, t.ropeSin, B, T, KV, hd, sign)

	// Q/K per-head RMSNorm backward.
	dqRaw := make([]float32, N*qDim)
	dkRaw := make([]float32, N*kvDim)
	if t.mut.DisableQNorm {
		copy(dqRaw, dqNormed)
	} else {
		rmsNormBwdCPU(dqRaw, g.QNorm, dqNormed, c.qRaw, lw.QNorm, c.qRstd, N*H, hd)
	}
	rmsNormBwdCPU(dkRaw, g.KNorm, dkNormed, c.kRaw, lw.KNorm, c.kRstd, N*KV, hd)

	// Q/K/V projections backward.
	matmulTNAddCPU(g.QProj, dqRaw, c.h1, qDim, D, N)
	matmulTNAddCPU(g.KProj, dkRaw, c.h1, kvDim, D, N)
	matmulTNAddCPU(g.VProj, dv, c.h1, kvDim, D, N)
	dh1 := make([]float32, N*D)
	matmulNNCPU(dh1, dqRaw, lw.QProj, N, D, qDim)
	matmulNNAddCPU(dh1, dkRaw, lw.KProj, N, D, kvDim)
	matmulNNAddCPU(dh1, dv, lw.VProj, N, D, kvDim)

	// h1 = rms_norm(x, input_layernorm)
	dx := make([]float32, N*D)
	rmsNormBwdCPU(dx, g.InputLayerNorm, dh1, c.xIn, lw.InputLayerNorm, c.h1Rstd, N, D)
	for i := range dx {
		dx[i] += dx1[i]
	}
	return dx
}

// --- CPU primitive helpers ---

func zeroWeights(w *Weights) {
	clear(w.Embed)
	clear(w.Norm)
	clear(w.LMHead)
	for l := range w.Layers {
		lw := &w.Layers[l]
		clear(lw.QProj)
		clear(lw.KProj)
		clear(lw.VProj)
		clear(lw.OProj)
		clear(lw.GateProj)
		clear(lw.UpProj)
		clear(lw.DownProj)
		clear(lw.InputLayerNorm)
		clear(lw.PostAttnLayerNorm)
		clear(lw.PostAttentionNorm)
		clear(lw.PostMLPLayerNorm)
		clear(lw.QNorm)
		clear(lw.KNorm)
	}
}

func embedFwdCPU(out, table []float32, ids []int32, D int) {
	for i, id := range ids {
		copy(out[i*D:(i+1)*D], table[int(id)*D:(int(id)+1)*D])
	}
}

func embedBwdCPU(dTable, dx []float32, ids []int32, D int) {
	for i, id := range ids {
		dst := dTable[int(id)*D : (int(id)+1)*D]
		src := dx[i*D : (i+1)*D]
		for c := 0; c < D; c++ {
			dst[c] += src[c]
		}
	}
}

func rmsNormFwdCPU(out, rstd, x, w []float32, rows, cols int, eps float32) {
	invCols := 1.0 / float64(cols)
	for r := 0; r < rows; r++ {
		xr := x[r*cols : (r+1)*cols]
		or := out[r*cols : (r+1)*cols]
		var ss float64
		for c := 0; c < cols; c++ {
			v := float64(xr[c])
			ss += v * v
		}
		rs := float32(1.0 / math.Sqrt(ss*invCols+float64(eps)))
		rstd[r] = rs
		for c := 0; c < cols; c++ {
			or[c] = xr[c] * rs * w[c]
		}
	}
}

func rmsNormBwdCPU(dx, dw, dy, x, w, rstd []float32, rows, cols int) {
	invCols := 1.0 / float64(cols)
	for r := 0; r < rows; r++ {
		xr := x[r*cols : (r+1)*cols]
		dyr := dy[r*cols : (r+1)*cols]
		dxr := dx[r*cols : (r+1)*cols]
		rs := float64(rstd[r])
		var dot float64
		for c := 0; c < cols; c++ {
			dot += float64(dyr[c]) * float64(w[c]) * float64(xr[c])
		}
		coeff := dot * rs * rs * invCols
		for c := 0; c < cols; c++ {
			dw[c] += float32(float64(dyr[c]) * float64(xr[c]) * rs)
			dxr[c] = float32(rs * (float64(dyr[c])*float64(w[c]) - float64(xr[c])*coeff))
		}
	}
}

func applyRoPECPU(out, x, cos, sin []float32, B, T, H, hd int, sign float32) {
	half := hd / 2
	for b := 0; b < B; b++ {
		for pos := 0; pos < T; pos++ {
			tok := b*T + pos
			cRow := cos[pos*hd : (pos+1)*hd]
			sRow := sin[pos*hd : (pos+1)*hd]
			for h := 0; h < H; h++ {
				off := (tok*H + h) * hd
				for j := 0; j < half; j++ {
					x0 := x[off+j]
					x1 := x[off+half+j]
					c := cRow[j]
					s := sign * sRow[j]
					out[off+j] = x0*c - x1*s
					out[off+half+j] = x1*c + x0*s
				}
			}
		}
	}
}

func attnVarlenFwdCPU(out, lse, q, k, v []float32, cu []int32, H, KV, hd, windowSize int) {
	scale := 1.0 / math.Sqrt(float64(hd))
	group := H / KV
	for seg := 0; seg+1 < len(cu); seg++ {
		start := int(cu[seg])
		end := int(cu[seg+1])
		L := end - start
		for h := 0; h < H; h++ {
			kh := h / group
			scores := make([]float64, L)
			for i := 0; i < L; i++ {
				jStart := 0
				if windowSize > 0 && i-(windowSize-1) > jStart {
					jStart = i - (windowSize - 1)
				}
				qi := q[((start+i)*H+h)*hd : ((start+i)*H+h+1)*hd]
				mx := math.Inf(-1)
				for j := jStart; j <= i; j++ {
					kj := k[((start+j)*KV+kh)*hd : ((start+j)*KV+kh+1)*hd]
					var dot float64
					for d := 0; d < hd; d++ {
						dot += float64(qi[d]) * float64(kj[d])
					}
					s := dot * scale
					scores[j] = s
					if s > mx {
						mx = s
					}
				}
				var sumExp float64
				for j := jStart; j <= i; j++ {
					scores[j] = math.Exp(scores[j] - mx)
					sumExp += scores[j]
				}
				lse[(start+i)*H+h] = float32(mx + math.Log(sumExp))
				oi := out[((start+i)*H+h)*hd : ((start+i)*H+h+1)*hd]
				clear(oi)
				invSum := 1.0 / sumExp
				for j := jStart; j <= i; j++ {
					p := scores[j] * invSum
					vj := v[((start+j)*KV+kh)*hd : ((start+j)*KV+kh+1)*hd]
					for d := 0; d < hd; d++ {
						oi[d] += float32(p * float64(vj[d]))
					}
				}
			}
		}
	}
}

func attnVarlenBwdCPU(dq, dk, dv, dout, q, k, v, out, lse []float32, cu []int32, H, KV, hd, windowSize int) {
	scale := 1.0 / math.Sqrt(float64(hd))
	group := H / KV
	for seg := 0; seg+1 < len(cu); seg++ {
		start := int(cu[seg])
		end := int(cu[seg+1])
		L := end - start
		for h := 0; h < H; h++ {
			kh := h / group
			for i := 0; i < L; i++ {
				jStart := 0
				if windowSize > 0 && i-(windowSize-1) > jStart {
					jStart = i - (windowSize - 1)
				}
				qi := q[((start+i)*H+h)*hd : ((start+i)*H+h+1)*hd]
				oi := out[((start+i)*H+h)*hd : ((start+i)*H+h+1)*hd]
				doi := dout[((start+i)*H+h)*hd : ((start+i)*H+h+1)*hd]
				dqi := dq[((start+i)*H+h)*hd : ((start+i)*H+h+1)*hd]
				li := float64(lse[(start+i)*H+h])
				var di float64
				for d := 0; d < hd; d++ {
					di += float64(doi[d]) * float64(oi[d])
				}
				for j := jStart; j <= i; j++ {
					kj := k[((start+j)*KV+kh)*hd : ((start+j)*KV+kh+1)*hd]
					vj := v[((start+j)*KV+kh)*hd : ((start+j)*KV+kh+1)*hd]
					dkj := dk[((start+j)*KV+kh)*hd : ((start+j)*KV+kh+1)*hd]
					dvj := dv[((start+j)*KV+kh)*hd : ((start+j)*KV+kh+1)*hd]
					var dot float64
					for d := 0; d < hd; d++ {
						dot += float64(qi[d]) * float64(kj[d])
					}
					p := math.Exp(dot*scale - li)
					var dp float64
					for d := 0; d < hd; d++ {
						dp += float64(doi[d]) * float64(vj[d])
						dvj[d] += float32(p * float64(doi[d]))
					}
					ds := p * (dp - di) * scale
					for d := 0; d < hd; d++ {
						dqi[d] += float32(ds * float64(kj[d]))
						dkj[d] += float32(ds * float64(qi[d]))
					}
				}
			}
		}
	}
}

// matmulNTCPU computes C = A @ B^T where A is [M, K], B is [N, K], C is [M, N].
func matmulNTCPU(C, A, B []float32, M, N, K int) {
	for m := 0; m < M; m++ {
		aRow := A[m*K : (m+1)*K]
		cRow := C[m*N : (m+1)*N]
		for n := 0; n < N; n++ {
			bRow := B[n*K : (n+1)*K]
			var sum float32
			for k := 0; k < K; k++ {
				sum += aRow[k] * bRow[k]
			}
			cRow[n] = sum
		}
	}
}

// matmulNNCPU computes C = A @ B where A is [M, K], B is [K, N], C is [M, N].
func matmulNNCPU(C, A, B []float32, M, N, K int) {
	clear(C[:M*N])
	matmulNNAddCPU(C, A, B, M, N, K)
}

// matmulNNAddCPU computes C += A @ B where A is [M, K], B is [K, N], C is [M, N].
func matmulNNAddCPU(C, A, B []float32, M, N, K int) {
	for m := 0; m < M; m++ {
		cRow := C[m*N : (m+1)*N]
		for k := 0; k < K; k++ {
			a := A[m*K+k]
			if a == 0 {
				continue
			}
			bRow := B[k*N : (k+1)*N]
			for n := 0; n < N; n++ {
				cRow[n] += a * bRow[n]
			}
		}
	}
}

// matmulTNAddCPU computes C += A^T @ B where A is [K, M], B is [K, N], C is [M, N].
func matmulTNAddCPU(C, A, B []float32, M, N, K int) {
	for k := 0; k < K; k++ {
		aRow := A[k*M : (k+1)*M]
		bRow := B[k*N : (k+1)*N]
		for m := 0; m < M; m++ {
			a := aRow[m]
			if a == 0 {
				continue
			}
			cRow := C[m*N : (m+1)*N]
			for n := 0; n < N; n++ {
				cRow[n] += a * bRow[n]
			}
		}
	}
}

func clipGroupCPU(grads [][]float32, maxNorm float32) float32 {
	var totalSq float64
	for _, g := range grads {
		var s float64
		for _, v := range g {
			s += float64(v) * float64(v)
		}
		totalSq += s
	}
	norm := float32(math.Sqrt(totalSq))
	if maxNorm > 0 && norm > maxNorm {
		scale := maxNorm / norm
		for _, g := range grads {
			for i := range g {
				g[i] *= scale
			}
		}
	}
	return norm
}

func transposeCPU(src []float32, rows, cols int) []float32 {
	dst := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			dst[c*rows+r] = src[r*cols+c]
		}
	}
	return dst
}

func frobNormCPU(x []float32) float32 {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	return float32(math.Sqrt(ss))
}

func newtonSchulzCPU(G []float32, r, c, steps int, eps float32) []float32 {
	X := make([]float32, r*c)
	den := frobNormCPU(G) + eps
	for i, v := range G {
		X[i] = v / den
	}
	A := make([]float32, r*r)
	AA := make([]float32, r*r)
	B := make([]float32, r*r)
	BX := make([]float32, r*c)
	for s := 0; s < steps; s++ {
		// A = X @ X^T  ([r, c] @ [c, r] -> [r, r])
		matmulNTCPU(A, X, X, r, r, c)
		// AA = A @ A   ([r, r] @ [r, r] -> [r, r])
		matmulNNCPU(AA, A, A, r, r, r)
		// B = b*A + c*AA
		for i := range B {
			B[i] = NSCoeffB*A[i] + NSCoeffC*AA[i]
		}
		// BX = B @ X
		matmulNNCPU(BX, B, X, r, c, r)
		// X = a*X + BX
		for i := range X {
			X[i] = NSCoeffA*X[i] + BX[i]
		}
	}
	return X
}

func normPreservingCPU(P, U []float32, lr float32) []float32 {
	pn := frobNormCPU(P)
	un := frobNormCPU(U)
	if un < 1e-10 {
		un = 1e-10
	}
	scale := lr * pn / un
	newP := make([]float32, len(P))
	for i := range P {
		newP[i] = P[i] - scale*U[i]
	}
	npn := frobNormCPU(newP)
	if npn < 1e-10 {
		npn = 1e-10
	}
	renorm := pn / npn
	for i := range newP {
		newP[i] *= renorm
	}
	return newP
}

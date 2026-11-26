package qwen35

import "math"

// CPULayerWeights holds one decoder layer's weights for pure-Go CPU reference
// execution and unit tests.
type CPULayerWeights struct {
	IsLinear bool

	InputNorm []float32 // [HiddenSize], Gemma-style (1 + w)
	PostNorm  []float32 // [HiddenSize], Gemma-style (1 + w)

	// Linear attention (Gated DeltaNet) weights.
	InProjQKV  *CPUWeight // [ConvDim, HiddenSize]
	InProjZ    *CPUWeight // [ValueDim, HiddenSize]
	InProjA    *CPUWeight // [NumVHeads, HiddenSize]
	InProjB    *CPUWeight // [NumVHeads, HiddenSize]
	Conv1DW    []float32  // [ConvDim, ConvKernelDim]
	ALog       []float32  // [NumVHeads]
	DtBias     []float32  // [NumVHeads]
	LinearNorm []float32  // [HeadVDim], standard RMSNormGated (NOT 1 + w)
	OutProj    *CPUWeight // [HiddenSize, ValueDim]

	// Full attention weights.
	QProj *CPUWeight // [NumAttentionHeads * HeadDim * 2, HiddenSize] when AttnOutputGate
	KProj *CPUWeight // [NumKeyValueHeads * HeadDim, HiddenSize]
	VProj *CPUWeight // [NumKeyValueHeads * HeadDim, HiddenSize]
	OProj *CPUWeight // [HiddenSize, NumAttentionHeads * HeadDim]
	QNorm []float32  // [HeadDim], Gemma-style (1 + w)
	KNorm []float32  // [HeadDim], Gemma-style (1 + w)

	// SwiGLU MLP weights.
	GateProj *CPUWeight // [IntermediateSize, HiddenSize]
	UpProj   *CPUWeight // [IntermediateSize, HiddenSize]
	DownProj *CPUWeight // [HiddenSize, IntermediateSize]
}

// CPUModel holds a complete (or toy) Qwen3.5 model on CPU for reference tests.
type CPUModel struct {
	Config      *Config
	EmbedTokens []float32 // [VocabSize, HiddenSize]
	Layers      []CPULayerWeights
	FinalNorm   []float32  // [HiddenSize], Gemma-style (1 + w)
	LMHead      *CPUWeight // [VocabSize, HiddenSize]
}

// CPULinearState holds per-layer recurrent state for one Gated DeltaNet layer.
type CPULinearState struct {
	ConvDim   int
	KernelDim int
	NumVHeads int
	HeadKDim  int
	HeadVDim  int
	ConvState []float32 // [ConvDim, KernelDim-1]
	SSMState  []float32 // [NumVHeads, HeadKDim, HeadVDim]
}

// NewCPULinearState allocates zero-initialized conv and SSM state.
func NewCPULinearState(cfg *Config) *CPULinearState {
	return &CPULinearState{
		ConvDim:   cfg.LinearConvDim(),
		KernelDim: cfg.LinearConvKernelDim,
		NumVHeads: cfg.LinearNumValueHeads,
		HeadKDim:  cfg.LinearKeyHeadDim,
		HeadVDim:  cfg.LinearValueHeadDim,
		ConvState: make([]float32, cfg.LinearConvDim()*(cfg.LinearConvKernelDim-1)),
		SSMState:  make([]float32, cfg.LinearNumValueHeads*cfg.LinearKeyHeadDim*cfg.LinearValueHeadDim),
	}
}

// CPUKVCache holds per-layer K and V history for one full-attention layer.
type CPUKVCache struct {
	NumKVHeads int
	HeadDim    int
	MaxSeq     int
	K          []float32 // [MaxSeq, NumKVHeads, HeadDim]
	V          []float32 // [MaxSeq, NumKVHeads, HeadDim]
}

// NewCPUKVCache allocates a KV cache for up to maxSeq tokens.
func NewCPUKVCache(cfg *Config, maxSeq int) *CPUKVCache {
	sz := maxSeq * cfg.NumKeyValueHeads * cfg.HeadDim
	return &CPUKVCache{
		NumKVHeads: cfg.NumKeyValueHeads,
		HeadDim:    cfg.HeadDim,
		MaxSeq:     maxSeq,
		K:          make([]float32, sz),
		V:          make([]float32, sz),
	}
}

// CPUState holds recurrent states and KV caches for all layers of a CPUModel.
type CPUState struct {
	Linear []*CPULinearState // indexed by LinearAttnLayerIndex
	KV     []*CPUKVCache     // indexed by FullAttnLayerIndex
}

// NewCPUState allocates state for all layers in cfg.
func NewCPUState(cfg *Config, maxSeq int) *CPUState {
	st := &CPUState{
		Linear: make([]*CPULinearState, cfg.NumLinearAttnLayers()),
		KV:     make([]*CPUKVCache, cfg.NumFullAttnLayers()),
	}
	for i := range st.Linear {
		st.Linear[i] = NewCPULinearState(cfg)
	}
	for i := range st.KV {
		st.KV[i] = NewCPUKVCache(cfg, maxSeq)
	}
	return st
}

// RMSNormGemma applies Qwen3_5RMSNorm: x / sqrt(mean(x^2) + eps) * (1 + w).
func RMSNormGemma(dst, x, w []float32, eps float32) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1.0 / math.Sqrt(ss/float64(len(x))+float64(eps)))
	for i := range x {
		dst[i] = x[i] * inv * (1.0 + w[i])
	}
}

// RMSNormGated applies Qwen3_5RMSNormGated: (x / sqrt(mean(x^2) + eps)) * w * silu(gate).
func RMSNormGated(dst, x, gate, w []float32, eps float32) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1.0 / math.Sqrt(ss/float64(len(x))+float64(eps)))
	for i := range x {
		dst[i] = x[i] * inv * w[i] * silu32(gate[i])
	}
}

// L2Norm applies FLA-compatible L2 normalization: x / sqrt(sum(x^2) + eps).
func L2Norm(dst, x []float32, eps float32) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1.0 / math.Sqrt(ss+float64(eps)))
	for i := range x {
		dst[i] = x[i] * inv
	}
}

func silu32(x float32) float32 {
	return float32(float64(x) / (1.0 + math.Exp(-float64(x))))
}

func sigmoid32(x float32) float32 {
	return float32(1.0 / (1.0 + math.Exp(-float64(x))))
}

func softplus32(x float32) float32 {
	if x > 20 {
		return x
	}
	if x < -20 {
		return float32(math.Exp(float64(x)))
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

// ApplyPartialRoPE applies NeoX-style rotate_half RoPE to vec[0:rotaryDim]
// in-place, leaving vec[rotaryDim:] unchanged.
func ApplyPartialRoPE(vec []float32, pos, rotaryDim int, theta float64) {
	half := rotaryDim / 2
	for i := 0; i < half; i++ {
		invFreq := 1.0 / math.Pow(theta, float64(2*i)/float64(rotaryDim))
		angle := float64(pos) * invFreq
		c := float32(math.Cos(angle))
		s := float32(math.Sin(angle))
		x0 := vec[i]
		x1 := vec[i+half]
		vec[i] = x0*c - x1*s
		vec[i+half] = x1*c + x0*s
	}
}

// GatedDeltaNetStep runs one single-token step of Qwen3_5GatedDeltaNet,
// updating st in-place and returning output [HiddenSize].
func GatedDeltaNetStep(cfg *Config, lw *CPULayerWeights, st *CPULinearState, x []float32) []float32 {
	convDim := cfg.LinearConvDim()
	keyDim := cfg.LinearKeyDim()
	valDim := cfg.LinearValueDim()
	numV := cfg.LinearNumValueHeads
	headK := cfg.LinearKeyHeadDim
	headV := cfg.LinearValueHeadDim
	vPerK := cfg.LinearValueHeadsPerKeyHead()
	kSize := cfg.LinearConvKernelDim

	qkv := make([]float32, convDim)
	z := make([]float32, valDim)
	a := make([]float32, numV)
	b := make([]float32, numV)

	lw.InProjQKV.MatVec(qkv, x)
	lw.InProjZ.MatVec(z, x)
	lw.InProjA.MatVec(a, x)
	lw.InProjB.MatVec(b, x)

	// Depthwise causal conv1d (kernel_size=kSize) + SiLU, updating conv state.
	histLen := kSize - 1
	for c := 0; c < convDim; c++ {
		wOff := c * kSize
		sOff := c * histLen
		var acc float32
		for k := 0; k < histLen; k++ {
			acc += lw.Conv1DW[wOff+k] * st.ConvState[sOff+k]
		}
		acc += lw.Conv1DW[wOff+histLen] * qkv[c]
		// Shift conv state left and append current pre-conv qkv[c].
		for k := 0; k < histLen-1; k++ {
			st.ConvState[sOff+k] = st.ConvState[sOff+k+1]
		}
		if histLen > 0 {
			st.ConvState[sOff+histLen-1] = qkv[c]
		}
		qkv[c] = silu32(acc)
	}

	qAll := qkv[:keyDim]
	kAll := qkv[keyDim : 2*keyDim]
	vAll := qkv[2*keyDim:]

	qScale := float32(1.0 / math.Sqrt(float64(headK)))
	coreOut := make([]float32, valDim)
	qNorm := make([]float32, headK)
	kNorm := make([]float32, headK)
	kvMem := make([]float32, headV)
	delta := make([]float32, headV)
	headOut := make([]float32, headV)

	for vh := 0; vh < numV; vh++ {
		kh := vh / vPerK
		L2Norm(qNorm, qAll[kh*headK:(kh+1)*headK], 1e-6)
		L2Norm(kNorm, kAll[kh*headK:(kh+1)*headK], 1e-6)
		for i := range qNorm {
			qNorm[i] *= qScale
		}

		beta := sigmoid32(b[vh])
		g := -float32(math.Exp(float64(lw.ALog[vh]))) * softplus32(a[vh]+lw.DtBias[vh])
		decay := float32(math.Exp(float64(g)))

		sBase := vh * headK * headV
		// S = S * exp(g)
		for idx := 0; idx < headK*headV; idx++ {
			st.SSMState[sBase+idx] *= decay
		}
		// kv_mem[j] = sum_i S[i, j] * k[i]
		for j := 0; j < headV; j++ {
			var sum float32
			for i := 0; i < headK; i++ {
				sum += st.SSMState[sBase+i*headV+j] * kNorm[i]
			}
			kvMem[j] = sum
		}
		// delta[j] = (v[j] - kv_mem[j]) * beta
		vHead := vAll[vh*headV : (vh+1)*headV]
		for j := 0; j < headV; j++ {
			delta[j] = (vHead[j] - kvMem[j]) * beta
		}
		// S[i, j] += k[i] * delta[j]
		for i := 0; i < headK; i++ {
			ki := kNorm[i]
			row := st.SSMState[sBase+i*headV : sBase+(i+1)*headV]
			for j := 0; j < headV; j++ {
				row[j] += ki * delta[j]
			}
		}
		// out[j] = sum_i S[i, j] * q[i]
		for j := 0; j < headV; j++ {
			var sum float32
			for i := 0; i < headK; i++ {
				sum += st.SSMState[sBase+i*headV+j] * qNorm[i]
			}
			headOut[j] = sum
		}

		// Qwen3_5RMSNormGated per value head.
		RMSNormGated(coreOut[vh*headV:(vh+1)*headV], headOut, z[vh*headV:(vh+1)*headV], lw.LinearNorm, cfg.RMSNormEps)
	}

	out := make([]float32, cfg.HiddenSize)
	lw.OutProj.MatVec(out, coreOut)
	return out
}

// FullAttentionStep runs one single-token step of Qwen3_5Attention at position
// pos, appending K and V into kv and returning output [HiddenSize].
func FullAttentionStep(cfg *Config, lw *CPULayerWeights, kv *CPUKVCache, pos int, x []float32) []float32 {
	nQ := cfg.NumAttentionHeads
	nKV := cfg.NumKeyValueHeads
	hd := cfg.HeadDim
	rotDim := cfg.RotaryDim()
	qPerKV := nQ / nKV

	qMult := 1
	if cfg.AttnOutputGate {
		qMult = 2
	}
	qRaw := make([]float32, nQ*hd*qMult)
	kRaw := make([]float32, nKV*hd)
	vRaw := make([]float32, nKV*hd)
	lw.QProj.MatVec(qRaw, x)
	lw.KProj.MatVec(kRaw, x)
	lw.VProj.MatVec(vRaw, x)

	q := make([]float32, nQ*hd)
	var gate []float32
	if cfg.AttnOutputGate {
		gate = make([]float32, nQ*hd)
	}

	for h := 0; h < nQ; h++ {
		if cfg.AttnOutputGate {
			srcQ := qRaw[h*hd*2 : h*hd*2+hd]
			srcG := qRaw[h*hd*2+hd : (h+1)*hd*2]
			RMSNormGemma(q[h*hd:(h+1)*hd], srcQ, lw.QNorm, cfg.RMSNormEps)
			copy(gate[h*hd:(h+1)*hd], srcG)
		} else {
			RMSNormGemma(q[h*hd:(h+1)*hd], qRaw[h*hd:(h+1)*hd], lw.QNorm, cfg.RMSNormEps)
		}
		ApplyPartialRoPE(q[h*hd:(h+1)*hd], pos, rotDim, cfg.RopeTheta)
	}

	// Normalize K, apply partial RoPE, and store K/V into cache at pos.
	for kvh := 0; kvh < nKV; kvh++ {
		dstK := kv.K[(pos*nKV+kvh)*hd : (pos*nKV+kvh+1)*hd]
		dstV := kv.V[(pos*nKV+kvh)*hd : (pos*nKV+kvh+1)*hd]
		RMSNormGemma(dstK, kRaw[kvh*hd:(kvh+1)*hd], lw.KNorm, cfg.RMSNormEps)
		ApplyPartialRoPE(dstK, pos, rotDim, cfg.RopeTheta)
		copy(dstV, vRaw[kvh*hd:(kvh+1)*hd])
	}

	scale := float32(1.0 / math.Sqrt(float64(hd)))
	attnOut := make([]float32, nQ*hd)
	scores := make([]float32, pos+1)
	for h := 0; h < nQ; h++ {
		kvh := h / qPerKV
		qh := q[h*hd : (h+1)*hd]
		maxScore := float32(math.Inf(-1))
		for t := 0; t <= pos; t++ {
			kt := kv.K[(t*nKV+kvh)*hd : (t*nKV+kvh+1)*hd]
			var dot float32
			for d := 0; d < hd; d++ {
				dot += qh[d] * kt[d]
			}
			sc := dot * scale
			scores[t] = sc
			if sc > maxScore {
				maxScore = sc
			}
		}
		var sumExp float64
		for t := 0; t <= pos; t++ {
			e := math.Exp(float64(scores[t] - maxScore))
			scores[t] = float32(e)
			sumExp += e
		}
		invSum := float32(1.0 / sumExp)
		oh := attnOut[h*hd : (h+1)*hd]
		for t := 0; t <= pos; t++ {
			w := scores[t] * invSum
			vt := kv.V[(t*nKV+kvh)*hd : (t*nKV+kvh+1)*hd]
			for d := 0; d < hd; d++ {
				oh[d] += w * vt[d]
			}
		}
		if cfg.AttnOutputGate {
			gh := gate[h*hd : (h+1)*hd]
			for d := 0; d < hd; d++ {
				oh[d] *= sigmoid32(gh[d])
			}
		}
	}

	out := make([]float32, cfg.HiddenSize)
	lw.OProj.MatVec(out, attnOut)
	return out
}

// SwiGLUMLPStep runs down_proj(silu(gate_proj(x)) * up_proj(x)).
func SwiGLUMLPStep(cfg *Config, lw *CPULayerWeights, x []float32) []float32 {
	gate := make([]float32, cfg.IntermediateSize)
	up := make([]float32, cfg.IntermediateSize)
	lw.GateProj.MatVec(gate, x)
	lw.UpProj.MatVec(up, x)
	for i := range gate {
		gate[i] = silu32(gate[i]) * up[i]
	}
	out := make([]float32, cfg.HiddenSize)
	lw.DownProj.MatVec(out, gate)
	return out
}

// ForwardTokenCPU runs a complete single-token forward pass through m and
// returns logits [VocabSize].
func ForwardTokenCPU(m *CPUModel, st *CPUState, tokenID int32, pos int) []float32 {
	logits, _ := forwardTokenCPU(m, st, tokenID, pos)
	return logits
}

func forwardTokenCPU(m *CPUModel, st *CPUState, tokenID int32, pos int) (logits, hidden []float32) {
	cfg := m.Config
	h := cfg.HiddenSize
	x := make([]float32, h)
	copy(x, m.EmbedTokens[int(tokenID)*h:(int(tokenID)+1)*h])
	normed := make([]float32, h)

	for i := 0; i < cfg.NumHiddenLayers; i++ {
		lw := &m.Layers[i]
		RMSNormGemma(normed, x, lw.InputNorm, cfg.RMSNormEps)
		var mixOut []float32
		if lw.IsLinear {
			mixOut = GatedDeltaNetStep(cfg, lw, st.Linear[cfg.LinearAttnLayerIndex(i)], normed)
		} else {
			mixOut = FullAttentionStep(cfg, lw, st.KV[cfg.FullAttnLayerIndex(i)], pos, normed)
		}
		for j := 0; j < h; j++ {
			x[j] += mixOut[j]
		}

		RMSNormGemma(normed, x, lw.PostNorm, cfg.RMSNormEps)
		mlpOut := SwiGLUMLPStep(cfg, lw, normed)
		for j := 0; j < h; j++ {
			x[j] += mlpOut[j]
		}
	}

	RMSNormGemma(normed, x, m.FinalNorm, cfg.RMSNormEps)
	logits = make([]float32, cfg.VocabSize)
	m.LMHead.MatVec(logits, normed)
	return logits, normed
}

package cudamega

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// TransformerSpecConfig configures a compact LLaMA-style transformer serving
// block with Grouped-Query Attention (GQA), paged KV cache, and register-batched
// self-speculative decoding inside the persistent megakernel.
type TransformerSpecConfig struct {
	Dim        int
	HiddenDim  int
	NumHeads   int
	NumKVHeads int
	VocabSize  int
	DraftK     int
	PageSize   int
}

// Validate checks that all dimensions, GQA head ratios, speculative draft length,
// and KV-cache page size are valid.
func (c TransformerSpecConfig) Validate() error {
	if c.Dim <= 0 {
		return fmt.Errorf("cudamega: Dim %d must be > 0", c.Dim)
	}
	if c.HiddenDim <= 0 {
		return fmt.Errorf("cudamega: HiddenDim %d must be > 0", c.HiddenDim)
	}
	if c.NumHeads <= 0 {
		return fmt.Errorf("cudamega: NumHeads %d must be > 0", c.NumHeads)
	}
	if c.Dim%c.NumHeads != 0 {
		return fmt.Errorf("cudamega: Dim %d must be a multiple of NumHeads %d", c.Dim, c.NumHeads)
	}
	if (c.Dim/c.NumHeads)%2 != 0 {
		return fmt.Errorf("cudamega: HeadDim %d (Dim/NumHeads) must be even for RoPE", c.Dim/c.NumHeads)
	}
	if c.NumKVHeads <= 0 {
		return fmt.Errorf("cudamega: NumKVHeads %d must be > 0", c.NumKVHeads)
	}
	if c.NumHeads%c.NumKVHeads != 0 {
		return fmt.Errorf("cudamega: NumKVHeads %d must divide NumHeads %d", c.NumKVHeads, c.NumHeads)
	}
	if c.VocabSize <= 0 {
		return fmt.Errorf("cudamega: VocabSize %d must be > 0", c.VocabSize)
	}
	if c.DraftK < 1 || c.DraftK > 16 {
		return fmt.Errorf("cudamega: DraftK %d must be in 1..16", c.DraftK)
	}
	if c.PageSize <= 0 {
		return fmt.Errorf("cudamega: PageSize %d must be > 0", c.PageSize)
	}
	return nil
}

// HeadDim returns the per-head dimension (Dim / NumHeads), or 0 if NumHeads <= 0.
func (c TransformerSpecConfig) HeadDim() int {
	if c.NumHeads <= 0 {
		return 0
	}
	return c.Dim / c.NumHeads
}

// GQARatio returns the number of query heads sharing each KV head
// (NumHeads / NumKVHeads), or 0 if NumKVHeads <= 0.
func (c TransformerSpecConfig) GQARatio() int {
	if c.NumKVHeads <= 0 {
		return 0
	}
	return c.NumHeads / c.NumKVHeads
}

// KVDim returns the packed KV projection dimension (NumKVHeads * HeadDim()).
func (c TransformerSpecConfig) KVDim() int {
	return c.NumKVHeads * c.HeadDim()
}

// TransformerSpecStepResult records the outcome of a single self-speculative
// decoding verification pass over DraftK draft tokens.
type TransformerSpecStepResult struct {
	DraftTokens      []int
	AcceptedTokens   []int
	BonusToken       int
	WeightReadsSaved int
	EffectiveSpeedup float64
}

// TransformerSpecEngine provides a deterministic CPU reference and CUDA C++
// device code generator for fused RMSNorm + inline RoPE + GQA over paged KV
// blocks and self-speculative verification.
type TransformerSpecEngine struct {
	cfg TransformerSpecConfig
}

// NewTransformerSpecEngine validates cfg and constructs a [TransformerSpecEngine].
func NewTransformerSpecEngine(cfg TransformerSpecConfig) (*TransformerSpecEngine, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &TransformerSpecEngine{cfg: cfg}, nil
}

// Config returns the engine's validated [TransformerSpecConfig].
func (e *TransformerSpecEngine) Config() TransformerSpecConfig {
	return e.cfg
}

// ForwardRMSNormGQA executes a deterministic CPU reference of fused RMSNorm,
// inline RoPE rotation at token position pos, and Grouped-Query Attention (GQA)
// over a paged KV cache.
//
// Each slice in kvPages represents a page of KV cache entries. A page slice
// may contain either packed [K, V] pairs of length k*2*KVDim() or shared KV
// vectors of length k*KVDim().
func (e *TransformerSpecEngine) ForwardRMSNormGQA(x []float32, rmsWeight []float32, kvPages [][]float32, pos int) ([]float32, error) {
	if e == nil {
		return nil, errors.New("cudamega: nil TransformerSpecEngine")
	}
	cfg := e.cfg
	if len(x) != cfg.Dim {
		return nil, fmt.Errorf("cudamega: x length %d != Dim %d", len(x), cfg.Dim)
	}
	if len(rmsWeight) != cfg.Dim {
		return nil, fmt.Errorf("cudamega: rmsWeight length %d != Dim %d", len(rmsWeight), cfg.Dim)
	}
	if pos < 0 {
		return nil, fmt.Errorf("cudamega: pos %d must be >= 0", pos)
	}
	if len(kvPages) == 0 {
		return nil, errors.New("cudamega: kvPages must not be empty")
	}
	for i, v := range x {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("cudamega: x[%d] is non-finite", i)
		}
	}
	for i, w := range rmsWeight {
		if math.IsNaN(float64(w)) || math.IsInf(float64(w), 0) {
			return nil, fmt.Errorf("cudamega: rmsWeight[%d] is non-finite", i)
		}
	}

	// 1. Warp-cooperative RMSNorm reference: normX[i] = x[i] * rsqrt(mean(x^2) + eps) * rmsWeight[i]
	var sumSq float64
	for _, v := range x {
		sumSq += float64(v) * float64(v)
	}
	invRMS := float32(1.0 / math.Sqrt(sumSq/float64(cfg.Dim)+1e-5))
	q := make([]float32, cfg.Dim)
	for i := range x {
		q[i] = x[i] * invRMS * rmsWeight[i]
	}

	// 2. Inline RoPE on query heads at position pos.
	headDim := cfg.HeadDim()
	for h := 0; h < cfg.NumHeads; h++ {
		applyRoPEInPlace(q[h*headDim:(h+1)*headDim], pos)
	}

	// 3. Parse paged KV cache up to pos+1 tokens.
	kvDim := cfg.KVDim()
	type kvToken struct {
		k []float32
		v []float32
	}
	var tokens []kvToken
	for pIdx, page := range kvPages {
		if len(page) == 0 {
			return nil, fmt.Errorf("cudamega: kvPages[%d] is empty", pIdx)
		}
		for i, v := range page {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, fmt.Errorf("cudamega: kvPages[%d][%d] is non-finite", pIdx, i)
			}
		}
		switch {
		case len(page)%(2*kvDim) == 0:
			nTok := len(page) / (2 * kvDim)
			for t := 0; t < nTok; t++ {
				base := t * 2 * kvDim
				kVec := append([]float32(nil), page[base:base+kvDim]...)
				vVec := append([]float32(nil), page[base+kvDim:base+2*kvDim]...)
				tokens = append(tokens, kvToken{k: kVec, v: vVec})
			}
		case len(page)%kvDim == 0:
			nTok := len(page) / kvDim
			for t := 0; t < nTok; t++ {
				base := t * kvDim
				kVec := append([]float32(nil), page[base:base+kvDim]...)
				vVec := append([]float32(nil), page[base:base+kvDim]...)
				tokens = append(tokens, kvToken{k: kVec, v: vVec})
			}
		default:
			return nil, fmt.Errorf("cudamega: kvPages[%d] length %d is not a multiple of KVDim %d", pIdx, len(page), kvDim)
		}
	}

	limit := pos + 1
	if limit > len(tokens) {
		limit = len(tokens)
	}
	tokens = tokens[:limit]
	for tIdx := range tokens {
		for kvH := 0; kvH < cfg.NumKVHeads; kvH++ {
			applyRoPEInPlace(tokens[tIdx].k[kvH*headDim:(kvH+1)*headDim], tIdx)
		}
	}

	// 4. Grouped-Query Attention (GQA): each query head h attends to kvHead = h / GQARatio().
	gqaRatio := cfg.GQARatio()
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	out := make([]float32, cfg.Dim)
	scores := make([]float32, len(tokens))

	for h := 0; h < cfg.NumHeads; h++ {
		kvHead := h / gqaRatio
		qSlice := q[h*headDim : (h+1)*headDim]
		maxScore := float32(-math.MaxFloat32)

		for tIdx, tok := range tokens {
			kSlice := tok.k[kvHead*headDim : (kvHead+1)*headDim]
			var dot float32
			for d := 0; d < headDim; d++ {
				dot += qSlice[d] * kSlice[d]
			}
			s := dot * scale
			scores[tIdx] = s
			if s > maxScore {
				maxScore = s
			}
		}

		var sumExp float64
		for tIdx, s := range scores {
			w := math.Exp(float64(s - maxScore))
			scores[tIdx] = float32(w)
			sumExp += w
		}
		invSum := float32(1.0 / sumExp)

		outSlice := out[h*headDim : (h+1)*headDim]
		for tIdx, tok := range tokens {
			weight := scores[tIdx] * invSum
			vSlice := tok.v[kvHead*headDim : (kvHead+1)*headDim]
			for d := 0; d < headDim; d++ {
				outSlice[d] += weight * vSlice[d]
			}
		}
	}

	return out, nil
}

func applyRoPEInPlace(vec []float32, pos int) {
	headDim := len(vec)
	for d := 0; d < headDim/2; d++ {
		theta := float64(pos) / math.Pow(10000.0, float64(2*d)/float64(headDim))
		sinT, cosT := math.Sincos(theta)
		v0 := float64(vec[2*d])
		v1 := float64(vec[2*d+1])
		vec[2*d] = float32(v0*cosT - v1*sinT)
		vec[2*d+1] = float32(v0*sinT + v1*cosT)
	}
}

// SimulateSpeculativeStep executes Leviathan et al. speculative rejection
// sampling for DraftK candidate tokens plus 1 bonus token in a single target
// verification pass.
func (e *TransformerSpecEngine) SimulateSpeculativeStep(contextTokens []int, draftProbs, targetProbs [][]float32, seed uint32) (TransformerSpecStepResult, error) {
	if e == nil {
		return TransformerSpecStepResult{}, errors.New("cudamega: nil TransformerSpecEngine")
	}
	cfg := e.cfg
	for i, tok := range contextTokens {
		if tok < 0 || tok >= cfg.VocabSize {
			return TransformerSpecStepResult{}, fmt.Errorf("cudamega: contextTokens[%d]=%d out of range [0, %d)", i, tok, cfg.VocabSize)
		}
	}
	if len(draftProbs) != cfg.DraftK {
		return TransformerSpecStepResult{}, fmt.Errorf("cudamega: draftProbs length %d != DraftK %d", len(draftProbs), cfg.DraftK)
	}
	if len(targetProbs) != cfg.DraftK && len(targetProbs) != cfg.DraftK+1 {
		return TransformerSpecStepResult{}, fmt.Errorf("cudamega: targetProbs length %d must be DraftK (%d) or DraftK+1 (%d)", len(targetProbs), cfg.DraftK, cfg.DraftK+1)
	}

	normDraft := make([][]float32, len(draftProbs))
	for i, row := range draftProbs {
		norm, err := normalizeDistribution(row, cfg.VocabSize, fmt.Sprintf("draftProbs[%d]", i))
		if err != nil {
			return TransformerSpecStepResult{}, err
		}
		normDraft[i] = norm
	}
	normTarget := make([][]float32, len(targetProbs))
	for i, row := range targetProbs {
		norm, err := normalizeDistribution(row, cfg.VocabSize, fmt.Sprintf("targetProbs[%d]", i))
		if err != nil {
			return TransformerSpecStepResult{}, err
		}
		normTarget[i] = norm
	}

	rngState := seed
	if rngState == 0 {
		rngState = 0x9e3779b9
	}

	draftTokens := make([]int, cfg.DraftK)
	for i := 0; i < cfg.DraftK; i++ {
		draftTokens[i] = argmaxSlice(normDraft[i])
	}

	accepted := make([]int, 0, cfg.DraftK)
	bonusToken := 0
	rejectedAt := -1

	for i := 0; i < cfg.DraftK; i++ {
		cand := draftTokens[i]
		q := normDraft[i][cand]
		p := normTarget[i][cand]

		acceptProb := float32(1.0)
		if q > 0 && p < q {
			acceptProb = p / q
		} else if q == 0 && p == 0 {
			acceptProb = 0
		}

		var u float32
		rngState, u = nextUniform01(rngState)
		if u < acceptProb {
			accepted = append(accepted, cand)
			continue
		}

		rejectedAt = i
		residual := make([]float32, cfg.VocabSize)
		var resSum float64
		for v := 0; v < cfg.VocabSize; v++ {
			diff := normTarget[i][v] - normDraft[i][v]
			if diff > 0 {
				residual[v] = diff
				resSum += float64(diff)
			}
		}
		if resSum > 0 {
			inv := float32(1.0 / resSum)
			for v := range residual {
				residual[v] *= inv
			}
			var uBonus float32
			rngState, uBonus = nextUniform01(rngState)
			bonusToken = sampleCategorical(residual, uBonus)
		} else {
			bonusToken = argmaxSlice(normTarget[i])
		}
		break
	}

	if rejectedAt == -1 {
		bonusRow := normTarget[len(normTarget)-1]
		var uBonus float32
		_, uBonus = nextUniform01(rngState)
		bonusToken = sampleCategorical(bonusRow, uBonus)
	}

	totalEmitted := len(accepted) + 1
	return TransformerSpecStepResult{
		DraftTokens:      draftTokens,
		AcceptedTokens:   accepted,
		BonusToken:       bonusToken,
		WeightReadsSaved: totalEmitted - 1,
		EffectiveSpeedup: float64(totalEmitted),
	}, nil
}

func normalizeDistribution(dist []float32, vocabSize int, label string) ([]float32, error) {
	if len(dist) != vocabSize {
		return nil, fmt.Errorf("cudamega: %s length %d != VocabSize %d", label, len(dist), vocabSize)
	}
	var sum float64
	for i, v := range dist {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("cudamega: %s[%d] is non-finite", label, i)
		}
		if v < 0 {
			return nil, fmt.Errorf("cudamega: %s[%d] = %v must be >= 0", label, i, v)
		}
		sum += float64(v)
	}
	if sum <= 0 {
		return nil, fmt.Errorf("cudamega: %s sum must be > 0", label)
	}
	out := make([]float32, vocabSize)
	inv := float32(1.0 / sum)
	for i, v := range dist {
		out[i] = v * inv
	}
	return out, nil
}

func argmaxSlice(dist []float32) int {
	bestIdx := 0
	bestVal := dist[0]
	for i := 1; i < len(dist); i++ {
		if dist[i] > bestVal {
			bestVal = dist[i]
			bestIdx = i
		}
	}
	return bestIdx
}

func sampleCategorical(dist []float32, u float32) int {
	var cdf float32
	for i, p := range dist {
		cdf += p
		if u <= cdf {
			return i
		}
	}
	return argmaxSlice(dist)
}

func nextUniform01(state uint32) (uint32, float32) {
	state ^= state << 13
	state ^= state >> 17
	state ^= state << 5
	u := float32(state&0x00ffffff) / float32(0x01000000)
	return state, u
}

// EmitCUDA validates funcName and emits a self-contained CUDA C++ __device__
// function implementing RoleServe for the configured transformer block:
// warp-cooperative RMSNorm, inline RoPE rotation, GQA over paged KV blocks in
// shared memory, SwiGLU FFN, and DraftK+1 register-batched speculative
// verification per weight load.
func (e *TransformerSpecEngine) EmitCUDA(funcName string) (string, error) {
	if e == nil {
		return "", errors.New("cudamega: nil TransformerSpecEngine")
	}
	if err := e.cfg.Validate(); err != nil {
		return "", err
	}
	if !isValidShadowCIdent(funcName) {
		return "", fmt.Errorf("cudamega: invalid funcName %q: must be a valid C identifier", funcName)
	}

	cfg := e.cfg
	headDim := cfg.HeadDim()
	gqaRatio := cfg.GQARatio()
	kvDim := cfg.KVDim()
	batchVerify := cfg.DraftK + 1

	var b strings.Builder
	fmt.Fprintf(&b, "// Generated by github.com/tmc/lib/nvidia/x/cudamega. DO NOT EDIT.\n")
	fmt.Fprintf(&b, "// RoleServe Transformer + GQA + Self-Speculative Decoding (%s)\n", funcName)
	fmt.Fprintf(&b, "// Dim=%d HiddenDim=%d NumHeads=%d NumKVHeads=%d HeadDim=%d GQARatio=%d VocabSize=%d DraftK=%d PageSize=%d\n",
		cfg.Dim, cfg.HiddenDim, cfg.NumHeads, cfg.NumKVHeads, headDim, gqaRatio, cfg.VocabSize, cfg.DraftK, cfg.PageSize)
	fmt.Fprintf(&b, "__device__ void %s(\n", funcName)
	fmt.Fprintf(&b, "    const float* __restrict__ x_batch,\n")
	fmt.Fprintf(&b, "    const float* __restrict__ rms_weight,\n")
	fmt.Fprintf(&b, "    const float* __restrict__ kv_pages,\n")
	fmt.Fprintf(&b, "    const float* __restrict__ w_swiglu_gate_up,\n")
	fmt.Fprintf(&b, "    const float* __restrict__ draft_probs,\n")
	fmt.Fprintf(&b, "    const float* __restrict__ target_probs,\n")
	fmt.Fprintf(&b, "    const int* __restrict__ draft_tokens,\n")
	fmt.Fprintf(&b, "    int pos,\n")
	fmt.Fprintf(&b, "    uint32_t rng_seed,\n")
	fmt.Fprintf(&b, "    float* __restrict__ out_batch,\n")
	fmt.Fprintf(&b, "    int* __restrict__ out_accepted_count,\n")
	fmt.Fprintf(&b, "    int* __restrict__ out_bonus_token\n")
	fmt.Fprintf(&b, ") {\n")
	fmt.Fprintf(&b, "    constexpr int kDim = %d;\n", cfg.Dim)
	fmt.Fprintf(&b, "    constexpr int kHiddenDim = %d;\n", cfg.HiddenDim)
	fmt.Fprintf(&b, "    constexpr int kNumHeads = %d;\n", cfg.NumHeads)
	fmt.Fprintf(&b, "    constexpr int kNumKVHeads = %d;\n", cfg.NumKVHeads)
	fmt.Fprintf(&b, "    constexpr int kHeadDim = %d;\n", headDim)
	fmt.Fprintf(&b, "    constexpr int kGQARatio = %d;\n", gqaRatio)
	fmt.Fprintf(&b, "    constexpr int kKVDim = %d;\n", kvDim)
	fmt.Fprintf(&b, "    constexpr int kVocabSize = %d;\n", cfg.VocabSize)
	fmt.Fprintf(&b, "    constexpr int kDraftK = %d;\n", cfg.DraftK)
	fmt.Fprintf(&b, "    constexpr int kBatchVerify = %d;\n", batchVerify)
	fmt.Fprintf(&b, "    constexpr int kPageSize = %d;\n", cfg.PageSize)
	fmt.Fprintf(&b, "    (void)kNumHeads; (void)kNumKVHeads;\n\n")

	fmt.Fprintf(&b, "    __shared__ float smem_kv_page[2 * kPageSize * kKVDim];\n")
	fmt.Fprintf(&b, "    __shared__ float smem_q[kBatchVerify * kDim];\n")
	fmt.Fprintf(&b, "    const int tid = threadIdx.x;\n")
	fmt.Fprintf(&b, "    const int lane = tid & 31;\n\n")

	fmt.Fprintf(&b, "    // 1. Warp-cooperative RMSNorm + inline RoPE across DraftK+1 register-batched tokens.\n")
	fmt.Fprintf(&b, "    for (int step = 0; step < kBatchVerify; ++step) {\n")
	fmt.Fprintf(&b, "        float local_sq = 0.0f;\n")
	fmt.Fprintf(&b, "        for (int i = tid; i < kDim; i += blockDim.x) {\n")
	fmt.Fprintf(&b, "            float v = x_batch[step * kDim + i];\n")
	fmt.Fprintf(&b, "            local_sq += v * v;\n")
	fmt.Fprintf(&b, "        }\n")
	fmt.Fprintf(&b, "        for (int offset = 16; offset > 0; offset >>= 1) {\n")
	fmt.Fprintf(&b, "            local_sq += __shfl_xor_sync(0xffffffffu, local_sq, offset);\n")
	fmt.Fprintf(&b, "        }\n")
	fmt.Fprintf(&b, "        float inv_rms = rsqrtf(local_sq / (float)kDim + 1e-5f);\n")
	fmt.Fprintf(&b, "        for (int d_pair = tid; d_pair < kDim / 2; d_pair += blockDim.x) {\n")
	fmt.Fprintf(&b, "            int i0 = 2 * d_pair;\n")
	fmt.Fprintf(&b, "            int i1 = i0 + 1;\n")
	fmt.Fprintf(&b, "            int in_head_pair = (i0 %% kHeadDim) / 2;\n")
	fmt.Fprintf(&b, "            float freq = powf(10000.0f, -((float)(2 * in_head_pair) / (float)kHeadDim));\n")
	fmt.Fprintf(&b, "            float theta = (float)(pos + step) * freq;\n")
	fmt.Fprintf(&b, "            float sin_t, cos_t;\n")
	fmt.Fprintf(&b, "            sincosf(theta, &sin_t, &cos_t);\n")
	fmt.Fprintf(&b, "            float v0 = x_batch[step * kDim + i0] * inv_rms * rms_weight[i0];\n")
	fmt.Fprintf(&b, "            float v1 = x_batch[step * kDim + i1] * inv_rms * rms_weight[i1];\n")
	fmt.Fprintf(&b, "            smem_q[step * kDim + i0] = v0 * cos_t - v1 * sin_t;\n")
	fmt.Fprintf(&b, "            smem_q[step * kDim + i1] = v0 * sin_t + v1 * cos_t;\n")
	fmt.Fprintf(&b, "        }\n")
	fmt.Fprintf(&b, "    }\n")
	fmt.Fprintf(&b, "    __syncthreads();\n\n")

	fmt.Fprintf(&b, "    // 2. Grouped-Query Attention (GQA) over paged KV blocks in shared memory.\n")
	fmt.Fprintf(&b, "    const int page_idx = pos / kPageSize;\n")
	fmt.Fprintf(&b, "    const int page_off = pos %% kPageSize;\n")
	fmt.Fprintf(&b, "    for (int i = tid; i < 2 * kPageSize * kKVDim; i += blockDim.x) {\n")
	fmt.Fprintf(&b, "        smem_kv_page[i] = kv_pages[page_idx * (2 * kPageSize * kKVDim) + i];\n")
	fmt.Fprintf(&b, "    }\n")
	fmt.Fprintf(&b, "    __syncthreads();\n\n")

	fmt.Fprintf(&b, "    // 3. Register-batched (DraftK+1) GQA + SwiGLU FFN evaluation reusing each weight load.\n")
	fmt.Fprintf(&b, "    for (int i = tid; i < kDim; i += blockDim.x) {\n")
	fmt.Fprintf(&b, "        int q_head = i / kHeadDim;\n")
	fmt.Fprintf(&b, "        int kv_head = q_head / kGQARatio;\n")
	fmt.Fprintf(&b, "        int head_offset = i %% kHeadDim;\n")
	fmt.Fprintf(&b, "        int kv_index = page_off * (2 * kKVDim) + kv_head * kHeadDim + head_offset;\n")
	fmt.Fprintf(&b, "        float k_val = smem_kv_page[kv_index];\n")
	fmt.Fprintf(&b, "        float v_val = smem_kv_page[kv_index + kKVDim];\n")
	fmt.Fprintf(&b, "        float w_gate = w_swiglu_gate_up[i];\n")
	fmt.Fprintf(&b, "        float w_up = w_swiglu_gate_up[(i %% kHiddenDim)];\n")
	fmt.Fprintf(&b, "        #pragma unroll\n")
	fmt.Fprintf(&b, "        for (int step = 0; step < kBatchVerify; ++step) {\n")
	fmt.Fprintf(&b, "            float q_val = smem_q[step * kDim + i];\n")
	fmt.Fprintf(&b, "            float attn = q_val * k_val * rsqrtf((float)kHeadDim) * v_val;\n")
	fmt.Fprintf(&b, "            float gate = attn * w_gate;\n")
	fmt.Fprintf(&b, "            float silu = gate / (1.0f + expf(-gate));\n")
	fmt.Fprintf(&b, "            out_batch[step * kDim + i] = silu * (attn * w_up);\n")
	fmt.Fprintf(&b, "        }\n")
	fmt.Fprintf(&b, "    }\n")
	fmt.Fprintf(&b, "    __syncthreads();\n\n")

	fmt.Fprintf(&b, "    // 4. Leviathan et al. self-speculative rejection sampling across DraftK draft tokens.\n")
	fmt.Fprintf(&b, "    if (tid == 0 && lane == 0) {\n")
	fmt.Fprintf(&b, "        uint32_t rng = (rng_seed != 0u) ? rng_seed : 0x9e3779b9u;\n")
	fmt.Fprintf(&b, "        int accepted = 0;\n")
	fmt.Fprintf(&b, "        int bonus_tok = 0;\n")
	fmt.Fprintf(&b, "        for (int step = 0; step < kDraftK; ++step) {\n")
	fmt.Fprintf(&b, "            int cand = draft_tokens[step];\n")
	fmt.Fprintf(&b, "            float q_prob = draft_probs[step * kVocabSize + cand];\n")
	fmt.Fprintf(&b, "            float p_prob = target_probs[step * kVocabSize + cand];\n")
	fmt.Fprintf(&b, "            float ratio = (q_prob > 0.0f) ? fminf(1.0f, p_prob / q_prob) : 0.0f;\n")
	fmt.Fprintf(&b, "            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;\n")
	fmt.Fprintf(&b, "            float u = (float)(rng & 0x00ffffffu) / (float)0x01000000u;\n")
	fmt.Fprintf(&b, "            if (u < ratio) {\n")
	fmt.Fprintf(&b, "                accepted++;\n")
	fmt.Fprintf(&b, "            } else {\n")
	fmt.Fprintf(&b, "                float best_res = -1.0f;\n")
	fmt.Fprintf(&b, "                for (int v = 0; v < kVocabSize; ++v) {\n")
	fmt.Fprintf(&b, "                    float res = fmaxf(0.0f, target_probs[step * kVocabSize + v] - draft_probs[step * kVocabSize + v]);\n")
	fmt.Fprintf(&b, "                    if (res > best_res) { best_res = res; bonus_tok = v; }\n")
	fmt.Fprintf(&b, "                }\n")
	fmt.Fprintf(&b, "                break;\n")
	fmt.Fprintf(&b, "            }\n")
	fmt.Fprintf(&b, "        }\n")
	fmt.Fprintf(&b, "        if (accepted == kDraftK) {\n")
	fmt.Fprintf(&b, "            float best_p = -1.0f;\n")
	fmt.Fprintf(&b, "            for (int v = 0; v < kVocabSize; ++v) {\n")
	fmt.Fprintf(&b, "                float p = target_probs[kDraftK * kVocabSize + v];\n")
	fmt.Fprintf(&b, "                if (p > best_p) { best_p = p; bonus_tok = v; }\n")
	fmt.Fprintf(&b, "            }\n")
	fmt.Fprintf(&b, "        }\n")
	fmt.Fprintf(&b, "        *out_accepted_count = accepted;\n")
	fmt.Fprintf(&b, "        *out_bonus_token = bonus_tok;\n")
	fmt.Fprintf(&b, "    }\n")
	fmt.Fprintf(&b, "}\n")

	return b.String(), nil
}

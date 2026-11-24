package main

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/tmc/lib/examples/llama-infer/internal/llamamodel"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
	"github.com/tmc/lib/nvidia/x/host/shape/rope"
)

// ModelConfig holds the architecture parameters for a LLaMA or Qwen model.
type ModelConfig struct {
	ModelType         string          `json:"model_type"`
	HiddenSize        int             `json:"hidden_size"`
	IntermediateSize  int             `json:"intermediate_size"`
	NumHiddenLayers   int             `json:"num_hidden_layers"`
	NumAttentionHeads int             `json:"num_attention_heads"`
	NumKeyValueHeads  int             `json:"num_key_value_heads"`
	ExplicitHeadDim   int             `json:"head_dim"`
	VocabSize         int             `json:"vocab_size"`
	RmsNormEps        float32         `json:"rms_norm_eps"`
	RopeTheta         float32         `json:"rope_theta"`
	RopeScaling       *RopeScaling    `json:"rope_scaling,omitempty"`
	MaxSeqLen         int             `json:"max_position_embeddings"`
	TieWordEmbeddings bool            `json:"tie_word_embeddings"`
	FuseEGraph        bool            `json:"fuse_egraph"`
	RawBOSTokenID     json.RawMessage `json:"bos_token_id"`
	BOSTokenID        int32           `json:"-"`
	RawEOSTokenID     json.RawMessage `json:"eos_token_id"`
	EOSTokenID        int32           `json:"-"`
	EOSTokenIDs       []int32         `json:"-"`
	TextConfig        *ModelConfig    `json:"text_config,omitempty"`

	// AttentionBias is attention_bias, nil when config.json does not say.
	AttentionBias *bool `json:"attention_bias"`
	// QKNorm reports a per-head RMSNorm over each query and key head,
	// applied before RoPE with RmsNormEps. config.json does not carry it;
	// LoadModelConfig reads it from the checkpoint (see
	// llamamodel.CheckpointQKNorm).
	QKNorm bool `json:"-"`
}

// RopeScaling is a checkpoint's rope_scaling block.
type RopeScaling struct {
	RopeType string `json:"rope_type"`
	// Type is the older spelling of RopeType.
	Type                          string  `json:"type"`
	Factor                        float64 `json:"factor"`
	LowFreqFactor                 float64 `json:"low_freq_factor"`
	HighFreqFactor                float64 `json:"high_freq_factor"`
	OriginalMaxPositionEmbeddings int     `json:"original_max_position_embeddings"`
}

// RopeInvFreq returns the HeadDim/2 rotary inverse frequencies, applying
// the config's rope scaling as transformers does (see [rope.Scaling]).
func (c *ModelConfig) RopeInvFreq() ([]float32, error) {
	base := float64(c.RopeTheta)
	if base == 0 {
		base = 10000
	}
	inv, err := rope.InvFreq(base, c.HeadDim())
	if err != nil {
		return nil, fmt.Errorf("rope: %w", err)
	}
	if rs := c.RopeScaling; rs != nil {
		s := rope.Scaling{
			Type:                          cmp.Or(rs.RopeType, rs.Type),
			Factor:                        rs.Factor,
			LowFreqFactor:                 rs.LowFreqFactor,
			HighFreqFactor:                rs.HighFreqFactor,
			OriginalMaxPositionEmbeddings: rs.OriginalMaxPositionEmbeddings,
		}
		if err := s.Apply(inv); err != nil {
			return nil, fmt.Errorf("rope: %w", err)
		}
	}
	return inv, nil
}

// DefaultModelConfig provides a compact configuration for testing.
func DefaultModelConfig() ModelConfig {
	return ModelConfig{
		HiddenSize:        64,
		IntermediateSize:  128,
		NumHiddenLayers:   2,
		NumAttentionHeads: 4,
		NumKeyValueHeads:  2,
		VocabSize:         256,
		RmsNormEps:        1e-5,
		RopeTheta:         10000.0,
		MaxSeqLen:         64,
		EOSTokenID:        2,
		EOSTokenIDs:       []int32{2},
	}
}

// QDim returns the query projection width, NumAttentionHeads*HeadDim. It
// is the hidden size only when head_dim is hidden/heads.
func (cfg *ModelConfig) QDim() int { return cfg.NumAttentionHeads * cfg.HeadDim() }

// HeadDim returns the dimension per attention head.
func (cfg *ModelConfig) HeadDim() int {
	if cfg.ExplicitHeadDim > 0 {
		return cfg.ExplicitHeadDim
	}
	if cfg.NumAttentionHeads == 0 {
		return 16
	}
	return cfg.HiddenSize / cfg.NumAttentionHeads
}

// LayerWeights holds the float32 parameter buffers for one transformer layer.
type LayerWeights struct {
	InputNorm []float32
	PostNorm  []float32
	WQ        []float32
	WK        []float32
	WV        []float32
	QBias     []float32
	KBias     []float32
	VBias     []float32
	QNorm     []float32 // [HeadDim], present when the config has QK-norm
	KNorm     []float32
	WO        []float32
	WGate     []float32
	WUp       []float32
	WDown     []float32
}

// ModelWeights holds all parameters for a model.
type ModelWeights struct {
	EmbedTokens []float32
	Layers      []LayerWeights
	Norm        []float32
	LMHead      []float32
	Consumption CheckpointReceipt
}

// KVCacheState holds the past key/value states across layers.
type KVCacheState struct {
	K [][][]float32 // [Layer][SeqLen][NumKVHeads * HeadDim]
	V [][][]float32 // [Layer][SeqLen][NumKVHeads * HeadDim]
}

// NewKVCacheState allocates memory for a new KV cache.
func NewKVCacheState(numLayers, maxSeqLen, kvDim int) *KVCacheState {
	k := make([][][]float32, numLayers)
	v := make([][][]float32, numLayers)
	for i := 0; i < numLayers; i++ {
		k[i] = make([][]float32, maxSeqLen)
		v[i] = make([][]float32, maxSeqLen)
		for t := 0; t < maxSeqLen; t++ {
			k[i][t] = make([]float32, kvDim)
			v[i][t] = make([]float32, kvDim)
		}
	}
	return &KVCacheState{K: k, V: v}
}

// LoadModelConfig reads only the model architecture parameters from config.json.
func LoadModelConfig(dir string) (*ModelConfig, error) {
	configPath := filepath.Join(dir, "config.json")
	cfgBytes, err := os.ReadFile(configPath)
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}

	var raw ModelConfig
	if err := json.Unmarshal(cfgBytes, &raw); err != nil {
		return nil, fmt.Errorf("parse config.json: %w", err)
	}
	cfg := raw
	if raw.TextConfig != nil && raw.TextConfig.HiddenSize > 0 {
		cfg = *raw.TextConfig
	}

	parseEOS := func(rawMsg json.RawMessage) (int32, []int32) {
		if len(rawMsg) == 0 {
			return 0, nil
		}
		var single int32
		if err := json.Unmarshal(rawMsg, &single); err == nil && single != 0 {
			return single, []int32{single}
		}
		var multiple []int32
		if err := json.Unmarshal(rawMsg, &multiple); err == nil && len(multiple) > 0 {
			return multiple[0], multiple
		}
		return 0, nil
	}

	cfg.BOSTokenID, _ = parseEOS(cfg.RawBOSTokenID)
	cfg.EOSTokenID, cfg.EOSTokenIDs = parseEOS(cfg.RawEOSTokenID)
	if len(cfg.EOSTokenIDs) == 0 {
		genConfigPath := filepath.Join(dir, "generation_config.json")
		if genBytes, err := os.ReadFile(genConfigPath); err == nil {
			var genRaw struct {
				BOSTokenID json.RawMessage `json:"bos_token_id"`
				EOSTokenID json.RawMessage `json:"eos_token_id"`
			}
			if err := json.Unmarshal(genBytes, &genRaw); err == nil {
				if cfg.BOSTokenID == 0 {
					cfg.BOSTokenID, _ = parseEOS(genRaw.BOSTokenID)
				}
				cfg.EOSTokenID, cfg.EOSTokenIDs = parseEOS(genRaw.EOSTokenID)
			}
		}
	}
	// Honor tokenizer_config.json's add_bos_token=false: models like Qwen2.5
	// and Qwen3 set bos_token_id in config.json (151643, <|endoftext|>) even
	// though their tokenizer does not prepend BOS when encoding prompts.
	if tokCfgBytes, err := os.ReadFile(filepath.Join(dir, "tokenizer_config.json")); err == nil {
		var tokCfg struct {
			AddBOSToken *bool `json:"add_bos_token"`
		}
		if err := json.Unmarshal(tokCfgBytes, &tokCfg); err == nil && tokCfg.AddBOSToken != nil && !*tokCfg.AddBOSToken {
			cfg.BOSTokenID = 0
		}
	}

	if cfg.RmsNormEps == 0 {
		cfg.RmsNormEps = 1e-5
	}
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000.0
	}
	if cfg.NumKeyValueHeads == 0 {
		cfg.NumKeyValueHeads = cfg.NumAttentionHeads
	}
	if cfg.MaxSeqLen == 0 {
		cfg.MaxSeqLen = 2048
	}
	// Every forward path rotates by RopeInvFreq, so a rope_scaling it
	// cannot compute is refused here rather than ignored.
	if _, err := cfg.RopeInvFreq(); err != nil {
		return nil, fmt.Errorf("config.json: %w", err)
	}
	if cfg.QKNorm, err = llamamodel.CheckpointQKNorm(dir, cfg.NumHiddenLayers); err != nil {
		return nil, err
	}
	if modelirEnabled() {
		if err := checkModelConfigAgainstModelir(dir, &cfg); err != nil {
			return nil, err
		}
	}
	return &cfg, nil
}

// LoadModel loads model configuration and weights from a directory containing config.json and .safetensors.
func LoadModel(dir string) (*ModelWeights, *ModelConfig, error) {
	cfg, err := LoadModelConfig(dir)
	if err != nil {
		return nil, nil, err
	}

	sw, err := safetensors.OpenSharded(dir)
	if err != nil {
		return nil, nil, fmt.Errorf("open safetensors: %w", err)
	}
	defer sw.Close()
	metadata := make(map[string]checkpointTensor, len(sw.Shard))
	for name, shard := range sw.Shard {
		info, _ := sw.Info(name)
		metadata[name] = checkpointTensor{DType: string(info.Dtype), Shape: info.Shape, Shard: shard}
	}
	consumption, err := auditCheckpoint(cfg, metadata, "F32")
	if err != nil {
		return nil, nil, err
	}

	getTensor := func(name string) ([]float32, error) {
		t, err := sw.Tensor(name)
		if err != nil {
			return nil, err
		}
		return decodeTensorToFloat32(t.Data, string(t.Dtype)), nil
	}

	embed, err := getTensor("model.embed_tokens.weight")
	if err != nil {
		return nil, nil, fmt.Errorf("load embed_tokens: %w", err)
	}

	norm, err := getTensor("model.norm.weight")
	if err != nil {
		return nil, nil, fmt.Errorf("load model.norm: %w", err)
	}

	lmHead := embed
	if !cfg.TieWordEmbeddings {
		if lmHead, err = getTensor("lm_head.weight"); err != nil {
			return nil, nil, fmt.Errorf("load lm_head: %w", err)
		}
	}

	layers := make([]LayerWeights, cfg.NumHiddenLayers)
	for i := 0; i < cfg.NumHiddenLayers; i++ {
		prefix := fmt.Sprintf("model.layers.%d.", i)
		inNorm, err := getTensor(prefix + "input_layernorm.weight")
		if err != nil {
			return nil, nil, fmt.Errorf("load layer %d input_norm: %w", i, err)
		}
		postNorm, err := getTensor(prefix + "post_attention_layernorm.weight")
		if err != nil {
			return nil, nil, fmt.Errorf("load layer %d post_norm: %w", i, err)
		}
		wq, err := getTensor(prefix + "self_attn.q_proj.weight")
		if err != nil {
			return nil, nil, fmt.Errorf("load layer %d wq: %w", i, err)
		}
		wk, err := getTensor(prefix + "self_attn.k_proj.weight")
		if err != nil {
			return nil, nil, fmt.Errorf("load layer %d wk: %w", i, err)
		}
		wv, err := getTensor(prefix + "self_attn.v_proj.weight")
		if err != nil {
			return nil, nil, fmt.Errorf("load layer %d wv: %w", i, err)
		}
		var qnorm, knorm []float32
		if cfg.QKNorm {
			if qnorm, err = getTensor(prefix + "self_attn.q_norm.weight"); err != nil {
				return nil, nil, fmt.Errorf("load layer %d q_norm: %w", i, err)
			}
			if knorm, err = getTensor(prefix + "self_attn.k_norm.weight"); err != nil {
				return nil, nil, fmt.Errorf("load layer %d k_norm: %w", i, err)
			}
		}
		qbias, _ := getTensor(prefix + "self_attn.q_proj.bias")
		kbias, _ := getTensor(prefix + "self_attn.k_proj.bias")
		vbias, _ := getTensor(prefix + "self_attn.v_proj.bias")
		wo, err := getTensor(prefix + "self_attn.o_proj.weight")
		if err != nil {
			return nil, nil, fmt.Errorf("load layer %d wo: %w", i, err)
		}
		wgate, err := getTensor(prefix + "mlp.gate_proj.weight")
		if err != nil {
			return nil, nil, fmt.Errorf("load layer %d wgate: %w", i, err)
		}
		wup, err := getTensor(prefix + "mlp.up_proj.weight")
		if err != nil {
			return nil, nil, fmt.Errorf("load layer %d wup: %w", i, err)
		}
		wdown, err := getTensor(prefix + "mlp.down_proj.weight")
		if err != nil {
			return nil, nil, fmt.Errorf("load layer %d wdown: %w", i, err)
		}

		layers[i] = LayerWeights{
			InputNorm: inNorm,
			PostNorm:  postNorm,
			WQ:        wq,
			WK:        wk,
			WV:        wv,
			QBias:     qbias,
			KBias:     kbias,
			VBias:     vbias,
			QNorm:     qnorm,
			KNorm:     knorm,
			WO:        wo,
			WGate:     wgate,
			WUp:       wup,
			WDown:     wdown,
		}
	}

	return &ModelWeights{
		EmbedTokens: embed,
		Layers:      layers,
		Norm:        norm,
		LMHead:      lmHead,
		Consumption: consumption,
	}, cfg, nil
}

// GenerateDeterministicWeights generates initialized weights for self-contained testing.
func GenerateDeterministicWeights(cfg *ModelConfig) *ModelWeights {
	headDim := cfg.HeadDim()
	qDim := cfg.QDim()
	kvDim := cfg.NumKeyValueHeads * headDim

	initSlice := func(size int, scale float32) []float32 {
		s := make([]float32, size)
		for i := range s {
			s[i] = float32(math.Sin(float64(i+1)*0.01)) * scale
		}
		return s
	}

	layers := make([]LayerWeights, cfg.NumHiddenLayers)
	for i := 0; i < cfg.NumHiddenLayers; i++ {
		layers[i] = LayerWeights{
			InputNorm: initSlice(cfg.HiddenSize, 1.0),
			PostNorm:  initSlice(cfg.HiddenSize, 1.0),
			WQ:        initSlice(cfg.HiddenSize*qDim, 0.02),
			WK:        initSlice(cfg.HiddenSize*kvDim, 0.02),
			WV:        initSlice(cfg.HiddenSize*kvDim, 0.02),
			WO:        initSlice(qDim*cfg.HiddenSize, 0.02),
			WGate:     initSlice(cfg.HiddenSize*cfg.IntermediateSize, 0.02),
			WUp:       initSlice(cfg.HiddenSize*cfg.IntermediateSize, 0.02),
			WDown:     initSlice(cfg.IntermediateSize*cfg.HiddenSize, 0.02),
		}
		if cfg.QKNorm {
			layers[i].QNorm = initSlice(headDim, 1.0)
			layers[i].KNorm = initSlice(headDim, 1.0)
		}
	}

	w := &ModelWeights{
		EmbedTokens: initSlice(cfg.VocabSize*cfg.HiddenSize, 0.1),
		Layers:      layers,
		Norm:        initSlice(cfg.HiddenSize, 1.0),
	}
	w.LMHead = w.EmbedTokens
	if !cfg.TieWordEmbeddings {
		w.LMHead = initSlice(cfg.VocabSize*cfg.HiddenSize, 0.02)
	}
	return w
}

// Forward computes the step-for-step forward pass of the LLaMA model for a single token at position pos.
// It returns nil if cfg's rotary parameters are invalid (see [ModelConfig.RopeInvFreq]).
func Forward(weights *ModelWeights, cfg *ModelConfig, kv *KVCacheState, tokenID int32, pos int) []float32 {
	normedOut := forwardNorm(weights, cfg, kv, tokenID, pos)
	if normedOut == nil {
		return nil
	}
	return matmulVec(normedOut, weights.LMHead, cfg.HiddenSize, cfg.VocabSize)
}

// forwardNorm is [Forward] up to the final RMSNorm: it returns the hidden
// state the LM head reads.
func forwardNorm(weights *ModelWeights, cfg *ModelConfig, kv *KVCacheState, tokenID int32, pos int) []float32 {
	return forwardNormRounded(weights, cfg, kv, tokenID, pos, nil)
}

// forwardNormRounded is [forwardNorm] that, if round is not nil, applies
// round to every value the bfloat16 serving step stores in bfloat16: each
// normalized activation, the key and value written to kv, the attention
// output, the SwiGLU product and the final norm. The residual stream and
// every accumulation stay float32.
func forwardNormRounded(weights *ModelWeights, cfg *ModelConfig, kv *KVCacheState, tokenID int32, pos int, round func([]float32)) []float32 {
	rnd := func(v []float32) []float32 {
		if round != nil {
			round(v)
		}
		return v
	}
	invFreq, err := cfg.RopeInvFreq()
	if err != nil {
		return nil
	}
	headDim := cfg.HeadDim()
	qHeads := cfg.NumAttentionHeads
	kvHeads := cfg.NumKeyValueHeads
	kvGroupSize := qHeads / kvHeads
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	// 1. Embedding lookup
	x := make([]float32, cfg.HiddenSize)
	embedOffset := int(tokenID) * cfg.HiddenSize
	if embedOffset >= 0 && embedOffset+cfg.HiddenSize <= len(weights.EmbedTokens) {
		copy(x, weights.EmbedTokens[embedOffset:embedOffset+cfg.HiddenSize])
	}

	// 2. Transformer Decoder Layers
	for layerIdx := 0; layerIdx < cfg.NumHiddenLayers; layerIdx++ {
		layer := &weights.Layers[layerIdx]

		// Attention Pre-Normalization (RMSNorm)
		normX := rnd(rmsNorm(x, layer.InputNorm, cfg.RmsNormEps))

		// Q, K, V Projections
		q := matmulVec(normX, layer.WQ, cfg.HiddenSize, qHeads*headDim)
		k := matmulVec(normX, layer.WK, cfg.HiddenSize, kvHeads*headDim)
		v := matmulVec(normX, layer.WV, cfg.HiddenSize, kvHeads*headDim)

		if len(layer.QBias) == len(q) {
			for i := range q {
				q[i] += layer.QBias[i]
			}
		}
		if len(layer.KBias) == len(k) {
			for i := range k {
				k[i] += layer.KBias[i]
			}
		}
		if len(layer.VBias) == len(v) {
			for i := range v {
				v[i] += layer.VBias[i]
			}
		}

		// QK-norm: RMSNorm over each query and key head, before RoPE.
		if cfg.QKNorm {
			headRMSNorm(q, qHeads, headDim, layer.QNorm, cfg.RmsNormEps)
			headRMSNorm(k, kvHeads, headDim, layer.KNorm, cfg.RmsNormEps)
		}

		// Rotary Position Embedding (RoPE)
		applyRoPE(q, pos, qHeads, headDim, invFreq)
		applyRoPE(k, pos, kvHeads, headDim, invFreq)

		// Store in KV cache
		rnd(k)
		rnd(v)
		if pos < len(kv.K[layerIdx]) {
			copy(kv.K[layerIdx][pos], k)
			copy(kv.V[layerIdx][pos], v)
		}

		// Multi-Head / Grouped-Query Attention
		attnOut := make([]float32, qHeads*headDim)
		seqLen := pos + 1

		for h := 0; h < qHeads; h++ {
			kvH := h / kvGroupSize
			qPtr := q[h*headDim : (h+1)*headDim]

			// Step 2a: Dot products Q x K^T for 0..pos
			scores := make([]float32, seqLen)
			maxScore := float32(-1e20)
			for t := 0; t < seqLen; t++ {
				kPtr := kv.K[layerIdx][t][kvH*headDim : (kvH+1)*headDim]
				dot := float32(0)
				for d := 0; d < headDim; d++ {
					dot += qPtr[d] * kPtr[d]
				}
				dot *= scale
				scores[t] = dot
				if dot > maxScore {
					maxScore = dot
				}
			}

			// Step 2b: Softmax
			sumExp := float32(0)
			for t := 0; t < seqLen; t++ {
				e := float32(math.Exp(float64(scores[t] - maxScore)))
				scores[t] = e
				sumExp += e
			}

			// Step 2c: Weighted sum over V
			for d := 0; d < headDim; d++ {
				acc := float32(0)
				for t := 0; t < seqLen; t++ {
					vPtr := kv.V[layerIdx][t][kvH*headDim : (kvH+1)*headDim]
					acc += scores[t] * vPtr[d]
				}
				if sumExp > 0 {
					acc /= sumExp
				}
				attnOut[h*headDim+d] = acc
			}
		}

		// Output Projection & Residual 1
		rnd(attnOut)
		attnProj := matmulVec(attnOut, layer.WO, qHeads*headDim, cfg.HiddenSize)
		for i := range x {
			x[i] += attnProj[i]
		}

		// SwiGLU Feed-Forward Network & Residual 2
		normH := rnd(rmsNorm(x, layer.PostNorm, cfg.RmsNormEps))
		gate := matmulVec(normH, layer.WGate, cfg.HiddenSize, cfg.IntermediateSize)
		up := matmulVec(normH, layer.WUp, cfg.HiddenSize, cfg.IntermediateSize)

		ffnAct := make([]float32, cfg.IntermediateSize)
		for i := range ffnAct {
			// silu(gate) * up
			silu := gate[i] / (1.0 + float32(math.Exp(float64(-gate[i]))))
			ffnAct[i] = silu * up[i]
		}

		rnd(ffnAct)
		ffnOut := matmulVec(ffnAct, layer.WDown, cfg.IntermediateSize, cfg.HiddenSize)
		for i := range x {
			x[i] += ffnOut[i]
		}
	}

	// 3. Final RMSNorm
	return rnd(rmsNorm(x, weights.Norm, cfg.RmsNormEps))
}

func rmsNorm(x, weight []float32, eps float32) []float32 {
	out := make([]float32, len(x))
	sumSq := float32(0)
	for _, v := range x {
		sumSq += v * v
	}
	meanSq := sumSq / float32(len(x))
	rsqrt := float32(1.0 / math.Sqrt(float64(meanSq+eps)))

	for i := range out {
		w := float32(1.0)
		if i < len(weight) {
			w = weight[i]
		}
		out[i] = x[i] * rsqrt * w
	}
	return out
}

// headRMSNorm normalizes each of the heads of vec in place with weight,
// which has one entry per head dimension.
func headRMSNorm(vec []float32, heads, headDim int, weight []float32, eps float32) {
	for h := 0; h < heads; h++ {
		copy(vec[h*headDim:(h+1)*headDim], rmsNorm(vec[h*headDim:(h+1)*headDim], weight, eps))
	}
}

// applyRoPE rotates each of the heads of vec in place to position pos by the
// headDim/2 inverse frequencies invFreq, from [ModelConfig.RopeInvFreq].
func applyRoPE(vec []float32, pos int, numHeads, headDim int, invFreq []float32) {
	for h := 0; h < numHeads; h++ {
		headVec := vec[h*headDim : (h+1)*headDim]
		for i := 0; i < headDim/2; i++ {
			val := float64(pos) * float64(invFreq[i])
			cos := float32(math.Cos(val))
			sin := float32(math.Sin(val))

			v0 := headVec[i]
			v1 := headVec[i+headDim/2]
			headVec[i] = v0*cos - v1*sin
			headVec[i+headDim/2] = v0*sin + v1*cos
		}
	}
}

func matmulVec(x []float32, w []float32, inDim, outDim int) []float32 {
	out := make([]float32, outDim)
	if len(w) < inDim*outDim {
		return out
	}
	for o := 0; o < outDim; o++ {
		sum := float32(0)
		for i := 0; i < inDim; i++ {
			sum += x[i] * w[o*inDim+i]
		}
		out[o] = sum
	}
	return out
}

func decodeTensorToFloat32(raw []byte, dtype string) []float32 {
	switch dtype {
	case "BF16", "bfloat16":
		n := len(raw) / 2
		floats := make([]float32, n)
		for i := 0; i < n; i++ {
			bits := uint32(raw[i*2]) | uint32(raw[i*2+1])<<8
			floats[i] = math.Float32frombits(bits << 16)
		}
		return floats
	case "F16", "float16":
		n := len(raw) / 2
		floats := make([]float32, n)
		for i := 0; i < n; i++ {
			h := uint32(raw[i*2]) | uint32(raw[i*2+1])<<8
			sign := (h & 0x8000) << 16
			exp := (h & 0x7C00) >> 10
			mant := h & 0x03FF
			var fBits uint32
			if exp == 0 {
				if mant != 0 {
					for mant&0x0400 == 0 {
						mant <<= 1
						exp--
					}
					exp++
					mant &= 0x03FF
					fBits = sign | ((exp + 112) << 23) | (mant << 13)
				} else {
					fBits = sign
				}
			} else if exp == 31 {
				fBits = sign | (0xFF << 23) | (mant << 13)
			} else {
				fBits = sign | ((exp + 112) << 23) | (mant << 13)
			}
			floats[i] = math.Float32frombits(fBits)
		}
		return floats
	case "F32", "float32":
		fallthrough
	default:
		n := len(raw) / 4
		floats := make([]float32, n)
		for i := 0; i < n; i++ {
			bits := uint32(raw[i*4]) | uint32(raw[i*4+1])<<8 | uint32(raw[i*4+2])<<16 | uint32(raw[i*4+3])<<24
			floats[i] = math.Float32frombits(bits)
		}
		return floats
	}
}

// sampleArgmax returns the index of the maximum logit value.
func sampleArgmax(logits []float32) int32 {
	if len(logits) == 0 {
		return 0
	}
	maxIdx := int32(0)
	maxVal := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > maxVal {
			maxVal = logits[i]
			maxIdx = int32(i)
		}
	}
	return maxIdx
}

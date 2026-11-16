package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	"github.com/tmc/lib/nvidia/x/host/shape/rope"
)

// RoPEScalingConfig holds the optional Hugging Face rope_scaling parameters.
// The factors are float64, as config.json gives them: transformers divides
// by them in float64 before rounding to float32, so a factor rounded to
// float32 first can move a frequency by an ulp.
type RoPEScalingConfig struct {
	RoPEType                      string  `json:"rope_type"`
	Type                          string  `json:"type"`
	Factor                        float64 `json:"factor"`
	LowFreqFactor                 float64 `json:"low_freq_factor"`
	HighFreqFactor                float64 `json:"high_freq_factor"`
	OriginalMaxPositionEmbeddings int     `json:"original_max_position_embeddings"`
}

func (s *RoPEScalingConfig) effectiveType() string {
	if s == nil {
		return ""
	}
	if s.RoPEType != "" {
		return s.RoPEType
	}
	return s.Type
}

func (s *RoPEScalingConfig) hasLlama3Params() bool {
	if s == nil {
		return false
	}
	if t := s.effectiveType(); t != "" && t != "llama3" {
		return false
	}
	return s.Factor > 0 && s.LowFreqFactor > 0 && s.HighFreqFactor > s.LowFreqFactor && s.OriginalMaxPositionEmbeddings > 0
}

// Validate checks that a non-empty RoPEScalingConfig specifies valid Llama-3
// smooth wavelength scaling parameters.
func (s *RoPEScalingConfig) Validate() error {
	if s == nil || *s == (RoPEScalingConfig{}) {
		return nil
	}
	t := s.effectiveType()
	if t == "default" {
		return nil
	}
	if t != "llama3" {
		return fmt.Errorf("unsupported rope_scaling type %q", t)
	}
	if !(s.Factor > 0) || math.IsInf(s.Factor, 0) {
		return fmt.Errorf("rope_scaling factor %v must be > 0", s.Factor)
	}
	if !(s.LowFreqFactor > 0) || math.IsInf(s.LowFreqFactor, 0) {
		return fmt.Errorf("rope_scaling low_freq_factor %v must be > 0", s.LowFreqFactor)
	}
	if !(s.HighFreqFactor > s.LowFreqFactor) || math.IsInf(s.HighFreqFactor, 0) {
		return fmt.Errorf("rope_scaling high_freq_factor %v must be > low_freq_factor %v", s.HighFreqFactor, s.LowFreqFactor)
	}
	if s.OriginalMaxPositionEmbeddings <= 0 {
		return fmt.Errorf("rope_scaling original_max_position_embeddings %d must be > 0", s.OriginalMaxPositionEmbeddings)
	}
	return nil
}

// ModelConfig holds the architecture parameters for a LLaMA or Qwen model.
type ModelConfig struct {
	ModelType         string             `json:"model_type"`
	HiddenSize        int                `json:"hidden_size"`
	IntermediateSize  int                `json:"intermediate_size"`
	NumHiddenLayers   int                `json:"num_hidden_layers"`
	NumAttentionHeads int                `json:"num_attention_heads"`
	NumKeyValueHeads  int                `json:"num_key_value_heads"`
	ExplicitHeadDim   int                `json:"head_dim"`
	VocabSize         int                `json:"vocab_size"`
	RmsNormEps        float32            `json:"rms_norm_eps"`
	RopeTheta         float32            `json:"rope_theta"`
	RoPEScaling       *RoPEScalingConfig `json:"rope_scaling,omitempty"`
	MaxSeqLen         int                `json:"max_position_embeddings"`
	TieWordEmbeddings bool               `json:"tie_word_embeddings"`
	TextConfig        *ModelConfig       `json:"text_config,omitempty"`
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
	}
}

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

// LoadModelConfig reads, normalizes, and validates config.json from dir.
func LoadModelConfig(dir string) (*ModelConfig, error) {
	cfg, _, err := loadModelConfig(dir)
	return cfg, err
}

func loadModelConfig(dir string) (*ModelConfig, bool, error) {
	configPath := filepath.Join(dir, "config.json")
	cfgBytes, err := os.ReadFile(configPath)
	if err != nil {
		return nil, false, fmt.Errorf("read config.json: %w", err)
	}

	var raw ModelConfig
	if err := json.Unmarshal(cfgBytes, &raw); err != nil {
		return nil, false, fmt.Errorf("parse config.json: %w", err)
	}
	cfg := raw
	// tie_word_embeddings defaults to true when absent, as in Hugging Face
	// configs; the ModelConfig field cannot tell absent from false.
	var tie struct {
		Tie  *bool `json:"tie_word_embeddings"`
		Text *struct {
			Tie *bool `json:"tie_word_embeddings"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(cfgBytes, &tie); err != nil {
		return nil, false, fmt.Errorf("parse config.json: %w", err)
	}
	tied := tie.Tie == nil || *tie.Tie
	if raw.TextConfig != nil && raw.TextConfig.HiddenSize > 0 && tie.Text != nil && tie.Text.Tie != nil {
		tied = *tie.Text.Tie
	}
	text := cfgBytes
	if raw.TextConfig != nil && raw.TextConfig.HiddenSize > 0 {
		cfg = *raw.TextConfig
		var outer struct {
			Text json.RawMessage `json:"text_config"`
		}
		if err := json.Unmarshal(cfgBytes, &outer); err != nil {
			return nil, false, fmt.Errorf("parse config.json: %w", err)
		}
		text = outer.Text
	}

	if err := cfg.RoPEScaling.Validate(); err != nil {
		return nil, false, fmt.Errorf("validate config.json: %w", err)
	}
	if cfg.RoPEScaling != nil && !cfg.RoPEScaling.hasLlama3Params() {
		cfg.RoPEScaling = nil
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
	switch {
	case cfg.MaxSeqLen == 0:
		// Hugging Face's LlamaConfig default.
		cfg.MaxSeqLen = 2048
	case cfg.MaxSeqLen < 0:
		return nil, false, fmt.Errorf("config.json: max_position_embeddings is %d, want > 0", cfg.MaxSeqLen)
	}
	if err := checkArchitecture(cfg.ModelType, text, cfg.MaxSeqLen); err != nil {
		return nil, false, fmt.Errorf("validate config.json: %w", err)
	}
	if hd := cfg.HeadDim(); hd <= 0 || hd%2 != 0 {
		return nil, false, fmt.Errorf("config.json: head dimension %d is not a positive even number", hd)
	}
	return &cfg, tied, nil
}

// checkArchitecture reports an error for a config, given as JSON, that asks
// for computation this decoder does not do and would otherwise silently
// skip: another model family (Qwen3's q and k norms, Gemma's embedding
// scale), an activation other than SiLU, attention output or MLP biases,
// or an attention window shorter than maxSeq. An empty modelType is the
// testing model.
func checkArchitecture(modelType string, config []byte, maxSeq int) error {
	switch modelType {
	case "", "llama", "mistral", "qwen2":
	default:
		return fmt.Errorf("unsupported model_type %q (want llama, mistral or qwen2)", modelType)
	}
	var c struct {
		HiddenAct        string `json:"hidden_act"`
		AttentionBias    bool   `json:"attention_bias"`
		MLPBias          bool   `json:"mlp_bias"`
		SlidingWindow    *int   `json:"sliding_window"`
		UseSlidingWindow *bool  `json:"use_sliding_window"`
	}
	if err := json.Unmarshal(config, &c); err != nil {
		return err
	}
	if c.HiddenAct != "" && c.HiddenAct != "silu" {
		return fmt.Errorf("unsupported hidden_act %q (want silu)", c.HiddenAct)
	}
	// Qwen2 biases q, k and v, which the decoder applies; attention_bias
	// in a Llama config also biases o_proj, which it does not.
	if c.AttentionBias {
		return errors.New("unsupported attention_bias: o_proj bias is not applied")
	}
	if c.MLPBias {
		return errors.New("unsupported mlp_bias")
	}
	if c.SlidingWindow != nil && *c.SlidingWindow < maxSeq && (c.UseSlidingWindow == nil || *c.UseSlidingWindow) {
		return fmt.Errorf("unsupported sliding_window %d < %d positions: attention is full", *c.SlidingWindow, maxSeq)
	}
	return nil
}

// limitContext sets cfg's context, the KV cache length, to n tokens. Zero
// keeps max_position_embeddings from the model configuration. A nonzero n
// must not exceed that configured limit.
func limitContext(cfg *ModelConfig, n int) error {
	switch {
	case n < 0:
		return fmt.Errorf("context of %d tokens, want >= 0", n)
	case n > cfg.MaxSeqLen:
		return fmt.Errorf("context of %d tokens exceeds the model's %d (max_position_embeddings)", n, cfg.MaxSeqLen)
	case n > 0:
		cfg.MaxSeqLen = n
	}
	return nil
}

// LoadModel loads model configuration and weights from a directory containing config.json and .safetensors.
func LoadModel(dir string) (*ModelWeights, *ModelConfig, error) {
	return loadModel(dir, openSharded)
}

// A tensorFile is the part of *safetensors.Sharded that loadModel uses.
type tensorFile interface {
	Info(name string) (safetensors.TensorInfo, bool)
	Tensor(name string) (safetensors.Tensor, error)
	Close() error
}

func openSharded(dir string) (tensorFile, error) {
	sw, err := safetensors.OpenSharded(dir)
	if err != nil {
		return nil, err
	}
	return sw, nil
}

// loadModel is LoadModel with the checkpoint in dir opened by open. An
// error closing the checkpoint is returned, joined with any load error, and
// no weights are returned with it.
func loadModel(dir string, open func(dir string) (tensorFile, error)) (mw *ModelWeights, mc *ModelConfig, err error) {
	cfgPtr, tied, err := loadModelConfig(dir)
	if err != nil {
		return nil, nil, err
	}
	cfg := *cfgPtr

	sw, err := open(dir)
	if err != nil {
		return nil, nil, fmt.Errorf("open safetensors: %w", err)
	}
	defer func() {
		if cerr := sw.Close(); cerr != nil {
			mw, mc, err = nil, nil, errors.Join(err, fmt.Errorf("close safetensors: %w", cerr))
		}
	}()

	hidden, vocab := cfg.HiddenSize, cfg.VocabSize

	// tensor reads the named tensor and checks its element count. A tensor
	// absent from the checkpoint is an error unless optional is set, in which
	// case it is reported as nil.
	tensor := func(name string, n int, optional bool) ([]float32, error) {
		if _, ok := sw.Info(name); !ok {
			if optional {
				return nil, nil
			}
			return nil, fmt.Errorf("missing tensor %s", name)
		}
		t, err := sw.Tensor(name)
		if err != nil {
			return nil, err
		}
		v, err := decodeTensorToFloat32(t.Data, string(t.Dtype))
		if err != nil {
			return nil, fmt.Errorf("decode %s: %w", name, err)
		}
		if len(v) != n {
			return nil, fmt.Errorf("tensor %s has %d elements, want %d", name, len(v), n)
		}
		return v, nil
	}

	embed, err := tensor("model.embed_tokens.weight", vocab*hidden, false)
	if err != nil {
		return nil, nil, err
	}
	norm, err := tensor("model.norm.weight", hidden, false)
	if err != nil {
		return nil, nil, err
	}
	// An absent lm_head is tied to embed_tokens.
	lmHead, err := tensor("lm_head.weight", vocab*hidden, true)
	if err != nil {
		return nil, nil, err
	}
	if lmHead == nil {
		if !tied {
			return nil, nil, fmt.Errorf("missing tensor lm_head.weight and tie_word_embeddings is false")
		}
		lmHead = embed
	}

	layers := make([]LayerWeights, cfg.NumHiddenLayers)
	for i := range layers {
		for _, t := range layerTensors(&cfg, i, &layers[i]) {
			if *t.dst, err = tensor(t.name, t.n, t.optional); err != nil {
				return nil, nil, err
			}
		}
	}

	return &ModelWeights{
		EmbedTokens: embed,
		Layers:      layers,
		Norm:        norm,
		LMHead:      lmHead,
	}, &cfg, nil
}

// A layerTensor is a layer's tensor: the field of LayerWeights that holds
// it, its checkpoint name, its element count, and whether the checkpoint
// may omit it.
type layerTensor struct {
	dst      *[]float32
	name     string
	n        int
	optional bool
}

// layerTensors lists the tensors of layer i, whose weights l holds, for a
// model with configuration cfg.
func layerTensors(cfg *ModelConfig, i int, l *LayerWeights) []layerTensor {
	headDim := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * headDim
	kvDim := cfg.NumKeyValueHeads * headDim
	hidden, inter := cfg.HiddenSize, cfg.IntermediateSize
	p := fmt.Sprintf("model.layers.%d.", i)
	return []layerTensor{
		{&l.InputNorm, p + "input_layernorm.weight", hidden, false},
		{&l.PostNorm, p + "post_attention_layernorm.weight", hidden, false},
		{&l.WQ, p + "self_attn.q_proj.weight", qDim * hidden, false},
		{&l.WK, p + "self_attn.k_proj.weight", kvDim * hidden, false},
		{&l.WV, p + "self_attn.v_proj.weight", kvDim * hidden, false},
		{&l.QBias, p + "self_attn.q_proj.bias", qDim, true},
		{&l.KBias, p + "self_attn.k_proj.bias", kvDim, true},
		{&l.VBias, p + "self_attn.v_proj.bias", kvDim, true},
		{&l.WO, p + "self_attn.o_proj.weight", hidden * qDim, false},
		{&l.WGate, p + "mlp.gate_proj.weight", inter * hidden, false},
		{&l.WUp, p + "mlp.up_proj.weight", inter * hidden, false},
		{&l.WDown, p + "mlp.down_proj.weight", hidden * inter, false},
	}
}

// checkpoint returns w, a model with configuration cfg, as an in-memory
// safetensors file of dtype tensors, rounded to nearest even. LoadModel
// reads an F32 checkpoint back as w. An lm_head tied to the embedding
// table, and absent optional tensors, are left out.
func (w *ModelWeights) checkpoint(cfg *ModelConfig, dtype safetensors.Dtype) (*safetensors.File, error) {
	var ts []safetensors.Tensor
	add := func(name string, v []float32) error {
		if len(v) == 0 {
			return nil
		}
		data, err := safetensors.EncodeFloat32(dtype, v)
		if err != nil {
			return fmt.Errorf("encode %s: %w", name, err)
		}
		ts = append(ts, safetensors.Tensor{Name: name, Dtype: dtype, Shape: []int{len(v)}, Data: data})
		return nil
	}
	if err := add("model.embed_tokens.weight", w.EmbedTokens); err != nil {
		return nil, err
	}
	for i := range w.Layers {
		for _, t := range layerTensors(cfg, i, &w.Layers[i]) {
			if err := add(t.name, *t.dst); err != nil {
				return nil, err
			}
		}
	}
	if err := add("model.norm.weight", w.Norm); err != nil {
		return nil, err
	}
	if !tiedHead(w) {
		if err := add("lm_head.weight", w.LMHead); err != nil {
			return nil, err
		}
	}
	var buf bytes.Buffer
	if err := safetensors.Write(&buf, ts, nil); err != nil {
		return nil, err
	}
	return safetensors.NewFile(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
}

// GenerateDeterministicWeights generates initialized weights for self-contained testing.
func GenerateDeterministicWeights(cfg *ModelConfig) *ModelWeights {
	headDim := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * headDim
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
	}

	return &ModelWeights{
		EmbedTokens: initSlice(cfg.VocabSize*cfg.HiddenSize, 0.1),
		Layers:      layers,
		Norm:        initSlice(cfg.HiddenSize, 1.0),
		LMHead:      initSlice(cfg.VocabSize*cfg.HiddenSize, 0.02),
	}
}

// Forward computes the step-for-step forward pass of the LLaMA model for a single token at position pos.
func Forward(weights *ModelWeights, cfg *ModelConfig, kv *KVCacheState, tokenID int32, pos int) []float32 {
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
		normX := rmsNorm(x, layer.InputNorm, cfg.RmsNormEps)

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

		// Rotary Position Embedding (RoPE)
		applyRoPEScaled(q, pos, qHeads, headDim, cfg.RopeTheta, cfg.RoPEScaling)
		applyRoPEScaled(k, pos, kvHeads, headDim, cfg.RopeTheta, cfg.RoPEScaling)

		// Store in KV cache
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
		attnProj := matmulVec(attnOut, layer.WO, qHeads*headDim, cfg.HiddenSize)
		for i := range x {
			x[i] += attnProj[i]
		}

		// SwiGLU Feed-Forward Network & Residual 2
		normH := rmsNorm(x, layer.PostNorm, cfg.RmsNormEps)
		gate := matmulVec(normH, layer.WGate, cfg.HiddenSize, cfg.IntermediateSize)
		up := matmulVec(normH, layer.WUp, cfg.HiddenSize, cfg.IntermediateSize)

		ffnAct := make([]float32, cfg.IntermediateSize)
		for i := range ffnAct {
			// silu(gate) * up
			silu := gate[i] / (1.0 + float32(math.Exp(float64(-gate[i]))))
			ffnAct[i] = silu * up[i]
		}

		ffnOut := matmulVec(ffnAct, layer.WDown, cfg.IntermediateSize, cfg.HiddenSize)
		for i := range x {
			x[i] += ffnOut[i]
		}
	}

	// 3. Final RMSNorm
	normedOut := rmsNorm(x, weights.Norm, cfg.RmsNormEps)

	// 4. LM Head Logits Projection
	logits := matmulVec(normedOut, weights.LMHead, cfg.HiddenSize, cfg.VocabSize)
	return logits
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

// ropeInvFreqs returns the headDim/2 rotary inverse frequencies
// 1/ropeTheta^(2d/headDim), with llama3 scaling applied when scaling
// specifies valid Llama-3 parameters (see package rope).
func ropeInvFreqs(headDim int, ropeTheta float32, scaling *RoPEScalingConfig) []float32 {
	inv, err := rope.InvFreq(float64(ropeTheta), headDim)
	if err != nil {
		panic(err) // LoadModelConfig refuses an odd head dimension.
	}
	if scaling.hasLlama3Params() {
		rope.Smooth{
			Factor:                        scaling.Factor,
			LowFreqFactor:                 scaling.LowFreqFactor,
			HighFreqFactor:                scaling.HighFreqFactor,
			OriginalMaxPositionEmbeddings: scaling.OriginalMaxPositionEmbeddings,
		}.Scale(inv)
	}
	return inv
}

func applyRoPE(vec []float32, pos int, numHeads, headDim int, theta float32) {
	for h := 0; h < numHeads; h++ {
		headVec := vec[h*headDim : (h+1)*headDim]
		for i := 0; i < headDim/2; i++ {
			freq := 1.0 / math.Pow(float64(theta), float64(2*i)/float64(headDim))
			val := float64(pos) * freq
			cos := float32(math.Cos(val))
			sin := float32(math.Sin(val))

			v0 := headVec[i]
			v1 := headVec[i+headDim/2]
			headVec[i] = v0*cos - v1*sin
			headVec[i+headDim/2] = v0*sin + v1*cos
		}
	}
}

func applyRoPEScaled(vec []float32, pos int, numHeads, headDim int, theta float32, scaling *RoPEScalingConfig) {
	if !scaling.hasLlama3Params() {
		applyRoPE(vec, pos, numHeads, headDim, theta)
		return
	}
	inv := ropeInvFreqs(headDim, theta, scaling)
	for h := 0; h < numHeads; h++ {
		headVec := vec[h*headDim : (h+1)*headDim]
		for i := 0; i < headDim/2; i++ {
			freq := float64(inv[i])
			val := float64(pos) * freq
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

// decodeTensorToFloat32 widens BF16, F16 or F32 tensor bytes to float32.
// Other dtypes and byte counts that are not a whole number of elements are
// errors.
func decodeTensorToFloat32(raw []byte, dtype string) ([]float32, error) {
	size := map[string]int{"BF16": 2, "bfloat16": 2, "F16": 2, "float16": 2, "F32": 4, "float32": 4}[dtype]
	if size == 0 {
		return nil, fmt.Errorf("unsupported dtype %q", dtype)
	}
	if len(raw)%size != 0 {
		return nil, fmt.Errorf("%d bytes is not a whole number of %s elements", len(raw), dtype)
	}
	switch dtype {
	case "BF16", "bfloat16":
		n := len(raw) / 2
		floats := make([]float32, n)
		for i := 0; i < n; i++ {
			bits := uint32(raw[i*2]) | uint32(raw[i*2+1])<<8
			floats[i] = math.Float32frombits(bits << 16)
		}
		return floats, nil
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
		return floats, nil
	default: // F32
		n := len(raw) / 4
		floats := make([]float32, n)
		for i := 0; i < n; i++ {
			bits := uint32(raw[i*4]) | uint32(raw[i*4+1])<<8 | uint32(raw[i*4+2])<<16 | uint32(raw[i*4+3])<<24
			floats[i] = math.Float32frombits(bits)
		}
		return floats, nil
	}
}

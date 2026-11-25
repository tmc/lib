package afmoe

import (
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/lm/speculative"
)

//go:embed afmoe_dspark.cu
var afmoeDSparkSource string

// AfmoeDSparkDefaultDraftLen is the default number of speculative tokens
// drafted per verification round in D-Spark.
const AfmoeDSparkDefaultDraftLen = 8

// AfmoeDSparkKernelNames lists the CUDA C++ entry points in afmoe_dspark.cu.
var AfmoeDSparkKernelNames = []string{
	"afmoe_dspark_fuse_taps_bf16",
	"afmoe_dspark_swiglu_gemv_bf16",
	"afmoe_dspark_argmax_logit_bf16",
}

// AfmoeDSparkConfig configures the EAGLE/D-Spark speculative drafter for
// AFMoE. D-Spark consumes the pre-final-norm hidden-state taps from the top 3
// target layers ([N-3, N-2, N-1], e.g. 29, 30, 31 on 32-layer Trinity-Mini),
// fuses them with the current token's scaled embedding, and runs an
// autoregressive K=8 draft loop sharing the target model's embedding table
// and lm_head.
type AfmoeDSparkConfig struct {
	HiddenSize       int     `json:"hidden_size"`
	NumTargetLayers  int     `json:"num_target_layers"`
	TapLayers        [3]int  `json:"tap_layers"`
	DraftLen         int     `json:"draft_len"`
	NumHeads         int     `json:"num_attention_heads"`
	NumKVHeads       int     `json:"num_key_value_heads"`
	HeadDim          int     `json:"head_dim"`
	IntermediateSize int     `json:"intermediate_size"`
	SlidingWindow    int     `json:"sliding_window"`
	VocabSize        int     `json:"vocab_size"`
	MaxSeqLen        int     `json:"max_position_embeddings"`
	RopeTheta        float32 `json:"rope_theta"`
	RmsNormEps       float32 `json:"rms_norm_eps"`
	MupEnabled       bool    `json:"mup_enabled"`
}

// NewAfmoeDSparkExtendedConfig returns a parameterized D-Spark configuration
// for an N-layer AFMoE target architecture tapping layers [N-3, N-2, N-1].
func NewAfmoeDSparkExtendedConfig(numTargetLayers, hiddenSize, interSize, numHeads, numKVHeads int) AfmoeDSparkConfig {
	if numTargetLayers < 3 {
		numTargetLayers = 32
	}
	return AfmoeDSparkConfig{
		HiddenSize:       hiddenSize,
		NumTargetLayers:  numTargetLayers,
		TapLayers:        [3]int{numTargetLayers - 3, numTargetLayers - 2, numTargetLayers - 1},
		DraftLen:         AfmoeDSparkDefaultDraftLen,
		NumHeads:         numHeads,
		NumKVHeads:       numKVHeads,
		HeadDim:          128,
		IntermediateSize: interSize,
		SlidingWindow:    2048,
		VocabSize:        200192,
		MaxSeqLen:        131072,
		RopeTheta:        10000,
		RmsNormEps:       1e-5,
		MupEnabled:       true,
	}
}

// NewAfmoeDSparkMiniConfig returns the default D-Spark configuration for the
// 32-layer AFMoE / Trinity-Mini architecture tapping layers 29, 30, 31.
func NewAfmoeDSparkMiniConfig() AfmoeDSparkConfig {
	return AfmoeDSparkConfig{
		HiddenSize:       2048,
		NumTargetLayers:  32,
		TapLayers:        [3]int{29, 30, 31},
		DraftLen:         AfmoeDSparkDefaultDraftLen,
		NumHeads:         32,
		NumKVHeads:       4,
		HeadDim:          128,
		IntermediateSize: 6144,
		SlidingWindow:    2048,
		VocabSize:        200192,
		MaxSeqLen:        131072,
		RopeTheta:        10000,
		RmsNormEps:       1e-5,
		MupEnabled:       true,
	}
}

// ParseAfmoeDSparkConfig parses a JSON D-Spark configuration and applies
// defaults for DraftLen (8) and TapLayers ([N-3, N-2, N-1]) when omitted.
func ParseAfmoeDSparkConfig(data []byte) (*AfmoeDSparkConfig, error) {
	var c AfmoeDSparkConfig
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, fmt.Errorf("afmoe dspark config: %w", err)
	}
	if c.DraftLen == 0 {
		c.DraftLen = AfmoeDSparkDefaultDraftLen
	}
	if c.TapLayers == ([3]int{0, 0, 0}) && c.NumTargetLayers >= 3 {
		c.TapLayers = [3]int{c.NumTargetLayers - 3, c.NumTargetLayers - 2, c.NumTargetLayers - 1}
	}
	if err := c.Validate(); err != nil {
		return nil, err
	}
	return &c, nil
}

// Validate checks that the D-Spark configuration dimensions and layer taps are well-formed.
func (c AfmoeDSparkConfig) Validate() error {
	if c.HiddenSize <= 0 || c.HiddenSize%2 != 0 {
		return fmt.Errorf("afmoe dspark config: invalid hidden size %d", c.HiddenSize)
	}
	if c.NumTargetLayers < 3 {
		return fmt.Errorf("afmoe dspark config: invalid target layer count %d", c.NumTargetLayers)
	}
	for i, l := range c.TapLayers {
		if l < 0 || l >= c.NumTargetLayers {
			return fmt.Errorf("afmoe dspark config: tap[%d]=%d out of [0, %d)", i, l, c.NumTargetLayers)
		}
		if i > 0 && l <= c.TapLayers[i-1] {
			return fmt.Errorf("afmoe dspark config: tap layers %v must be strictly increasing", c.TapLayers)
		}
	}
	if c.DraftLen < 1 || c.DraftLen > 64 {
		return fmt.Errorf("afmoe dspark config: invalid draft length %d", c.DraftLen)
	}
	shape := afmoeAttentionShape{Heads: c.NumHeads, KVHeads: c.NumKVHeads, HeadDim: c.HeadDim}
	if err := shape.validate(); err != nil {
		return fmt.Errorf("afmoe dspark config: %w", err)
	}
	if c.IntermediateSize < 1 || c.VocabSize < 1 || c.MaxSeqLen < 1 || c.SlidingWindow < 0 {
		return fmt.Errorf("afmoe dspark config: invalid intermediate, vocab, context or window")
	}
	if !afmoeFinite(c.RopeTheta) || c.RopeTheta <= 0 || !afmoeFinite(c.RmsNormEps) || c.RmsNormEps <= 0 {
		return fmt.Errorf("afmoe dspark config: invalid rope theta or rms norm eps")
	}
	return nil
}

// AfmoeDSparkWeights holds the BF16-rounded float32 weights of the D-Spark
// drafter layer plus the shared target embedding table and lm_head.
type AfmoeDSparkWeights struct {
	EmbedTokens    []float32
	TapNormWeights [3][]float32
	FuseWeight     []float32 // [HiddenSize, 3*HiddenSize] (with +tokenEmbed) or [HiddenSize, 4*HiddenSize]
	InputNorm      []float32
	QProj          []float32
	KProj          []float32
	VProj          []float32
	GateProj       []float32
	OProj          []float32
	QNorm          []float32
	KNorm          []float32
	PostAttnNorm   []float32
	PreMLPNorm     []float32
	MLPGateProj    []float32
	MLPUpProj      []float32
	MLPDownProj    []float32
	PostMLPNorm    []float32
	FinalNorm      []float32
	LMHead         []float32
}

// Validate checks that every weight tensor in w matches the shapes required by c.
func (w *AfmoeDSparkWeights) Validate(c AfmoeDSparkConfig) error {
	if w == nil {
		return errors.New("afmoe dspark weights: nil weights")
	}
	if err := c.Validate(); err != nil {
		return err
	}
	h := c.HiddenSize
	q := c.NumHeads * c.HeadDim
	kv := c.NumKVHeads * c.HeadDim
	inter := c.IntermediateSize
	for i, tn := range w.TapNormWeights {
		if len(tn) != h {
			return fmt.Errorf("afmoe dspark weights: tap_norm[%d] len %d, want %d", i, len(tn), h)
		}
	}
	if len(w.FuseWeight) != h*3*h && len(w.FuseWeight) != h*4*h {
		return fmt.Errorf("afmoe dspark weights: fuse_weight len %d, want %d (3*H->H) or %d (4*H->H)", len(w.FuseWeight), h*3*h, h*4*h)
	}
	checks := []struct {
		name string
		buf  []float32
		want int
	}{
		{"embed_tokens", w.EmbedTokens, c.VocabSize * h},
		{"input_layernorm", w.InputNorm, h},
		{"q_proj", w.QProj, q * h},
		{"k_proj", w.KProj, kv * h},
		{"v_proj", w.VProj, kv * h},
		{"gate_proj", w.GateProj, q * h},
		{"o_proj", w.OProj, h * q},
		{"q_norm", w.QNorm, c.HeadDim},
		{"k_norm", w.KNorm, c.HeadDim},
		{"post_attention_layernorm", w.PostAttnNorm, h},
		{"pre_mlp_layernorm", w.PreMLPNorm, h},
		{"mlp.gate_proj", w.MLPGateProj, inter * h},
		{"mlp.up_proj", w.MLPUpProj, inter * h},
		{"mlp.down_proj", w.MLPDownProj, h * inter},
		{"post_mlp_layernorm", w.PostMLPNorm, h},
		{"final_norm", w.FinalNorm, h},
		{"lm_head", w.LMHead, c.VocabSize * h},
	}
	for _, chk := range checks {
		if len(chk.buf) != chk.want {
			return fmt.Errorf("afmoe dspark weights: %s len %d, want %d", chk.name, len(chk.buf), chk.want)
		}
	}
	return nil
}

// ExtractAfmoeDSparkTaps extracts and concatenates the pre-final-norm hidden
// states from cfg.TapLayers (e.g. [h_{N-3}, h_{N-2}, h_{N-1}]) into a flat
// [3 * HiddenSize] BF16-rounded slice.
func ExtractAfmoeDSparkTaps(layerPreNormStates [][]float32, cfg AfmoeDSparkConfig) ([]float32, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if len(layerPreNormStates) < cfg.NumTargetLayers {
		return nil, fmt.Errorf("afmoe dspark taps: got %d target layers, want at least %d", len(layerPreNormStates), cfg.NumTargetLayers)
	}
	h := cfg.HiddenSize
	out := make([]float32, 3*h)
	for t, layerIdx := range cfg.TapLayers {
		src := layerPreNormStates[layerIdx]
		if len(src) != h {
			return nil, fmt.Errorf("afmoe dspark taps: layer %d len %d, want %d", layerIdx, len(src), h)
		}
		dst := out[t*h : (t+1)*h]
		for i, v := range src {
			if !afmoeFinite(v) {
				return nil, fmt.Errorf("afmoe dspark taps: non-finite value at layer %d index %d", layerIdx, i)
			}
			dst[i] = afmoeBF16(v)
		}
	}
	return out, nil
}

// tileAfmoeDSparkHidden repeats a single hidden state of length HiddenSize 3
// times to form the [3 * HiddenSize] tap input for subsequent draft steps s > 0.
func tileAfmoeDSparkHidden(hidden []float32) ([]float32, error) {
	h := len(hidden)
	if h == 0 {
		return nil, errors.New("afmoe dspark tile: empty hidden state")
	}
	out := make([]float32, 3*h)
	for t := 0; t < 3; t++ {
		for i, v := range hidden {
			if !afmoeFinite(v) {
				return nil, fmt.Errorf("afmoe dspark tile: non-finite hidden state at %d", i)
			}
			out[t*h+i] = afmoeBF16(v)
		}
	}
	return out, nil
}

// afmoeDSparkLinear computes y = bf16(W * x) for a row-major weight matrix W
// of shape [rows, cols] and input vector x of length cols.
func afmoeDSparkLinear(weight, x []float32, rows, cols int) ([]float32, error) {
	if rows < 1 || cols < 1 || len(weight) != rows*cols || len(x) != cols {
		return nil, fmt.Errorf("afmoe dspark linear: invalid shape [%d, %d] for weight=%d x=%d", rows, cols, len(weight), len(x))
	}
	out := make([]float32, rows)
	for r := 0; r < rows; r++ {
		wRow := weight[r*cols : (r+1)*cols]
		var sum float32
		for c := 0; c < cols; c++ {
			w := afmoeBF16(wRow[c])
			xv := afmoeBF16(x[c])
			prod := float32(w * xv)
			sum = float32(sum + prod)
		}
		if !afmoeFinite(sum) {
			return nil, fmt.Errorf("afmoe dspark linear: non-finite output at row %d", r)
		}
		out[r] = afmoeBF16(sum)
	}
	return out, nil
}

// AfmoeDSparkFuseTaps normalizes each of the 3 pre-final-norm layer taps of
// width hiddenSize with RMSNorm and fuses them with tokenEmbed [hiddenSize]
// into a single D-Spark hidden state [hiddenSize] with BF16 boundary rounding.
//
// When fuseWeight has shape [hiddenSize, 3*hiddenSize], it projects
// [norm(tap_0), norm(tap_1), norm(tap_2)] -> hiddenSize and adds tokenEmbed
// (matching afmoe_dspark_fuse_taps_bf16). When fuseWeight has shape
// [hiddenSize, 4*hiddenSize], it projects the concatenated 4*hiddenSize vector
// [norm(tap_0), norm(tap_1), norm(tap_2), tokenEmbed] -> hiddenSize.
func AfmoeDSparkFuseTaps(taps []float32, tapNormWeights [3][]float32, fuseWeight, tokenEmbed []float32, hiddenSize int, eps float32) ([]float32, error) {
	if hiddenSize < 1 || len(taps) != 3*hiddenSize || len(tokenEmbed) != hiddenSize {
		return nil, fmt.Errorf("afmoe dspark fuse: invalid taps (%d) or embed (%d) for hidden %d", len(taps), len(tokenEmbed), hiddenSize)
	}
	if len(fuseWeight) != hiddenSize*3*hiddenSize && len(fuseWeight) != hiddenSize*4*hiddenSize {
		return nil, fmt.Errorf("afmoe dspark fuse: invalid fuseWeight len %d for hidden %d", len(fuseWeight), hiddenSize)
	}
	normedTaps := make([]float32, 0, 4*hiddenSize)
	for t := 0; t < 3; t++ {
		tapSlice := taps[t*hiddenSize : (t+1)*hiddenSize]
		normed, err := afmoeRMSNorm(tapSlice, tapNormWeights[t], eps)
		if err != nil {
			return nil, fmt.Errorf("afmoe dspark fuse tap %d: %w", t, err)
		}
		normedTaps = append(normedTaps, normed...)
	}
	if len(fuseWeight) == hiddenSize*4*hiddenSize {
		for i, v := range tokenEmbed {
			if !afmoeFinite(v) {
				return nil, fmt.Errorf("afmoe dspark fuse: non-finite tokenEmbed at %d", i)
			}
			normedTaps = append(normedTaps, afmoeBF16(v))
		}
		return afmoeDSparkLinear(fuseWeight, normedTaps, hiddenSize, 4*hiddenSize)
	}
	projected, err := afmoeDSparkLinear(fuseWeight, normedTaps, hiddenSize, 3*hiddenSize)
	if err != nil {
		return nil, err
	}
	out := make([]float32, hiddenSize)
	for i := 0; i < hiddenSize; i++ {
		if !afmoeFinite(tokenEmbed[i]) {
			return nil, fmt.Errorf("afmoe dspark fuse: non-finite tokenEmbed at %d", i)
		}
		out[i] = afmoeBF16(projected[i] + afmoeBF16(tokenEmbed[i]))
	}
	return out, nil
}

// AfmoeDSparkSwiGLUGEMV computes the fused Gate+Up projection and SwiGLU
// activation for the D-Spark FFN, matching afmoe_dspark_swiglu_gemv_bf16.
func AfmoeDSparkSwiGLUGEMV(gateWeight, upWeight, x []float32, intermediateSize, hiddenSize int) ([]float32, error) {
	gate, err := afmoeDSparkLinear(gateWeight, x, intermediateSize, hiddenSize)
	if err != nil {
		return nil, fmt.Errorf("afmoe dspark swiglu gate: %w", err)
	}
	up, err := afmoeDSparkLinear(upWeight, x, intermediateSize, hiddenSize)
	if err != nil {
		return nil, fmt.Errorf("afmoe dspark swiglu up: %w", err)
	}
	out := make([]float32, intermediateSize)
	for i := 0; i < intermediateSize; i++ {
		g := afmoeBF16(gate[i])
		sig := float32(1.0 / (1.0 + math.Exp(-float64(g))))
		silu := afmoeBF16(g * sig)
		out[i] = afmoeBF16(silu * afmoeBF16(up[i]))
	}
	return out, nil
}

// AfmoeDSparkArgmaxLogit returns the greedy argmax token ID over BF16-rounded
// logits, breaking ties toward the lowest index to match afmoe_dspark_argmax_logit_bf16.
func AfmoeDSparkArgmaxLogit(logits []float32) (int32, error) {
	if len(logits) == 0 {
		return -1, errors.New("afmoe dspark argmax: empty logits")
	}
	bestVal := float32(math.Inf(-1))
	bestIdx := -1
	for i, raw := range logits {
		v := afmoeBF16(raw)
		if !afmoeFinite(v) {
			return -1, fmt.Errorf("afmoe dspark argmax: non-finite logit at %d", i)
		}
		if bestIdx < 0 || v > bestVal {
			bestVal = v
			bestIdx = i
		}
	}
	return int32(bestIdx), nil
}

// afmoeDSparkHeadNorm applies per-head RMSNorm across numHeads heads of width headDim.
func afmoeDSparkHeadNorm(vec, weight []float32, numHeads, headDim int, eps float32) ([]float32, error) {
	if len(vec) != numHeads*headDim || len(weight) != headDim {
		return nil, fmt.Errorf("afmoe dspark head norm: invalid vec (%d) or weight (%d) for %dx%d", len(vec), len(weight), numHeads, headDim)
	}
	out := make([]float32, len(vec))
	for h := 0; h < numHeads; h++ {
		headSlice := vec[h*headDim : (h+1)*headDim]
		normed, err := afmoeRMSNorm(headSlice, weight, eps)
		if err != nil {
			return nil, err
		}
		copy(out[h*headDim:(h+1)*headDim], normed)
	}
	return out, nil
}

// AfmoeDSparkDrafter manages the D-Spark speculative decoder block and its
// draft KV cache with rollback support on partial draft acceptance.
type AfmoeDSparkDrafter struct {
	cfg      AfmoeDSparkConfig
	weights  *AfmoeDSparkWeights
	maxSeq   int
	validPos int
	keys     []float32
	values   []float32
}

// NewAfmoeDSparkDrafter constructs a D-Spark speculative drafter with a draft
// KV cache for maxSeq positions.
func NewAfmoeDSparkDrafter(cfg AfmoeDSparkConfig, weights *AfmoeDSparkWeights, maxSeq int) (*AfmoeDSparkDrafter, error) {
	if err := weights.Validate(cfg); err != nil {
		return nil, err
	}
	if maxSeq < 1 || maxSeq > cfg.MaxSeqLen {
		return nil, fmt.Errorf("afmoe dspark drafter: invalid maxSeq %d (max %d)", maxSeq, cfg.MaxSeqLen)
	}
	kv := cfg.NumKVHeads * cfg.HeadDim
	return &AfmoeDSparkDrafter{
		cfg:     cfg,
		weights: weights,
		maxSeq:  maxSeq,
		keys:    make([]float32, maxSeq*kv),
		values:  make([]float32, maxSeq*kv),
	}, nil
}

// ValidPos returns the number of active KV cache positions in the drafter.
func (d *AfmoeDSparkDrafter) ValidPos() int {
	if d == nil {
		return 0
	}
	return d.validPos
}

// RollbackDraftKV rewinds the draft KV cache to acceptedPos and clears any
// rejected speculative KV entries at or beyond acceptedPos.
func (d *AfmoeDSparkDrafter) RollbackDraftKV(acceptedPos int) error {
	if d == nil {
		return errors.New("afmoe dspark rollback: nil drafter")
	}
	if acceptedPos < 0 || acceptedPos > d.maxSeq {
		return fmt.Errorf("afmoe dspark rollback: position %d outside [0, %d]", acceptedPos, d.maxSeq)
	}
	kv := d.cfg.NumKVHeads * d.cfg.HeadDim
	clearEnd := d.validPos
	if acceptedPos > clearEnd {
		clearEnd = acceptedPos
	}
	for idx := acceptedPos * kv; idx < clearEnd*kv && idx < len(d.keys); idx++ {
		d.keys[idx] = 0
		d.values[idx] = 0
	}
	d.validPos = acceptedPos
	return nil
}

// lookupTokenEmbedding extracts and optionally muP-scales (\sqrt{HiddenSize})
// the embedding vector for token.
func (d *AfmoeDSparkDrafter) lookupTokenEmbedding(token int32) ([]float32, error) {
	if token < 0 || int(token) >= d.cfg.VocabSize {
		return nil, fmt.Errorf("afmoe dspark embed: token %d outside [0, %d)", token, d.cfg.VocabSize)
	}
	h := d.cfg.HiddenSize
	row := d.weights.EmbedTokens[int(token)*h : (int(token)+1)*h]
	if d.cfg.MupEnabled {
		return afmoeScaleEmbedding(row, h)
	}
	out := make([]float32, h)
	for i, v := range row {
		if !afmoeFinite(v) {
			return nil, fmt.Errorf("afmoe dspark embed: non-finite value at %d", i)
		}
		out[i] = afmoeBF16(v)
	}
	return out, nil
}

// StepDraftCPU runs one D-Spark draft step at pos:
//  1. Fuses featureTaps [3*H] with embed(token) [H] -> x [H]
//  2. Applies input RMSNorm, Q/K/V/Gate projections, Q/K per-head RMSNorm,
//     and split-half RoPE at pos
//  3. Writes K, V into the draft KV cache at pos and runs gated GQA attention
//  4. Runs O projection, post-attention RMSNorm + residual
//  5. Runs pre-MLP RMSNorm, fused Gate+Up SwiGLU FFN, down projection,
//     post-MLP RMSNorm + residual -> preNormHidden [H]
//  6. Applies D-Spark final RMSNorm + shared lm_head + greedy ArgMax -> nextToken
func (d *AfmoeDSparkDrafter) StepDraftCPU(featureTaps []float32, token int32, pos int) (nextToken int32, preNormHidden, logits []float32, err error) {
	if d == nil {
		return -1, nil, nil, errors.New("afmoe dspark step: nil drafter")
	}
	if pos < 0 || pos >= d.maxSeq {
		return -1, nil, nil, fmt.Errorf("afmoe dspark step: pos %d outside [0, %d)", pos, d.maxSeq)
	}
	c := d.cfg
	w := d.weights
	h := c.HiddenSize
	qDim := c.NumHeads * c.HeadDim
	kvDim := c.NumKVHeads * c.HeadDim

	tokEmbed, err := d.lookupTokenEmbedding(token)
	if err != nil {
		return -1, nil, nil, err
	}
	x, err := AfmoeDSparkFuseTaps(featureTaps, w.TapNormWeights, w.FuseWeight, tokEmbed, h, c.RmsNormEps)
	if err != nil {
		return -1, nil, nil, err
	}

	// Decoder block: input layernorm + QKV + Gate projections
	inNorm, err := afmoeRMSNorm(x, w.InputNorm, c.RmsNormEps)
	if err != nil {
		return -1, nil, nil, err
	}
	qVec, err := afmoeDSparkLinear(w.QProj, inNorm, qDim, h)
	if err != nil {
		return -1, nil, nil, err
	}
	kVec, err := afmoeDSparkLinear(w.KProj, inNorm, kvDim, h)
	if err != nil {
		return -1, nil, nil, err
	}
	vVec, err := afmoeDSparkLinear(w.VProj, inNorm, kvDim, h)
	if err != nil {
		return -1, nil, nil, err
	}
	gateVec, err := afmoeDSparkLinear(w.GateProj, inNorm, qDim, h)
	if err != nil {
		return -1, nil, nil, err
	}

	qVec, err = afmoeDSparkHeadNorm(qVec, w.QNorm, c.NumHeads, c.HeadDim, c.RmsNormEps)
	if err != nil {
		return -1, nil, nil, err
	}
	kVec, err = afmoeDSparkHeadNorm(kVec, w.KNorm, c.NumKVHeads, c.HeadDim, c.RmsNormEps)
	if err != nil {
		return -1, nil, nil, err
	}

	attnShape := afmoeAttentionShape{Heads: c.NumHeads, KVHeads: c.NumKVHeads, HeadDim: c.HeadDim}
	if err := afmoeApplyRoPE(qVec, kVec, attnShape, pos, c.RopeTheta); err != nil {
		return -1, nil, nil, err
	}

	// Update draft KV cache at pos
	copy(d.keys[pos*kvDim:(pos+1)*kvDim], kVec)
	copy(d.values[pos*kvDim:(pos+1)*kvDim], vVec)
	if pos+1 > d.validPos {
		d.validPos = pos + 1
	}

	attnOut, err := afmoeAttentionDecode(qVec, d.keys[:(pos+1)*kvDim], d.values[:(pos+1)*kvDim], attnShape, pos, c.SlidingWindow)
	if err != nil {
		return -1, nil, nil, err
	}
	if err := afmoeGateAttention(attnOut, gateVec); err != nil {
		return -1, nil, nil, err
	}
	projOut, err := afmoeDSparkLinear(w.OProj, attnOut, h, qDim)
	if err != nil {
		return -1, nil, nil, err
	}
	postAttn, err := afmoeRMSNorm(projOut, w.PostAttnNorm, c.RmsNormEps)
	if err != nil {
		return -1, nil, nil, err
	}
	for i := 0; i < h; i++ {
		x[i] = afmoeBF16(x[i] + postAttn[i])
	}

	// SwiGLU FFN sublayer
	preMLP, err := afmoeRMSNorm(x, w.PreMLPNorm, c.RmsNormEps)
	if err != nil {
		return -1, nil, nil, err
	}
	swigluAct, err := AfmoeDSparkSwiGLUGEMV(w.MLPGateProj, w.MLPUpProj, preMLP, c.IntermediateSize, h)
	if err != nil {
		return -1, nil, nil, err
	}
	mlpOut, err := afmoeDSparkLinear(w.MLPDownProj, swigluAct, h, c.IntermediateSize)
	if err != nil {
		return -1, nil, nil, err
	}
	postMLP, err := afmoeRMSNorm(mlpOut, w.PostMLPNorm, c.RmsNormEps)
	if err != nil {
		return -1, nil, nil, err
	}
	preNormHidden = make([]float32, h)
	for i := 0; i < h; i++ {
		preNormHidden[i] = afmoeBF16(x[i] + postMLP[i])
	}

	// Final RMSNorm + shared target lm_head + greedy ArgMax
	finalHidden, err := afmoeRMSNorm(preNormHidden, w.FinalNorm, c.RmsNormEps)
	if err != nil {
		return -1, nil, nil, err
	}
	logits, err = afmoeDSparkLinear(w.LMHead, finalHidden, c.VocabSize, h)
	if err != nil {
		return -1, nil, nil, err
	}
	nextToken, err = AfmoeDSparkArgmaxLogit(logits)
	if err != nil {
		return -1, nil, nil, err
	}
	return nextToken, preNormHidden, logits, nil
}

// DraftKTokensCPU runs the autoregressive K-step (default K=8) D-Spark draft loop.
// At step s=0 it consumes initialTaps ([h_{L-3}, h_{L-2}, h_{L-1}], width 3*H)
// and startToken at startPos. At step s>0 it tiles the previous draft step's
// pre-final-norm hidden state 3x and feeds draftTokens[s-1] at startPos + s.
func (d *AfmoeDSparkDrafter) DraftKTokensCPU(initialTaps []float32, startToken int32, startPos, k int) (draftTokens []int32, draftHiddenStates [][]float32, err error) {
	if d == nil {
		return nil, nil, errors.New("afmoe dspark draft: nil drafter")
	}
	if k <= 0 {
		k = d.cfg.DraftLen
	}
	if startPos < 0 || startPos+k > d.maxSeq {
		return nil, nil, fmt.Errorf("afmoe dspark draft: range [%d, %d) exceeds maxSeq %d", startPos, startPos+k, d.maxSeq)
	}
	draftTokens = make([]int32, k)
	draftHiddenStates = make([][]float32, k)
	curTaps := initialTaps
	curTok := startToken
	for s := 0; s < k; s++ {
		nextTok, preNorm, _, stepErr := d.StepDraftCPU(curTaps, curTok, startPos+s)
		if stepErr != nil {
			return nil, nil, fmt.Errorf("afmoe dspark step %d: %w", s, stepErr)
		}
		draftTokens[s] = nextTok
		draftHiddenStates[s] = preNorm
		curTok = nextTok
		if s+1 < k {
			curTaps, err = tileAfmoeDSparkHidden(preNorm)
			if err != nil {
				return nil, nil, err
			}
		}
	}
	return draftTokens, draftHiddenStates, nil
}

// AfmoeDSparkKernelOp describes one GPU kernel node in the D-Spark K-step draft plan.
type AfmoeDSparkKernelOp struct {
	Step       int
	Pos        int
	KernelName string
	GridDimX   int
	BlockDimX  int
}

// AfmoeDSparkGPUPlan describes the device-resident K-step speculative draft
// execution schedule without host round-trips between steps.
type AfmoeDSparkGPUPlan struct {
	Config     AfmoeDSparkConfig
	StartPos   int
	DraftSteps int
	Ops        []AfmoeDSparkKernelOp
}

// DraftKTokensGPUPlan constructs the device-side kernel schedule for K=8
// speculative draft steps starting at startPos.
func DraftKTokensGPUPlan(cfg AfmoeDSparkConfig, startPos, k int) (*AfmoeDSparkGPUPlan, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if k <= 0 {
		k = cfg.DraftLen
	}
	if startPos < 0 || startPos+k > cfg.MaxSeqLen {
		return nil, fmt.Errorf("afmoe dspark gpu plan: range [%d, %d) exceeds maxSeq %d", startPos, startPos+k, cfg.MaxSeqLen)
	}
	h := cfg.HiddenSize
	q := cfg.NumHeads * cfg.HeadDim
	kv := cfg.NumKVHeads * cfg.HeadDim
	ops := make([]AfmoeDSparkKernelOp, 0, k*16)
	for s := 0; s < k; s++ {
		pos := startPos + s
		stepOps := []AfmoeDSparkKernelOp{
			{Step: s, Pos: pos, KernelName: "AfmoeEmbeddingAt", GridDimX: (h + 255) / 256, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "afmoe_dspark_fuse_taps_bf16", GridDimX: h, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "AfmoeRMSNorm", GridDimX: 1, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "AfmoeLinear", GridDimX: q, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "AfmoeLinearAt", GridDimX: kv, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "AfmoeLinearAt", GridDimX: kv, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "AfmoeLinear", GridDimX: q, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "AfmoeHeadNorm", GridDimX: cfg.NumHeads, BlockDimX: 128},
			{Step: s, Pos: pos, KernelName: "AfmoeHeadNormAt", GridDimX: cfg.NumKVHeads, BlockDimX: 128},
			{Step: s, Pos: pos, KernelName: "AfmoeRoPEAt", GridDimX: cfg.NumHeads, BlockDimX: 64},
			{Step: s, Pos: pos, KernelName: "AfmoeAttentionDecodeAt", GridDimX: cfg.NumHeads, BlockDimX: 128},
			{Step: s, Pos: pos, KernelName: "AfmoeGateAttention", GridDimX: (q + 255) / 256, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "AfmoeLinear", GridDimX: h, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "AfmoeResidual", GridDimX: (h + 255) / 256, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "afmoe_dspark_swiglu_gemv_bf16", GridDimX: cfg.IntermediateSize, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "AfmoeLinear", GridDimX: h, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "AfmoeResidual", GridDimX: (h + 255) / 256, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "AfmoeRMSNorm", GridDimX: 1, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "AfmoeLinear", GridDimX: cfg.VocabSize, BlockDimX: 256},
			{Step: s, Pos: pos, KernelName: "afmoe_dspark_argmax_logit_bf16", GridDimX: 1, BlockDimX: 256},
		}
		ops = append(ops, stepOps...)
	}
	return &AfmoeDSparkGPUPlan{
		Config:     cfg,
		StartPos:   startPos,
		DraftSteps: k,
		Ops:        ops,
	}, nil
}

// VerifyAfmoeDSparkStep runs one full D-Spark speculative round:
//  1. Drafts up to K=cfg.DraftLen tokens starting from (pendingToken, initialTaps) at pos.
//  2. Evaluates targetForward on [pendingToken, draft_0, ..., draft_{k-1}] at positions [pos .. pos+k].
//  3. Uses greedy verification to accept the longest matching prefix a in [0, k] plus 1 bonus token.
//  4. Rolls back the drafter KV cache to pos + 1 + a so rejected draft tokens leave no stale KV state.
//  5. Extracts the target layer taps from the last accepted position (pos + a) for the next round.
func VerifyAfmoeDSparkStep(
	drafter *AfmoeDSparkDrafter,
	targetForward func(tok int32, pos int) (pred int32, layerPreNorms [][]float32, err error),
	pendingToken int32,
	initialTaps []float32,
	pos, maxSeq, budget int,
) (emitted []int32, nextPending int32, nextTaps []float32, newPos int, err error) {
	if drafter == nil {
		return nil, pendingToken, nil, pos, errors.New("afmoe dspark verify: nil drafter")
	}
	if targetForward == nil {
		return nil, pendingToken, nil, pos, errors.New("afmoe dspark verify: nil targetForward")
	}
	if maxSeq <= 0 || maxSeq > drafter.maxSeq {
		return nil, pendingToken, nil, pos, fmt.Errorf("afmoe dspark verify: invalid maxSeq %d", maxSeq)
	}
	if pos < 0 || pos >= maxSeq {
		return nil, pendingToken, nil, pos, fmt.Errorf("afmoe dspark verify: pos %d outside [0, %d)", pos, maxSeq)
	}
	if budget < 0 {
		return nil, pendingToken, nil, pos, fmt.Errorf("afmoe dspark verify: negative budget %d", budget)
	}
	if budget == 0 {
		return nil, pendingToken, initialTaps, pos, nil
	}

	k := min(drafter.cfg.DraftLen, maxSeq-pos-1, budget-1)
	var drafts []int32
	if k > 0 {
		drafts, _, err = drafter.DraftKTokensCPU(initialTaps, pendingToken, pos, k)
		if err != nil {
			return nil, pendingToken, nil, pos, err
		}
	}

	verifyInputs := append([]int32{pendingToken}, drafts...)
	targets := make([]int32, len(verifyInputs))
	layerTapsPerStep := make([][][]float32, len(verifyInputs))
	for i, tok := range verifyInputs {
		pred, preNorms, ferr := targetForward(tok, pos+i)
		if ferr != nil {
			return nil, pendingToken, nil, pos, fmt.Errorf("afmoe dspark target verify at pos %d: %w", pos+i, ferr)
		}
		targets[i] = pred
		layerTapsPerStep[i] = preNorms
	}

	res := speculative.VerifyGreedy(targets, drafts)
	accepted := res.AcceptedTokens
	numAccepted := len(accepted)
	emitted = append([]int32{pendingToken}, accepted...)
	nextPending = targets[numAccepted]
	newPos = pos + 1 + numAccepted

	// Rewind draft KV cache to pos and replay exact target-layer taps for the
	// accepted tokens so the drafter's KV cache at [pos, pos+1+numAccepted) is
	// conditioned on true target states before the next round starts at newPos.
	if err := drafter.RollbackDraftKV(pos); err != nil {
		return nil, pendingToken, nil, pos, err
	}
	for i := 0; i < numAccepted; i++ {
		stepTaps := initialTaps
		if i > 0 {
			stepTaps, err = ExtractAfmoeDSparkTaps(layerTapsPerStep[i-1], drafter.cfg)
			if err != nil {
				return nil, pendingToken, nil, pos, err
			}
		}
		_, _, _, err = drafter.StepDraftCPU(stepTaps, verifyInputs[i], pos+i)
		if err != nil {
			return nil, pendingToken, nil, pos, err
		}
	}

	nextTaps, err = ExtractAfmoeDSparkTaps(layerTapsPerStep[numAccepted], drafter.cfg)
	if err != nil {
		return nil, pendingToken, nil, pos, err
	}
	return emitted, nextPending, nextTaps, newPos, nil
}

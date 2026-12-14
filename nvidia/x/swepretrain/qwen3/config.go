package qwen3

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// Special token IDs used by SWE-PreTrain (Llama-3 / Marin tokenizer).
const (
	BOSID int32 = 128000
	EOSID int32 = 128001
)

// Config specifies the Qwen3 model hyperparameters.
// Use [DefaultConfig] for the 22.82M non-embedding (154.15M total) baseline.
type Config struct {
	Vocab     int     `json:"vocab"`
	Hidden    int     `json:"hidden"`
	Inter     int     `json:"inter"`
	Layers    int     `json:"layers"`
	Heads     int     `json:"heads"`
	KVHeads   int     `json:"kv_heads"`
	HeadDim   int     `json:"head_dim"`
	RoPETheta float32 `json:"rope_theta"`
	Eps       float32 `json:"eps"`
	SeqLen    int     `json:"seq_len"`
	// LayerWindows optionally specifies comma-separated per-layer causal
	// sliding-window sizes in tokens (e.g. "4096,4096,0,4096,4096,0"; 0 or
	// >= SeqLen means full causal attention within each document). Empty means
	// full causal attention on all layers. Kept as a string so Config stays
	// comparable.
	LayerWindows string `json:"layer_windows,omitempty"`
	// EOSTokenID overrides the document-boundary EOS token ID when > 0
	// (default 0 uses EOSID = 128001).
	EOSTokenID int32 `json:"eos_token_id,omitempty"`
}

// DefaultConfig returns the exact qwen3_130m baseline configuration from
// baselines/qwen3_130m/model.py (22,820,096 non-embedding parameters,
// 154,154,240 total parameters).
func DefaultConfig() Config {
	return Config{
		Vocab:     128256,
		Hidden:    512,
		Inter:     1792,
		Layers:    6,
		Heads:     8,
		KVHeads:   8,
		HeadDim:   64,
		RoPETheta: 500000.0,
		Eps:       1e-5,
		SeqLen:    32768,
	}
}

// Validate checks that c has consistent, positive dimensions.
func (c Config) Validate() error {
	if c.Vocab <= 0 {
		return fmt.Errorf("qwen3: vocab must be > 0, got %d", c.Vocab)
	}
	if c.Hidden <= 0 {
		return fmt.Errorf("qwen3: hidden must be > 0, got %d", c.Hidden)
	}
	if c.Inter <= 0 {
		return fmt.Errorf("qwen3: inter must be > 0, got %d", c.Inter)
	}
	if c.Layers <= 0 {
		return fmt.Errorf("qwen3: layers must be > 0, got %d", c.Layers)
	}
	if c.Heads <= 0 || c.KVHeads <= 0 || c.Heads%c.KVHeads != 0 {
		return fmt.Errorf("qwen3: invalid heads=%d kv_heads=%d", c.Heads, c.KVHeads)
	}
	if c.HeadDim <= 0 || c.HeadDim%2 != 0 {
		return fmt.Errorf("qwen3: head_dim must be positive and even, got %d", c.HeadDim)
	}
	if c.RoPETheta <= 0 || math.IsNaN(float64(c.RoPETheta)) || math.IsInf(float64(c.RoPETheta), 0) {
		return fmt.Errorf("qwen3: invalid rope_theta %g", c.RoPETheta)
	}
	if c.Eps <= 0 || math.IsNaN(float64(c.Eps)) || math.IsInf(float64(c.Eps), 0) {
		return fmt.Errorf("qwen3: invalid eps %g", c.Eps)
	}
	if c.SeqLen <= 0 {
		return fmt.Errorf("qwen3: seq_len must be > 0, got %d", c.SeqLen)
	}
	if c.LayerWindows != "" {
		ws, err := parseLayerWindows(c.LayerWindows, c.Layers)
		if err != nil {
			return err
		}
		_ = ws
	}
	if c.EOSTokenID < 0 || int(c.EOSTokenID) >= c.Vocab {
		return fmt.Errorf("qwen3: eos_token_id=%d out of range [0, %d)", c.EOSTokenID, c.Vocab)
	}
	return nil
}

func parseLayerWindows(spec string, layers int) ([]int, error) {
	parts := strings.Split(spec, ",")
	if len(parts) != layers {
		return nil, fmt.Errorf("qwen3: len(layer_windows)=%d must equal layers=%d", len(parts), layers)
	}
	out := make([]int, layers)
	for i, p := range parts {
		p = strings.TrimSpace(p)
		v, err := strconv.Atoi(p)
		if err != nil || v < 0 {
			return nil, fmt.Errorf("qwen3: layer_windows[%d] invalid %q", i, p)
		}
		out[i] = v
	}
	return out, nil
}

// WindowSize returns the causal sliding-window size for layer l (0 means full
// causal attention within each document).
func (c Config) WindowSize(layer int) int {
	if c.LayerWindows == "" || layer < 0 || layer >= c.Layers {
		return 0
	}
	ws, err := parseLayerWindows(c.LayerWindows, c.Layers)
	if err != nil {
		return 0
	}
	w := ws[layer]
	if w <= 0 || w >= c.SeqLen {
		return 0
	}
	return w
}

// EffectiveEOSID returns EOSTokenID when > 0, otherwise the default EOSID.
func (c Config) EffectiveEOSID() int32 {
	if c.EOSTokenID > 0 {
		return c.EOSTokenID
	}
	return EOSID
}

// ParamCounts returns the non-embedding and total parameter counts.
// Embedding and lm_head are untied, so total = nonEmbed + 2*Vocab*Hidden.
func (c Config) ParamCounts() (nonEmbed, total int64) {
	d := int64(c.Hidden)
	i := int64(c.Inter)
	h := int64(c.Heads)
	kv := int64(c.KVHeads)
	hd := int64(c.HeadDim)
	perLayer := d*(h*hd) + // q_proj
		d*(kv*hd) + // k_proj
		d*(kv*hd) + // v_proj
		(h*hd)*d + // o_proj
		d*i + // gate_proj
		d*i + // up_proj
		i*d + // down_proj
		4*d + // input, post_attn, post_attention, post_mlp layernorms
		2*hd // q_norm, k_norm
	nonEmbed = int64(c.Layers)*perLayer + d // + final norm
	embedParams := int64(c.Vocab) * d
	total = nonEmbed + 2*embedParams
	return nonEmbed, total
}

// OptimizerConfig holds hyperparameters for MuonH (2D block weights),
// AdamH (lm_head), and Adam (embed + 1D norm weights).
type OptimizerConfig struct {
	Momentum    float32 `json:"momentum"`
	Beta1       float32 `json:"beta1"`
	Beta2       float32 `json:"beta2"`
	Eps         float32 `json:"eps"`
	EmbedEps    float32 `json:"embed_eps,omitempty"`
	MaxGradNorm float32 `json:"max_grad_norm"`
	NSEps       float32 `json:"ns_eps"`
	NSSteps     int     `json:"ns_steps"`
	CEChunk     int     `json:"ce_chunk"`
	// SMLimit restricts GPU execution to N SMs via a CUDA green context when > 0 (0 = full device).
	SMLimit int `json:"sm_limit,omitempty"`
	// LinearPrecision selects forward linear projection GEMM precision
	// ("", "bf16", "fp8", "mxfp8", or "nvfp4"; default BF16).
	LinearPrecision LinearPrecision `json:"linear_precision,omitempty"`
}

// EffectiveEmbedEps returns EmbedEps when > 0, otherwise Eps.
func (o OptimizerConfig) EffectiveEmbedEps() float32 {
	if o.EmbedEps > 0 {
		return o.EmbedEps
	}
	return o.Eps
}

// DefaultOptimizerConfig returns the exact optimizer hyperparameters from
// baselines/qwen3_130m/train.py.
func DefaultOptimizerConfig() OptimizerConfig {
	return OptimizerConfig{
		Momentum:    0.95,
		Beta1:       0.9,
		Beta2:       0.98,
		Eps:         1e-20,
		MaxGradNorm: 1.0,
		NSEps:       1e-5,
		NSSteps:     5,
		CEChunk:     4096,
	}
}

// Newton-Schulz "simple" quintic coefficients from train.py.
const (
	NSCoeffA float32 = 3.4445
	NSCoeffB float32 = -4.7750
	NSCoeffC float32 = 2.0315
)

// Mutation injects deliberate defects for negative-control (RED) testing of
// loss-matching checks. The zero value applies no mutations.
type Mutation struct {
	// DisableDocBoundaryReset disables EOS document-boundary resets in causal
	// attention, allowing cross-document attention within a window.
	DisableDocBoundaryReset bool
	// NewtonSchulzSteps overrides OptimizerConfig.NSSteps when non-zero
	// (e.g. 4 instead of 5).
	NewtonSchulzSteps int
	// DisableQNorm skips per-head RMSNorm on Q before RoPE.
	DisableQNorm bool
	// NegateRoPESin negates sin in apply_rope.
	NegateRoPESin bool
}

// StepStats records scalar diagnostics returned by a single training step.
type StepStats struct {
	Step      int     `json:"step"`
	Loss      float32 `json:"loss"`
	GNormMuon float32 `json:"gnorm_muon"`
	GNormHead float32 `json:"gnorm_head"`
	GNormAdam float32 `json:"gnorm_adam"`
	LR        float32 `json:"lr"`
	AdamLR    float32 `json:"adam_lr"`
}

// DocBoundaries computes cumulative document lengths cu_seqlens (length S+1)
// and maxSeqLen over flattened [B, T] token IDs. A new document starts at
// every window start (t == 0) and immediately after every EOSID token
// (ids[b*T + t - 1] == EOSID). When disableReset is true (for mutation
// testing), EOS tokens do not start new documents and only window boundaries
// separate documents.
func DocBoundaries(ids []int32, B, T int, disableReset bool) (cuSeqlens []int32, maxSeqLen int) {
	return DocBoundariesWithEOS(ids, B, T, EOSID, disableReset)
}

// DocBoundariesWithEOS is like [DocBoundaries] with an explicit EOS token ID.
func DocBoundariesWithEOS(ids []int32, B, T int, eosID int32, disableReset bool) (cuSeqlens []int32, maxSeqLen int) {
	cu := make([]int32, 0, B+16)
	for b := 0; b < B; b++ {
		base := b * T
		cu = append(cu, int32(base))
		if !disableReset {
			for t := 1; t < T; t++ {
				if ids[base+t-1] == eosID {
					cu = append(cu, int32(base+t))
				}
			}
		}
	}
	cu = append(cu, int32(B*T))
	for s := 0; s+1 < len(cu); s++ {
		if l := int(cu[s+1] - cu[s]); l > maxSeqLen {
			maxSeqLen = l
		}
	}
	return cu, maxSeqLen
}

// RoPETables computes FP32 cosine and sine tables of shape [T, headDim]
// matching baselines/qwen3_130m/model.py:rope_tables (rotate-half layout:
// emb = [freqs, freqs]).
func RoPETables(T, headDim int, theta float32) (cos, sin []float32) {
	half := headDim / 2
	invFreq := make([]float64, half)
	for i := 0; i < half; i++ {
		invFreq[i] = 1.0 / math.Pow(float64(theta), float64(2*i)/float64(headDim))
	}
	cos = make([]float32, T*headDim)
	sin = make([]float32, T*headDim)
	for t := 0; t < T; t++ {
		row := t * headDim
		for i := 0; i < half; i++ {
			angle := float64(t) * invFreq[i]
			c := float32(math.Cos(angle))
			s := float32(math.Sin(angle))
			cos[row+i] = c
			cos[row+half+i] = c
			sin[row+i] = s
			sin[row+half+i] = s
		}
	}
	return cos, sin
}

// LRFactor returns the learning rate multiplier for 0-indexed step out of
// total planned steps: constant 1.0 for the first (1 - decay) fraction, then
// linear decay to 0. Matches baselines/qwen3_130m/train.py:lr_factor.
func LRFactor(step, total int, decay float64) float32 {
	decaySteps := int(decay * float64(total))
	stable := total - decaySteps
	if step < stable || decaySteps <= 0 {
		return 1.0
	}
	f := 1.0 - float64(step-stable)/float64(decaySteps)
	if f < 0 {
		return 0
	}
	return float32(f)
}

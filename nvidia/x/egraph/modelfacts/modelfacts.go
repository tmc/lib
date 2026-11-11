package modelfacts

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
)

// A Model is the architecture record of a decoder-only language model.
type Model struct {
	// Hidden is the width of the residual stream.
	Hidden int `json:"hidden"`
	// Vocab is the vocabulary size, or 0 when the record covers layers only.
	Vocab int `json:"vocab,omitempty"`
	// Weights and KVCache name the storage formats of the checkpoint's
	// projection weights and of the KV cache: "bf16", "e4m3" or "nvfp4".
	Weights string `json:"weights"`
	KVCache string `json:"kv_cache"`
	// Layers holds one record per decoder layer, in order.
	Layers []Layer `json:"layers"`
}

// A Layer is one decoder layer:
//
//	a = Attention(RoPE(QKNorm(AttnNorm(h)·Q)), RoPE(QKNorm(AttnNorm(h)·K)), AttnNorm(h)·V)·O
//	h = h + Residual·PostAttnNorm(a)
//	h = h + Residual·PostMLPNorm(MLP(MLPNorm(h)))
//
// where a nil PostAttnNorm, PostMLPNorm or QKNorm is the identity.
type Layer struct {
	// Heads and KVHeads count query and key-value heads, each HeadDim wide.
	Heads   int `json:"heads"`
	KVHeads int `json:"kv_heads"`
	HeadDim int `json:"head_dim"`

	AttnNorm     Norm    `json:"attn_norm"`
	PostAttnNorm *Norm   `json:"post_attn_norm,omitempty"`
	MLPNorm      Norm    `json:"mlp_norm"`
	PostMLPNorm  *Norm   `json:"post_mlp_norm,omitempty"`
	QKNorm       *QKNorm `json:"qk_norm,omitempty"`

	// Q, K, V and O are the attention projections. Q is
	// [Heads·HeadDim, hidden], K and V [KVHeads·HeadDim, hidden], and O
	// [hidden, Heads·HeadDim].
	Q Projection `json:"q"`
	K Projection `json:"k"`
	V Projection `json:"v"`
	O Projection `json:"o"`

	RoPE      RoPE      `json:"rope"`
	Attention Attention `json:"attention"`

	// Residual multiplies each branch before it is added to the residual
	// stream. It is 1 for most models.
	Residual float64 `json:"residual"`

	MLP MLP `json:"mlp"`
}

// A Norm is an RMSNorm over the last axis:
//
//	y = x·rsqrt(mean(x²) + Eps)·(Offset + w)
//
// Offset is 0 for most models and 1 for those that store w - 1.
type Norm struct {
	Weight string  `json:"weight"`
	Eps    float64 `json:"eps"`
	Offset float64 `json:"offset,omitempty"`
}

// A QKNorm normalizes each query and key head over HeadDim, after the
// projection and before RoPE.
type QKNorm struct {
	Q Norm `json:"q"`
	K Norm `json:"k"`
}

// A Projection names a weight [out, in] and an optional bias [out].
type Projection struct {
	Weight string `json:"weight"`
	Bias   string `json:"bias,omitempty"`
}

// RoPE describes the rotary position embedding of one layer.
type RoPE struct {
	// Theta is the base of the inverse frequencies θ^(-2i/RotaryDim).
	Theta float64 `json:"theta"`
	// RotaryDim is the number of leading columns of each head that rotate.
	// The rest pass through.
	RotaryDim int `json:"rotary_dim"`
	// Interleaved pairs columns (2i, 2i+1). Otherwise column i pairs with
	// column i + RotaryDim/2, the rotate-half layout of most checkpoints.
	Interleaved bool `json:"interleaved,omitempty"`
	// Scaling rescales the inverse frequencies; nil means none.
	Scaling *RoPEScaling `json:"scaling,omitempty"`
}

// RoPEScaling is a rescaling of the RoPE inverse frequencies.
type RoPEScaling struct {
	// Type is ScalingLinear (every frequency divided by Factor) or
	// ScalingLlama3 (wavelengths above OriginalMaxPos/LowFreqFactor divided by Factor,
	// those below OriginalMaxPos/HighFreqFactor kept, and a smooth blend
	// between).
	Type           string  `json:"type"`
	Factor         float64 `json:"factor"`
	LowFreqFactor  float64 `json:"low_freq_factor,omitempty"`
	HighFreqFactor float64 `json:"high_freq_factor,omitempty"`
	OriginalMaxPos int     `json:"original_max_position,omitempty"`
}

// The RoPE scaling types. ScalingLlama3 names the method, which models
// other than Llama use too.
const (
	ScalingLinear = "linear"
	ScalingLlama3 = "llama3"
)

// Attention holds the facts of the attention core.
type Attention struct {
	// Scale multiplies q·k before the softmax, usually HeadDim^-0.5.
	Scale float64 `json:"scale"`
	// SlidingWindow limits each query to that many most recent keys; 0
	// means unlimited.
	SlidingWindow int `json:"sliding_window,omitempty"`
	// OutputGate reports a sigmoid gate on the attention output, computed
	// from the layer input.
	OutputGate bool `json:"output_gate,omitempty"`
	// Softcap bounds each scaled score s as Softcap·tanh(s/Softcap); 0
	// means none.
	Softcap float64 `json:"softcap,omitempty"`
	// Sinks names a [Heads] tensor of per-head logits that join each
	// softmax denominator without contributing a value; empty for none.
	Sinks string `json:"sinks,omitempty"`
}

// MLP is a gated feed-forward block,
//
//	Down(act(Gate·x) ⊙ Up·x)
//
// or, when Experts is set, a routed mixture of such blocks.
type MLP struct {
	// Activation is one of [Activations].
	Activation   string     `json:"activation"`
	Intermediate int        `json:"intermediate"`
	Gate         Projection `json:"gate"`
	Up           Projection `json:"up"`
	Down         Projection `json:"down"`
	Experts      *Experts   `json:"experts,omitempty"`
}

// Experts describes a routed mixture of experts. Gate, Up and Down of the
// enclosing MLP are then the shared experts, and are empty when there are
// none. For a token x the routed output is
//
//	s = Score(Router·x)
//	E = the TopK experts by s + SelectionBias
//	w_e = s_e / Σ_{e∈E} s_e if Normalize, else s_e
//	y = Scale · Σ_{e∈E} w_e · Expert_e(x)
//
// where a missing SelectionBias is zero.
type Experts struct {
	Count        int    `json:"count"`
	TopK         int    `json:"top_k"`
	Intermediate int    `json:"intermediate"`
	Router       string `json:"router"`
	// Score is ScoreSoftmax, over all Count logits, or ScoreSigmoid.
	Score string `json:"score"`
	// SelectionBias names a [Count] tensor that moves expert selection but
	// not the weights; empty for none.
	SelectionBias string  `json:"selection_bias,omitempty"`
	Normalize     bool    `json:"normalize,omitempty"`
	Scale         float64 `json:"scale"`
}

// The router score functions.
const (
	ScoreSoftmax = "softmax"
	ScoreSigmoid = "sigmoid"
)

// The MLP activations. ActivationGELUTanh is the tanh approximation of
// GELU.
const (
	ActivationSiLU     = "silu"
	ActivationGELUTanh = "gelu_tanh"
)

// Activations lists the MLP activations a Layer may name.
var Activations = []string{ActivationSiLU, ActivationGELUTanh}

// Formats lists the storage formats Model.Weights and Model.KVCache may name.
var Formats = []string{"bf16", "e4m3", "nvfp4"}

// Decode reads a Model encoded as JSON and validates it. Unknown fields are
// an error.
func Decode(r io.Reader) (*Model, error) {
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	var m Model
	if err := dec.Decode(&m); err != nil {
		return nil, fmt.Errorf("modelfacts: decode: %w", err)
	}
	if dec.More() {
		return nil, errors.New("modelfacts: decode: trailing data")
	}
	if err := m.Validate(); err != nil {
		return nil, err
	}
	return &m, nil
}

// Encode writes m as indented JSON.
func Encode(w io.Writer, m *Model) error {
	if err := m.Validate(); err != nil {
		return err
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	if err := enc.Encode(m); err != nil {
		return fmt.Errorf("modelfacts: encode: %w", err)
	}
	return nil
}

// Validate reports the first fact of m that is missing or inconsistent.
func (m *Model) Validate() error {
	if m.Hidden <= 0 {
		return fmt.Errorf("modelfacts: hidden %d must be positive", m.Hidden)
	}
	if m.Vocab < 0 {
		return fmt.Errorf("modelfacts: vocab %d is negative", m.Vocab)
	}
	if !slices.Contains(Formats, m.Weights) {
		return fmt.Errorf("modelfacts: weights format %q is not one of %q", m.Weights, Formats)
	}
	if !slices.Contains(Formats[:2], m.KVCache) {
		return fmt.Errorf("modelfacts: kv cache format %q is not one of %q", m.KVCache, Formats[:2])
	}
	if len(m.Layers) == 0 {
		return errors.New("modelfacts: no layers")
	}
	for i := range m.Layers {
		if err := m.Layers[i].validate(); err != nil {
			return fmt.Errorf("modelfacts: layer %d: %w", i, err)
		}
	}
	return nil
}

func (l *Layer) validate() error {
	switch {
	case l.Heads <= 0 || l.KVHeads <= 0 || l.HeadDim <= 0:
		return fmt.Errorf("heads %d, kv heads %d and head dim %d must be positive", l.Heads, l.KVHeads, l.HeadDim)
	case l.Heads%l.KVHeads != 0:
		return fmt.Errorf("%d kv heads do not divide %d heads", l.KVHeads, l.Heads)
	}
	norms := map[string]*Norm{"attn norm": &l.AttnNorm, "post attn norm": l.PostAttnNorm, "mlp norm": &l.MLPNorm, "post mlp norm": l.PostMLPNorm}
	if l.QKNorm != nil {
		norms["q norm"], norms["k norm"] = &l.QKNorm.Q, &l.QKNorm.K
	}
	for _, name := range slices.Sorted(maps.Keys(norms)) {
		n := norms[name]
		if n != nil && (n.Weight == "" || !(n.Eps > 0) || math.IsInf(n.Eps, 0)) {
			return fmt.Errorf("%s needs a weight and a positive eps", name)
		}
	}
	for _, p := range []struct {
		name string
		p    Projection
	}{{"q", l.Q}, {"k", l.K}, {"v", l.V}, {"o", l.O}} {
		if p.p.Weight == "" {
			return fmt.Errorf("%s projection has no weight", p.name)
		}
	}
	r := l.RoPE
	switch {
	case !(r.Theta > 0) || math.IsInf(r.Theta, 0):
		return fmt.Errorf("rope theta %v must be positive", r.Theta)
	case r.RotaryDim <= 0 || r.RotaryDim > l.HeadDim || r.RotaryDim%2 != 0:
		return fmt.Errorf("rotary dim %d must be even and in (0, %d]", r.RotaryDim, l.HeadDim)
	}
	if s := r.Scaling; s != nil {
		switch {
		case s.Type != ScalingLinear && s.Type != ScalingLlama3:
			return fmt.Errorf("rope scaling type %q is not linear or llama3", s.Type)
		case !(s.Factor > 0):
			return fmt.Errorf("rope scaling factor %v must be positive", s.Factor)
		case s.Type == ScalingLlama3 && !(s.LowFreqFactor > 0 && s.HighFreqFactor > s.LowFreqFactor && s.OriginalMaxPos > 0):
			return errors.New("llama3 rope scaling needs 0 < low_freq_factor < high_freq_factor and original_max_position")
		}
	}
	if !(l.Attention.Scale > 0) || l.Attention.SlidingWindow < 0 {
		return fmt.Errorf("attention scale %v must be positive and sliding window %d not negative", l.Attention.Scale, l.Attention.SlidingWindow)
	}
	if c := l.Attention.Softcap; !(c >= 0) || math.IsInf(c, 0) {
		return fmt.Errorf("attention softcap %v must be finite and not negative", c)
	}
	if !(l.Residual > 0) {
		return fmt.Errorf("residual multiplier %v must be positive", l.Residual)
	}
	mlp := l.MLP
	if !slices.Contains(Activations, mlp.Activation) {
		return fmt.Errorf("mlp activation %q is not one of %q", mlp.Activation, Activations)
	}
	dense := mlp.Gate.Weight != "" || mlp.Up.Weight != "" || mlp.Down.Weight != ""
	if dense && (mlp.Gate.Weight == "" || mlp.Up.Weight == "" || mlp.Down.Weight == "" || mlp.Intermediate <= 0) {
		return errors.New("mlp needs gate, up and down weights and a positive intermediate size")
	}
	if e := mlp.Experts; e != nil {
		switch {
		case e.Count <= 0 || e.TopK <= 0 || e.TopK > e.Count || e.Intermediate <= 0 || e.Router == "":
			return fmt.Errorf("experts %d top %d intermediate %d router %q are inconsistent", e.Count, e.TopK, e.Intermediate, e.Router)
		case e.Score != ScoreSoftmax && e.Score != ScoreSigmoid:
			return fmt.Errorf("expert score %q is not softmax or sigmoid", e.Score)
		case !(e.Scale > 0) || math.IsInf(e.Scale, 0):
			return fmt.Errorf("expert scale %v must be positive", e.Scale)
		}
	} else if !dense {
		return errors.New("mlp has neither dense weights nor experts")
	}
	return nil
}

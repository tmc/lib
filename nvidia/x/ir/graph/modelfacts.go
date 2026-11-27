package graph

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
	// projection weights (unless overridden by Experts.WeightFormat) and the
	// KV cache. Weights may be "bf16", "e4m3", "nvfp4" or "mxfp8". The cache
	// supports "bf16" and "e4m3".
	Weights string `json:"weights"`
	// WeightFormat holds optional storage/layout metadata for quantized
	// weight formats. Required when Weights is "mxfp8".
	WeightFormat *FormatSpec `json:"weight_format,omitempty"`
	KVCache      string      `json:"kv_cache"`
	// EmbedScale is an optional multiplier applied to token embeddings
	// before layer 0 (for example sqrt(hidden)).
	EmbedScale *EmbedScale `json:"embed_scale,omitempty"`
	// Layers holds one record per physical decoder layer, in physical order.
	Layers []Layer `json:"layers"`
	// Visits holds an optional explicit execution schedule over Layers,
	// binding each execution ordinal to a physical layer and a unique KV
	// cache slot. When empty, Layers run once in order with KV slot == layer.
	Visits []Visit `json:"visits,omitempty"`
	// MTP describes an optional multi-token prediction head. Its layers are
	// independent of the main decoder's execution schedule and KV slots.
	MTP *MTP `json:"mtp,omitempty"`
}

// MTP describes a head that projects concatenated token embeddings and
// decoder states from 2*Hidden to Hidden before a stack of decoder layers.
type MTP struct {
	InputProjection Projection `json:"input_projection"`
	Layers          []Layer    `json:"layers"`
}

// A Visit binds one step of a model's execution schedule to a physical layer
// in Model.Layers and an explicit KV cache slot. Repeated visits to the same
// physical layer share its weights and use distinct KV slots.
type Visit struct {
	Ordinal int `json:"ordinal"`
	Layer   int `json:"layer"`
	KVSlot  int `json:"kv_slot"`
}

// FormatSpec carries storage and scale-layout metadata for quantized weight
// formats such as mxfp8 so scale tensors and layouts survive lowering.
type FormatSpec struct {
	Format      string `json:"format"`
	ScaleDType  string `json:"scale_dtype,omitempty"`
	BlockSize   int    `json:"block_size,omitempty"`
	ScaleLayout string `json:"scale_layout,omitempty"`
}

// EmbedScale describes a typed embedding multiplier applied after token lookup.
type EmbedScale struct {
	// Kind is EmbedScaleConstant or EmbedScaleSqrtHidden.
	Kind  string  `json:"kind"`
	Value float64 `json:"value,omitempty"`
	DType string  `json:"dtype,omitempty"`
}

// The embedding scale kinds.
const (
	EmbedScaleConstant   = "constant"
	EmbedScaleSqrtHidden = "sqrt_hidden"
)

// The scale dtypes and layouts recognized in FormatSpec.
var (
	ScaleDTypes   = []string{"ue8m0", "e4m3", "f32"}
	ScaleLayouts  = []string{"row_major", "tcgen05_128x4", "blocked_32x4"}
	ComputeDTypes = []string{"f32", "bf16", "f16"}
)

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
	// [hidden, Heads·HeadDim]. With Attention.PackedQGate, Q instead
	// has two consecutive HeadDim segments per head (query, then gate).
	Q Projection `json:"q"`
	K Projection `json:"k"`
	V Projection `json:"v"`
	O Projection `json:"o"`

	// RoPE is optional; nil represents NoPE (no rotary position embedding).
	RoPE      *RoPE     `json:"rope,omitempty"`
	Attention Attention `json:"attention"`

	// Residual multiplies each branch before it is added to the residual
	// stream. It is 1 for most models.
	Residual float64 `json:"residual"`

	MLP MLP `json:"mlp"`

	// Kind selects the decoder mixer. The empty kind is [LayerAttention].
	// GatedDeltaNet is populated only for [LayerGatedDeltaNet].
	Kind          LayerKind      `json:"kind,omitempty"`
	GatedDeltaNet *GatedDeltaNet `json:"gated_delta_net,omitempty"`
}

// A Norm is an RMSNorm over the last axis:
//
//	y = x·rsqrt(mean(x²) + Eps)·(Offset + w)
//
// Offset is 0 for most models and 1 for those that store w - 1.
// DType optionally records the storage dtype of Weight ("f32", "bf16", "f16").
type Norm struct {
	Weight string  `json:"weight"`
	Eps    float64 `json:"eps"`
	Offset float64 `json:"offset,omitempty"`
	DType  string  `json:"dtype,omitempty"`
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
	// ScaleExpr is an optional typed position-dependent pre-attention
	// multiplier applied to Q (for example bias + scale * log1p(max(pos, 0))).
	// Scale still holds the QK score multiplier.
	ScaleExpr *QScaleExpr `json:"scale_expr,omitempty"`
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
	// PackedQGate stores the gate projection in the second segment of
	// each head in Q instead of a separately bound projection.
	PackedQGate bool `json:"packed_q_gate,omitempty"`
}

// QScaleExpr describes a typed position-dependent pre-attention Q multiplier.
// For Kind == QScaleLog1pPos, the multiplier is:
//
//	Bias + Scale * log1p(max(pos, 0))
//
// evaluated in DType, where pos is the absolute token position. BiasParam and
// ScaleParam optionally name learned checkpoint parameter tensors.
type QScaleExpr struct {
	Kind       string  `json:"kind"`
	DType      string  `json:"dtype"`
	Bias       float64 `json:"bias,omitempty"`
	Scale      float64 `json:"scale,omitempty"`
	BiasParam  string  `json:"bias_param,omitempty"`
	ScaleParam string  `json:"scale_param,omitempty"`
}

// The pre-attention Q scale expression kinds.
const QScaleLog1pPos = "log1p_pos"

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
	// SharedExpertGate is an optional scalar projection [1, hidden]. Its
	// sigmoid multiplies the shared branch before it joins the routed output.
	SharedExpertGate *Projection `json:"shared_expert_gate,omitempty"`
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
	SelectionBias string `json:"selection_bias,omitempty"`
	// SelectionBiasOn records where SelectionBias is added:
	// SelectionBiasScores ("scores") or SelectionBiasLogits ("logits").
	// Empty defaults to scores for backward compatibility.
	SelectionBiasOn string `json:"selection_bias_on,omitempty"`
	Normalize       bool   `json:"normalize,omitempty"`
	// NormalizeEps is the epsilon added to the renormalization denominator
	// (sum(w) + NormalizeEps) when Normalize is true.
	NormalizeEps float64 `json:"normalize_eps,omitempty"`
	Scale        float64 `json:"scale"`
	// RouterDType and CombineDType record the compute dtypes of router
	// scoring and expert output combination ("f32", "bf16", "f16").
	RouterDType  string `json:"router_dtype,omitempty"`
	CombineDType string `json:"combine_dtype,omitempty"`
	// WeightFormat overrides Model.Weights for the routed experts.
	WeightFormat string `json:"weight_format,omitempty"`
	// TensorPrefix precedes the decimal expert index and dot in numbered
	// checkpoint keys. An empty prefix leaves the binding to the consumer.
	TensorPrefix string `json:"tensor_prefix,omitempty"`
}

// The selection bias placement modes for Experts.SelectionBiasOn.
const (
	SelectionBiasScores = "scores"
	SelectionBiasLogits = "logits"
)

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
var Formats = []string{"bf16", "e4m3", "nvfp4", "mxfp8"}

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
	if err := validateWeightFormat(m.Weights, m.WeightFormat); err != nil {
		return fmt.Errorf("modelfacts: %w", err)
	}
	if !slices.Contains(Formats[:2], m.KVCache) {
		return fmt.Errorf("modelfacts: kv cache format %q is not one of %q", m.KVCache, Formats[:2])
	}
	if err := validateEmbedScale(m.Hidden, m.EmbedScale); err != nil {
		return fmt.Errorf("modelfacts: %w", err)
	}
	if len(m.Layers) == 0 {
		return errors.New("modelfacts: no layers")
	}
	for i := range m.Layers {
		if err := m.Layers[i].validate(); err != nil {
			return fmt.Errorf("modelfacts: layer %d: %w", i, err)
		}
	}
	if err := validateVisits(len(m.Layers), m.Visits); err != nil {
		return fmt.Errorf("modelfacts: %w", err)
	}
	if mtp := m.MTP; mtp != nil {
		if mtp.InputProjection.Weight == "" || len(mtp.Layers) == 0 {
			return errors.New("modelfacts: mtp requires an input projection weight and layers")
		}
		for i := range mtp.Layers {
			if err := mtp.Layers[i].validate(); err != nil {
				return fmt.Errorf("modelfacts: mtp layer %d: %w", i, err)
			}
		}
	}
	return nil
}

func validateWeightFormat(weights string, spec *FormatSpec) error {
	if weights == "mxfp8" && spec == nil {
		return errors.New("mxfp8 weights require weight_format storage/layout metadata")
	}
	if spec == nil {
		return nil
	}
	if !slices.Contains(Formats, spec.Format) {
		return fmt.Errorf("weight_format format %q is not one of %q", spec.Format, Formats)
	}
	if spec.Format != weights {
		return fmt.Errorf("weight_format format %q does not match weights %q", spec.Format, weights)
	}
	if spec.Format == "mxfp8" {
		if !slices.Contains(ScaleDTypes, spec.ScaleDType) {
			return fmt.Errorf("mxfp8 scale_dtype %q is not one of %q", spec.ScaleDType, ScaleDTypes)
		}
		if spec.BlockSize <= 0 {
			return fmt.Errorf("mxfp8 block_size %d must be positive", spec.BlockSize)
		}
		if !slices.Contains(ScaleLayouts, spec.ScaleLayout) {
			return fmt.Errorf("mxfp8 scale_layout %q is not one of %q", spec.ScaleLayout, ScaleLayouts)
		}
		return nil
	}
	if spec.ScaleDType != "" && !slices.Contains(ScaleDTypes, spec.ScaleDType) {
		return fmt.Errorf("weight_format scale_dtype %q is not one of %q", spec.ScaleDType, ScaleDTypes)
	}
	if spec.BlockSize < 0 {
		return fmt.Errorf("weight_format block_size %d is negative", spec.BlockSize)
	}
	if spec.ScaleLayout != "" && !slices.Contains(ScaleLayouts, spec.ScaleLayout) {
		return fmt.Errorf("weight_format scale_layout %q is not one of %q", spec.ScaleLayout, ScaleLayouts)
	}
	return nil
}

func validateEmbedScale(hidden int, es *EmbedScale) error {
	if es == nil {
		return nil
	}
	if es.DType != "" && !slices.Contains(ComputeDTypes, es.DType) {
		return fmt.Errorf("embed_scale dtype %q is not one of %q", es.DType, ComputeDTypes)
	}
	switch es.Kind {
	case EmbedScaleConstant:
		if !(es.Value > 0) || math.IsInf(es.Value, 0) {
			return fmt.Errorf("embed_scale value %v must be positive and finite", es.Value)
		}
	case EmbedScaleSqrtHidden:
		if es.Value != 0 {
			want := math.Sqrt(float64(hidden))
			if math.IsNaN(es.Value) || math.IsInf(es.Value, 0) || math.Abs(es.Value-want) > 1e-6*want {
				return fmt.Errorf("embed_scale value %v does not match sqrt(%d) = %v", es.Value, hidden, want)
			}
		}
	default:
		return fmt.Errorf("embed_scale kind %q is not %q or %q", es.Kind, EmbedScaleConstant, EmbedScaleSqrtHidden)
	}
	return nil
}

func validateVisits(numLayers int, visits []Visit) error {
	if len(visits) == 0 {
		return nil
	}
	seenSlots := make(map[int]int, len(visits))
	for i, v := range visits {
		if v.Ordinal != i {
			return fmt.Errorf("visit %d has ordinal %d, want %d", i, v.Ordinal, i)
		}
		if v.Layer < 0 || v.Layer >= numLayers {
			return fmt.Errorf("visit %d physical layer %d out of range [0, %d)", i, v.Layer, numLayers)
		}
		if v.KVSlot < 0 {
			return fmt.Errorf("visit %d kv_slot %d is negative", i, v.KVSlot)
		}
		if prev, dup := seenSlots[v.KVSlot]; dup {
			return fmt.Errorf("visit %d reuses kv_slot %d already bound to visit %d", i, v.KVSlot, prev)
		}
		seenSlots[v.KVSlot] = i
	}
	return nil
}

func (l *Layer) validate() error {
	switch l.DecoderKind() {
	case LayerAttention:
		if l.GatedDeltaNet != nil {
			return errors.New("attention layer has gated delta net facts")
		}
	case LayerGatedDeltaNet:
		if l.GatedDeltaNet == nil {
			return errors.New("gated delta net layer has no mixer facts")
		}
		if l.Heads != 0 || l.KVHeads != 0 || l.HeadDim != 0 || l.QKNorm != nil ||
			l.Q != (Projection{}) || l.K != (Projection{}) || l.V != (Projection{}) || l.O != (Projection{}) ||
			(l.RoPE != nil && *l.RoPE != (RoPE{})) || l.Attention != (Attention{}) {
			return errors.New("gated delta net layer has full attention facts")
		}
	default:
		return fmt.Errorf("unknown decoder kind %q", l.Kind)
	}
	if l.DecoderKind() == LayerAttention {
		if err := l.validateAttention(); err != nil {
			return err
		}
	} else if err := l.GatedDeltaNet.validate(); err != nil {
		return err
	}
	norms := map[string]*Norm{"attn norm": &l.AttnNorm, "post attn norm": l.PostAttnNorm, "mlp norm": &l.MLPNorm, "post mlp norm": l.PostMLPNorm}
	if l.QKNorm != nil {
		norms["q norm"], norms["k norm"] = &l.QKNorm.Q, &l.QKNorm.K
	}
	for _, name := range slices.Sorted(maps.Keys(norms)) {
		n := norms[name]
		if n == nil {
			continue
		}
		if n.Weight == "" || !(n.Eps > 0) || math.IsInf(n.Eps, 0) {
			return fmt.Errorf("%s needs a weight and a positive eps", name)
		}
		if n.DType != "" && !slices.Contains(ComputeDTypes, n.DType) {
			return fmt.Errorf("%s dtype %q is not one of %q", name, n.DType, ComputeDTypes)
		}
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
	if p := mlp.SharedExpertGate; p != nil && (!dense || mlp.Experts == nil || p.Weight == "") {
		return errors.New("shared expert gate needs a weight, routed experts and a shared branch")
	}
	if e := mlp.Experts; e != nil {
		switch {
		case e.Count <= 0 || e.TopK <= 0 || e.TopK > e.Count || e.Intermediate <= 0 || e.Router == "":
			return fmt.Errorf("experts %d top %d intermediate %d router %q are inconsistent", e.Count, e.TopK, e.Intermediate, e.Router)
		case e.WeightFormat == "mxfp8":
			return errors.New("mxfp8 expert overrides require a storage/layout binding; use model weight_format")
		case e.WeightFormat != "" && !slices.Contains(Formats, e.WeightFormat):
			return fmt.Errorf("unsupported expert weight format %q", e.WeightFormat)
		case e.Score != ScoreSoftmax && e.Score != ScoreSigmoid:
			return fmt.Errorf("expert score %q is not softmax or sigmoid", e.Score)
		case !(e.Scale > 0) || math.IsInf(e.Scale, 0):
			return fmt.Errorf("expert scale %v must be positive", e.Scale)
		case !(e.NormalizeEps >= 0) || math.IsInf(e.NormalizeEps, 0):
			return fmt.Errorf("expert normalize_eps %v must be finite and not negative", e.NormalizeEps)
		case e.RouterDType != "" && !slices.Contains(ComputeDTypes, e.RouterDType):
			return fmt.Errorf("expert router_dtype %q is not one of %q", e.RouterDType, ComputeDTypes)
		case e.CombineDType != "" && !slices.Contains(ComputeDTypes, e.CombineDType):
			return fmt.Errorf("expert combine_dtype %q is not one of %q", e.CombineDType, ComputeDTypes)
		case e.SelectionBiasOn != "" && e.SelectionBiasOn != SelectionBiasScores && e.SelectionBiasOn != SelectionBiasLogits:
			return fmt.Errorf("expert selection_bias_on %q is not %q or %q", e.SelectionBiasOn, SelectionBiasScores, SelectionBiasLogits)
		}
	} else if !dense {
		return errors.New("mlp has neither dense weights nor experts")
	}
	return nil
}

func (l *Layer) validateAttention() error {
	switch {
	case l.Heads <= 0 || l.KVHeads <= 0 || l.HeadDim <= 0:
		return fmt.Errorf("heads %d, kv heads %d and head dim %d must be positive", l.Heads, l.KVHeads, l.HeadDim)
	case l.Heads%l.KVHeads != 0:
		return fmt.Errorf("%d kv heads do not divide %d heads", l.KVHeads, l.Heads)
	}
	for _, p := range []struct {
		name string
		p    Projection
	}{{"q", l.Q}, {"k", l.K}, {"v", l.V}, {"o", l.O}} {
		if p.p.Weight == "" {
			return fmt.Errorf("%s projection has no weight", p.name)
		}
	}
	if r := l.RoPE; r != nil {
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
	}
	if !(l.Attention.Scale > 0) || l.Attention.SlidingWindow < 0 {
		return fmt.Errorf("attention scale %v must be positive and sliding window %d not negative", l.Attention.Scale, l.Attention.SlidingWindow)
	}
	if se := l.Attention.ScaleExpr; se != nil {
		switch {
		case se.Kind != QScaleLog1pPos:
			return fmt.Errorf("attention scale_expr kind %q is not %q", se.Kind, QScaleLog1pPos)
		case !slices.Contains(ComputeDTypes, se.DType):
			return fmt.Errorf("attention scale_expr dtype %q is not one of %q", se.DType, ComputeDTypes)
		case math.IsNaN(se.Bias) || math.IsInf(se.Bias, 0) || math.IsNaN(se.Scale) || math.IsInf(se.Scale, 0):
			return errors.New("attention scale_expr bias and scale must be finite")
		case se.Scale == 0 && se.ScaleParam == "":
			return errors.New("attention scale_expr requires non-zero scale or scale_param")
		}
	}
	if l.Attention.PackedQGate && !l.Attention.OutputGate {
		return errors.New("packed query gate requires an attention output gate")
	}
	if se := l.Attention.ScaleExpr; se != nil {
		switch {
		case se.Kind != QScaleLog1pPos:
			return fmt.Errorf("attention scale_expr kind %q is not %q", se.Kind, QScaleLog1pPos)
		case !slices.Contains(ComputeDTypes, se.DType):
			return fmt.Errorf("attention scale_expr dtype %q is not one of %q", se.DType, ComputeDTypes)
		case math.IsNaN(se.Bias) || math.IsInf(se.Bias, 0) || math.IsNaN(se.Scale) || math.IsInf(se.Scale, 0):
			return errors.New("attention scale_expr bias and scale must be finite")
		case se.Scale == 0 && se.ScaleParam == "":
			return errors.New("attention scale_expr requires non-zero scale or scale_param")
		}
	}
	if c := l.Attention.Softcap; !(c >= 0) || math.IsInf(c, 0) {
		return fmt.Errorf("attention softcap %v must be finite and not negative", c)
	}
	return nil
}

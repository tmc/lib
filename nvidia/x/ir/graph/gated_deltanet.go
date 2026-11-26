package graph

import (
	"errors"
	"fmt"
	"math"
)

// LayerKind identifies the mixer used by a decoder layer.
type LayerKind string

const (
	LayerAttention     LayerKind = "attention"
	LayerGatedDeltaNet LayerKind = "gated_deltanet"
)

// DecoderKind reports the mixer, treating the omitted legacy kind as attention.
func (l Layer) DecoderKind() LayerKind {
	if l.Kind == "" {
		return LayerAttention
	}
	return l.Kind
}

// GatedDeltaNet describes a causal depthwise convolution followed by the
// recurrent gated delta rule. Its inputs are the normalized residual stream.
// QKV packs Q, K and V consecutively. Each channel uses its own
// convolution filter over the current token and preceding history, with
// missing earlier tokens treated as zero. The convolution is followed by
// SiLU before Q and K are L2-normalized and Q is scaled by the inverse
// square root of KeyHeadDim. Each key head is repeated over a contiguous
// group of value heads.
//
// The beta gate is sigmoid(B(x)). With a := A(x), the state decay is
// exp(-exp(ALog)*softplus(a+DTBias)). OutputNorm normalizes each recurrent
// value head before multiplying by SiLU(Z(x)) and applying Output.
type GatedDeltaNet struct {
	KeyHeads     int `json:"key_heads"`
	ValueHeads   int `json:"value_heads"`
	KeyHeadDim   int `json:"key_head_dim"`
	ValueHeadDim int `json:"value_head_dim"`
	ConvKernel   int `json:"conv_kernel"`

	// QKV, Z, A and B have respectively [QKVChannels, hidden],
	// [ValueHeads*ValueHeadDim, hidden] and two [ValueHeads, hidden]
	// weights. Output has weight [hidden, ValueHeads*ValueHeadDim].
	QKV    Projection `json:"qkv"`
	Z      Projection `json:"z"`
	A      Projection `json:"a"`
	B      Projection `json:"b"`
	Output Projection `json:"output"`

	// ConvWeight is [QKVChannels, 1, ConvKernel]. ALog and DTBias are
	// [ValueHeads], and OutputNorm's weight is [ValueHeadDim].
	ConvWeight string `json:"conv_weight"`
	ALog       string `json:"a_log"`
	DTBias     string `json:"dt_bias"`
	OutputNorm Norm   `json:"output_norm"`

	// State formats describe live cache storage, not checkpoint weights.
	ConvHistoryDType string `json:"conv_history_dtype"`
	StateDType       string `json:"state_dtype"`
}

// GatedDeltaLayout gives per-sequence cache extents. A decoder allocates
// independent state per recurrent layer and sequence. Both are zero at the
// start of a new sequence.
type GatedDeltaLayout struct {
	QKVChannels    int
	ConvHistory    [2]int // QKV channel, previous token
	RecurrentState [3]int // value head, key feature, value feature
}

// Layout derives the cache shapes, rejecting dimensions whose index products
// overflow int.
func (g GatedDeltaNet) Layout() (GatedDeltaLayout, error) {
	if g.KeyHeads <= 0 || g.ValueHeads <= 0 || g.KeyHeadDim <= 0 || g.ValueHeadDim <= 0 || g.ConvKernel <= 0 {
		return GatedDeltaLayout{}, errors.New("gated delta net dimensions must be positive")
	}
	if g.ValueHeads%g.KeyHeads != 0 {
		return GatedDeltaLayout{}, errors.New("gated delta net key heads must divide value heads")
	}
	if g.KeyHeads > math.MaxInt/g.KeyHeadDim || g.ValueHeads > math.MaxInt/g.ValueHeadDim {
		return GatedDeltaLayout{}, errors.New("gated delta net projection width overflows int")
	}
	k := g.KeyHeads * g.KeyHeadDim
	v := g.ValueHeads * g.ValueHeadDim
	if k > (math.MaxInt-v)/2 {
		return GatedDeltaLayout{}, errors.New("gated delta net QKV width overflows int")
	}
	channels := 2*k + v
	if channels > math.MaxInt/g.ConvKernel || v > math.MaxInt/g.KeyHeadDim {
		return GatedDeltaLayout{}, errors.New("gated delta net convolution or recurrent extent overflows int")
	}
	return GatedDeltaLayout{
		QKVChannels:    channels,
		ConvHistory:    [2]int{channels, g.ConvKernel - 1},
		RecurrentState: [3]int{g.ValueHeads, g.KeyHeadDim, g.ValueHeadDim},
	}, nil
}

func (g GatedDeltaNet) validate() error {
	if _, err := g.Layout(); err != nil {
		return err
	}
	for _, projection := range []struct {
		name string
		fact Projection
	}{{"qkv", g.QKV}, {"z", g.Z}, {"a", g.A}, {"b", g.B}, {"output", g.Output}} {
		if projection.fact.Weight == "" {
			return fmt.Errorf("gated delta net %s projection has no weight", projection.name)
		}
	}
	if g.ConvWeight == "" || g.ALog == "" || g.DTBias == "" {
		return errors.New("gated delta net needs convolution, a_log and dt_bias tensors")
	}
	if g.OutputNorm.Weight == "" || !(g.OutputNorm.Eps > 0) || math.IsInf(g.OutputNorm.Eps, 0) || g.OutputNorm.Offset != 0 {
		return errors.New("gated delta net output norm needs a weight, finite positive eps and zero offset")
	}
	if g.ConvHistoryDType != "f32" || g.StateDType != "f32" {
		return errors.New("gated delta net convolution history and recurrent state must be f32")
	}
	return nil
}

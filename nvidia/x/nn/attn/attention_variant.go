package attn

import (
	"fmt"
	"math"
	"strings"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
)

// An AttentionVariant is one layer's attention parameters beyond plain
// causal attention, as a model's resolved configuration states them. The
// zero value is plain causal attention with no RoPE facts.
//
// Kernels take it as the fixed-layout C struct eg_attn_variant
// ([AttentionVariantCDecl]), passed by value at launch. An attention
// kernel reads Window, Softcap and the sinks pointer; a RoPE kernel reads
// Theta and RotaryDim.
type AttentionVariant struct {
	// Window is the keys a query attends, its own included: a query at
	// position p sees positions p-Window+1 .. p. 0 means all of 0 .. p.
	Window int

	// Theta is the layer's RoPE base, the local base on a sliding layer
	// of a model that has one.
	Theta float64

	// RotaryDim is the leading lanes of a head that RoPE rotates; the
	// rest pass through. 0 means the whole head.
	RotaryDim int

	// Softcap, when positive, caps each scaled logit s at
	// Softcap·tanh(s/Softcap) before the softmax.
	Softcap float32

	// Sinks reports that each query head has a learned sink logit that
	// joins the softmax's denominator and adds no value. The launch
	// passes the logits, float [query heads], in the sinks pointer.
	Sinks bool
}

// AttentionVariantFor returns the attention variant of the layer l
// describes. A layer's facts come from a model's resolved configuration;
// modelfacts has no softcap or sinks yet, so the result has neither.
func AttentionVariantFor(l modelfacts.Layer) (AttentionVariant, error) {
	if l.Attention.ScaleExpr != nil {
		return AttentionVariant{}, fmt.Errorf("attention variant: position-dependent query scale is not lowered")
	}
	v := AttentionVariant{
		Window: l.Attention.SlidingWindow,
	}
	if l.RoPE != nil {
		v.Theta = l.RoPE.Theta
		v.RotaryDim = l.RoPE.RotaryDim
	}
	if err := v.Validate(l.HeadDim); err != nil {
		return AttentionVariant{}, err
	}
	return v, nil
}

// AttentionFeatures is a set of the variant paths an attention kernel
// implements, or that an [AttentionVariant] needs.
type AttentionFeatures uint8

const (
	AttnWindow  AttentionFeatures = 1 << iota // a lower bound on each query's keys
	AttnSoftcap                               // logit softcap
	AttnSinks                                 // per-head sink logits
)

var attnFeatureNames = []string{"window", "softcap", "sinks"}

// String returns the features' names joined by "+", or "none".
func (f AttentionFeatures) String() string {
	var names []string
	for i, n := range attnFeatureNames {
		if f&(1<<i) != 0 {
			names = append(names, n)
		}
	}
	if len(names) == 0 {
		return "none"
	}
	return strings.Join(names, "+")
}

// Features returns the attention-kernel paths v needs. Theta and RotaryDim
// are RoPE's and need none.
func (v AttentionVariant) Features() AttentionFeatures {
	var f AttentionFeatures
	if v.Window > 0 {
		f |= AttnWindow
	}
	if v.Softcap > 0 {
		f |= AttnSoftcap
	}
	if v.Sinks {
		f |= AttnSinks
	}
	return f
}

// Validate checks v's values for heads of headDim lanes.
func (v AttentionVariant) Validate(headDim int) error {
	switch {
	case v.Window < 0:
		return fmt.Errorf("attention variant: window %d", v.Window)
	case math.IsNaN(v.Theta) || math.IsInf(v.Theta, 0) || v.Theta < 0:
		return fmt.Errorf("attention variant: rope theta %v", v.Theta)
	case v.RotaryDim < 0 || v.RotaryDim > headDim || v.RotaryDim%2 != 0:
		return fmt.Errorf("attention variant: rotary dim %d for head dim %d, want an even number at most %d", v.RotaryDim, headDim, headDim)
	case math.IsNaN(float64(v.Softcap)) || math.IsInf(float64(v.Softcap), 0) || v.Softcap < 0:
		return fmt.Errorf("attention variant: softcap %v", v.Softcap)
	}
	return nil
}

// CheckAttentionVariant returns an error naming each feature v needs that
// a kernel implementing has does not.
func CheckAttentionVariant(kernel string, has AttentionFeatures, v AttentionVariant, headDim int) error {
	if err := v.Validate(headDim); err != nil {
		return fmt.Errorf("%s: %w", kernel, err)
	}
	if missing := v.Features() &^ has; missing != 0 {
		return fmt.Errorf("%s: attention variant needs %s, which the kernel (%s) does not implement", kernel, missing, has)
	}
	return nil
}

// RoPETable returns the cos_sin_table a RoPE kernel such as
// [QKNormRoPEKVAppend] reads to rotate positions 0 .. maxPos-1 with v's
// theta, for heads of headDim lanes. Row pos holds v's rotary dim floats
// (headDim when RotaryDim is 0): the cosines of its pairs, then their
// sines, or each pair's cosine and sine side by side when interleaved.
// A model whose local and global layers differ only in theta runs one
// kernel with two tables.
func (v AttentionVariant) RoPETable(maxPos, headDim int, interleaved bool) ([]float32, error) {
	if err := v.Validate(headDim); err != nil {
		return nil, err
	}
	if !(v.Theta > 0) {
		return nil, fmt.Errorf("attention variant: rope theta %v, want a positive base", v.Theta)
	}
	if maxPos < 1 {
		return nil, fmt.Errorf("attention variant: rope table of %d positions", maxPos)
	}
	rd := v.RotaryDim
	if rd == 0 {
		rd = headDim
	}
	half := rd / 2
	tab := make([]float32, maxPos*rd)
	for pos := range maxPos {
		row := tab[pos*rd : (pos+1)*rd]
		for i := range half {
			ang := float64(pos) * math.Pow(v.Theta, -float64(2*i)/float64(rd))
			c, s := float32(math.Cos(ang)), float32(math.Sin(ang))
			if interleaved {
				row[2*i], row[2*i+1] = c, s
			} else {
				row[i], row[i+half] = c, s
			}
		}
	}
	return tab, nil
}

// AttentionVariantCDecl declares eg_attn_variant, the C layout of an
// [AttentionVariant]: 24 bytes, 8-byte aligned.
const AttentionVariantCDecl = `#ifndef EG_ATTN_VARIANT
#define EG_ATTN_VARIANT
struct eg_attn_variant {
    int window;          // 0: all keys
    int rotary_dim;      // 0: the whole head
    float theta;
    float softcap;       // 0: none
    const float* sinks;  // [query heads] logits, or null
};
#endif
`

// CInit returns a C++ expression of type eg_attn_variant holding v, with
// sinks, a C++ expression of type const float*, as its sinks pointer
// ("nullptr" when v has none).
func (v AttentionVariant) CInit(sinks string) string {
	if !v.Sinks {
		sinks = "nullptr"
	}
	return fmt.Sprintf("eg_attn_variant{%d, %d, %s, %s, %s}", v.Window, v.RotaryDim,
		floatC(float32(v.Theta)), floatC(v.Softcap), sinks)
}

func floatC(f float32) string {
	s := fmt.Sprintf("%v", f)
	if !strings.ContainsAny(s, ".e") {
		s += ".0"
	}
	return s + "f"
}

// logit applies v's softcap to s, a scaled logit in natural
// units, as the kernels do.
func (v AttentionVariant) logit(s float64) float64 {
	if v.Softcap > 0 {
		c := float64(v.Softcap)
		return c * math.Tanh(s/c)
	}
	return s
}

// attends reports whether a query at position p attends key position t
// under v.
func (v AttentionVariant) attends(p, t int) bool {
	return t <= p && (v.Window == 0 || t > p-v.Window)
}

// Attend writes to out the float64 attention output of a query at position
// pos under v: score(t) is its scaled logit for key position t, value(t, j)
// lane j of that key's value, and sink the head's sink logit when v has
// Sinks.
func (v AttentionVariant) Attend(pos int, score func(t int) float64, value func(t, j int) float64, sink float64, out []float64) {
	var ts []int
	var s []float64
	mx := math.Inf(-1)
	for t := 0; t <= pos; t++ {
		if !v.attends(pos, t) {
			continue
		}
		ts = append(ts, t)
		s = append(s, v.logit(score(t)))
		mx = max(mx, s[len(s)-1])
	}
	if v.Sinks {
		mx = max(mx, sink)
	}
	var sum float64
	for i := range s {
		s[i] = math.Exp(s[i] - mx)
		sum += s[i]
	}
	if v.Sinks {
		sum += math.Exp(sink - mx)
	}
	for j := range out {
		var o float64
		for i, t := range ts {
			o += s[i] * value(t, j)
		}
		out[j] = o / sum
	}
}

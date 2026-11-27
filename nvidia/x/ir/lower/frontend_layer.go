package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/host/shape/rope"
	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
	"math"
)

// A FrontendLayer is one decoder layer lowered from [modelfacts] records. It is a
// sequence of stages, each an imported graph, with holes between them for
// the computations the layer leaves to other components.
type FrontendLayer struct {
	// Stages are in execution order. A stage's inputs are the layer input
	// "layer_in", the RoPE tables, earlier stage outputs and hole outputs,
	// each named by its tensor leaf; its output is a tensor named after the
	// stage.
	Stages []FrontendStage
	// Holes are the computations no stage lowers.
	Holes []Hole
	// Unlowered names the holes, in order.
	Unlowered []string
	// WeightMap maps every checkpoint tensor the layer reads to its shape.
	WeightMap map[string][]int
}

// A FrontendStage is a lowered part of a layer. Its Plan is nil: [Compile]
// does not yet cover every width a model uses (a skinny GEMM needs K a
// multiple of 256, a row kernel a supported width), so callers compile
// the Expr for the shapes they serve.
type FrontendStage struct {
	// Name is the stage's name and the leaf name of its output.
	Name string
	// Out is the dtype the output is stored in.
	Out DType
	ImportResult
}

// A Hole is a computation of a layer that no stage lowers: the attention
// core, which lane 71's kernels fill, or routed experts.
type Hole struct {
	// Name is the hole's name and the leaf name of its output.
	Name string
	// Inputs name the stage outputs the hole reads.
	Inputs []string
	// Out and Shape are the stored dtype and shape of the output.
	Out   DType
	Shape []int
	// Attention is set for the attention core. Its q and k inputs are
	// [tokens, heads·HeadDim] in the column order of [Weight.Interleave].
	Attention *AttentionHole
	// Experts is set for routed experts.
	Experts *modelfacts.Experts
}

// AttentionHole holds the facts the attention core needs.
type AttentionHole struct {
	Heads, KVHeads, HeadDim int
	modelfacts.Attention
}

// An Interleave reorders the leading RotaryDim rows of each HeadDim-row
// block of a weight from rotate-half order, where row i pairs with row
// i+RotaryDim/2, to interleaved order, where row 2i pairs with row 2i+1.
// The lowered RoPE rotates interleaved pairs; queries and keys permuted
// alike give the same attention scores. The zero Interleave is the
// identity.
type Interleave struct {
	HeadDim, RotaryDim int
}

// Source returns the source row stored at row i of the reordered weight.
func (p Interleave) Source(i int) int {
	if p.RotaryDim == 0 {
		return i
	}
	head, c := i/p.HeadDim, i%p.HeadDim
	if c < p.RotaryDim {
		half := p.RotaryDim / 2
		c = c/2 + (c%2)*half
	}
	return head*p.HeadDim + c
}

// ImportLayer lowers layer i of m for a step of tokens rows. The stages
// are:
//
//	attn_norm  x = AttnNorm(layer_in), stored BF16
//	q, k       RoPE(QKNorm(x·Qᵀ + b)), FP32
//	v          x·Vᵀ + b, FP32
//	attention  (hole) softmax(Scale·q·kᵀ)·v, stored BF16
//	attn_out   layer_in + Residual·PostAttnNorm(attention·Oᵀ + b), stored BF16
//	mlp        attn_out + Residual·PostMLPNorm(Down(act(Gate·n)·Up·n)), FP32
//
// with n = MLPNorm(attn_out). RoPE reads the tables "rope_cos_q",
// "rope_sin_q", "rope_cos_k" and "rope_sin_k" from [RoPETables]. For a
// layer with routed experts, the mlp stage splits around an "experts" hole.
// Every branch follows the facts; nothing depends on a model's name.
// ImportLayer refuses a record with a fact it would drop; see layerCaps.
func ImportLayer(m *modelfacts.Model, i, tokens int) (FrontendLayer, error) {
	if err := m.Validate(); err != nil {
		return FrontendLayer{}, fmt.Errorf("import layer: %w", err)
	}
	if i < 0 || i >= len(m.Layers) {
		return FrontendLayer{}, fmt.Errorf("import layer: layer %d of %d", i, len(m.Layers))
	}
	if tokens <= 0 {
		return FrontendLayer{}, fmt.Errorf("import layer: %d tokens", tokens)
	}
	if err := layerCaps.Check(m); err != nil {
		return FrontendLayer{}, err
	}
	f := &m.Layers[i]
	b := &layerBuilder{facts: f, hidden: m.Hidden, tokens: tokens, out: FrontendLayer{WeightMap: make(map[string][]int)}}
	steps := []func() error{b.attnNorm, b.query, b.key, b.value, b.attention, b.attnOut}
	if f.MLP.Experts != nil {
		steps = append(steps, b.mlpNorm, b.experts)
	}
	steps = append(steps, b.mlp)
	for _, step := range steps {
		if err := step(); err != nil {
			return FrontendLayer{}, fmt.Errorf("import layer %d: %w", i, err)
		}
	}
	return b.out, nil
}

// layerCaps records what [ImportLayer] does with each fact. The holes
// carry the attention and experts facts to the kernels that fill them,
// and [RoPETables], not the stages, reads the RoPE frequencies.
var layerCaps = &modelfacts.Caps{
	Name: "import layer",
	Fields: map[string]modelfacts.Cap{
		"hidden": modelfacts.Lower(),
		"vocab":  modelfacts.Ignore("a layer has no embedding or output head"),
		// The stages declare BF16 weights, and the attention hole does
		// not say how its cache is stored.
		"weights":        modelfacts.Only("bf16"),
		"weight_format":  modelfacts.Only(),
		"mtp":            modelfacts.Only(),
		"kv_cache":       modelfacts.Only("bf16"),
		"embed_scale":    modelfacts.Ignore("a layer has no embedding or output head"),
		"visits.ordinal": modelfacts.Only(),
		"visits.layer":   modelfacts.Only(),
		"visits.kv_slot": modelfacts.Only(),

		"layers.kind":            modelfacts.Only(modelfacts.LayerKind(""), modelfacts.LayerAttention),
		"layers.gated_delta_net": modelfacts.Only(),
		"layers.heads":           modelfacts.Lower(),
		"layers.kv_heads":        modelfacts.Lower(),
		"layers.head_dim":        modelfacts.Lower(),

		"layers.attn_norm.weight":      modelfacts.Lower(),
		"layers.attn_norm.eps":         modelfacts.Lower(),
		"layers.attn_norm.offset":      modelfacts.Lower(),
		"layers.attn_norm.dtype":       modelfacts.Only(""),
		"layers.post_attn_norm":        modelfacts.Lower(),
		"layers.post_attn_norm.weight": modelfacts.Lower(),
		"layers.post_attn_norm.eps":    modelfacts.Lower(),
		"layers.post_attn_norm.offset": modelfacts.Lower(),
		"layers.post_attn_norm.dtype":  modelfacts.Only(""),
		"layers.mlp_norm.weight":       modelfacts.Lower(),
		"layers.mlp_norm.eps":          modelfacts.Lower(),
		"layers.mlp_norm.offset":       modelfacts.Lower(),
		"layers.mlp_norm.dtype":        modelfacts.Only(""),
		"layers.post_mlp_norm":         modelfacts.Lower(),
		"layers.post_mlp_norm.weight":  modelfacts.Lower(),
		"layers.post_mlp_norm.eps":     modelfacts.Lower(),
		"layers.post_mlp_norm.offset":  modelfacts.Lower(),
		"layers.post_mlp_norm.dtype":   modelfacts.Only(""),
		"layers.qk_norm":               modelfacts.Lower(),
		"layers.qk_norm.q.weight":      modelfacts.Lower(),
		"layers.qk_norm.q.eps":         modelfacts.Lower(),
		"layers.qk_norm.q.offset":      modelfacts.Lower(),
		"layers.qk_norm.q.dtype":       modelfacts.Only(""),
		"layers.qk_norm.k.weight":      modelfacts.Lower(),
		"layers.qk_norm.k.eps":         modelfacts.Lower(),
		"layers.qk_norm.k.offset":      modelfacts.Lower(),
		"layers.qk_norm.k.dtype":       modelfacts.Only(""),

		"layers.q.weight": modelfacts.Lower(),
		"layers.q.bias":   modelfacts.Lower(),
		"layers.k.weight": modelfacts.Lower(),
		"layers.k.bias":   modelfacts.Lower(),
		"layers.v.weight": modelfacts.Lower(),
		"layers.v.bias":   modelfacts.Lower(),
		"layers.o.weight": modelfacts.Lower(),
		"layers.o.bias":   modelfacts.Lower(),

		"layers.rope":             modelfacts.Lower(),
		"layers.rope.theta":       modelfacts.Ignore("RoPETables reads it; the stages take the tables as inputs"),
		"layers.rope.rotary_dim":  modelfacts.Lower(),
		"layers.rope.interleaved": modelfacts.Lower(),
		"layers.rope.scaling":     modelfacts.Ignore("RoPETables reads it; the stages take the tables as inputs"),

		"layers.attention.scale":          modelfacts.Lower(),
		"layers.attention.scale_expr":     modelfacts.Only(),
		"layers.attention.sliding_window": modelfacts.Lower(),
		// No stage computes the gate, and the hole's output is the
		// attention core alone.
		"layers.attention.packed_q_gate": modelfacts.Only(false),
		"layers.attention.output_gate":   modelfacts.Only(false),
		"layers.attention.softcap":       modelfacts.Lower(),
		"layers.attention.sinks":         modelfacts.Lower(),

		"layers.residual":                      modelfacts.Lower(),
		"layers.mlp.activation":                modelfacts.Lower(),
		"layers.mlp.intermediate":              modelfacts.Lower(),
		"layers.mlp.gate.weight":               modelfacts.Lower(),
		"layers.mlp.gate.bias":                 modelfacts.Lower(),
		"layers.mlp.up.weight":                 modelfacts.Lower(),
		"layers.mlp.up.bias":                   modelfacts.Lower(),
		"layers.mlp.down.weight":               modelfacts.Lower(),
		"layers.mlp.down.bias":                 modelfacts.Lower(),
		"layers.mlp.experts":                   modelfacts.Lower(),
		"layers.mlp.experts.count":             modelfacts.Lower(),
		"layers.mlp.experts.top_k":             modelfacts.Lower(),
		"layers.mlp.experts.intermediate":      modelfacts.Lower(),
		"layers.mlp.experts.router":            modelfacts.Lower(),
		"layers.mlp.experts.score":             modelfacts.Lower(),
		"layers.mlp.experts.selection_bias":    modelfacts.Lower(),
		"layers.mlp.experts.selection_bias_on": modelfacts.Only(""),
		"layers.mlp.experts.normalize":         modelfacts.Lower(),
		"layers.mlp.experts.normalize_eps":     modelfacts.Only(0.0),
		"layers.mlp.experts.scale":             modelfacts.Lower(),
		"layers.mlp.experts.router_dtype":      modelfacts.Only(""),
		"layers.mlp.experts.combine_dtype":     modelfacts.Only(""),
		"layers.mlp.shared_expert_gate":        modelfacts.Only(),
		"layers.mlp.experts.weight_format":     modelfacts.Only(""),
		"layers.mlp.experts.tensor_prefix":     modelfacts.Only(""),
	},
}

type layerBuilder struct {
	facts  *modelfacts.Layer
	hidden int
	tokens int
	out    FrontendLayer
	l      *lowerer // the stage being built
}

func (b *layerBuilder) weight(name string, shape ...int) value {
	b.out.WeightMap[name] = shape
	return b.l.weight(name, BF16, shape)
}

// rotatedWeight is a weight whose rows feed RoPE, reordered to the
// interleaved layout when the checkpoint stores rotate-half pairs.
func (b *layerBuilder) rotatedWeight(name string, shape ...int) value {
	w := b.weight(name, shape...)
	if r := b.facts.RoPE; r != nil && !r.Interleaved {
		w.leaf.interleave = Interleave{HeadDim: b.facts.HeadDim, RotaryDim: r.RotaryDim}
	}
	return w
}

// finish ends the stage whose root is v, storing it as d.
func (b *layerBuilder) finish(name string, v value, d DType) error {
	var err error
	if d == BF16 {
		if v, err = b.l.convert(v, d); err != nil {
			return err
		}
	}
	res, err := b.l.optimize(v)
	if err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	b.out.Stages = append(b.out.Stages, FrontendStage{Name: name, Out: d, ImportResult: res})
	b.l = nil
	return nil
}

func (b *layerBuilder) attnNorm() error {
	b.l = newLowerer()
	h := b.l.input("layer_in", BF16, []int{b.tokens, b.hidden})
	x, err := b.norm(h, b.facts.AttnNorm, b.hidden)
	if err != nil {
		return err
	}
	return b.finish("attn_norm", x, BF16)
}

// norm is an RMSNorm of x over its last axis of width d.
func (b *layerBuilder) norm(x value, n modelfacts.Norm, d int) (value, error) {
	return b.normWeight(x, n, b.weight(n.Weight, d))
}

func (b *layerBuilder) normWeight(x value, n modelfacts.Norm, w value) (value, error) {
	g, err := b.l.convert(w, F32)
	if err != nil {
		return value{}, err
	}
	if n.Offset != 0 {
		if g, err = b.l.binary("add", g, b.l.constant(float32(n.Offset), F32)); err != nil {
			return value{}, err
		}
	}
	return b.l.rmsNorm(x, g, float32(n.Eps))
}

// project is x·wᵀ + bias for a projection with out rows.
func (b *layerBuilder) project(x value, p modelfacts.Projection, out, in int) (value, error) {
	return b.projectWith(x, p, out, in, b.weight)
}

// projectWith is project with the weights declared by weight.
func (b *layerBuilder) projectWith(x value, p modelfacts.Projection, out, in int, weight func(string, ...int) value) (value, error) {
	y, err := b.l.matmul(x, weight(p.Weight, out, in), false)
	if err != nil || p.Bias == "" {
		return y, err
	}
	bias, err := b.l.convert(weight(p.Bias, out), F32)
	if err != nil {
		return value{}, err
	}
	return b.l.binary("add", y, bias)
}

func (b *layerBuilder) query() error {
	var n *modelfacts.Norm
	if b.facts.QKNorm != nil {
		n = &b.facts.QKNorm.Q
	}
	return b.rotated("q", b.facts.Q, b.facts.Heads, n)
}

func (b *layerBuilder) key() error {
	var n *modelfacts.Norm
	if b.facts.QKNorm != nil {
		n = &b.facts.QKNorm.K
	}
	return b.rotated("k", b.facts.K, b.facts.KVHeads, n)
}

// rotated lowers a query or key: the projection, the per-head norm and RoPE.
func (b *layerBuilder) rotated(name string, p modelfacts.Projection, heads int, n *modelfacts.Norm) error {
	f := b.facts
	b.l = newLowerer()
	x := b.l.input("attn_norm", BF16, []int{b.tokens, b.hidden})
	y, err := b.projectWith(x, p, heads*f.HeadDim, b.hidden, b.rotatedWeight)
	if err != nil {
		return err
	}
	rows := []int{b.tokens * heads, f.HeadDim}
	if y, err = b.l.reshape(y, rows); err != nil {
		return err
	}
	if n != nil {
		if y, err = b.normWeight(y, *n, b.rotatedWeight(n.Weight, f.HeadDim)); err != nil {
			return err
		}
	}
	// Interleaved pairs rotate as y·cos + pair(y)·sgn·sin.
	cos := b.l.input("rope_cos_"+name, F32, rows)
	sin := b.l.input("rope_sin_"+name, F32, rows)
	sw, err := b.l.pair(y)
	if err != nil {
		return err
	}
	sg, err := b.l.sgn(y)
	if err != nil {
		return err
	}
	a, err := b.l.binary("mul", y, cos)
	if err == nil {
		sw, err = b.l.binary("mul", sw, sg)
	}
	if err == nil {
		sw, err = b.l.binary("mul", sw, sin)
	}
	if err == nil {
		a, err = b.l.binary("add", a, sw)
	}
	if err == nil {
		a, err = b.l.reshape(a, []int{b.tokens, heads * f.HeadDim})
	}
	if err != nil {
		return err
	}
	return b.finish(name, a, F32)
}

func (b *layerBuilder) value() error {
	f := b.facts
	b.l = newLowerer()
	x := b.l.input("attn_norm", BF16, []int{b.tokens, b.hidden})
	y, err := b.project(x, f.V, f.KVHeads*f.HeadDim, b.hidden)
	if err != nil {
		return err
	}
	return b.finish("v", y, F32)
}

func (b *layerBuilder) attention() error {
	f := b.facts
	b.out.Holes = append(b.out.Holes, Hole{
		Name:      "attention",
		Inputs:    []string{"q", "k", "v"},
		Out:       BF16,
		Shape:     []int{b.tokens, f.Heads * f.HeadDim},
		Attention: &AttentionHole{Heads: f.Heads, KVHeads: f.KVHeads, HeadDim: f.HeadDim, Attention: f.Attention},
	})
	if f.Attention.Sinks != "" {
		b.out.WeightMap[f.Attention.Sinks] = []int{f.Heads}
	}
	b.out.Unlowered = append(b.out.Unlowered, "attention")
	return nil
}

// residual is h + Residual·PostNorm(y), with h the BF16 residual stream.
func (b *layerBuilder) residual(h, y value, post *modelfacts.Norm) (value, error) {
	var err error
	if post != nil {
		if y, err = b.norm(y, *post, b.hidden); err != nil {
			return value{}, err
		}
	}
	if r := b.facts.Residual; r != 1 {
		if y, err = b.l.binary("mul", y, b.l.constant(float32(r), F32)); err != nil {
			return value{}, err
		}
	}
	h32, err := b.l.convert(h, F32)
	if err != nil {
		return value{}, err
	}
	return b.l.binary("add", y, h32)
}

func (b *layerBuilder) attnOut() error {
	f := b.facts
	b.l = newLowerer()
	a := b.l.input("attention", BF16, []int{b.tokens, f.Heads * f.HeadDim})
	h := b.l.input("layer_in", BF16, []int{b.tokens, b.hidden})
	y, err := b.project(a, f.O, b.hidden, f.Heads*f.HeadDim)
	if err == nil {
		y, err = b.residual(h, y, f.PostAttnNorm)
	}
	if err != nil {
		return err
	}
	return b.finish("attn_out", y, BF16)
}

func (b *layerBuilder) mlpNorm() error {
	b.l = newLowerer()
	h := b.l.input("attn_out", BF16, []int{b.tokens, b.hidden})
	n, err := b.norm(h, b.facts.MLPNorm, b.hidden)
	if err != nil {
		return err
	}
	return b.finish("mlp_norm", n, BF16)
}

func (b *layerBuilder) experts() error {
	e := b.facts.MLP.Experts
	b.out.WeightMap[e.Router] = []int{e.Count, b.hidden}
	if e.SelectionBias != "" {
		b.out.WeightMap[e.SelectionBias] = []int{e.Count}
	}
	b.out.Holes = append(b.out.Holes, Hole{
		Name:    "experts",
		Inputs:  []string{"mlp_norm"},
		Out:     F32,
		Shape:   []int{b.tokens, b.hidden},
		Experts: e,
	})
	b.out.Unlowered = append(b.out.Unlowered, "experts")
	return nil
}

// mlp lowers the feed-forward block and the second residual. For a dense
// layer the term is the MLP sub-block term the deleted config importer
// built (see testdata/llama-3.2-1b-mlp.fingerprint).
func (b *layerBuilder) mlp() error {
	f := b.facts
	b.l = newLowerer()
	h := b.l.input("attn_out", BF16, []int{b.tokens, b.hidden})
	var y value
	var err error
	if f.MLP.Experts == nil {
		var n value
		if n, err = b.norm(h, f.MLPNorm, b.hidden); err == nil {
			n, err = b.l.convert(n, BF16)
		}
		if err == nil {
			y, err = b.gated(n)
		}
	} else {
		y = b.l.input("experts", F32, []int{b.tokens, b.hidden})
		if f.MLP.Gate.Weight != "" {
			n := b.l.input("mlp_norm", BF16, []int{b.tokens, b.hidden})
			var shared value
			if shared, err = b.gated(n); err == nil {
				y, err = b.l.binary("add", shared, y)
			}
		}
	}
	if err == nil {
		y, err = b.residual(h, y, f.PostMLPNorm)
	}
	if err != nil {
		return err
	}
	return b.finish("mlp", y, F32)
}

// gated is Down(act(Gate·n) ⊙ Up·n) for BF16 n.
func (b *layerBuilder) gated(n value) (value, error) {
	mlp := b.facts.MLP
	d, inter := b.hidden, mlp.Intermediate
	u, err := b.project(n, mlp.Up, inter, d)
	if err != nil {
		return value{}, err
	}
	g, err := b.project(n, mlp.Gate, inter, d)
	if err != nil {
		return value{}, err
	}
	a, err := b.activation(g, mlp.Activation)
	if err == nil {
		a, err = b.l.binary("mul", a, u)
	}
	if err == nil {
		a, err = b.l.convert(a, BF16)
	}
	if err != nil {
		return value{}, err
	}
	return b.project(a, mlp.Down, d, inter)
}

// geluTanhScale is 2·sqrt(2/π): gelu_tanh(x) = x·sigmoid(2·sqrt(2/π)·(x + 0.044715·x³)),
// the identity 0.5·(1 + tanh(z)) = sigmoid(2z) applied to the tanh form.
var geluTanhScale = float32(2 * math.Sqrt(2/math.Pi))

func (b *layerBuilder) activation(g value, act string) (value, error) {
	l := b.l
	var z value
	var err error
	switch act {
	case modelfacts.ActivationSiLU:
		z = g
	case modelfacts.ActivationGELUTanh:
		var g3 value
		if g3, err = l.binary("mul", g, g); err == nil {
			g3, err = l.binary("mul", g3, g)
		}
		if err == nil {
			g3, err = l.binary("mul", g3, l.constant(0.044715, F32))
		}
		if err == nil {
			z, err = l.binary("add", g, g3)
		}
		if err == nil {
			z, err = l.binary("mul", z, l.constant(geluTanhScale, F32))
		}
	default:
		return value{}, fmt.Errorf("activation %q is not lowered", act)
	}
	if err != nil {
		return value{}, err
	}
	s, err := l.unary("sigmoid", z)
	if err != nil {
		return value{}, err
	}
	return l.binary("mul", g, s)
}

// RoPETables returns the cosine and sine tables a layer's q or k stage
// reads, for heads heads at the given token positions: [len(positions)·heads,
// HeadDim] in the interleaved column order, with cos 1 and sin 0 past the
// rotary columns.
func RoPETables(f *modelfacts.Layer, heads int, positions []int) (cos, sin Value) {
	d := f.HeadDim
	shape := []int{len(positions) * heads, d}
	cos = Value{Shape: shape, Data: make([]float64, shape[0]*d)}
	sin = Value{Shape: shape, Data: make([]float64, shape[0]*d)}
	if f.RoPE == nil {
		for i := range cos.Data {
			cos.Data[i] = 1
		}
		return cos, sin
	}
	inv := InverseFrequencies(*f.RoPE)
	for t, pos := range positions {
		for h := range heads {
			row := (t*heads + h) * d
			for c := range d {
				if c >= f.RoPE.RotaryDim {
					cos.Data[row+c] = 1
					continue
				}
				angle := float64(pos) * inv[c/2]
				cos.Data[row+c], sin.Data[row+c] = math.Cos(angle), math.Sin(angle)
			}
		}
	}
	return cos, sin
}

// InverseFrequencies returns the RotaryDim/2 inverse frequencies of r,
// θ^(-2i/RotaryDim), rescaled as r.Scaling says. Llama3 frequencies are
// the float32 values transformers computes (see package rope); they need a
// positive even RotaryDim, as [modelfacts.Model.Validate] requires.
func InverseFrequencies(r modelfacts.RoPE) []float64 {
	s := r.Scaling
	if s != nil && s.Type == modelfacts.ScalingLlama3 {
		f32, err := rope.InvFreq(r.Theta, r.RotaryDim)
		if err != nil {
			panic(err)
		}
		rope.Smooth{Factor: s.Factor, LowFreqFactor: s.LowFreqFactor, HighFreqFactor: s.HighFreqFactor, OriginalMaxPositionEmbeddings: s.OriginalMaxPos}.Scale(f32)
		inv := make([]float64, len(f32))
		for i, f := range f32 {
			inv[i] = float64(f)
		}
		return inv
	}
	inv := make([]float64, r.RotaryDim/2)
	for i := range inv {
		inv[i] = 1 / math.Pow(r.Theta, float64(2*i)/float64(r.RotaryDim))
	}
	if s != nil && s.Type == modelfacts.ScalingLinear {
		for i := range inv {
			inv[i] /= s.Factor
		}
	}
	return inv
}

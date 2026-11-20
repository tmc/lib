// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import (
	"fmt"
	"math"
)

// RoPE is rotate-half rotary position embedding (the Llama and Qwen form):
// for i < Dim/2, x[i] and x[i+Dim/2] rotate by position·Theta^(-2i/Dim).
// BF16Frequencies rounds the inverse frequencies to bfloat16 first, as the
// released DNeo drafter does.
type RoPE struct {
	Theta           float64
	BF16Frequencies bool
}

// Apply rotates each head of x, heads×dim values, in place.
func (r RoPE) Apply(x []float32, dim, position int) {
	half := dim / 2
	for h := 0; h+dim <= len(x); h += dim {
		v := x[h : h+dim]
		for i := range half {
			inv := float32(1 / math.Pow(r.Theta, float64(2*i)/float64(dim)))
			if r.BF16Frequencies {
				inv = RoundBF16(inv)
			}
			theta := float64(float32(position) * inv)
			c, s := float32(math.Cos(theta)), float32(math.Sin(theta))
			a, b := v[i], v[i+half]
			v[i], v[i+half] = a*c-b*s, b*c+a*s
		}
	}
}

// RoundBF16 rounds x to the nearest bfloat16, ties to even.
func RoundBF16(x float32) float32 {
	b := math.Float32bits(x)
	if x != x {
		return x
	}
	b += 0x7fff + (b>>16)&1
	return math.Float32frombits(b &^ 0xffff)
}

// A Layer is one Qwen3-style drafter layer of the DFlash family (DFlash,
// DFlash-2, DNeo). Block queries attend to context keys and values projected
// straight from the encoded target features, and to the block's own keys
// under Mode. Matrices are PyTorch layout, [out][in] row-major.
//
// When Group is not zero the layer has DFlash-2/DNeo convolutions: each
// sublayer's normalized input goes through stage 0 of a [Conv2] and its
// output through stage 1, with coefficients ConvBase [stage][tap][width]
// plus ConvProjection·(normalized input), [4·Width/Group][Width], split by
// [SplitConvProjection].
type Layer struct {
	Heads      Heads
	Width, FFN int
	Eps        float32
	Mode       Mode

	Q, K, V, O         []float32
	QNorm, KNorm       []float32
	InputNorm, MLPNorm []float32
	Gate, Up, Down     []float32

	Group                            int
	AttnConvBase, AttnConvProjection []float32
	MLPConvBase, MLPConvProjection   []float32
}

func (l *Layer) valid() bool {
	h, w := l.Heads, l.Width
	ok := h.valid() && w > 0 && l.FFN > 0 && l.Eps > 0 &&
		len(l.Q) == h.Query*h.Dim*w && len(l.K) == h.KV*h.Dim*w && len(l.V) == len(l.K) && len(l.O) == w*h.Query*h.Dim &&
		len(l.QNorm) == h.Dim && len(l.KNorm) == h.Dim && len(l.InputNorm) == w && len(l.MLPNorm) == w &&
		len(l.Gate) == l.FFN*w && len(l.Up) == len(l.Gate) && len(l.Down) == w*l.FFN
	if !ok || l.Group == 0 {
		return ok
	}
	groups := w / l.Group
	return w%l.Group == 0 && len(l.AttnConvBase) == 4*w && len(l.MLPConvBase) == 4*w &&
		len(l.AttnConvProjection) == 4*groups*w && len(l.MLPConvProjection) == len(l.AttnConvProjection)
}

// Context projects encoded context features, rows of Width values at the
// given positions, into the layer's keys and values: K is KNorm per head
// and RoPE, V is the plain projection. No input norm is applied.
func (l *Layer) Context(features []float32, positions []int, rope RoPE) (k, v []float32, err error) {
	if !l.valid() || len(features) != len(positions)*l.Width {
		return nil, nil, fmt.Errorf("layer context: %w", errShape)
	}
	h := l.Heads
	for i, p := range positions {
		f := features[i*l.Width : (i+1)*l.Width]
		kr, err := headNorm(matvec(l.K, f, h.KV*h.Dim), l.KNorm, h.Dim, l.Eps)
		if err != nil {
			return nil, nil, err
		}
		rope.Apply(kr, h.Dim, p)
		k = append(k, kr...)
		v = append(v, matvec(l.V, f, h.KV*h.Dim)...)
	}
	return k, v, nil
}

// Forward runs the layer on one block of len(positions) rows of Width
// values. ck and cv are the context keys and values from [Layer.Context],
// prefix rows then memory rows.
func (l *Layer) Forward(x, ck, cv []float32, positions []int, rope RoPE) ([]float32, error) {
	h, w := l.Heads, l.Width
	block := len(positions)
	if !l.valid() || block < 1 || len(x) != block*w || len(ck)%(h.KV*h.Dim) != 0 || len(cv) != len(ck) {
		return nil, fmt.Errorf("layer forward: %w", errShape)
	}
	ctx := len(ck) / (h.KV * h.Dim)

	normed, err := rowNorm(x, l.InputNorm, w, l.Eps)
	if err != nil {
		return nil, err
	}
	in, finish, err := l.prepare(normed, l.AttnConvBase, l.AttnConvProjection, block)
	if err != nil {
		return nil, err
	}
	var q, bk, bv []float32
	for i, p := range positions {
		row := in[i*w : (i+1)*w]
		qr, err := headNorm(matvec(l.Q, row, h.Query*h.Dim), l.QNorm, h.Dim, l.Eps)
		if err != nil {
			return nil, err
		}
		kr, err := headNorm(matvec(l.K, row, h.KV*h.Dim), l.KNorm, h.Dim, l.Eps)
		if err != nil {
			return nil, err
		}
		rope.Apply(qr, h.Dim, p)
		rope.Apply(kr, h.Dim, p)
		q, bk, bv = append(q, qr...), append(bk, kr...), append(bv, matvec(l.V, row, h.KV*h.Dim)...)
	}
	att, err := Attend(q, append(append([]float32(nil), ck...), bk...), append(append([]float32(nil), cv...), bv...), Mask(ctx, 0, block, l.Mode), h)
	if err != nil {
		return nil, err
	}
	o := rowsMatvec(l.O, att, h.Query*h.Dim, w)
	if o, err = l.finish(o, l.AttnConvBase, finish, block); err != nil {
		return nil, err
	}
	mid := add(x, o)

	normed, err = rowNorm(mid, l.MLPNorm, w, l.Eps)
	if err != nil {
		return nil, err
	}
	in, finish, err = l.prepare(normed, l.MLPConvBase, l.MLPConvProjection, block)
	if err != nil {
		return nil, err
	}
	gate := rowsMatvec(l.Gate, in, w, l.FFN)
	up := rowsMatvec(l.Up, in, w, l.FFN)
	for i, g := range gate {
		gate[i] = g / (1 + float32(math.Exp(float64(-g)))) * up[i]
	}
	down := rowsMatvec(l.Down, gate, l.FFN, w)
	if down, err = l.finish(down, l.MLPConvBase, finish, block); err != nil {
		return nil, err
	}
	return add(mid, down), nil
}

// prepare applies stage 0 of a sublayer's convolution to its normalized
// input and returns the stage 1 correction for finish.
func (l *Layer) prepare(normed, base, proj []float32, block int) (out, finish []float32, err error) {
	if l.Group == 0 {
		return normed, nil, nil
	}
	groups := l.Width / l.Group
	p := rowsMatvec(proj, normed, l.Width, 4*groups)
	prep, finish, err := SplitConvProjection(p, groups)
	if err != nil {
		return nil, nil, err
	}
	out, err = Conv2(normed, l.Width, block, base[:2*l.Width], prep, l.Group)
	return out, finish, err
}

func (l *Layer) finish(x, base, finish []float32, block int) ([]float32, error) {
	if l.Group == 0 {
		return x, nil
	}
	return Conv2(x, l.Width, block, base[2*l.Width:], finish, l.Group)
}

func rowNorm(x, w []float32, width int, eps float32) ([]float32, error) {
	out := make([]float32, 0, len(x))
	for i := 0; i < len(x); i += width {
		r, err := RMSNorm(x[i:i+width], w, eps)
		if err != nil {
			return nil, err
		}
		out = append(out, r...)
	}
	return out, nil
}

func headNorm(x, w []float32, dim int, eps float32) ([]float32, error) {
	return rowNorm(x, w, dim, eps)
}

// rowsMatvec applies m [out][in] to each row of x.
func rowsMatvec(m, x []float32, in, out int) []float32 {
	y := make([]float32, 0, len(x)/in*out)
	for i := 0; i < len(x); i += in {
		y = append(y, matvec(m, x[i:i+in], out)...)
	}
	return y
}

func add(a, b []float32) []float32 {
	out := make([]float32, len(a))
	for i := range a {
		out[i] = a[i] + b[i]
	}
	return out
}

// A Backbone is a stack of drafter layers and a final RMSNorm.
type Backbone struct {
	Layers []*Layer
	Norm   []float32
	Eps    float32
	RoPE   RoPE
}

// Forward runs the backbone on block, rows of Width values at positions,
// against encoded context features (prefix rows, then memory rows) at
// contextPositions, and returns the normalized final hidden rows. DNeo
// drafts from rows 1 and on; row 0 is the anchor.
func (b *Backbone) Forward(block, context []float32, positions, contextPositions []int) ([]float32, error) {
	if len(b.Layers) == 0 {
		return nil, fmt.Errorf("backbone forward: no layers")
	}
	w := b.Layers[0].Width
	x := block
	for i, l := range b.Layers {
		ck, cv, err := l.Context(context, contextPositions, b.RoPE)
		if err != nil {
			return nil, fmt.Errorf("backbone layer %d: %w", i, err)
		}
		if x, err = l.Forward(x, ck, cv, positions, b.RoPE); err != nil {
			return nil, fmt.Errorf("backbone layer %d: %w", i, err)
		}
	}
	return rowNorm(x, b.Norm, w, b.Eps)
}

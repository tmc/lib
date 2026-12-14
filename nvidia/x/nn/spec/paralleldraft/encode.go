// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import (
	"fmt"
	"math"
)

// DenseEncode is the dense feature encoder of DFlash and DSpark: it projects
// one row's concatenated layer features (layers×width values) with
// projection, a [width][layers×width] row-major matrix, and RMS-normalizes
// the result with weight norm and epsilon eps.
//
// As in ds4-min's recorded DSpark reference, the projection uses fused
// float32 multiply-adds in input order and the sum of squares uses float64.
func DenseEncode(features, projection, norm []float32, eps float32) ([]float32, error) {
	width := len(norm)
	if width < 1 || len(features) == 0 || len(projection) != width*len(features) || !(eps > 0) || math.IsInf(float64(eps), 0) {
		return nil, fmt.Errorf("dense encode: %w", errShape)
	}
	if !finite(features, projection, norm) {
		return nil, fmt.Errorf("dense encode: nonfinite input")
	}
	x := make([]float32, width)
	cols := len(features)
	for row := range width {
		for col := range cols {
			x[row] = fma32(projection[row*cols+col], features[col], x[row])
		}
	}
	return RMSNorm(x, norm, eps)
}

// fma32 rounds a*b+c once, as in the arm64 DSpark reference. Go permits
// the compiler to fuse a*b+c but does not require it.
func fma32(a, b, c float32) float32 {
	p, q := float64(a)*float64(b), float64(c)
	s := p + q
	// The product is exact. Rounding the sum to float64 can change the
	// final rounding only at a float32 midpoint, which has at most 25
	// significant bits.
	const low = 1<<(53-25) - 1
	if math.Float64bits(s)&low != 0 {
		return float32(s)
	}
	// Recover the rounding error with FastTwoSum. If the sum was
	// inexact, step one float64 ulp toward the exact sum to break ties.
	if math.Abs(p) < math.Abs(q) {
		p, q = q, p
	}
	err := q - (s - p)
	if err > 0 {
		s = math.Nextafter(s, math.Inf(1))
	} else if err < 0 {
		s = math.Nextafter(s, math.Inf(-1))
	}
	return float32(s)
}

// RMSNorm returns x scaled by 1/sqrt(mean(x²)+eps) and by weight.
func RMSNorm(x, weight []float32, eps float32) ([]float32, error) {
	if len(x) == 0 || len(x) != len(weight) || !(eps > 0) {
		return nil, fmt.Errorf("rms norm: %w", errShape)
	}
	var sum float64
	for _, v := range x {
		sum += float64(v * v)
	}
	scale := float32(1 / math.Sqrt(sum/float64(len(x))+float64(eps)))
	out := make([]float32, len(x))
	for i := range x {
		out[i] = x[i] * scale * weight[i]
	}
	return out, nil
}

// MoFAWeights returns the Mixture-of-Features gate of DNeo: a float32
// softmax over router logits, one per target layer, restricted to the
// layers whose candidates entry is true. Other layers get weight zero. A
// nil candidates admits every layer.
func MoFAWeights(logits []float32, candidates []bool) ([]float32, error) {
	if len(logits) == 0 || candidates != nil && len(candidates) != len(logits) {
		return nil, fmt.Errorf("mofa weights: %w", errShape)
	}
	if !finite(logits) {
		return nil, fmt.Errorf("mofa weights: nonfinite logit")
	}
	admitted := func(i int) bool { return candidates == nil || candidates[i] }
	peak := float32(math.Inf(-1))
	for i, v := range logits {
		if admitted(i) {
			peak = max(peak, v)
		}
	}
	if math.IsInf(float64(peak), -1) {
		return nil, fmt.Errorf("mofa weights: no candidate layer")
	}
	w := make([]float32, len(logits))
	var sum float32
	for i, v := range logits {
		if admitted(i) {
			w[i] = float32(math.Exp(float64(v - peak)))
			sum += w[i]
		}
	}
	for i := range w {
		w[i] /= sum
	}
	return w, nil
}

// MoFA fuses features, rows of len(weights)×width values in [row][layer]
// order, into rows of width values: out[r][c] = Σ_l weights[l]·features[r][l][c],
// summed in layer order in float32 with each product rounded before the
// sum (no fused multiply-add), so a kernel can match it bit for bit. Every output coordinate mixes only the
// same coordinate across layers, so the encoder does no residual mixing.
//
// Layers with weight zero may be omitted from the journal: pass only the
// candidate layers' weights, in the journal's layer order.
func MoFA(features, weights []float32, width int) ([]float32, error) {
	layers := len(weights)
	if layers < 1 || width < 1 || len(features)%(layers*width) != 0 {
		return nil, fmt.Errorf("mofa: %w", errShape)
	}
	rows := len(features) / (layers * width)
	out := make([]float32, rows*width)
	for r := range rows {
		in := features[r*layers*width:]
		o := out[r*width : (r+1)*width]
		for l, w := range weights {
			f := in[l*width : (l+1)*width]
			for c := range o {
				o[c] += float32(w * f[c]) // rounded product: no FMA
			}
		}
	}
	return out, nil
}

// Compact returns the weights of the admitted layers, in order, and their
// indexes: the weights [MoFA] takes for a journal that holds only those
// layers.
func Compact(weights []float32, candidates []bool) (compact []float32, layers []int) {
	for i, w := range weights {
		if candidates == nil || candidates[i] {
			compact = append(compact, w)
			layers = append(layers, i)
		}
	}
	return compact, layers
}

func finite(a ...[]float32) bool {
	for _, s := range a {
		for _, v := range s {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return false
			}
		}
	}
	return true
}

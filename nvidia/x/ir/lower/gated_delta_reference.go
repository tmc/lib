package lower

import (
	"fmt"
	"math"
	"slices"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
)

// GatedDeltaWeights holds the recurrent operator's weights as decoded FP32.
type GatedDeltaWeights struct {
	Conv, ALog, DTBias, Norm []float32
}

// GatedDeltaToken holds one token's QKV, Z, A and B projection results.
// QKV packs the unexpanded Q, K and V heads consecutively.
type GatedDeltaToken struct {
	QKV, Z, A, B []float32
}

// GatedDeltaReference evaluates a single recurrent layer of one sequence.
// It starts with zeroed FP32 history and state and advances one token at a time.
// Construct a reference with [NewGatedDeltaReference].
type GatedDeltaReference struct {
	spec    modelfacts.GatedDeltaNet
	weights GatedDeltaWeights
	layout  modelfacts.GatedDeltaLayout
	history []float32
	state   []float32
}

// NewGatedDeltaReference validates the recurrent geometry and copies its
// weights. The projection operations are supplied by the caller.
func NewGatedDeltaReference(spec modelfacts.GatedDeltaNet, w GatedDeltaWeights) (*GatedDeltaReference, error) {
	layout, err := spec.Layout()
	if err != nil {
		return nil, err
	}
	if spec.ConvHistoryDType != "f32" || spec.StateDType != "f32" {
		return nil, fmt.Errorf("gated delta reference needs f32 convolution history and recurrent state")
	}
	eps := spec.OutputNorm.Eps
	if !(eps > 0) || math.IsInf(eps, 0) || spec.OutputNorm.Offset != 0 {
		return nil, fmt.Errorf("gated delta reference needs finite positive epsilon and zero norm offset")
	}
	channels := layout.QKVChannels
	for _, p := range []struct {
		name      string
		got, want int
	}{
		{"convolution weight", len(w.Conv), channels * spec.ConvKernel},
		{"A log", len(w.ALog), spec.ValueHeads},
		{"dt bias", len(w.DTBias), spec.ValueHeads},
		{"normalization weight", len(w.Norm), spec.ValueHeadDim},
	} {
		if p.got != p.want {
			return nil, fmt.Errorf("gated delta %s has %d values, want %d", p.name, p.got, p.want)
		}
	}
	return &GatedDeltaReference{
		spec: spec, layout: layout,
		weights: GatedDeltaWeights{slices.Clone(w.Conv), slices.Clone(w.ALog), slices.Clone(w.DTBias), slices.Clone(w.Norm)},
		history: make([]float32, channels*(spec.ConvKernel-1)),
		state:   make([]float32, spec.ValueHeads*spec.KeyHeadDim*spec.ValueHeadDim),
	}, nil
}

// Step advances the history and recurrent state and returns the gated,
// normalized output, before the output projection. A shape error leaves
// the history and recurrent state unchanged.
func (r *GatedDeltaReference) Step(t GatedDeltaToken) ([]float32, error) {
	s := r.spec
	heads, dk, dv := s.ValueHeads, s.KeyHeadDim, s.ValueHeadDim
	channels := r.layout.QKVChannels
	if channels == 0 {
		return nil, fmt.Errorf("uninitialized gated delta reference")
	}
	for _, p := range []struct {
		name      string
		got, want int
	}{
		{"QKV", len(t.QKV), channels},
		{"Z", len(t.Z), heads * dv},
		{"A", len(t.A), heads},
		{"B", len(t.B), heads},
	} {
		if p.got != p.want {
			return nil, fmt.Errorf("gated delta token %s has %d values, want %d", p.name, p.got, p.want)
		}
	}
	conv := make([]float32, channels)
	prior := s.ConvKernel - 1
	for ch, current := range t.QKV {
		history := r.history[ch*prior : (ch+1)*prior]
		filter := r.weights.Conv[ch*s.ConvKernel : (ch+1)*s.ConvKernel]
		var sum float64
		for j, prev := range history {
			sum += float64(prev) * float64(filter[j])
		}
		sum += float64(current) * float64(filter[prior])
		if prior > 0 {
			copy(history, history[1:])
			history[prior-1] = current
		}
		conv[ch] = gatedDeltaSiLU(float32(sum))
	}

	qkWidth := s.KeyHeads * dk
	scale := float32(1 / math.Sqrt(float64(dk)))
	for i := range s.KeyHeads {
		gatedDeltaL2(conv[i*dk:(i+1)*dk], scale)
		gatedDeltaL2(conv[qkWidth+i*dk:qkWidth+(i+1)*dk], 1)
	}
	result := make([]float32, heads*dv)
	prediction := make([]float64, dv)
	for h := range heads {
		keyHead := h / (heads / s.KeyHeads)
		q := conv[keyHead*dk : (keyHead+1)*dk]
		k := conv[qkWidth+keyHead*dk : qkWidth+(keyHead+1)*dk]
		v := conv[2*qkWidth+h*dv : 2*qkWidth+(h+1)*dv]
		state := r.state[h*dk*dv : (h+1)*dk*dv]
		x := t.A[h] + r.weights.DTBias[h]
		if x <= 20 {
			x = float32(math.Log1p(math.Exp(float64(x))))
		}
		decay := float32(math.Exp(float64(-float32(math.Exp(float64(r.weights.ALog[h]))) * x)))
		beta := gatedDeltaSigmoid(t.B[h])
		clear(prediction)
		for i, ki := range k {
			for j := range dv {
				at := i*dv + j
				state[at] *= decay
				prediction[j] += float64(state[at]) * float64(ki)
			}
		}
		var ss float64
		for j, vj := range v {
			delta := (vj - float32(prediction[j])) * beta
			var dot float64
			for i, ki := range k {
				at := i*dv + j
				state[at] += ki * delta
				dot += float64(state[at]) * float64(q[i])
			}
			result[h*dv+j] = float32(dot)
			ss += float64(result[h*dv+j]) * float64(result[h*dv+j])
		}
		inv := float32(1 / math.Sqrt(ss/float64(dv)+s.OutputNorm.Eps))
		for j := range dv {
			at := h*dv + j
			result[at] = result[at] * inv * r.weights.Norm[j] * gatedDeltaSiLU(t.Z[at])
		}
	}
	return result, nil
}

func gatedDeltaL2(x []float32, scale float32) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1 / math.Sqrt(ss+1e-6))
	for i := range x {
		x[i] = x[i] * inv * scale
	}
}

func gatedDeltaSigmoid(x float32) float32 {
	return 1 / (1 + float32(math.Exp(float64(-x))))
}

func gatedDeltaSiLU(x float32) float32 {
	return x / (1 + float32(math.Exp(float64(-x))))
}

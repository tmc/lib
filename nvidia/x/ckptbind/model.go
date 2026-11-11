package ckptbind

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/egraph/modelfacts"
	"github.com/tmc/lib/nvidia/x/safetensors"
)

// formatDtypes gives the tensor dtypes of each storage format whose
// weights are one tensor per slot.
var formatDtypes = map[string][]safetensors.Dtype{
	"bf16": {safetensors.BF16},
}

// ModelSlots returns a slot for every tensor the decoder layers of m name:
// norms, QK-norms, projections and their biases, the dense or shared MLP,
// and the expert router and selection bias. Shapes follow the record's
// documented layout. Every slot accepts the dtypes of m.Weights.
//
// The record names neither the embedding, the final norm and the output
// head, nor each routed expert's weights, nor the attention output gate;
// the caller adds slots for those it reads. ModelSlots refuses an invalid
// record, and a weight format such as nvfp4 whose weights are not one
// tensor per slot.
func ModelSlots(m *modelfacts.Model) ([]Slot, error) {
	if err := m.Validate(); err != nil {
		return nil, fmt.Errorf("ckptbind: %w", err)
	}
	dtypes, ok := formatDtypes[m.Weights]
	if !ok {
		return nil, fmt.Errorf("ckptbind: weights format %s has no one-tensor slots", m.Weights)
	}
	var out []Slot
	add := func(name string, shape ...int) {
		if name != "" {
			out = append(out, Slot{Name: name, Dtypes: dtypes, Shape: shape})
		}
	}
	proj := func(p modelfacts.Projection, n, k int) {
		add(p.Weight, n, k)
		add(p.Bias, n)
	}
	h := m.Hidden
	for i := range m.Layers {
		l := &m.Layers[i]
		q, kv := l.Heads*l.HeadDim, l.KVHeads*l.HeadDim
		add(l.AttnNorm.Weight, h)
		add(l.MLPNorm.Weight, h)
		for _, n := range []*modelfacts.Norm{l.PostAttnNorm, l.PostMLPNorm} {
			if n != nil {
				add(n.Weight, h)
			}
		}
		if l.QKNorm != nil {
			add(l.QKNorm.Q.Weight, l.HeadDim)
			add(l.QKNorm.K.Weight, l.HeadDim)
		}
		proj(l.Q, q, h)
		proj(l.K, kv, h)
		proj(l.V, kv, h)
		proj(l.O, h, q)
		mlp := l.MLP
		proj(mlp.Gate, mlp.Intermediate, h)
		proj(mlp.Up, mlp.Intermediate, h)
		proj(mlp.Down, h, mlp.Intermediate)
		if e := mlp.Experts; e != nil {
			add(e.Router, e.Count, h)
			add(e.SelectionBias, e.Count)
		}
	}
	return out, nil
}

package dfly

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"

	st "github.com/tmc/lib/nvidia/x/host/safetensors"
)

// The export stores two E2M1 values per byte and one unsigned E8M0
// power-of-two scale per group of 32 columns.
type packedMatrix struct {
	data  []byte
	scale []float32
	cols  int
}

type packedExpert struct {
	gate, up, down packedMatrix
}

var e2m1 = [...]float32{0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6}

func (m packedMatrix) mul(x []float32) []float32 {
	out := make([]float32, len(m.data)/(m.cols/2))
	groups := m.cols / 32
	for row := range out {
		var sum float32
		for group := 0; group < groups; group++ {
			scale := m.scale[row*groups+group]
			start := (row*groups + group) * 16
			col := group * 32
			for i, b := range m.data[start : start+16] {
				sum += (e2m1[b&15] * scale) * x[col+2*i]
				sum += (e2m1[b>>4] * scale) * x[col+2*i+1]
			}
		}
		out[row] = sum
	}
	return out
}

func (e packedExpert) forward(x []float32, limit float32) []float32 {
	g, u := e.gate.mul(x), e.up.mul(x)
	for i, v := range g {
		v = min(v, limit)
		g[i] = v * sigmoid(v) * min(limit, max(-limit, u[i]))
	}
	return e.down.mul(g)
}

func loadExport(cp *Checkpoint) (*Model, error) {
	c := cp.Config
	c.TargetKVLayers = slices.Clone(c.TargetKVLayers)
	c.TargetIndexLayer = slices.Clone(c.TargetIndexLayer)
	specs, err := c.specs()
	if err != nil {
		return nil, err
	}
	m := &Model{c: c, w: make(map[string][]float32), packed: make(map[string][]packedExpert)}
	names := strings.NewReplacer(".attn.", ".self_attn.", ".attn_norm.", ".input_layernorm.",
		".ffn_norm.", ".post_attention_layernorm.", ".ffn.gate.weight", ".mlp.router.gate.weight",
		".ffn.gate.bias", ".mlp.expert_bias", ".ffn.shared_experts.w1.", ".mlp.shared_mlp.gate_proj.",
		".ffn.shared_experts.w2.", ".mlp.shared_mlp.down_proj.", ".ffn.shared_experts.w3.", ".mlp.shared_mlp.up_proj.")
	for _, name := range slices.Sorted(maps.Keys(specs)) {
		spec := specs[name]
		if spec.dtype != st.BF16 && spec.dtype != st.F32 {
			continue
		}
		key := strings.TrimPrefix(name, "model.")
		// Use the text router's bias for this text drafter.
		if strings.HasSuffix(key, ".ffn.gate.bias_vl") {
			continue
		}
		key = names.Replace(key)
		t, err := cp.Tensor(name)
		if err != nil {
			return nil, err
		}
		m.w[key], err = st.DecodeFloat32(t.Dtype, t.Data)
		if err != nil {
			return nil, fmt.Errorf("dfly: decode %s: %w", name, err)
		}
	}
	for layer := 0; layer < c.NumHiddenLayers; layer++ {
		experts := make([]packedExpert, c.NumExperts)
		for i := range experts {
			e := &experts[i]
			for j, dst := range []*packedMatrix{&e.gate, &e.down, &e.up} {
				p := fmt.Sprintf("model.layers.%d.ffn.experts.%d.w%d", layer, i, j+1)
				w, err := cp.Tensor(p + ".weight")
				if err != nil {
					return nil, err
				}
				s, err := cp.Tensor(p + ".scale")
				if err != nil {
					return nil, err
				}
				dst.data, dst.cols = w.Data, w.Shape[1]*2
				dst.scale = make([]float32, len(s.Data))
				for k, b := range s.Data {
					if b == 255 {
						return nil, fmt.Errorf("dfly: nonfinite scale in %s", p)
					}
					dst.scale[k] = float32(math.Ldexp(1, int(b)-127))
				}
			}
		}
		m.packed[fmt.Sprintf("layers.%d.mlp.", layer)] = experts
	}
	return m, nil
}

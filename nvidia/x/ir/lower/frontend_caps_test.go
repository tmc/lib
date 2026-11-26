package lower

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
)

func TestLayerCapsCoverage(t *testing.T) {
	if err := layerCaps.Coverage(); err != nil {
		t.Fatal(err)
	}
}

// capsFacts returns a one-layer dense record with no optional facts.
func capsFacts() *modelfacts.Model {
	return &modelfacts.Model{Hidden: 256, Vocab: 1000, Weights: "bf16", KVCache: "bf16", Layers: []modelfacts.Layer{{
		Heads: 4, KVHeads: 2, HeadDim: 64,
		AttnNorm:  modelfacts.Norm{Weight: "in.w", Eps: 1e-5},
		MLPNorm:   modelfacts.Norm{Weight: "post.w", Eps: 1e-5},
		Q:         modelfacts.Projection{Weight: "q.w"},
		K:         modelfacts.Projection{Weight: "k.w"},
		V:         modelfacts.Projection{Weight: "v.w"},
		O:         modelfacts.Projection{Weight: "o.w"},
		RoPE:      &modelfacts.RoPE{Theta: 10000, RotaryDim: 64},
		Attention: modelfacts.Attention{Scale: 0.125},
		Residual:  1,
		MLP: modelfacts.MLP{Activation: modelfacts.ActivationSiLU, Intermediate: 512,
			Gate: modelfacts.Projection{Weight: "g.w"}, Up: modelfacts.Projection{Weight: "u.w"}, Down: modelfacts.Projection{Weight: "d.w"}},
	}}}
}

// capsNorms returns capsFacts with post-norms and a QK norm.
func capsNorms() *modelfacts.Model {
	m := capsFacts()
	l := &m.Layers[0]
	l.PostAttnNorm = &modelfacts.Norm{Weight: "pa.w", Eps: 1e-5}
	l.PostMLPNorm = &modelfacts.Norm{Weight: "pm.w", Eps: 1e-5}
	l.QKNorm = &modelfacts.QKNorm{Q: modelfacts.Norm{Weight: "qn.w", Eps: 1e-5}, K: modelfacts.Norm{Weight: "kn.w", Eps: 1e-5}}
	return m
}

func capsExperts() *modelfacts.Model {
	m := capsFacts()
	l := &m.Layers[0]
	l.MLP.Gate, l.MLP.Up, l.MLP.Down = modelfacts.Projection{}, modelfacts.Projection{}, modelfacts.Projection{}
	l.MLP.Experts = &modelfacts.Experts{Count: 8, TopK: 2, Intermediate: 128, Router: "router",
		Score: modelfacts.ScoreSigmoid, Normalize: true, Scale: 1}
	return m
}

// layerText returns all that ImportLayer produces for layer 0 of m.
func layerText(m *modelfacts.Model) (string, error) {
	lay, err := ImportLayer(m, 0, 1)
	if err != nil {
		return "", err
	}
	var b strings.Builder
	for _, s := range lay.Stages {
		fmt.Fprintf(&b, "%s %v %s\n", s.Name, s.Out, s.Expr.Fingerprint())
		w, err := json.Marshal(s.Weights)
		if err != nil {
			return "", err
		}
		b.Write(w)
	}
	for _, v := range []any{lay.Holes, lay.Unlowered, lay.WeightMap} {
		j, err := json.Marshal(v)
		if err != nil {
			return "", err
		}
		b.Write(j)
	}
	return b.String(), nil
}

// TestLayerCapsHold changes each fact of records ImportLayer accepts and
// checks the result against layerCaps with [modelfacts.Caps.Hold].
func TestLayerCapsHold(t *testing.T) {
	dense, norms, moe := capsFacts, capsNorms, capsExperts
	norm := &modelfacts.Norm{Weight: "n.w", Eps: 1e-5}
	tests := []struct {
		path string
		base func() *modelfacts.Model
		val  any
		edit func(*modelfacts.Model) error // nil sets path to val
	}{
		{path: "hidden", base: dense, val: 512},
		{path: "vocab", base: dense, val: 32000},
		{path: "weights", base: dense, val: "nvfp4"},
		{path: "mtp", base: dense, edit: func(m *modelfacts.Model) error {
			m.MTP = &modelfacts.MTP{InputProjection: modelfacts.Projection{Weight: "mtp.fc"}, Layers: m.Layers}
			return nil
		}},
		{path: "weight_format", base: dense, val: &modelfacts.FormatSpec{Format: "bf16"}},
		{path: "kv_cache", base: dense, val: "e4m3"},
		{path: "embed_scale", base: dense, val: &modelfacts.EmbedScale{Kind: modelfacts.EmbedScaleSqrtHidden}},
		{path: "visits.ordinal", base: dense, edit: func(m *modelfacts.Model) error {
			m.Visits = []modelfacts.Visit{{Ordinal: 0, Layer: 0, KVSlot: 0}}
			return nil
		}},
		{path: "visits.layer", base: dense, edit: func(m *modelfacts.Model) error {
			m.Visits = []modelfacts.Visit{{Ordinal: 0, Layer: 0, KVSlot: 0}}
			return nil
		}},
		{path: "visits.kv_slot", base: dense, edit: func(m *modelfacts.Model) error {
			m.Visits = []modelfacts.Visit{{Ordinal: 0, Layer: 0, KVSlot: 0}}
			return nil
		}},
		{path: "layers.heads", base: dense, val: 8},
		{path: "layers.kv_heads", base: dense, val: 4},
		{path: "layers.head_dim", base: dense, edit: func(m *modelfacts.Model) error {
			m.Layers[0].HeadDim, m.Layers[0].RoPE.RotaryDim = 32, 32
			return nil
		}},
		{path: "layers.attn_norm.weight", base: dense, val: "renamed"},
		{path: "layers.attn_norm.eps", base: dense, val: 1e-6},
		{path: "layers.attn_norm.offset", base: dense, val: 1.0},
		{path: "layers.attn_norm.dtype", base: dense, val: "f32"},
		{path: "layers.post_attn_norm", base: dense, val: norm},
		{path: "layers.post_attn_norm.weight", base: norms, val: "renamed"},
		{path: "layers.post_attn_norm.eps", base: norms, val: 1e-6},
		{path: "layers.post_attn_norm.offset", base: norms, val: 1.0},
		{path: "layers.post_attn_norm.dtype", base: norms, val: "f32"},
		{path: "layers.mlp_norm.weight", base: dense, val: "renamed"},
		{path: "layers.mlp_norm.eps", base: dense, val: 1e-6},
		{path: "layers.mlp_norm.offset", base: dense, val: 1.0},
		{path: "layers.mlp_norm.dtype", base: dense, val: "f32"},
		{path: "layers.post_mlp_norm", base: dense, val: norm},
		{path: "layers.post_mlp_norm.weight", base: norms, val: "renamed"},
		{path: "layers.post_mlp_norm.eps", base: norms, val: 1e-6},
		{path: "layers.post_mlp_norm.offset", base: norms, val: 1.0},
		{path: "layers.post_mlp_norm.dtype", base: norms, val: "f32"},
		{path: "layers.qk_norm", base: dense, val: &modelfacts.QKNorm{Q: *norm, K: *norm}},
		{path: "layers.qk_norm.q.weight", base: norms, val: "renamed"},
		{path: "layers.qk_norm.q.eps", base: norms, val: 1e-6},
		{path: "layers.qk_norm.q.offset", base: norms, val: 1.0},
		{path: "layers.qk_norm.q.dtype", base: norms, val: "f32"},
		{path: "layers.qk_norm.k.weight", base: norms, val: "renamed"},
		{path: "layers.qk_norm.k.eps", base: norms, val: 1e-6},
		{path: "layers.qk_norm.k.offset", base: norms, val: 1.0},
		{path: "layers.qk_norm.k.dtype", base: norms, val: "f32"},
		{path: "layers.q.weight", base: dense, val: "renamed"},
		{path: "layers.q.bias", base: dense, val: "bias"},
		{path: "layers.k.weight", base: dense, val: "renamed"},
		{path: "layers.k.bias", base: dense, val: "bias"},
		{path: "layers.v.weight", base: dense, val: "renamed"},
		{path: "layers.v.bias", base: dense, val: "bias"},
		{path: "layers.o.weight", base: dense, val: "renamed"},
		{path: "layers.o.bias", base: dense, val: "bias"},
		{path: "layers.rope", base: dense, val: (*modelfacts.RoPE)(nil)},
		{path: "layers.rope.theta", base: dense, val: 1e6},
		{path: "layers.rope.rotary_dim", base: dense, val: 32},
		{path: "layers.rope.interleaved", base: dense, val: true},
		{path: "layers.rope.scaling", base: dense, val: &modelfacts.RoPEScaling{Type: "linear", Factor: 4}},
		{path: "layers.attention.scale", base: dense, val: 0.1},
		{path: "layers.attention.scale_expr", base: dense, val: &modelfacts.QScaleExpr{Kind: modelfacts.QScaleLog1pPos, DType: "f32", Bias: 1, Scale: 0.1}},
		{path: "layers.attention.sliding_window", base: dense, val: 128},
		{path: "layers.attention.packed_q_gate", base: dense, edit: func(m *modelfacts.Model) error {
			for i := range m.Layers {
				a := &m.Layers[i].Attention
				a.OutputGate, a.PackedQGate = true, true
			}
			return nil
		}},
		{path: "layers.attention.output_gate", base: dense, val: true},
		{path: "layers.attention.softcap", base: dense, val: 30.0},
		{path: "layers.attention.sinks", base: dense, val: "sinks"},
		{path: "layers.residual", base: dense, val: 0.5},
		{path: "layers.mlp.activation", base: dense, val: modelfacts.ActivationGELUTanh},
		{path: "layers.mlp.intermediate", base: dense, val: 1024},
		{path: "layers.mlp.gate.weight", base: dense, val: "renamed"},
		{path: "layers.mlp.gate.bias", base: dense, val: "bias"},
		{path: "layers.mlp.up.weight", base: dense, val: "renamed"},
		{path: "layers.mlp.up.bias", base: dense, val: "bias"},
		{path: "layers.mlp.down.weight", base: dense, val: "renamed"},
		{path: "layers.mlp.down.bias", base: dense, val: "bias"},
		{path: "layers.mlp.experts", base: dense, edit: func(m *modelfacts.Model) error {
			*m = *capsExperts()
			return nil
		}},
		{path: "layers.mlp.shared_expert_gate", base: moe, edit: func(m *modelfacts.Model) error {
			l := &m.Layers[0].MLP
			l.Intermediate = 128
			l.Gate.Weight, l.Up.Weight, l.Down.Weight = "gate", "up", "down"
			l.SharedExpertGate = &modelfacts.Projection{Weight: "shared_gate"}
			return nil
		}},
		{path: "layers.mlp.experts.weight_format", base: moe, val: "nvfp4"},
		{path: "layers.mlp.experts.tensor_prefix", base: moe, val: "experts."},
		{path: "layers.mlp.experts.count", base: moe, val: 64},
		{path: "layers.mlp.experts.top_k", base: moe, val: 4},
		{path: "layers.mlp.experts.intermediate", base: moe, val: 256},
		{path: "layers.mlp.experts.router", base: moe, val: "renamed"},
		{path: "layers.mlp.experts.score", base: moe, val: modelfacts.ScoreSoftmax},
		{path: "layers.mlp.experts.selection_bias", base: moe, val: "bias"},
		{path: "layers.mlp.experts.selection_bias_on", base: moe, val: modelfacts.SelectionBiasLogits},
		{path: "layers.mlp.experts.normalize", base: moe, val: false},
		{path: "layers.mlp.experts.normalize_eps", base: moe, val: 1e-20},
		{path: "layers.mlp.experts.scale", base: moe, val: 2.0},
		{path: "layers.mlp.experts.router_dtype", base: moe, val: "f32"},
		{path: "layers.mlp.experts.combine_dtype", base: moe, val: "f32"},
	}
	tested := make(map[string]bool)
	for _, tt := range tests {
		tested[tt.path] = true
		t.Run(tt.path, func(t *testing.T) {
			if err := layerCaps.Hold(tt.path, tt.base, tt.edit, tt.val, layerText); err != nil {
				t.Fatal(err)
			}
		})
	}
	m := dense()
	m.Layers[0].Kind = modelfacts.LayerAttention
	if err := layerCaps.Check(m); err != nil {
		t.Fatalf("explicit attention rejected: %v", err)
	}
	m.Layers[0].Kind = modelfacts.LayerGatedDeltaNet
	m.Layers[0].GatedDeltaNet = &modelfacts.GatedDeltaNet{}
	for _, path := range []string{"layers.kind", "layers.gated_delta_net"} {
		tested[path] = true
		if err := layerCaps.Check(m); err == nil || !strings.Contains(err.Error(), path) {
			t.Errorf("unsupported %s: got %v", path, err)
		}
	}
	for p := range layerCaps.Fields {
		if !tested[p] {
			t.Errorf("no test changes %s", p)
		}
	}
}

// TestImportLayerSinks checks that a layer with attention sinks lists
// the sinks tensor among the weights it reads, so a loader loads it.
func TestImportLayerSinks(t *testing.T) {
	m := capsFacts()
	m.Layers[0].Attention.Sinks = "sinks"
	lay, err := ImportLayer(m, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if got := lay.WeightMap["sinks"]; len(got) != 1 || got[0] != 4 {
		t.Errorf("sinks shape %v, want [4]", got)
	}
}

package plan

import (
	"encoding/json"
	"strings"
	"testing"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
)

func TestArchCapsCoverage(t *testing.T) {
	if err := archCaps.Coverage(); err != nil {
		t.Fatal(err)
	}
}

// smallFacts returns a two-layer dense record small enough to compile
// quickly.
func smallFacts() *modelfacts.Model { return testFacts(256, 512, 2, 4, 2, 64) }

// smallMoE returns smallFacts with routed experts in place of the MLP.
func smallMoE() *modelfacts.Model {
	m := smallFacts()
	for i := range m.Layers {
		toMoE(&m.Layers[i])
	}
	return m
}

func toMoE(l *modelfacts.Layer) {
	l.MLP.Gate, l.MLP.Up, l.MLP.Down = modelfacts.Projection{}, modelfacts.Projection{}, modelfacts.Projection{}
	l.MLP.Experts = &modelfacts.Experts{Count: 8, TopK: 2, Intermediate: 128, Router: "router",
		Score: modelfacts.ScoreSigmoid, Normalize: true, Scale: 1}
}

// compiledText returns what the compiled layer for m emits: its kernel
// sources and cost estimates, without the config it echoes.
func compiledText(t *testing.T, m *modelfacts.Model) (string, error) {
	t.Helper()
	cfg, err := ArchConfigFromFacts(m)
	if err != nil {
		return "", err
	}
	l, err := CompileLayer(cfg, 1, 64, "NVIDIA H200")
	if err != nil {
		t.Fatalf("CompileLayer: %v", err)
	}
	est, err := json.Marshal(l.Estimates)
	if err != nil {
		t.Fatal(err)
	}
	return l.Mode + "\n" + l.CUDASource + "\n" + l.MegakernelSource + "\n" + l.TVMFFISource + "\n" + string(est), nil
}

// TestArchCapsHold changes each fact of a record the compiled layer
// accepts and checks the result against archCaps with [modelfacts.Caps.Hold].
func TestArchCapsHold(t *testing.T) {
	sets := func(kv ...any) func(*modelfacts.Model) error {
		return func(m *modelfacts.Model) error {
			for i := 0; i < len(kv); i += 2 {
				if err := modelfacts.Set(m, kv[i].(string), kv[i+1]); err != nil {
					return err
				}
			}
			return nil
		}
	}
	dense := smallFacts
	tests := []struct {
		path string
		base func() *modelfacts.Model
		edit func(*modelfacts.Model) error // nil sets path to value
		val  any
	}{
		{path: "hidden", base: dense, val: 512},
		{path: "vocab", base: dense, val: 32000},
		{path: "weights", base: dense, val: "e4m3"},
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
		{path: "layers.head_dim", base: dense, val: 128},
		{path: "layers.attn_norm.weight", base: dense, val: "renamed"},
		{path: "layers.attn_norm.eps", base: dense, edit: sets("layers.attn_norm.eps", 1e-6, "layers.mlp_norm.eps", 1e-6)},
		{path: "layers.attn_norm.offset", base: dense, val: 1.0},
		{path: "layers.attn_norm.dtype", base: dense, val: "f32"},
		{path: "layers.post_attn_norm", base: dense, val: &modelfacts.Norm{Weight: "post", Eps: 1e-5}},
		{path: "layers.mlp_norm.weight", base: dense, val: "renamed"},
		{path: "layers.mlp_norm.eps", base: dense, edit: sets("layers.mlp_norm.eps", 1e-6, "layers.attn_norm.eps", 1e-6)},
		{path: "layers.mlp_norm.offset", base: dense, val: 1.0},
		{path: "layers.mlp_norm.dtype", base: dense, val: "f32"},
		{path: "layers.post_mlp_norm", base: dense, val: &modelfacts.Norm{Weight: "post", Eps: 1e-5}},
		{path: "layers.qk_norm", base: dense, val: &modelfacts.QKNorm{Q: modelfacts.Norm{Weight: "q_norm", Eps: 1e-5}, K: modelfacts.Norm{Weight: "k_norm", Eps: 1e-5}}},
		{path: "layers.q.weight", base: dense, val: "renamed"},
		{path: "layers.q.bias", base: dense, val: "bias"},
		{path: "layers.k.weight", base: dense, val: "renamed"},
		{path: "layers.k.bias", base: dense, val: "bias"},
		{path: "layers.v.weight", base: dense, val: "renamed"},
		{path: "layers.v.bias", base: dense, val: "bias"},
		{path: "layers.o.weight", base: dense, val: "renamed"},
		{path: "layers.o.bias", base: dense, val: "bias"},
		{path: "layers.rope", base: dense, val: (*modelfacts.RoPE)(nil)},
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
			for i := range m.Layers {
				toMoE(&m.Layers[i])
			}
			return nil
		}},
		{path: "layers.mlp.shared_expert_gate", base: smallMoE, edit: func(m *modelfacts.Model) error {
			l := &m.Layers[0].MLP
			l.Intermediate = 128
			l.Gate.Weight, l.Up.Weight, l.Down.Weight = "gate", "up", "down"
			l.SharedExpertGate = &modelfacts.Projection{Weight: "shared_gate"}
			return nil
		}},
		{path: "layers.mlp.experts.weight_format", base: smallMoE, val: "nvfp4"},
		{path: "layers.mlp.experts.tensor_prefix", base: smallMoE, val: "experts."},
		{path: "layers.mlp.experts.count", base: smallMoE, val: 64},
		{path: "layers.mlp.experts.top_k", base: smallMoE, val: 4},
		{path: "layers.mlp.experts.intermediate", base: smallMoE, val: 256},
		{path: "layers.mlp.experts.router", base: smallMoE, val: "renamed"},
		{path: "layers.mlp.experts.score", base: smallMoE, val: modelfacts.ScoreSoftmax},
		{path: "layers.mlp.experts.selection_bias", base: smallMoE, val: "bias"},
		{path: "layers.mlp.experts.selection_bias_on", base: smallMoE, val: modelfacts.SelectionBiasLogits},
		{path: "layers.mlp.experts.normalize", base: smallMoE, val: false},
		{path: "layers.mlp.experts.normalize_eps", base: smallMoE, val: 1e-20},
		{path: "layers.mlp.experts.scale", base: smallMoE, val: 2.0},
		{path: "layers.mlp.experts.router_dtype", base: smallMoE, val: "f32"},
		{path: "layers.mlp.experts.combine_dtype", base: smallMoE, val: "f32"},
	}
	tested := make(map[string]bool)
	for _, tt := range tests {
		tested[tt.path] = true
		t.Run(tt.path, func(t *testing.T) {
			if err := archCaps.Hold(tt.path, tt.base, tt.edit, tt.val, func(m *modelfacts.Model) (string, error) {
				return compiledText(t, m)
			}); err != nil {
				t.Fatal(err)
			}
		})
	}
	m := dense()
	m.Layers[0].Kind = modelfacts.LayerAttention
	if err := archCaps.Check(m); err != nil {
		t.Fatalf("explicit attention rejected: %v", err)
	}
	m.Layers[0].Kind = modelfacts.LayerGatedDeltaNet
	m.Layers[0].GatedDeltaNet = &modelfacts.GatedDeltaNet{}
	for _, path := range []string{"layers.kind", "layers.gated_delta_net"} {
		tested[path] = true
		if err := archCaps.Check(m); err == nil || !strings.Contains(err.Error(), path) {
			t.Errorf("unsupported %s: got %v", path, err)
		}
	}
	for p := range archCaps.Fields {
		if !tested[p] {
			t.Errorf("no test changes %s", p)
		}
	}
}

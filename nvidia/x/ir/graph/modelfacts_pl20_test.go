package graph

import (
	"bytes"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"
)

// pl20Model models the PL20 handoff geometry. Tensor names, MXFP8
// layout and KV dtype are fixture inputs without checkpoint provenance:
//   - 20 physical layers, 40 visits, 40 unique KV slots: [0,5)x1 + [5,15)x3 + [15,20)x1
//   - Full-attention visits at ordinals [7, 17, 27, 35, 39] (physical layers 7, 15, 19):
//     NoPE (RoPE == nil) + FP32 pre-attention Q-scale bias + scale * log1p(max(pos, 0))
//   - SWA layers: sliding window 512 keys + NeoX half-split RoPE (theta 10000)
//   - Layer 0 dense; layers 1-19 MoE with 576 routed top-4 + 1 shared expert,
//     biased-logit selection, unbiased sigmoid weights renormalized with eps 1e-20 and scale 2.448
//   - FP32 norm weights with eps 1e-5, embedding scale sqrt(960)
func pl20Model() *Model {
	fullPhysical := map[int]bool{7: true, 15: true, 19: true}
	layers := make([]Layer, 20)
	for i := range layers {
		p := fmt.Sprintf("fixture.layers.%d.", i)
		l := Layer{
			Heads:    16,
			KVHeads:  2,
			HeadDim:  128,
			AttnNorm: Norm{Weight: p + "input_layernorm.weight", Eps: 1e-5, DType: "f32"},
			MLPNorm:  Norm{Weight: p + "post_attention_layernorm.weight", Eps: 1e-5, DType: "f32"},
			QKNorm: &QKNorm{
				Q: Norm{Weight: p + "self_attn.q_norm.weight", Eps: 1e-5, DType: "f32"},
				K: Norm{Weight: p + "self_attn.k_norm.weight", Eps: 1e-5, DType: "f32"},
			},
			Q:            Projection{Weight: p + "self_attn.q_proj.weight"},
			K:            Projection{Weight: p + "self_attn.k_proj.weight"},
			V:            Projection{Weight: p + "self_attn.v_proj.weight"},
			O:            Projection{Weight: p + "self_attn.o_proj.weight"},
			Attention:    Attention{Scale: 1 / math.Sqrt(128), OutputGate: true},
			PostAttnNorm: &Norm{Weight: p + "post_attn_norm", Eps: 1e-5, DType: "f32"},
			PostMLPNorm:  &Norm{Weight: p + "post_mlp_norm", Eps: 1e-5, DType: "f32"},
			Residual:     1,
		}
		if fullPhysical[i] {
			l.RoPE = nil // NoPE
			l.Attention.ScaleExpr = &QScaleExpr{
				Kind:       QScaleLog1pPos,
				DType:      "f32",
				BiasParam:  p + "self_attn.q_scale_bias",
				ScaleParam: p + "self_attn.q_scale_slope",
			}
		} else {
			l.RoPE = &RoPE{Theta: 10000, RotaryDim: 128}
			l.Attention.SlidingWindow = 512
		}
		if i == 0 {
			l.MLP = MLP{
				Activation:   ActivationSiLU,
				Intermediate: 3840,
				Gate:         Projection{Weight: p + "mlp.gate_proj.weight"},
				Up:           Projection{Weight: p + "mlp.up_proj.weight"},
				Down:         Projection{Weight: p + "mlp.down_proj.weight"},
			}
		} else {
			l.MLP = MLP{
				Activation:   ActivationSiLU,
				Intermediate: 960,
				Gate:         Projection{Weight: p + "mlp.shared_expert.gate_proj.weight"},
				Up:           Projection{Weight: p + "mlp.shared_expert.up_proj.weight"},
				Down:         Projection{Weight: p + "mlp.shared_expert.down_proj.weight"},
				Experts: &Experts{
					Count:           576,
					TopK:            4,
					Intermediate:    960,
					Router:          p + "mlp.gate.weight",
					Score:           ScoreSigmoid,
					SelectionBias:   p + "mlp.gate.e_score_correction_bias",
					SelectionBiasOn: SelectionBiasLogits,
					Normalize:       true,
					NormalizeEps:    1e-20,
					Scale:           2.448,
					RouterDType:     "f32",
					CombineDType:    "f32",
				},
			}
		}
		layers[i] = l
	}

	var visits []Visit
	addRange := func(lo, hi int) {
		for layer := lo; layer < hi; layer++ {
			ord := len(visits)
			visits = append(visits, Visit{Ordinal: ord, Layer: layer, KVSlot: ord})
		}
	}
	addRange(0, 5)
	addRange(5, 15)
	addRange(5, 15)
	addRange(5, 15)
	addRange(15, 20)

	return &Model{
		Hidden:  960,
		Vocab:   200192,
		Weights: "mxfp8",
		WeightFormat: &FormatSpec{
			Format:      "mxfp8",
			ScaleDType:  "ue8m0",
			BlockSize:   32,
			ScaleLayout: "tcgen05_128x4",
		},
		KVCache: "bf16",
		EmbedScale: &EmbedScale{
			Kind:  EmbedScaleSqrtHidden,
			Value: math.Sqrt(960),
			DType: "f32",
		},
		Layers: layers,
		Visits: visits,
	}
}

func TestPL20ModelFactsRoundTrip(t *testing.T) {
	m := pl20Model()
	if err := m.Validate(); err != nil {
		t.Fatalf("Validate(pl20) = %v", err)
	}
	if len(m.Layers) != 20 || len(m.Visits) != 40 {
		t.Fatalf("got %d layers, %d visits; want 20, 40", len(m.Layers), len(m.Visits))
	}

	var fullOrdinals []int
	for _, v := range m.Visits {
		if m.Layers[v.Layer].RoPE == nil {
			fullOrdinals = append(fullOrdinals, v.Ordinal)
		}
	}
	wantFull := []int{7, 17, 27, 35, 39}
	if !slices.Equal(fullOrdinals, wantFull) {
		t.Fatalf("NoPE full-attention visit ordinals = %v, want %v", fullOrdinals, wantFull)
	}

	var buf bytes.Buffer
	if err := Encode(&buf, m); err != nil {
		t.Fatalf("Encode(pl20): %v", err)
	}
	back, err := Decode(&buf)
	if err != nil {
		t.Fatalf("Decode(pl20): %v", err)
	}
	if !reflect.DeepEqual(back, m) {
		t.Errorf("Decode(Encode(pl20)) round-trip mismatch")
	}
}

func TestPL20ValidateRejects(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Model)
		want   string
	}{
		{"duplicate kv slot", func(m *Model) { m.Visits[10].KVSlot = m.Visits[3].KVSlot }, "reuses kv_slot"},
		{"negative kv slot", func(m *Model) { m.Visits[0].KVSlot = -1 }, "kv_slot -1 is negative"},
		{"layer out of range", func(m *Model) { m.Visits[5].Layer = 20 }, "physical layer 20 out of range"},
		{"layer negative", func(m *Model) { m.Visits[5].Layer = -1 }, "physical layer -1 out of range"},
		{"non-sequential ordinal", func(m *Model) { m.Visits[2].Ordinal = 9 }, "ordinal 9, want 2"},
		{"mxfp8 missing format spec", func(m *Model) { m.WeightFormat = nil }, "mxfp8 weights require weight_format"},
		{"mxfp8 format mismatch", func(m *Model) { m.WeightFormat.Format = "bf16" }, "does not match weights"},
		{"mxfp8 bad scale dtype", func(m *Model) { m.WeightFormat.ScaleDType = "int8" }, "mxfp8 scale_dtype"},
		{"mxfp8 bad block size", func(m *Model) { m.WeightFormat.BlockSize = 0 }, "mxfp8 block_size"},
		{"mxfp8 bad scale layout", func(m *Model) { m.WeightFormat.ScaleLayout = "unknown" }, "mxfp8 scale_layout"},
		{"unknown weights format", func(m *Model) { m.Weights = "fp6" }, "weights format"},
		{"embed scale bad kind", func(m *Model) { m.EmbedScale.Kind = "linear" }, "embed_scale kind"},
		{"embed scale wrong sqrt", func(m *Model) { m.EmbedScale.Value = 10 }, "does not match sqrt"},
		{"embed scale bad dtype", func(m *Model) { m.EmbedScale.DType = "int4" }, "embed_scale dtype"},
		{"norm bad dtype", func(m *Model) { m.Layers[0].AttnNorm.DType = "fp8" }, "attn norm dtype"},
		{"non-nil zero rope", func(m *Model) { m.Layers[7].RoPE = &RoPE{} }, "rope theta"},
		{"scale_expr bad kind", func(m *Model) { m.Layers[7].Attention.ScaleExpr.Kind = "exp" }, "scale_expr kind"},
		{"scale_expr bad dtype", func(m *Model) { m.Layers[7].Attention.ScaleExpr.DType = "f64" }, "scale_expr dtype"},
		{"scale_expr zero scale", func(m *Model) {
			m.Layers[7].Attention.ScaleExpr.Scale = 0
			m.Layers[7].Attention.ScaleExpr.ScaleParam = ""
		}, "requires non-zero scale"},
		{"experts bad selection_bias_on", func(m *Model) { m.Layers[1].MLP.Experts.SelectionBiasOn = "weights" }, "selection_bias_on"},
		{"experts neg normalize_eps", func(m *Model) { m.Layers[1].MLP.Experts.NormalizeEps = -1e-5 }, "normalize_eps"},
		{"experts bad router_dtype", func(m *Model) { m.Layers[1].MLP.Experts.RouterDType = "e4m3" }, "router_dtype"},
		{"experts bad combine_dtype", func(m *Model) { m.Layers[1].MLP.Experts.CombineDType = "i32" }, "combine_dtype"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := pl20Model()
			tt.mutate(m)
			if err := m.Validate(); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Validate = %v, want error containing %q", err, tt.want)
			}
		})
	}
}

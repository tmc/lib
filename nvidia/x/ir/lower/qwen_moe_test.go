package lower

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	"github.com/tmc/lib/nvidia/x/ir/graph"
)

type moeTestTensors map[string]safetensors.Tensor

func (m moeTestTensors) Tensor(name string) (safetensors.Tensor, error) {
	t, ok := m[name]
	if !ok {
		return t, fmt.Errorf("missing tensor %s", name)
	}
	return t, nil
}

func qwenMoETestModel() *graph.Model {
	p := func(name string) graph.Projection { return graph.Projection{Weight: name} }
	norm := graph.Norm{Weight: "norm", Eps: 1e-6}
	return &graph.Model{
		Hidden: 64, Weights: "bf16", KVCache: "e4m3",
		Layers: []graph.Layer{{
			Heads: 1, KVHeads: 1, HeadDim: 64,
			AttnNorm: norm, MLPNorm: norm, Residual: 1,
			Q: p("q"), K: p("k"), V: p("v"), O: p("o"),
			RoPE:      &graph.RoPE{Theta: 10000, RotaryDim: 64},
			Attention: graph.Attention{Scale: 0.125},
			MLP: graph.MLP{
				Activation: graph.ActivationSiLU, Intermediate: 1,
				Gate: p("shared.gate"), Up: p("shared.up"), Down: p("shared.down"),
				SharedExpertGate: &graph.Projection{Weight: "shared.sigmoid"},
				Experts: &graph.Experts{
					Count: 3, TopK: 2, Intermediate: 64,
					Router: "router", Score: graph.ScoreSoftmax, Normalize: true, Scale: 1,
					WeightFormat: "nvfp4", TensorPrefix: "model.language_model.layers.0.mlp.experts.",
				},
			},
		}},
	}
}

func qwenMoETestWeights() moeTestTensors {
	m := make(moeTestTensors)
	bf16 := func(name string, rows, cols int, values map[int]float32) {
		data := make([]byte, 2*rows*cols)
		for i, v := range values {
			binary.LittleEndian.PutUint16(data[2*i:], uint16(math.Float32bits(v)>>16))
		}
		m[name] = safetensors.Tensor{Dtype: safetensors.BF16, Shape: []int{rows, cols}, Data: data}
	}
	scalar := func(name string, v float32) {
		data := make([]byte, 4)
		binary.LittleEndian.PutUint32(data, math.Float32bits(v))
		m[name] = safetensors.Tensor{Dtype: safetensors.F32, Data: data}
	}
	nvfp4 := func(prefix string, weights, scales map[int]uint8, global float32) {
		packed := make([]byte, 64*32)
		for i, v := range weights {
			packed[i] = v
		}
		blocks := make([]byte, 64*4)
		for i, v := range scales {
			blocks[i] = v
		}
		m[prefix+".weight"] = safetensors.Tensor{Dtype: safetensors.U8, Shape: []int{64, 32}, Data: packed}
		m[prefix+".weight_scale"] = safetensors.Tensor{Dtype: safetensors.F8E4M3, Shape: []int{64, 4}, Data: blocks}
		scalar(prefix+".weight_scale_2", global)
		scalar(prefix+".input_scale", 8) // W4A16 reference must not use this.
	}
	bf16("router", 3, 64, map[int]float32{0: 2, 64: 1, 128: 1})
	bf16("shared.sigmoid", 1, 64, map[int]float32{0: -2})
	bf16("shared.gate", 1, 64, map[int]float32{0: 1})
	bf16("shared.up", 1, 64, map[int]float32{0: 2})
	bf16("shared.down", 64, 1, map[int]float32{0: 3, 1: 2})
	for expert := range 2 {
		p := fmt.Sprintf("model.language_model.layers.0.mlp.experts.%d.", expert)
		nvfp4(p+"gate_proj", map[int]uint8{0: 0x42, 8: 3}, map[int]uint8{0: 0x38, 1: 0x30}, 2)
		nvfp4(p+"up_proj", map[int]uint8{0: 2}, map[int]uint8{0: 0x38}, 1)
		nvfp4(p+"down_proj", map[int]uint8{32 * expert: 2}, map[int]uint8{4 * expert: 0x38}, 1)
	}
	return m
}

func TestQwenMoEHost(t *testing.T) {
	model, weights := qwenMoETestModel(), qwenMoETestWeights()
	bound, err := BindQwenMoE(model, 0, weights)
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float32, 64)
	x[0], x[1], x[16] = 1, 2, 1
	got, err := bound.Evaluate(x)
	if err != nil {
		t.Fatal(err)
	}

	// Independent scalar oracle. Gate expert row 0 decodes from literal
	// packed nibbles to [1,2] within the first unit-scale group and 1.5
	// within the second half-scale group. A separate global scale is 2.
	g := float32(2 * (1.0 + 2*2 + 1.5*0.5))
	routed := g / (1 + float32(math.Exp(float64(-g))))
	shared := float32(2) / (1 + float32(math.Exp(-1)))
	sharedGate := float32(1) / (1 + float32(math.Exp(2)))
	// Router logits [2,1,1] select experts 0 and 1 in checkpoint order.
	// Their down matrices place the routed result in different rows.
	e1 := math.Exp(-1)
	all := 1 + e1 + e1
	s0, s1 := 1/all, e1/all
	p0, p1 := float32(s0/(s0+s1)), float32(s1/(s0+s1))
	want := []float32{
		float32(p0*routed) + float32(sharedGate*(3*shared)),
		float32(p1*routed) + float32(sharedGate*(2*shared)),
	}
	for i, v := range got {
		if i < len(want) {
			if v != want[i] {
				t.Errorf("row %d: got %g, want %g", i, v, want[i])
			}
		} else if v != 0 {
			t.Errorf("row %d: got %g, want 0", i, v)
		}
	}
}

func TestQwenMoERejectsMalformedBinding(t *testing.T) {
	model, weights := qwenMoETestModel(), qwenMoETestWeights()
	gate := weights["shared.sigmoid"]
	weights["shared.sigmoid"] = safetensors.Tensor{Dtype: gate.Dtype, Shape: []int{64, 1}, Data: gate.Data}
	if bound, err := BindQwenMoE(model, 0, weights); bound != nil || err == nil || !strings.Contains(err.Error(), "shared.sigmoid") {
		t.Fatalf("invalid gate binding: %v, %v", bound, err)
	}
	weights["shared.sigmoid"] = gate
	bound, err := BindQwenMoE(model, 0, weights)
	if err != nil {
		t.Fatal(err)
	}
	key := model.Layers[0].MLP.Experts.TensorPrefix + "0.gate_proj.input_scale"
	delete(weights, key)
	if got, err := bound.Evaluate(make([]float32, 64)); got != nil || err == nil || !strings.Contains(err.Error(), key) {
		t.Fatalf("missing routed checkpoint tensor: %v, %v", got, err)
	}
}

func ExampleBindQwenMoE() {
	bound, err := BindQwenMoE(qwenMoETestModel(), 0, qwenMoETestWeights())
	if err != nil {
		panic(err)
	}
	out, err := bound.Evaluate(make([]float32, 64))
	if err != nil {
		panic(err)
	}
	fmt.Println(len(out), out[0])
	// Output: 64 0
}

func TestQwenMoERoutedRounding(t *testing.T) {
	model, weights := qwenMoETestModel(), qwenMoETestWeights()
	prefix := model.Layers[0].MLP.Experts.TensorPrefix
	const scale = 32768
	for expert := range 2 {
		p := fmt.Sprintf("%s%d.down_proj.", prefix, expert)
		w, s := weights[p+"weight"], weights[p+"weight_scale"]
		clear(w.Data)
		clear(s.Data)
		w.Data[0] = []uint8{2, 10}[expert] // +1 and -1 in the same output row.
		s.Data[0] = 0x38                   // Unit block scale.
		binary.LittleEndian.PutUint32(weights[p+"weight_scale_2"].Data, math.Float32bits(scale))
	}
	const sharedDown = -4.65625 * scale // Exactly representable in BF16.
	binary.LittleEndian.PutUint16(weights["shared.down"].Data, uint16(math.Float32bits(sharedDown)>>16))

	bound, err := BindQwenMoE(model, 0, weights)
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float32, 64)
	x[0] = 1
	got, err := bound.Evaluate(x)
	if err != nil {
		t.Fatal(err)
	}

	// The sparse fixture reduces to two selected first-row expert
	// outputs and one shared term. Evaluate the pinned O1 reference
	// boundaries explicitly using scalar values, without the matrix
	// reader, tensor unpacker, router sort or evaluator.
	a, b := math.Exp(0), math.Exp(-1)
	den := a + b + b // All three router logits [2, 1, 1].
	top0, top1 := a/den, b/den
	p0, p1 := top0/(top0+top1), top1/(top0+top1)
	silu1 := float32(1) / (1 + float32(math.Exp(-1)))
	silu2 := float32(2) / (1 + float32(math.Exp(-2)))
	expert := float32(scale * silu2)
	t0, t1 := float32(expert*float32(p0)), float32(-expert*float32(p1))
	subtotal := float32(float64(t0) + float64(t1))
	sigmoid := float32(1) / (1 + float32(math.Exp(2)))
	shared := float32(sigmoid * (sharedDown * (2 * silu1)))
	want := subtotal + shared
	if got[0] != want {
		t.Errorf("cancellation row: got %g (%#08x), want %g (%#08x)", got[0], math.Float32bits(got[0]), want, math.Float32bits(want))
	}
	wide := float32(p0*float64(expert) - p1*float64(expert) + float64(shared))
	if wide == want {
		t.Fatalf("oracle does not distinguish the widened accumulation: %g", wide)
	}
}

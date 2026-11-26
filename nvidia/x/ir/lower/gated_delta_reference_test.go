package lower

import (
	"fmt"
	"math"
	"slices"
	"testing"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
)

func gatedDeltaFixture() (modelfacts.GatedDeltaNet, GatedDeltaWeights, []GatedDeltaToken) {
	spec := modelfacts.GatedDeltaNet{
		KeyHeads: 1, ValueHeads: 2, KeyHeadDim: 2, ValueHeadDim: 2, ConvKernel: 2,
		ConvHistoryDType: "f32", StateDType: "f32", OutputNorm: modelfacts.Norm{Eps: 1e-6},
	}
	weights := GatedDeltaWeights{ALog: []float32{-0.3, 0.4}, DTBias: []float32{0.1, -0.2}, Norm: []float32{1, 1.25}}
	for range 8 {
		weights.Conv = append(weights.Conv, 0.25, 0.75)
	}
	var tokens []GatedDeltaToken
	for _, qkv := range [][]float32{
		{1, 2, 3, 4, 2, -2, -4, 3},
		{3, 4, 2, 1, -1, 5, 1, -2},
		{1, -1, 3, 2, 1, 1, -2, -3},
	} {
		tokens = append(tokens, GatedDeltaToken{QKV: qkv, Z: []float32{1, -1, 2, 0.5}, A: []float32{0.2, -0.1}, B: []float32{1, 0}})
	}
	return spec, weights, tokens
}

func TestGatedDeltaReference(t *testing.T) {
	spec, weights, tokens := gatedDeltaFixture()
	r, err := NewGatedDeltaReference(spec, weights)
	if err != nil {
		t.Fatal(err)
	}
	check := func(got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("got %d values, want %d", len(got), len(want))
		}
		for i, x := range got {
			if !(math.Abs(float64(x-want[i])) < 1e-5) {
				t.Errorf("value %d = %g, want %g", i, x, want[i])
			}
		}
	}
	// Independently expanded scalar fixture. Successive tokens require both
	// convolution history and the decayed recurrent matrix from earlier steps.
	for i, want := range [][]float32{
		{1.0090565, 0.1035355, -0.1737140, 0.5488412},
		{0.0435104, -0.4750043, -1.1469985, 0.4883449},
		{0.1287427, -0.4717248, -2.1113361, -0.2919615},
	} {
		t.Run(fmt.Sprint(i), func(t *testing.T) {
			token := tokens[i]
			got, err := r.Step(token)
			if err != nil {
				t.Fatal(err)
			}
			check(got, want)
			if !slices.Equal(r.history, token.QKV) {
				t.Fatalf("history = %v, want %v", r.history, token.QKV)
			}
		})
	}
	check(r.state, []float32{0.1595205, 1.3375238, 0.1859672, 0.9018709, -0.1296769, -0.0898699, -0.0835236, 0.0233699})
	history, state := slices.Clone(r.history), slices.Clone(r.state)
	if _, err := r.Step(GatedDeltaToken{QKV: make([]float32, 8)}); err == nil {
		t.Fatal("accepted missing gate inputs")
	}
	if !slices.Equal(r.history, history) || !slices.Equal(r.state, state) {
		t.Fatal("bad token modified recurrent state")
	}
}

func ExampleNewGatedDeltaReference() {
	spec := modelfacts.GatedDeltaNet{
		KeyHeads: 1, ValueHeads: 1, KeyHeadDim: 1, ValueHeadDim: 1, ConvKernel: 1,
		ConvHistoryDType: "f32", StateDType: "f32", OutputNorm: modelfacts.Norm{Eps: 1e-6},
	}
	r, err := NewGatedDeltaReference(spec, GatedDeltaWeights{
		Conv: []float32{1, 1, 1}, ALog: []float32{0}, DTBias: []float32{0}, Norm: []float32{1},
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	out, err := r.Step(GatedDeltaToken{QKV: []float32{1, 1, 1}, Z: []float32{1}, A: []float32{0}, B: []float32{0}})
	fmt.Printf("%.4f %v\n", out[0], err)
	// Output: 0.7311 <nil>
}

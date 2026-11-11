package frontend

import (
	"errors"
	"fmt"
	"math"
	"os/exec"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/egraph/modelfacts"
)

// TestImportLayerMLPFingerprint holds the mlp stage lowered from the
// Llama-3.2-1B facts to the term ImportHFConfig built from its config.json,
// recorded in testdata/llama-3.2-1b-mlp.fingerprint before that importer
// was deleted.
func TestImportLayerMLPFingerprint(t *testing.T) {
	lay, err := ImportLayer(readFacts(t, "Llama-3.2-1B-Instruct"), 0, 4)
	if err != nil {
		t.Fatal(err)
	}
	want := strings.TrimSpace(string(readTestdata(t, "llama-3.2-1b-mlp.fingerprint")))
	if got := CanonicalFingerprint(lay.Stages[len(lay.Stages)-1].Expr); got != want {
		t.Errorf("Llama-3.2-1B MLP term differs from the config importer's:\n got %s\nwant %s", got, want)
	}
}

// TestImportLayerUnlowered checks that every layer of the dense models
// leaves only the attention core unlowered, and that a layer with routed
// experts adds only the experts.
func TestImportLayerUnlowered(t *testing.T) {
	for _, name := range []string{"Llama-3.2-1B-Instruct", "Qwen3-0.6B", "gemma-3-1b-it"} {
		m := readFacts(t, name)
		for i := range m.Layers {
			lay, err := ImportLayer(m, i, 2)
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			if !slices.Equal(lay.Unlowered, []string{"attention"}) {
				t.Errorf("%s layer %d: unlowered %q, want only the attention core", name, i, lay.Unlowered)
			}
		}
	}
	m := readFacts(t, "Qwen3-0.6B")
	l := &m.Layers[0]
	l.MLP.Experts = &modelfacts.Experts{Count: 8, TopK: 2, Intermediate: 64, Router: "model.layers.0.mlp.gate.weight",
		Score: modelfacts.ScoreSigmoid, SelectionBias: "model.layers.0.mlp.expert_bias", Normalize: true, Scale: 1}
	l.MLP.Gate, l.MLP.Up, l.MLP.Down = modelfacts.Projection{}, modelfacts.Projection{}, modelfacts.Projection{}
	lay, err := ImportLayer(m, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(lay.Unlowered, []string{"attention", "experts"}) {
		t.Errorf("moe layer: unlowered %q, want attention and experts", lay.Unlowered)
	}
	if got := lay.WeightMap["model.layers.0.mlp.gate.weight"]; !slices.Equal(got, []int{8, 1024}) {
		t.Errorf("router shape %v, want [8 1024]", got)
	}
	if got := lay.WeightMap["model.layers.0.mlp.expert_bias"]; !slices.Equal(got, []int{8}) {
		t.Errorf("selection bias shape %v, want [8]", got)
	}
}

// TestImportLayerShapes checks the weight shapes come from the facts:
// Qwen3-0.6B's head_dim 128 makes q_proj [2048, 1024], not hidden by
// hidden, and Llama-3.2-1B's 8 KV heads make k_proj [512, 2048].
func TestImportLayerShapes(t *testing.T) {
	tests := []struct {
		facts  string
		layer  int
		weight string
		shape  []int
	}{
		{"Llama-3.2-1B-Instruct", 0, "model.layers.0.self_attn.k_proj.weight", []int{512, 2048}},
		{"Llama-3.2-1B-Instruct", 0, "model.layers.0.self_attn.o_proj.weight", []int{2048, 2048}},
		{"Qwen3-0.6B", 0, "model.layers.0.self_attn.q_proj.weight", []int{2048, 1024}},
		{"Qwen3-0.6B", 0, "model.layers.0.self_attn.o_proj.weight", []int{1024, 2048}},
		{"Qwen3-0.6B", 0, "model.layers.0.self_attn.q_norm.weight", []int{128}},
		{"gemma-3-1b-it", 5, "model.layers.5.self_attn.k_proj.weight", []int{256, 1152}},
		{"gemma-3-1b-it", 5, "model.layers.5.post_feedforward_layernorm.weight", []int{1152}},
		{"Qwen2.5-0.5B", 0, "model.layers.0.self_attn.k_proj.bias", []int{128}},
	}
	for _, tt := range tests {
		lay, err := ImportLayer(readFacts(t, tt.facts), tt.layer, 1)
		if err != nil {
			t.Fatal(err)
		}
		if got := lay.WeightMap[tt.weight]; !slices.Equal(got, tt.shape) {
			t.Errorf("%s %s: shape %v, want %v", tt.facts, tt.weight, got, tt.shape)
		}
	}
}

// TestImportLayerCompiles compiles every Llama-3.2-1B stage. Stages of
// other models do not all compile yet (see [Stage]).
func TestImportLayerCompiles(t *testing.T) {
	lay, err := ImportLayer(readFacts(t, "Llama-3.2-1B-Instruct"), 0, 4)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range lay.Stages {
		if _, err := cudalower.Compile(s.Expr, "block", s.Out); err != nil {
			t.Errorf("stage %s: %v", s.Name, err)
		}
	}
}

func TestImportLayerRejects(t *testing.T) {
	m := readFacts(t, "llama-mlp-256")
	if _, err := ImportLayer(m, 2, 1); err == nil {
		t.Error("ImportLayer accepted layer 2 of 2")
	}
	if _, err := ImportLayer(m, 0, 0); err == nil {
		t.Error("ImportLayer accepted 0 tokens")
	}
	m.Layers[0].Attention.OutputGate = true
	if _, err := ImportLayer(m, 0, 1); err == nil || !strings.Contains(err.Error(), "layers.attention.output_gate") {
		t.Errorf("ImportLayer with an output gate = %v, want a refusal", err)
	}
	m = readFacts(t, "llama-mlp-256")
	m.Layers[1].MLP.Activation = "relu"
	if _, err := ImportLayer(m, 0, 1); err == nil {
		t.Error("ImportLayer accepted an invalid record")
	}
}

// TestNoFamilyNames checks the lowering branches on facts only: no
// architecture name appears in the frontend's non-test sources.
func TestNoFamilyNames(t *testing.T) {
	out, err := exec.Command("git", "grep", "-n", "-i", "-E", `"(llama|qwen|gemma|deepseek|nemotron|mistral|granite)`, "--", ".", ":!*_test.go", ":!testdata").Output()
	var exit *exec.ExitError
	switch {
	case errors.As(err, &exit) && exit.ExitCode() == 1:
		// git grep exits 1 when nothing matches.
	case err != nil:
		t.Skipf("git grep: %v", err)
	default:
		t.Errorf("frontend sources name architectures:\n%s", out)
	}
}

func TestInterleaveSource(t *testing.T) {
	p := Interleave{HeadDim: 8, RotaryDim: 4}
	var got []int
	for i := range 16 {
		got = append(got, p.Source(i))
	}
	// Per head: rotary rows (0, 2) and (1, 3) become pairs (0, 1) and
	// (2, 3); rows 4..7 pass through.
	want := []int{0, 2, 1, 3, 4, 5, 6, 7, 8, 10, 9, 11, 12, 13, 14, 15}
	if !slices.Equal(got, want) {
		t.Errorf("Source = %v, want %v", got, want)
	}
	if (Interleave{}).Source(5) != 5 {
		t.Error("zero Interleave is not the identity")
	}
}

// TestInverseFrequencies checks llama3 scaling against values computed by
// transformers 5.2.0 _compute_llama3_parameters for Llama-3.2-1B
// (theta 500000, head_dim 64, factor 32, low 1, high 4, original 8192).
func TestInverseFrequencies(t *testing.T) {
	r := readFacts(t, "Llama-3.2-1B-Instruct").Layers[0].RoPE
	got := InverseFrequencies(r)
	for _, c := range []struct {
		i    int
		want float64
	}{
		{0, 1},
		{10, 0.01656044088},
		{20, 8.570255886e-06},
		{31, 9.41830649e-08},
	} {
		if math.Abs(got[c.i]-c.want) > 1e-5*c.want {
			t.Errorf("inv_freq[%d] = %g, want %g", c.i, got[c.i], c.want)
		}
	}
	r.Scaling = nil
	if plain := InverseFrequencies(r); plain[31] <= got[31]*31 {
		t.Errorf("unscaled inv_freq[31] = %g, scaled %g: want a factor of 32", plain[31], got[31])
	}
}

func ExampleImportLayer() {
	m := &modelfacts.Model{Hidden: 256, Weights: "bf16", KVCache: "bf16", Layers: []modelfacts.Layer{{
		Heads: 4, KVHeads: 2, HeadDim: 64,
		AttnNorm:  modelfacts.Norm{Weight: "in.w", Eps: 1e-5},
		MLPNorm:   modelfacts.Norm{Weight: "post.w", Eps: 1e-5},
		Q:         modelfacts.Projection{Weight: "q.w"},
		K:         modelfacts.Projection{Weight: "k.w"},
		V:         modelfacts.Projection{Weight: "v.w"},
		O:         modelfacts.Projection{Weight: "o.w"},
		RoPE:      modelfacts.RoPE{Theta: 10000, RotaryDim: 64},
		Attention: modelfacts.Attention{Scale: 0.125},
		Residual:  1,
		MLP: modelfacts.MLP{Activation: "silu", Intermediate: 512,
			Gate: modelfacts.Projection{Weight: "g.w"}, Up: modelfacts.Projection{Weight: "u.w"}, Down: modelfacts.Projection{Weight: "d.w"}},
	}}}
	lay, err := ImportLayer(m, 0, 1)
	if err != nil {
		fmt.Println(err)
		return
	}
	var names []string
	for _, s := range lay.Stages {
		names = append(names, s.Name)
	}
	fmt.Println(strings.Join(names, " "))
	fmt.Println(lay.Unlowered, lay.WeightMap["q.w"], lay.WeightMap["k.w"])
	// Output:
	// attn_norm q k v attn_out mlp
	// [attention] [256 256] [128 256]
}

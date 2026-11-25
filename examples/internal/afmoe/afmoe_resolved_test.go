package afmoe

import (
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/resolvercorpus"
)

// readAfmoeFacts reads the corpus facts through parseAfmoeConfig. Facts
// the afmoe path fixes rather than reads are stated where the code fixes
// them: QK-norm (tensors names q_norm and k_norm in every layer), no
// biases (parseAfmoeConfig refuses attention_bias and mlp_bias), no RoPE
// scaling (refused), and the muP multiplier afmoeScaleEmbedding applies.
func readAfmoeFacts(data []byte) (map[string]any, error) {
	c, err := parseAfmoeConfig(data)
	if err != nil {
		return nil, err
	}
	sliding, moe := []int{}, []int{}
	for i, t := range c.LayerTypes {
		if t == "sliding_attention" {
			sliding = append(sliding, i)
		}
	}
	for i := c.NumDenseLayers; i < c.NumHiddenLayers; i++ {
		moe = append(moe, i)
	}
	mup := 1.0
	if c.MupEnabled {
		mup = math.Sqrt(float64(c.HiddenSize))
	}
	return map[string]any{
		"model_type":           c.ModelType,
		"hidden":               c.HiddenSize,
		"layers":               c.NumHiddenLayers,
		"heads":                c.NumAttentionHeads,
		"kv_heads":             c.NumKeyValueHeads,
		"head_dim":             c.HeadDim(),
		"vocab":                c.VocabSize,
		"intermediate":         c.IntermediateSize,
		"norm_eps":             c.RmsNormEps,
		"activation":           c.HiddenAct,
		"rope_theta":           c.RopeTheta,
		"rope_scaling":         "",
		"qk_norm":              true,
		"attn_bias":            false,
		"mlp_bias":             false,
		"tie_embeddings":       c.TieWordEmbeddings,
		"sliding_window":       c.SlidingWindow,
		"sliding_layers":       sliding,
		"moe_layers":           moe,
		"experts":              c.NumExperts,
		"top_k":                c.NumExpertsPerTok,
		"expert_intermediate":  c.MoEIntermediateSize,
		"score":                c.ScoreFunc,
		"normalize":            c.RouteNorm,
		"route_scale":          c.RouteScale,
		"shared_experts":       c.NumSharedExperts,
		"embedding_multiplier": mup,
		"dtype":                c.DType,
	}, nil
}

// TestAfmoeResolvedEquivalence compares parseAfmoeConfig and modelir's
// resolver with the facts the corpus derives for the pinned Trinity-Mini
// config from transformers' afmoe source. parseAfmoeConfig's states are
// pinned in testdata/afmoe-mini/resolved.states, modelir's in the
// corpus's modelir.states. The lane 91 swap from parseAfmoeConfig to
// facts needs modelir equal wherever parseAfmoeConfig is; the log lists
// the rows where it is not.
func TestAfmoeResolvedEquivalence(t *testing.T) {
	entries, err := resolvercorpus.Load("../../internal/resolvercorpus/testdata/corpus")
	if err != nil {
		t.Fatal(err)
	}
	var mini *resolvercorpus.Entry
	for _, e := range entries {
		if e.Name == "Trinity-Mini" {
			mini = e
		}
	}
	if mini == nil {
		t.Fatal("corpus has no Trinity-Mini entry")
	}
	afmoe, err := mini.Compare(readAfmoeFacts)
	if err != nil {
		t.Fatal(err)
	}
	pinned, err := os.ReadFile("testdata/afmoe-mini/resolved.states")
	if err != nil {
		t.Fatal(err)
	}
	changes, err := resolvercorpus.Changes(pinned, afmoe)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range changes {
		t.Error(c)
	}

	resolved, err := mini.Compare(resolvercorpus.Modelir)
	if err != nil {
		t.Fatal(err)
	}
	var table strings.Builder
	equivalent := 0
	fmt.Fprintf(&table, "| fact | parseAfmoeConfig | modelir |\n|---|---|---|\n")
	for i, a := range afmoe {
		r := resolved[i]
		if a.State == resolvercorpus.Equal && r.State == resolvercorpus.Equal {
			equivalent++
			continue
		}
		fmt.Fprintf(&table, "| %s | %s | %s |\n", a.Fact, a.State, r.State)
	}
	t.Logf("modelir equals parseAfmoeConfig on %d of %d facts\n%s", equivalent, len(afmoe), table.String())
}

package main

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/modelir"
	"github.com/tmc/modelir/config"
)

// The equivalence states of one afmoeConfig fact against modelir's
// resolved view of the same config.json.
const (
	resolvedEqual   = "equal"
	resolvedDiffers = "differs"
	resolvedMissing = "afmoe only"
)

// afmoeResolvedRow compares one afmoeConfig fact with modelir's resolved
// view. resolved returns ok false when Resolved has no field for the fact.
type afmoeResolvedRow struct {
	key      string
	afmoe    func(*afmoeConfig) any
	resolved func(*modelir.Resolved) (v any, ok bool)
	want     string
}

func resolvedLayers(r *modelir.Resolved, f func(modelir.ResolvedLayer) any) any {
	var out []any
	for _, l := range r.Layers {
		out = append(out, f(l))
	}
	return fmt.Sprint(out)
}

func moeField(r *modelir.Resolved, f func(*modelir.ResolvedMoE) any) (any, bool) {
	if r.MoE == nil {
		return nil, false
	}
	return f(r.MoE), true
}

// afmoeResolvedRows is the field-by-field table of afmoeConfig against
// modelir v0.2.16's Resolved for the pinned Trinity-Mini config. The lane 91
// swap from parseAfmoeConfig to facts needs every row equal.
var afmoeResolvedRows = []afmoeResolvedRow{
	{"model_type", func(c *afmoeConfig) any { return c.ModelType }, func(r *modelir.Resolved) (any, bool) { return r.Family, true }, resolvedEqual},
	{"hidden_size", func(c *afmoeConfig) any { return c.HiddenSize }, func(r *modelir.Resolved) (any, bool) { return r.HiddenDim, true }, resolvedEqual},
	{"num_hidden_layers", func(c *afmoeConfig) any { return c.NumHiddenLayers }, func(r *modelir.Resolved) (any, bool) { return r.NumLayers, true }, resolvedEqual},
	{"num_attention_heads", func(c *afmoeConfig) any { return c.NumAttentionHeads }, func(r *modelir.Resolved) (any, bool) { return r.NumHeads, true }, resolvedEqual},
	{"num_key_value_heads", func(c *afmoeConfig) any { return c.NumKeyValueHeads }, func(r *modelir.Resolved) (any, bool) { return r.NumKVHeads, true }, resolvedEqual},
	{"head_dim", func(c *afmoeConfig) any { return c.HeadDim() }, func(r *modelir.Resolved) (any, bool) { return r.HeadDim, true }, resolvedEqual},
	{"vocab_size", func(c *afmoeConfig) any { return c.VocabSize }, func(r *modelir.Resolved) (any, bool) { return r.VocabSize, true }, resolvedEqual},
	{"rms_norm_eps", func(c *afmoeConfig) any { return c.RmsNormEps }, func(r *modelir.Resolved) (any, bool) { return float32(r.NormEps), true }, resolvedEqual},
	{"rope_theta", func(c *afmoeConfig) any { return c.RopeTheta }, func(r *modelir.Resolved) (any, bool) { return float32(r.RoPE.Theta), true }, resolvedEqual},
	{"hidden_act", func(c *afmoeConfig) any { return c.HiddenAct }, func(r *modelir.Resolved) (any, bool) { return string(r.Activation), true }, resolvedEqual},
	{"rope_scaling", func(c *afmoeConfig) any { return "" }, func(r *modelir.Resolved) (any, bool) { return r.RoPE.ScalingType, true }, resolvedEqual},
	// Resolved gives every layer this width; afmoe uses it only in the
	// first num_dense_layers layers.
	{"intermediate_size", func(c *afmoeConfig) any { return c.IntermediateSize }, func(r *modelir.Resolved) (any, bool) { return r.Intermediate, true }, resolvedEqual},
	// Resolved applies sliding_window to every layer, the full-attention
	// layers of layer_types included.
	{"layer_types", func(c *afmoeConfig) any {
		var out []any
		for _, t := range c.LayerTypes {
			w := 0
			if t == "sliding_attention" {
				w = c.SlidingWindow
			}
			out = append(out, w)
		}
		return fmt.Sprint(out)
	}, func(r *modelir.Resolved) (any, bool) {
		return resolvedLayers(r, func(l modelir.ResolvedLayer) any { return l.SlidingWindow }), true
	}, resolvedDiffers},
	{"num_dense_layers", func(c *afmoeConfig) any {
		var out []any
		for i := range c.NumHiddenLayers {
			out = append(out, i >= c.NumDenseLayers)
		}
		return fmt.Sprint(out)
	}, func(r *modelir.Resolved) (any, bool) {
		return resolvedLayers(r, func(l modelir.ResolvedLayer) any { return l.Type == modelir.LayerTypeSparse }), true
	}, resolvedDiffers},
	// Resolved reads only num_local_experts, so it resolves no MoE block
	// for afmoe's num_experts.
	{"num_experts", func(c *afmoeConfig) any { return c.NumExperts }, func(r *modelir.Resolved) (any, bool) {
		return moeField(r, func(m *modelir.ResolvedMoE) any { return m.NumExperts })
	}, resolvedMissing},
	{"num_experts_per_tok", func(c *afmoeConfig) any { return c.NumExpertsPerTok }, func(r *modelir.Resolved) (any, bool) {
		return moeField(r, func(m *modelir.ResolvedMoE) any { return m.TopK })
	}, resolvedMissing},
	{"score_func", func(c *afmoeConfig) any { return c.ScoreFunc }, func(r *modelir.Resolved) (any, bool) {
		return moeField(r, func(m *modelir.ResolvedMoE) any { return m.ScoreMode })
	}, resolvedMissing},
	{"num_shared_experts", func(c *afmoeConfig) any { return c.NumSharedExperts }, func(r *modelir.Resolved) (any, bool) {
		return moeField(r, func(m *modelir.ResolvedMoE) any { return m.SharedExperts })
	}, resolvedMissing},
	{"moe_intermediate_size", func(c *afmoeConfig) any { return c.MoEIntermediateSize }, nil, resolvedMissing},
	{"route_norm", func(c *afmoeConfig) any { return c.RouteNorm }, nil, resolvedMissing},
	{"route_scale", func(c *afmoeConfig) any { return c.RouteScale }, nil, resolvedMissing},
	{"num_expert_groups", func(c *afmoeConfig) any { return c.NumExpertGroups }, nil, resolvedMissing},
	{"num_limited_groups", func(c *afmoeConfig) any { return c.NumLimitedGroups }, nil, resolvedMissing},
	{"n_group", func(c *afmoeConfig) any { return c.NGroup }, nil, resolvedMissing},
	{"topk_group", func(c *afmoeConfig) any { return c.TopKGroup }, nil, resolvedMissing},
	{"mup_enabled", func(c *afmoeConfig) any { return c.MupEnabled }, nil, resolvedMissing},
	{"sliding_window", func(c *afmoeConfig) any { return c.SlidingWindow }, func(r *modelir.Resolved) (any, bool) {
		return r.KVCache.WindowSize, true
	}, resolvedEqual},
	{"global_attn_every_n_layers", func(c *afmoeConfig) any { return c.GlobalAttnEveryNLayers }, nil, resolvedMissing},
	{"max_position_embeddings", func(c *afmoeConfig) any { return c.MaxSeqLen }, nil, resolvedMissing},
	{"dtype", func(c *afmoeConfig) any { return c.DType }, nil, resolvedMissing},
	{"tie_word_embeddings", func(c *afmoeConfig) any { return c.TieWordEmbeddings }, nil, resolvedMissing},
	{"attention_dropout", func(c *afmoeConfig) any { return c.AttentionDropout }, nil, resolvedMissing},
}

// afmoeUnread lists the Trinity-Mini config keys that neither afmoeConfig
// nor the table reads: loader and training metadata.
var afmoeUnread = []string{
	"architectures", "auto_map", "initializer_range", "load_balance_coeff",
	"transformers_version", "use_cache", "use_grouped_mm",
}

// TestAfmoeResolvedEquivalence compares parseAfmoeConfig's view of the
// pinned Trinity-Mini config with modelir's resolved view, field by field.
// It pins today's gap: modelir resolves the dense attention shape, but no
// MoE routing fact, and it gives every layer the sliding window. A row that
// changes state, or a config key the table does not account for, fails.
func TestAfmoeResolvedEquivalence(t *testing.T) {
	data := afmoeMiniFixture(t)
	c, err := parseAfmoeConfig(data)
	if err != nil {
		t.Fatal(err)
	}
	_, ms, err := config.Parse(data)
	if err != nil {
		t.Fatal(err)
	}
	r, ds := modelir.Resolve(ms, modelir.ConfigSpec{})
	if len(ds) > 0 {
		t.Fatal(ds)
	}

	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatal(err)
	}
	seen := make(map[string]bool)
	var table strings.Builder
	fmt.Fprintf(&table, "| key | afmoeConfig | Resolved | state |\n|---|---|---|---|\n")
	for _, row := range afmoeResolvedRows {
		if _, ok := raw[row.key]; !ok {
			t.Errorf("%s: not a key of the pinned config", row.key)
		}
		seen[row.key] = true
		a := row.afmoe(c)
		var v any
		ok := false
		if row.resolved != nil {
			v, ok = row.resolved(r)
		}
		got := resolvedMissing
		switch {
		case !ok:
		case fmt.Sprint(a) == fmt.Sprint(v):
			got = resolvedEqual
		default:
			got = resolvedDiffers
		}
		rv := "-"
		if ok {
			rv = fmt.Sprint(v)
		}
		fmt.Fprintf(&table, "| %s | %v | %s | %s |\n", row.key, a, rv, got)
		if got != row.want {
			t.Errorf("%s: afmoe %v, resolved %s: %s, want %s", row.key, a, rv, got, row.want)
		}
	}
	for _, k := range afmoeUnread {
		seen[k] = true
	}
	for k := range raw {
		if !seen[k] {
			t.Errorf("config key %s is in neither the table nor afmoeUnread", k)
		}
	}
	var equal int
	for _, row := range afmoeResolvedRows {
		if row.want == resolvedEqual {
			equal++
		}
	}
	t.Logf("%d of %d rows equal\n%s", equal, len(afmoeResolvedRows), table.String())
}

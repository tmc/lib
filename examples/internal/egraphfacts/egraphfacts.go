// Package egraphfacts builds the [modelfacts.Model] record that the egraph
// frontend lowers from a Hugging Face config.json, through modelir.
//
// [FromConfig] parses the config with [config.Parse], resolves it with
// [modelir.Resolve], and copies the resolved architecture into the record.
// It fails closed: a config is refused unless every key in it is either
// carried by modelir's resolved view or known not to change a decoder
// layer's computation, and unless its model type has no structure the
// resolved view cannot express. modelir v0.2.16 resolves no biases,
// QK-norm, norm offsets, post-norms or residual multipliers, so configs
// that need them are refused with the facts they lack named.
//
// Routed experts are mapped where modelir resolves them, which in v0.2.16
// is only for num_local_experts (Mixtral). modelir resolves the expert
// count, top-k and score function; the selected-weight normalization and
// output scale, which it does not resolve, come from [routing], per model
// type. AFMoE, whose experts modelir does not resolve, is refused.
//
// modelir v0.2.16 also leaves RoPE scaling unresolved: its ResolvedRoPE has
// the fields, but nothing fills them. FromConfig reads rope_scaling from
// the raw config instead, accepting the linear and llama3 types with
// exactly their keys, and refuses any other type or key.
package egraphfacts

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/modelir"
	"github.com/tmc/modelir/config"
)

// unexpressed lists, per model type, the structure the model's
// transformers implementation has that modelir's resolved view does not
// carry. A model type absent from both this map and [layerNames] is
// refused as unknown.
var unexpressed = map[string]string{
	"qwen2":         "q, k and v projection biases",
	"qwen3":         "QK-norm",
	"gemma3":        "(1 + w) norms, post-norms, tanh GELU, query_pre_attn_scalar, and the per-layer RoPE base and sliding pattern",
	"gemma3_text":   "(1 + w) norms, post-norms, tanh GELU, query_pre_attn_scalar, and the per-layer RoPE base and sliding pattern",
	"granite":       "residual, attention and embedding multipliers",
	"deepseek_v2":   "multi-head latent attention (kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim), yarn RoPE and routed experts",
	"deepseek_v3":   "multi-head latent attention and routed experts",
	"glm4_moe_lite": "multi-head latent attention (q_lora_rank, kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim) and routed experts",
	"minicpm3":      "multi-head latent attention (q_lora_rank, kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim), longrope RoPE and embedding and depth multipliers",
	"afmoe":         "routed experts (num_experts, sigmoid scores, route_norm, route_scale, expert groups, shared experts), dense leading layers, per-layer sliding and full attention, QK-norm, gated attention, post-norms and muP",
	"nemotron_h":    "hybrid Mamba and attention layers",
}

// layerNames gives, per accepted model type, the checkpoint tensor names
// of layer i's parameters.
var layerNames = map[string]func(i int) names{
	"llama":   hfNames,
	"mixtral": mixtralNames,
}

type names struct {
	attnNorm, mlpNorm, q, k, v, o, gate, up, down string
	router                                        string
}

func hfNames(i int) names {
	p := fmt.Sprintf("model.layers.%d.", i)
	return names{
		attnNorm: p + "input_layernorm.weight",
		mlpNorm:  p + "post_attention_layernorm.weight",
		q:        p + "self_attn.q_proj.weight",
		k:        p + "self_attn.k_proj.weight",
		v:        p + "self_attn.v_proj.weight",
		o:        p + "self_attn.o_proj.weight",
		gate:     p + "mlp.gate_proj.weight",
		up:       p + "mlp.up_proj.weight",
		down:     p + "mlp.down_proj.weight",
	}
}

// mixtralNames names a Mixtral layer, whose MLP is a routed block with
// no shared experts (transformers MixtralSparseMoeBlock).
func mixtralNames(i int) names {
	n := hfNames(i)
	n.gate, n.up, n.down = "", "", ""
	n.router = fmt.Sprintf("model.layers.%d.block_sparse_moe.gate.weight", i)
	return n
}

// routing gives, per model type with routed experts, the routing facts
// modelir does not resolve. transformers' Mixtral divides the top-k
// softmax scores by their sum and does not scale the output.
var routing = map[string]struct {
	normalize bool
	scale     float64
}{
	"mixtral": {true, 1},
}

// carried lists the config keys whose values reach the record through
// modelir's resolved view.
var carried = []string{
	"head_dim", "hidden_act", "hidden_size", "intermediate_size",
	"model_type", "num_attention_heads", "num_experts_per_tok",
	"num_hidden_layers", "num_key_value_heads", "num_local_experts",
	"rms_norm_eps", "rope_theta", "vocab_size",
}

// inert lists the config keys that do not change a decoder layer's
// computation in inference.
var inert = []string{
	"architectures", "attention_dropout", "bos_token_id", "eos_token_id",
	"initializer_range", "max_position_embeddings", "output_router_logits",
	"pad_token_id", "pretraining_tp", "router_aux_loss_coef",
	"router_jitter_noise", "tie_word_embeddings", "transformers_version",
	"unsloth_fixed", "use_cache",
}

// absentOr lists the config keys that change the computation unless they
// hold the given value, which modelir assumes.
var absentOr = map[string]string{
	"attention_bias": "false",
	"mlp_bias":       "false",
	"sliding_window": "null",
}

// ropeScalingKeys lists, per rope_scaling type, the keys the type requires
// besides the type itself. transformers reads the type from rope_type, or
// from type in older configs.
var ropeScalingKeys = map[string][]string{
	modelfacts.ScalingLinear: {"factor"},
	modelfacts.ScalingLlama3: {"factor", "high_freq_factor", "low_freq_factor", "original_max_position_embeddings"},
}

// ropeScaling decodes a rope_scaling value. It returns nil for null.
func ropeScaling(v json.RawMessage) (*modelfacts.RoPEScaling, error) {
	if v == nil || string(bytes.TrimSpace(v)) == "null" {
		return nil, nil
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(v, &raw); err != nil {
		return nil, fmt.Errorf("rope_scaling: %w", err)
	}
	var typ, typeKey string
	for _, k := range []string{"rope_type", "type"} {
		if t, ok := raw[k]; ok {
			var s string
			if err := json.Unmarshal(t, &s); err != nil {
				return nil, fmt.Errorf("rope_scaling: %s: %w", k, err)
			}
			if typ != "" && s != typ {
				return nil, fmt.Errorf("rope_scaling: rope_type %q and type %q differ", typ, s)
			}
			typ, typeKey = s, k
		}
	}
	want, ok := ropeScalingKeys[typ]
	if !ok {
		return nil, fmt.Errorf("rope_scaling type %q is not mapped", typ)
	}
	nums := make(map[string]float64)
	var bad []string
	for k, v := range raw {
		switch {
		case k == "rope_type" || k == "type":
		case slices.Contains(want, k):
			var f float64
			if err := json.Unmarshal(v, &f); err != nil {
				return nil, fmt.Errorf("rope_scaling: %s: %w", k, err)
			}
			nums[k] = f
		default:
			bad = append(bad, k)
		}
	}
	for _, k := range want {
		if _, ok := nums[k]; !ok {
			bad = append(bad, "missing "+k)
		}
	}
	if len(bad) > 0 {
		sort.Strings(bad)
		return nil, fmt.Errorf("rope_scaling (%s %q): unaccounted keys %s", typeKey, typ, strings.Join(bad, ", "))
	}
	s := &modelfacts.RoPEScaling{
		Type:           typ,
		Factor:         nums["factor"],
		LowFreqFactor:  nums["low_freq_factor"],
		HighFreqFactor: nums["high_freq_factor"],
	}
	if p := nums["original_max_position_embeddings"]; p != 0 {
		if p != math.Trunc(p) || p < 1 || p > math.MaxInt32 {
			return nil, fmt.Errorf("rope_scaling: original_max_position_embeddings %v is not a position count", p)
		}
		s.OriginalMaxPos = int(p)
	}
	return s, nil
}

// dtypeKeys name the checkpoint storage type; transformers 5 renamed
// torch_dtype to dtype.
var dtypeKeys = []string{"torch_dtype", "dtype"}

// FromConfig returns the model facts for the Hugging Face config.json in
// data, or an error naming why modelir's view of it is not enough.
func FromConfig(data []byte) (*modelfacts.Model, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("egraphfacts: parse config: %w", err)
	}
	var modelType string
	if err := json.Unmarshal(raw["model_type"], &modelType); err != nil || modelType == "" {
		return nil, fmt.Errorf("egraphfacts: config has no model_type")
	}
	if modelType == "qwen3_5_moe" {
		inventory, err := Qwen35InventoryFromConfig(data)
		if err != nil {
			return nil, err
		}
		return nil, fmt.Errorf("egraphfacts: %s has %d text layers; executable facts require GDN convolution and recurrent state, packed query/output-gate projection, multimodal RoPE, shared-expert gating, and mixed NVFP4/BF16 projections", inventory.Repository, len(inventory.AttentionKinds))
	}
	if what, ok := unexpressed[modelType]; ok {
		return nil, fmt.Errorf("egraphfacts: model type %s needs %s, which modelir does not resolve", modelType, what)
	}
	layer, ok := layerNames[modelType]
	if !ok {
		return nil, fmt.Errorf("egraphfacts: model type %s has no facts mapping", modelType)
	}
	weights, err := accountKeys(raw)
	if err != nil {
		return nil, err
	}
	scaling, err := ropeScaling(raw["rope_scaling"])
	if err != nil {
		return nil, fmt.Errorf("egraphfacts: %w", err)
	}

	_, ms, err := config.Parse(data)
	if err != nil {
		return nil, fmt.Errorf("egraphfacts: %w", err)
	}
	if ds := modelir.ValidateModuleSet(ms); len(ds) > 0 {
		return nil, fmt.Errorf("egraphfacts: %w", modelir.Diagnostics(ds))
	}
	r, ds := modelir.Resolve(ms, modelir.ConfigSpec{})
	if len(ds) > 0 {
		return nil, fmt.Errorf("egraphfacts: %w", ds)
	}
	if err := checkResolved(r, modelType, raw, scaling); err != nil {
		return nil, fmt.Errorf("egraphfacts: %w", err)
	}

	m := &modelfacts.Model{Hidden: r.HiddenDim, Vocab: r.VocabSize, Weights: weights, KVCache: weights}
	for _, l := range r.Layers {
		n := layer(l.Index)
		mlp := modelfacts.MLP{
			Activation:   string(r.Activation),
			Intermediate: r.Intermediate,
			Gate:         modelfacts.Projection{Weight: n.gate},
			Up:           modelfacts.Projection{Weight: n.up},
			Down:         modelfacts.Projection{Weight: n.down},
		}
		if r.MoE != nil {
			rt := routing[modelType]
			// intermediate_size is the expert width; there is no dense MLP.
			mlp.Intermediate = 0
			mlp.Experts = &modelfacts.Experts{
				Count:        r.MoE.NumExperts,
				TopK:         r.MoE.TopK,
				Intermediate: r.Intermediate,
				Router:       n.router,
				Score:        r.MoE.ScoreMode,
				Normalize:    rt.normalize,
				Scale:        rt.scale,
			}
		}
		m.Layers = append(m.Layers, modelfacts.Layer{
			Heads:     l.NumHeads,
			KVHeads:   l.NumKVHeads,
			HeadDim:   l.HeadDim,
			AttnNorm:  modelfacts.Norm{Weight: n.attnNorm, Eps: r.NormEps},
			MLPNorm:   modelfacts.Norm{Weight: n.mlpNorm, Eps: r.NormEps},
			Q:         modelfacts.Projection{Weight: n.q},
			K:         modelfacts.Projection{Weight: n.k},
			V:         modelfacts.Projection{Weight: n.v},
			O:         modelfacts.Projection{Weight: n.o},
			RoPE:      &modelfacts.RoPE{Theta: r.RoPE.Theta, RotaryDim: l.HeadDim, Scaling: scaling},
			Attention: modelfacts.Attention{Scale: 1 / math.Sqrt(float64(l.HeadDim))},
			Residual:  1,
			MLP:       mlp,
		})
	}
	if err := m.Validate(); err != nil {
		return nil, fmt.Errorf("egraphfacts: %w", err)
	}
	return m, nil
}

// accountKeys refuses every key of raw that is neither carried, inert,
// nor at the value modelir assumes, and returns the checkpoint's weight
// format.
func accountKeys(raw map[string]json.RawMessage) (string, error) {
	var bad []string
	for k, v := range raw {
		switch {
		case slices.Contains(carried, k), slices.Contains(inert, k), slices.Contains(dtypeKeys, k), k == "rope_scaling":
		case absentOr[k] != "":
			if string(bytes.TrimSpace(v)) != absentOr[k] {
				bad = append(bad, fmt.Sprintf("%s=%s", k, bytes.TrimSpace(v)))
			}
		default:
			bad = append(bad, k)
		}
	}
	if len(bad) > 0 {
		sort.Strings(bad)
		return "", fmt.Errorf("egraphfacts: modelir resolves no fact for config keys %s", strings.Join(bad, ", "))
	}
	var dtype string
	for _, k := range dtypeKeys {
		if v, ok := raw[k]; ok {
			if err := json.Unmarshal(v, &dtype); err != nil {
				return "", fmt.Errorf("egraphfacts: %s: %w", k, err)
			}
		}
	}
	if dtype != "bfloat16" {
		return "", fmt.Errorf("egraphfacts: checkpoint dtype %q is not bfloat16", dtype)
	}
	return "bf16", nil
}

// checkResolved refuses a resolved view whose structure the record
// cannot hold, or which disagrees with the config it came from.
func checkResolved(r *modelir.Resolved, modelType string, raw map[string]json.RawMessage, scaling *modelfacts.RoPEScaling) error {
	var act string
	if v, ok := raw["hidden_act"]; ok {
		if err := json.Unmarshal(v, &act); err != nil {
			return fmt.Errorf("hidden_act: %w", err)
		}
	}
	switch {
	case modelir.NormKind(r.NormKind) != modelir.NormRMSNorm:
		return fmt.Errorf("norm kind %s is not rmsnorm", r.NormKind)
	case r.MLPKind != modelir.MLPSwiGLU:
		return fmt.Errorf("mlp kind %s is not swiglu", r.MLPKind)
	case r.Activation != modelir.MLPActivationSiLU || act != "silu":
		return fmt.Errorf("activation %s (config %q) is not silu", r.Activation, act)
	case r.RoPE.Traditional:
		return fmt.Errorf("interleaved rope is not mapped")
	case r.RoPE.ScalingType != "" && (scaling == nil || r.RoPE.ScalingType != scaling.Type || r.RoPE.Factor != scaling.Factor):
		// A modelir that resolves rope_scaling must agree with the raw read.
		return fmt.Errorf("modelir rope scaling %s×%v differs from the config's", r.RoPE.ScalingType, r.RoPE.Factor)
	case len(r.Layers) != r.NumLayers || r.NumLayers == 0:
		return fmt.Errorf("%d layers resolved for %d declared", len(r.Layers), r.NumLayers)
	}
	_, routed := routing[modelType]
	want := modelir.ResolvedLayer{Type: modelir.LayerTypeDense}
	switch e := r.MoE; {
	case e == nil && routed:
		return fmt.Errorf("model type %s resolved no routed experts", modelType)
	case e == nil:
	case !routed:
		return fmt.Errorf("routed experts of model type %s are not mapped", modelType)
	case e.NumExperts <= 0 || e.TopK <= 0 || e.TopK > e.NumExperts:
		return fmt.Errorf("%d experts with top %d are inconsistent", e.NumExperts, e.TopK)
	case e.Routing != "generic" || e.ScoreMode != modelfacts.ScoreSoftmax:
		// v0.2.16 resolves generic softmax for every num_local_experts
		// config, and SharedExperts "always", its default (resolve.go:206),
		// though a Mixtral checkpoint has no shared experts.
		return fmt.Errorf("%s routing with %s scores is not mapped", e.Routing, e.ScoreMode)
	default:
		want = modelir.ResolvedLayer{Type: modelir.LayerTypeSparse, NumExperts: e.NumExperts, TopK: e.TopK}
	}
	for _, l := range r.Layers {
		if l.Type != want.Type || l.SlidingWindow != 0 || l.NumExperts != want.NumExperts || l.TopK != want.TopK {
			return fmt.Errorf("layer %d is %s (window %d, %d experts, top %d), not %s with %d experts", l.Index, l.Type, l.SlidingWindow, l.NumExperts, l.TopK, want.Type, want.NumExperts)
		}
	}
	return nil
}

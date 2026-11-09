// Package egraphfacts builds the [modelfacts.Model] record that the egraph
// frontend lowers from a Hugging Face config.json, through modelir.
//
// [FromConfig] parses the config with [config.Parse], resolves it with
// [modelir.Resolve], and copies the resolved architecture into the record.
// It fails closed: a config is refused unless every key in it is either
// carried by modelir's resolved view or known not to change a decoder
// layer's computation, and unless its model type has no structure the
// resolved view cannot express. modelir v0.3.0 resolves no RoPE scaling,
// biases, QK-norm, norm offsets, post-norms or residual multipliers, so
// configs that need them are refused with the facts they lack named.
package egraphfacts

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/egraph/modelfacts"
	"github.com/tmc/modelir"
	"github.com/tmc/modelir/config"
)

// unexpressed lists, per model type, the structure the model's
// transformers implementation has that modelir's resolved view does not
// carry. A model type absent from both this map and [layerNames] is
// refused as unknown.
var unexpressed = map[string]string{
	"qwen2":       "q, k and v projection biases",
	"qwen3":       "QK-norm",
	"gemma3":      "(1 + w) norms, post-norms, tanh GELU, query_pre_attn_scalar, and the per-layer RoPE base and sliding pattern",
	"gemma3_text": "(1 + w) norms, post-norms, tanh GELU, query_pre_attn_scalar, and the per-layer RoPE base and sliding pattern",
	"granite":     "residual, attention and embedding multipliers",
	"deepseek_v3": "multi-head latent attention and routed experts",
	"nemotron_h":  "hybrid Mamba and attention layers",
}

// layerNames gives, per accepted model type, the checkpoint tensor names
// of layer i's parameters.
var layerNames = map[string]func(i int) names{
	"llama": hfNames,
}

type names struct {
	attnNorm, mlpNorm, q, k, v, o, gate, up, down string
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

// carried lists the config keys whose values reach the record through
// modelir's resolved view.
var carried = []string{
	"head_dim", "hidden_act", "hidden_size", "intermediate_size",
	"model_type", "num_attention_heads", "num_hidden_layers",
	"num_key_value_heads", "rms_norm_eps", "rope_theta", "vocab_size",
}

// inert lists the config keys that do not change a decoder layer's
// computation in inference.
var inert = []string{
	"architectures", "attention_dropout", "bos_token_id", "eos_token_id",
	"initializer_range", "max_position_embeddings", "pad_token_id",
	"pretraining_tp", "tie_word_embeddings", "transformers_version",
	"unsloth_fixed", "use_cache",
}

// absentOr lists the config keys that change the computation unless they
// hold the given value, which modelir assumes.
var absentOr = map[string]string{
	"attention_bias": "false",
	"mlp_bias":       "false",
	"rope_scaling":   "null",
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
	if err := checkResolved(r, raw); err != nil {
		return nil, fmt.Errorf("egraphfacts: %w", err)
	}

	m := &modelfacts.Model{Hidden: r.HiddenDim, Vocab: r.VocabSize, Weights: weights, KVCache: weights}
	for _, l := range r.Layers {
		n := layer(l.Index)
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
			RoPE:      modelfacts.RoPE{Theta: r.RoPE.Theta, RotaryDim: l.HeadDim},
			Attention: modelfacts.Attention{Scale: 1 / math.Sqrt(float64(l.HeadDim))},
			Residual:  1,
			MLP: modelfacts.MLP{
				Activation:   string(r.Activation),
				Intermediate: r.Intermediate,
				Gate:         modelfacts.Projection{Weight: n.gate},
				Up:           modelfacts.Projection{Weight: n.up},
				Down:         modelfacts.Projection{Weight: n.down},
			},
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
		case slices.Contains(carried, k), slices.Contains(inert, k), slices.Contains(dtypeKeys, k):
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
func checkResolved(r *modelir.Resolved, raw map[string]json.RawMessage) error {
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
	case r.RoPE.ScalingType != "":
		return fmt.Errorf("rope scaling %s is not mapped", r.RoPE.ScalingType)
	case r.MoE != nil:
		return fmt.Errorf("routed experts are not mapped")
	case len(r.Layers) != r.NumLayers || r.NumLayers == 0:
		return fmt.Errorf("%d layers resolved for %d declared", len(r.Layers), r.NumLayers)
	}
	for _, l := range r.Layers {
		if l.Type != modelir.LayerTypeDense || l.SlidingWindow != 0 || l.NumExperts != 0 {
			return fmt.Errorf("layer %d is %s (window %d, %d experts), not dense", l.Index, l.Type, l.SlidingWindow, l.NumExperts)
		}
	}
	return nil
}

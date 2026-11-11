package resolvercorpus

import (
	"fmt"

	"github.com/tmc/modelir"
	"github.com/tmc/modelir/config"
)

// Modelir reads facts through modelir's config frontend and resolver.
// It returns only what the resolved view carries. modelir's Intermediate
// is read as the dense MLP width when no experts are resolved and as the
// expert width otherwise, as examples/internal/egraphfacts reads it. A
// shared-experts mode other than "none" is returned as its name, since
// the resolved view has no count.
func Modelir(data []byte) (map[string]any, error) {
	_, ms, err := config.Parse(data)
	if err != nil {
		return nil, fmt.Errorf("modelir: %w", err)
	}
	r, ds := modelir.Resolve(ms, modelir.ConfigSpec{})
	if len(ds) > 0 {
		return nil, fmt.Errorf("modelir: %w", ds)
	}
	sliding, moe := []int{}, []int{}
	for _, l := range r.Layers {
		if l.SlidingWindow > 0 {
			sliding = append(sliding, l.Index)
		}
		if l.Type == modelir.LayerTypeSparse {
			moe = append(moe, l.Index)
		}
	}
	out := map[string]any{
		"model_type":     r.Family,
		"hidden":         r.HiddenDim,
		"layers":         r.NumLayers,
		"heads":          r.NumHeads,
		"kv_heads":       r.NumKVHeads,
		"head_dim":       r.HeadDim,
		"vocab":          r.VocabSize,
		"norm_eps":       r.NormEps,
		"activation":     string(r.Activation),
		"rope_theta":     r.RoPE.Theta,
		"rope_scaling":   r.RoPE.ScalingType,
		"sliding_layers": sliding,
		"moe_layers":     moe,
	}
	if r.KVCache != nil {
		out["sliding_window"] = r.KVCache.WindowSize
	}
	if e := r.MoE; e != nil {
		out["experts"] = e.NumExperts
		out["top_k"] = e.TopK
		out["score"] = e.ScoreMode
		out["expert_intermediate"] = r.Intermediate
		out["shared_experts"] = e.SharedExperts
		if e.SharedExperts == "none" || e.SharedExperts == "" {
			out["shared_experts"] = 0
		}
	} else {
		out["intermediate"] = r.Intermediate
	}
	return out, nil
}

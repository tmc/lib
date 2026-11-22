// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

// A DNeoConfig is the part of a DNeo checkpoint's config.json a drafter
// needs.
type DNeoConfig struct {
	BlockSize       int     `json:"block_size"`
	MaskToken       int     `json:"mask_token_id"`
	TargetLayers    []int   `json:"target_layer_ids"`
	NumTargetLayers int     `json:"num_target_layers"`
	Hidden          int     `json:"hidden_size"`
	FFN             int     `json:"intermediate_size"`
	Layers          int     `json:"num_hidden_layers"`
	QueryHeads      int     `json:"num_attention_heads"`
	KVHeads         int     `json:"num_key_value_heads"`
	HeadDim         int     `json:"head_dim"`
	Group           int     `json:"conv_group_size"`
	Eps             float32 `json:"rms_norm_eps"`
	RopeTheta       float64 `json:"rope_theta"`
	RotaryDtype     string  `json:"rotary_frequency_dtype"`
	HeadRank        int     `json:"head_rank"`
	FoldedRank      int     `json:"folded_rank"`
	Vocab           int     `json:"vocab_size"`
	SharedLayerMoFA bool    `json:"shared_layer_mofa"`
	TargetModel     string  `json:"target_model_name_or_path"`
	TargetRevision  string  `json:"target_revision"`
}

// A DNeo is a DNeo drafter loaded on the host. Weights are the MoFA
// weights of Config.TargetLayers, in that order. The embedding and output
// head are the target's and are not part of it.
type DNeo struct {
	Config   DNeoConfig
	Weights  []float32
	Backbone *Backbone
	Head     *FoldedHead
}

// LoadDNeo reads a DNeo checkpoint (config.json and safetensors) from dir.
func LoadDNeo(dir string) (*DNeo, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("load dneo: %w", err)
	}
	var c DNeoConfig
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, fmt.Errorf("load dneo: config: %w", err)
	}
	if c.BlockSize < 2 || c.Layers < 1 || c.Hidden < 1 || c.QueryHeads < 1 || c.KVHeads < 1 || c.HeadDim < 1 ||
		len(c.TargetLayers) == 0 || !slices.IsSorted(c.TargetLayers) || c.TargetLayers[len(c.TargetLayers)-1] >= c.NumTargetLayers {
		return nil, fmt.Errorf("load dneo: unsupported config")
	}
	if !c.SharedLayerMoFA {
		return nil, fmt.Errorf("load dneo: per-layer MoFA routers are not supported")
	}
	st, err := safetensors.OpenSharded(dir)
	if err != nil {
		return nil, fmt.Errorf("load dneo: %w", err)
	}
	defer st.Close()
	var loadErr error
	get := func(name string, n int) []float32 {
		if loadErr != nil {
			return nil
		}
		t, err := st.Tensor(name)
		if err != nil {
			loadErr = err
			return nil
		}
		v, err := safetensors.DecodeFloat32(t.Dtype, t.Data)
		if err != nil {
			loadErr = fmt.Errorf("%s: %w", name, err)
			return nil
		}
		if len(v) != n {
			loadErr = fmt.Errorf("%s: %d values, want %d", name, len(v), n)
			return nil
		}
		return v
	}
	cand := make([]bool, c.NumTargetLayers)
	for _, l := range c.TargetLayers {
		cand[l] = true
	}
	d := &DNeo{Config: c}
	router := get("conditioner.router_logits", c.NumTargetLayers)
	if loadErr == nil {
		full, err := MoFAWeights(router, cand)
		if err != nil {
			return nil, fmt.Errorf("load dneo: %w", err)
		}
		d.Weights, _ = Compact(full, cand)
	}
	w, h := c.Hidden, Heads{Query: c.QueryHeads, KV: c.KVHeads, Dim: c.HeadDim}
	qw, kw, groups := h.Query*h.Dim, h.KV*h.Dim, 0
	if c.Group > 0 {
		groups = w / c.Group
	}
	d.Backbone = &Backbone{Eps: c.Eps, RoPE: RoPE{Theta: c.RopeTheta, BF16Frequencies: c.RotaryDtype == "bfloat16"}}
	for i := range c.Layers {
		p := func(s string, n int) []float32 { return get(fmt.Sprintf("draft.layers.%d.%s", i, s), n) }
		l := &Layer{
			Heads: h, Width: w, FFN: c.FFN, Eps: c.Eps, Mode: PrefixOnly,
			Q: p("q_proj.weight", qw*w), K: p("k_proj.weight", kw*w), V: p("v_proj.weight", kw*w), O: p("o_proj.weight", w*qw),
			QNorm: p("q_norm.weight", h.Dim), KNorm: p("k_norm.weight", h.Dim),
			InputNorm: p("input_layernorm.weight", w), MLPNorm: p("post_attention_layernorm.weight", w),
			Gate: p("mlp.gate_proj.weight", c.FFN*w), Up: p("mlp.up_proj.weight", c.FFN*w), Down: p("mlp.down_proj.weight", w*c.FFN),
			Group: c.Group,
		}
		if c.Group > 0 {
			l.AttnConvBase, l.AttnConvProjection = p("attention_conv.base_kernel", 4*w), p("attention_conv.kernel_projection.weight", 4*groups*w)
			l.MLPConvBase, l.MLPConvProjection = p("mlp_conv.base_kernel", 4*w), p("mlp_conv.kernel_projection.weight", 4*groups*w)
		}
		d.Backbone.Layers = append(d.Backbone.Layers, l)
	}
	d.Backbone.Norm = get("draft.norm.weight", w)
	v, r, f, n := c.Vocab, c.HeadRank, c.FoldedRank, c.BlockSize-1
	d.Head = &FoldedHead{
		Vocab: v, Width: w, Rank: r, Folded: f,
		HiddenProjection: get("ar_head.hidden_projection.weight", r*w),
		Codebook:         get("ar_head.predecessor_codebook.weight", v*r),
		FoldedEmbed:      get("ar_head.folded_token_embed.weight", v*f),
		LatentProjection: get("ar_head.df2_latent_projection.weight", f*r),
		OutProjection:    get("ar_head.folded_out_proj.weight", v*f),
		DSparkScale:      get("ar_head.dspark_logit_scale", n),
		DF2Scale:         get("ar_head.df2_logit_scale", n),
	}
	if loadErr != nil {
		return nil, fmt.Errorf("load dneo: %w", loadErr)
	}
	return d, nil
}

package egraphfacts

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
)

const (
	qwen35Repository = "nvidia/Qwen3.5-122B-A10B-NVFP4"
	qwen35Revision   = "98915d837c4e7c87ac8296d02e89de19b3207e6d"
	qwen35ConfigSHA  = "4bbd5a6e8662d412cb6e57efeee5dfd4f8e13dc07e2b43398994f85a58f9993d"
)

// Qwen35Inventory describes the text layer sequence of the pinned NVIDIA
// Qwen3.5 checkpoint. AttentionKinds is indexed by checkpoint layer number.
// The inventory describes source metadata for the text graph.
type Qwen35Inventory struct {
	Repository     string
	Revision       string
	ConfigSHA256   string
	HiddenSize     int
	AttentionKinds []Qwen35AttentionKind
}

// Qwen35AttentionKind identifies a Qwen3.5 text layer's attention operation.
type Qwen35AttentionKind string

const (
	// Qwen35GDN is a gated delta network with convolution and recurrent state.
	Qwen35GDN Qwen35AttentionKind = "linear_attention"
	// Qwen35FullAttention is full attention with a learned output gate.
	Qwen35FullAttention Qwen35AttentionKind = "full_attention"
)

type qwen35TextConfig struct {
	ModelType           string                `json:"model_type"`
	HiddenSize          int                   `json:"hidden_size"`
	VocabSize           int                   `json:"vocab_size"`
	NumLayers           int                   `json:"num_hidden_layers"`
	AttentionKinds      []Qwen35AttentionKind `json:"layer_types"`
	NormEps             float64               `json:"rms_norm_eps"`
	Heads               int                   `json:"num_attention_heads"`
	KVHeads             int                   `json:"num_key_value_heads"`
	HeadDim             int                   `json:"head_dim"`
	PartialRotaryFactor float64               `json:"partial_rotary_factor"`
	RoPE                struct {
		Theta float64 `json:"rope_theta"`
	} `json:"rope_parameters"`
	KeyHeads           int `json:"linear_num_key_heads"`
	ValueHeads         int `json:"linear_num_value_heads"`
	KeyHeadDim         int `json:"linear_key_head_dim"`
	ValueHeadDim       int `json:"linear_value_head_dim"`
	ConvKernel         int `json:"linear_conv_kernel_dim"`
	Experts            int `json:"num_experts"`
	TopK               int `json:"num_experts_per_tok"`
	ExpertIntermediate int `json:"moe_intermediate_size"`
	SharedIntermediate int `json:"shared_expert_intermediate_size"`
}

func readQwen35TextConfig(data []byte) (*qwen35TextConfig, error) {
	if digest := fmt.Sprintf("%x", sha256.Sum256(data)); digest != qwen35ConfigSHA {
		return nil, fmt.Errorf("egraphfacts: %s@%s config sha256 %s, want %s", qwen35Repository, qwen35Revision, digest, qwen35ConfigSHA)
	}
	var config struct {
		Text qwen35TextConfig `json:"text_config"`
	}
	if err := json.Unmarshal(data, &config); err != nil {
		return nil, fmt.Errorf("egraphfacts: read Qwen3.5 config: %w", err)
	}
	text := &config.Text
	if text.ModelType != "qwen3_5_moe_text" || text.HiddenSize <= 0 || text.NumLayers <= 0 || len(text.AttentionKinds) != text.NumLayers {
		return nil, fmt.Errorf("egraphfacts: invalid Qwen3.5 text layer inventory")
	}
	for i, kind := range text.AttentionKinds {
		switch kind {
		case Qwen35GDN, Qwen35FullAttention:
		default:
			return nil, fmt.Errorf("egraphfacts: Qwen3.5 text layer %d has unsupported attention kind %q", i, kind)
		}
	}
	return text, nil
}

// Qwen35InventoryFromConfig reads the text layer sequence from the config
// for NVIDIA's Qwen3.5-122B-A10B-NVFP4 checkpoint. It verifies the SHA256
// before interpreting the config and requires the explicit layer list.
// The pin matches examples/nvidia/llama-infer/testdata/qwen35/config.json.
func Qwen35InventoryFromConfig(data []byte) (*Qwen35Inventory, error) {
	text, err := readQwen35TextConfig(data)
	if err != nil {
		return nil, err
	}
	return &Qwen35Inventory{
		Repository:     qwen35Repository,
		Revision:       qwen35Revision,
		ConfigSHA256:   qwen35ConfigSHA,
		HiddenSize:     text.HiddenSize,
		AttentionKinds: text.AttentionKinds,
	}, nil
}

// qwen35FromConfig maps the checkpoint's text decoder layers. Its tensor names
// follow qwen35_inventory.go in examples/nvidia/llama-infer.
func qwen35FromConfig(data []byte) (*modelfacts.Model, error) {
	c, err := readQwen35TextConfig(data)
	if err != nil {
		return nil, err
	}
	m := &modelfacts.Model{
		Hidden:  c.HiddenSize,
		Vocab:   c.VocabSize,
		Weights: "bf16",
		KVCache: "e4m3", // modelopt FP8 cache scheme in the pinned config
		Layers:  make([]modelfacts.Layer, len(c.AttentionKinds)),
	}
	for i, kind := range c.AttentionKinds {
		p := fmt.Sprintf("model.language_model.layers.%d.", i)
		proj := func(name string) modelfacts.Projection {
			return modelfacts.Projection{Weight: p + name + ".weight"}
		}
		norm := func(name string, offset float64) modelfacts.Norm {
			return modelfacts.Norm{Weight: p + name + ".weight", Eps: c.NormEps, Offset: offset}
		}
		sharedGate := proj("mlp.shared_expert_gate")
		l := modelfacts.Layer{
			AttnNorm: norm("input_layernorm", 1),
			MLPNorm:  norm("post_attention_layernorm", 1),
			Residual: 1,
			MLP: modelfacts.MLP{
				Activation:       modelfacts.ActivationSiLU,
				Intermediate:     c.SharedIntermediate,
				Gate:             proj("mlp.shared_expert.gate_proj"),
				Up:               proj("mlp.shared_expert.up_proj"),
				Down:             proj("mlp.shared_expert.down_proj"),
				SharedExpertGate: &sharedGate,
				Experts: &modelfacts.Experts{
					Count:        c.Experts,
					TopK:         c.TopK,
					Intermediate: c.ExpertIntermediate,
					Router:       p + "mlp.gate.weight",
					Score:        modelfacts.ScoreSoftmax,
					Normalize:    true,
					Scale:        1,
					WeightFormat: "nvfp4",
					TensorPrefix: p + "mlp.experts.",
				},
			},
		}
		switch kind {
		case Qwen35GDN:
			// Retain the original zero RoPE record in pinned facts.
			l.RoPE = &modelfacts.RoPE{}
			l.Kind = modelfacts.LayerGatedDeltaNet
			l.GatedDeltaNet = &modelfacts.GatedDeltaNet{
				KeyHeads:         c.KeyHeads,
				ValueHeads:       c.ValueHeads,
				KeyHeadDim:       c.KeyHeadDim,
				ValueHeadDim:     c.ValueHeadDim,
				ConvKernel:       c.ConvKernel,
				QKV:              proj("linear_attn.in_proj_qkv"),
				Z:                proj("linear_attn.in_proj_z"),
				A:                proj("linear_attn.in_proj_a"),
				B:                proj("linear_attn.in_proj_b"),
				Output:           proj("linear_attn.out_proj"),
				ConvWeight:       p + "linear_attn.conv1d.weight",
				ALog:             p + "linear_attn.A_log",
				DTBias:           p + "linear_attn.dt_bias",
				OutputNorm:       norm("linear_attn.norm", 0),
				ConvHistoryDType: "f32",
				StateDType:       "f32",
			}
		case Qwen35FullAttention:
			l.Kind = modelfacts.LayerAttention
			l.Heads, l.KVHeads, l.HeadDim = c.Heads, c.KVHeads, c.HeadDim
			l.Q = proj("self_attn.q_proj")
			l.K = proj("self_attn.k_proj")
			l.V = proj("self_attn.v_proj")
			l.O = proj("self_attn.o_proj")
			l.QKNorm = &modelfacts.QKNorm{
				Q: norm("self_attn.q_norm", 1),
				K: norm("self_attn.k_norm", 1),
			}
			l.RoPE = &modelfacts.RoPE{
				Theta:     c.RoPE.Theta,
				RotaryDim: int(float64(c.HeadDim) * c.PartialRotaryFactor),
			}
			l.Attention = modelfacts.Attention{
				Scale:       1 / math.Sqrt(float64(c.HeadDim)),
				OutputGate:  true,
				PackedQGate: true,
			}
		}
		m.Layers[i] = l
	}
	if err := m.Validate(); err != nil {
		return nil, fmt.Errorf("egraphfacts: %w", err)
	}
	return m, nil
}

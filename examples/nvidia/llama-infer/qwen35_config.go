package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"slices"
)

// The pinned checkpoint: nvidia/Qwen3.5-122B-A10B-NVFP4 at this Hugging Face
// revision, identified by the sha256 of its metadata files. Shard hashes are
// in testdata/qwen35/shards.sha256.
const (
	qwen35Repo              = "nvidia/Qwen3.5-122B-A10B-NVFP4"
	qwen35Revision          = "98915d837c4e7c87ac8296d02e89de19b3207e6d"
	qwen35ConfigSHA256      = "4bbd5a6e8662d412cb6e57efeee5dfd4f8e13dc07e2b43398994f85a58f9993d"
	qwen35QuantConfigSHA256 = "0ee08c97b6123d808734e28951385ce0722c61737ac8c14a9f9a9e3889646c83"
	qwen35IndexSHA256       = "b0f1f40086d4c60f765c4c0f19a05bed95b39e072be8f18a68c55dd69dccadb7"
)

// qwen35RopeParameters is text_config.rope_parameters.
type qwen35RopeParameters struct {
	MropeInterleaved    bool    `json:"mrope_interleaved"`
	MropeSection        []int   `json:"mrope_section"`
	PartialRotaryFactor float64 `json:"partial_rotary_factor"`
	RopeTheta           float64 `json:"rope_theta"`
	RopeType            string  `json:"rope_type"`
}

// qwen35TextConfig is config.json's text_config: the language model. Every
// key the pinned file has is declared, so an unknown key is a decode error.
type qwen35TextConfig struct {
	AttentionBias              bool                 `json:"attention_bias"`
	AttentionDropout           float64              `json:"attention_dropout"`
	AttnOutputGate             bool                 `json:"attn_output_gate"`
	BOSTokenID                 *int                 `json:"bos_token_id"`
	DType                      string               `json:"dtype"`
	EOSTokenID                 int                  `json:"eos_token_id"`
	FullAttentionInterval      int                  `json:"full_attention_interval"`
	HeadDim                    int                  `json:"head_dim"`
	HiddenAct                  string               `json:"hidden_act"`
	HiddenSize                 int                  `json:"hidden_size"`
	InitializerRange           float64              `json:"initializer_range"`
	LayerTypes                 []string             `json:"layer_types"`
	LinearConvKernelDim        int                  `json:"linear_conv_kernel_dim"`
	LinearKeyHeadDim           int                  `json:"linear_key_head_dim"`
	LinearNumKeyHeads          int                  `json:"linear_num_key_heads"`
	LinearNumValueHeads        int                  `json:"linear_num_value_heads"`
	LinearValueHeadDim         int                  `json:"linear_value_head_dim"`
	MambaSSMDType              string               `json:"mamba_ssm_dtype"`
	MaxPositionEmbeddings      int                  `json:"max_position_embeddings"`
	MLPOnlyLayers              []int                `json:"mlp_only_layers"`
	ModelType                  string               `json:"model_type"`
	MoEIntermediateSize        int                  `json:"moe_intermediate_size"`
	MTPNumHiddenLayers         int                  `json:"mtp_num_hidden_layers"`
	MTPUseDedicatedEmbeddings  bool                 `json:"mtp_use_dedicated_embeddings"`
	NumAttentionHeads          int                  `json:"num_attention_heads"`
	NumExperts                 int                  `json:"num_experts"`
	NumExpertsPerTok           int                  `json:"num_experts_per_tok"`
	NumHiddenLayers            int                  `json:"num_hidden_layers"`
	NumKeyValueHeads           int                  `json:"num_key_value_heads"`
	OutputRouterLogits         bool                 `json:"output_router_logits"`
	PadTokenID                 *int                 `json:"pad_token_id"`
	PartialRotaryFactor        float64              `json:"partial_rotary_factor"`
	RMSNormEps                 float64              `json:"rms_norm_eps"`
	RopeParameters             qwen35RopeParameters `json:"rope_parameters"`
	RouterAuxLossCoef          float64              `json:"router_aux_loss_coef"`
	SharedExpertIntermediateSz int                  `json:"shared_expert_intermediate_size"`
	TieWordEmbeddings          bool                 `json:"tie_word_embeddings"`
	UseCache                   bool                 `json:"use_cache"`
	VocabSize                  int                  `json:"vocab_size"`
}

// qwen35QuantizationConfig is config.json's quantization_config, the
// compressed-tensors view of hf_quant_config.json.
type qwen35QuantizationConfig struct {
	ConfigGroups map[string]struct {
		InputActivations qwen35QuantArgs `json:"input_activations"`
		Weights          qwen35QuantArgs `json:"weights"`
		Targets          []string        `json:"targets"`
	} `json:"config_groups"`
	Ignore        []string        `json:"ignore"`
	QuantAlgo     string          `json:"quant_algo"`
	KVCacheScheme qwen35QuantArgs `json:"kv_cache_scheme"`
	Producer      struct {
		Name    string `json:"name"`
		Version string `json:"version"`
	} `json:"producer"`
	QuantMethod string `json:"quant_method"`
}

type qwen35QuantArgs struct {
	Dynamic   bool   `json:"dynamic"`
	NumBits   int    `json:"num_bits"`
	Type      string `json:"type"`
	GroupSize int    `json:"group_size,omitempty"`
}

// qwen35File is config.json. The vision tower and the MTP head are not
// supported: vision_config is kept undecoded and ignored, and the text
// config's mtp_* keys are checked for their pinned values but nothing reads
// them.
type qwen35File struct {
	Architectures       []string                 `json:"architectures"`
	DType               string                   `json:"dtype"`
	ImageTokenID        int                      `json:"image_token_id"`
	ModelType           string                   `json:"model_type"`
	TextConfig          qwen35TextConfig         `json:"text_config"`
	TieWordEmbeddings   bool                     `json:"tie_word_embeddings"`
	TransformersVersion string                   `json:"transformers_version"`
	VideoTokenID        int                      `json:"video_token_id"`
	VisionConfig        json.RawMessage          `json:"vision_config"`
	VisionEndTokenID    int                      `json:"vision_end_token_id"`
	VisionStartTokenID  int                      `json:"vision_start_token_id"`
	QuantizationConfig  qwen35QuantizationConfig `json:"quantization_config"`
}

// qwen35Config is the text model of the pinned checkpoint.
type qwen35Config struct {
	qwen35TextConfig
	Ignore []string // quantization_config.ignore
}

// parseQwen35Config decodes config.json. It rejects a file whose sha256 is
// not the pinned one, any key it does not declare, and any value the host
// reference does not implement.
func parseQwen35Config(data []byte) (*qwen35Config, error) {
	if sum := sha256.Sum256(data); hex.EncodeToString(sum[:]) != qwen35ConfigSHA256 {
		return nil, fmt.Errorf("qwen35 config: sha256 %x, want %s (%s@%s)", sum, qwen35ConfigSHA256, qwen35Repo, qwen35Revision)
	}
	return decodeQwen35Config(data)
}

// decodeQwen35Config is parseQwen35Config without the hash pin, so tests
// can feed it edited files.
func decodeQwen35Config(data []byte) (*qwen35Config, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var f qwen35File
	if err := dec.Decode(&f); err != nil {
		return nil, fmt.Errorf("qwen35 config: %w", err)
	}
	if dec.More() {
		return nil, fmt.Errorf("qwen35 config: trailing data")
	}
	if !slices.Equal(f.Architectures, []string{"Qwen3_5MoeForConditionalGeneration"}) || f.ModelType != "qwen3_5_moe" || f.DType != "bfloat16" || f.TieWordEmbeddings {
		return nil, fmt.Errorf("qwen35 config: architectures %v model_type %q dtype %q tied %v: want untied bfloat16 qwen3_5_moe", f.Architectures, f.ModelType, f.DType, f.TieWordEmbeddings)
	}
	if len(f.VisionConfig) == 0 {
		return nil, fmt.Errorf("qwen35 config: no vision_config; this is not the pinned multimodal checkpoint")
	}
	c := &f.TextConfig
	if err := c.check(); err != nil {
		return nil, fmt.Errorf("qwen35 config: text_config: %w", err)
	}
	if err := f.QuantizationConfig.check(); err != nil {
		return nil, fmt.Errorf("qwen35 config: quantization_config: %w", err)
	}
	return &qwen35Config{qwen35TextConfig: *c, Ignore: f.QuantizationConfig.Ignore}, nil
}

// check rejects every value the host reference does not implement. Keys
// that only matter for training (initializer_range, router_aux_loss_coef)
// or for the unsupported MTP head are pinned too, so a different
// checkpoint cannot pass silently.
func (c *qwen35TextConfig) check() error {
	type want struct {
		key      string
		got, val any
	}
	pins := []want{
		{"model_type", c.ModelType, "qwen3_5_moe_text"},
		{"dtype", c.DType, "bfloat16"},
		{"hidden_act", c.HiddenAct, "silu"},
		{"hidden_size", c.HiddenSize, 3072},
		{"vocab_size", c.VocabSize, 248320},
		{"num_hidden_layers", c.NumHiddenLayers, 48},
		{"full_attention_interval", c.FullAttentionInterval, 4},
		{"num_attention_heads", c.NumAttentionHeads, 32},
		{"num_key_value_heads", c.NumKeyValueHeads, 2},
		{"head_dim", c.HeadDim, 256},
		{"attn_output_gate", c.AttnOutputGate, true},
		{"attention_bias", c.AttentionBias, false},
		{"attention_dropout", c.AttentionDropout, 0.0},
		{"partial_rotary_factor", c.PartialRotaryFactor, 0.25},
		{"rope_parameters.partial_rotary_factor", c.RopeParameters.PartialRotaryFactor, 0.25},
		{"rope_parameters.rope_type", c.RopeParameters.RopeType, "default"},
		{"rope_parameters.rope_theta", c.RopeParameters.RopeTheta, 1e7},
		{"rope_parameters.mrope_interleaved", c.RopeParameters.MropeInterleaved, true},
		{"rms_norm_eps", c.RMSNormEps, 1e-6},
		{"linear_conv_kernel_dim", c.LinearConvKernelDim, 4},
		{"linear_num_key_heads", c.LinearNumKeyHeads, 16},
		{"linear_key_head_dim", c.LinearKeyHeadDim, 128},
		{"linear_num_value_heads", c.LinearNumValueHeads, 64},
		{"linear_value_head_dim", c.LinearValueHeadDim, 128},
		{"mamba_ssm_dtype", c.MambaSSMDType, "float32"},
		{"num_experts", c.NumExperts, 256},
		{"num_experts_per_tok", c.NumExpertsPerTok, 8},
		{"moe_intermediate_size", c.MoEIntermediateSize, 1024},
		{"shared_expert_intermediate_size", c.SharedExpertIntermediateSz, 1024},
		{"tie_word_embeddings", c.TieWordEmbeddings, false},
		{"output_router_logits", c.OutputRouterLogits, false},
		{"max_position_embeddings", c.MaxPositionEmbeddings, 262144},
		{"eos_token_id", c.EOSTokenID, 248044},
		{"mtp_num_hidden_layers", c.MTPNumHiddenLayers, 1},
		{"mtp_use_dedicated_embeddings", c.MTPUseDedicatedEmbeddings, false},
		{"router_aux_loss_coef", c.RouterAuxLossCoef, 0.001},
		{"initializer_range", c.InitializerRange, 0.02},
		{"use_cache", c.UseCache, true},
	}
	for _, p := range pins {
		if p.got != p.val {
			return fmt.Errorf("%s = %v, want %v", p.key, p.got, p.val)
		}
	}
	if c.BOSTokenID != nil || c.PadTokenID != nil {
		return fmt.Errorf("bos_token_id and pad_token_id must be null")
	}
	if len(c.MLPOnlyLayers) != 0 {
		return fmt.Errorf("mlp_only_layers = %v, want none (every layer is MoE)", c.MLPOnlyLayers)
	}
	// Interleaved mRoPE takes T, H and W frequencies from three position
	// streams. Text-only input has the same position in all three, so it
	// is 1-D RoPE over the rotary dims, provided the sections cover
	// exactly rotaryDim/2 frequencies.
	var sections int
	for _, s := range c.RopeParameters.MropeSection {
		sections += s
	}
	if !slices.Equal(c.RopeParameters.MropeSection, []int{11, 11, 10}) || sections != c.rotaryDim()/2 {
		return fmt.Errorf("rope_parameters.mrope_section = %v, want [11 11 10] covering %d frequencies", c.RopeParameters.MropeSection, c.rotaryDim()/2)
	}
	if len(c.LayerTypes) != c.NumHiddenLayers {
		return fmt.Errorf("layer_types has %d entries, want %d", len(c.LayerTypes), c.NumHiddenLayers)
	}
	for i, kind := range c.LayerTypes {
		want := "linear_attention"
		if (i+1)%c.FullAttentionInterval == 0 {
			want = "full_attention"
		}
		if kind != want {
			return fmt.Errorf("layer_types[%d] = %q, want %q", i, kind, want)
		}
	}
	return nil
}

// rotaryDim is the number of leading head dims RoPE rotates.
func (c *qwen35TextConfig) rotaryDim() int {
	return int(float64(c.HeadDim) * c.PartialRotaryFactor)
}

func (q *qwen35QuantizationConfig) check() error {
	if q.QuantMethod != "modelopt" || q.QuantAlgo != "NVFP4" || q.Producer.Name != "modelopt" {
		return fmt.Errorf("quant_method %q quant_algo %q producer %q, want modelopt NVFP4", q.QuantMethod, q.QuantAlgo, q.Producer.Name)
	}
	g, ok := q.ConfigGroups["group_0"]
	if len(q.ConfigGroups) != 1 || !ok {
		return fmt.Errorf("config_groups has %d groups, want only group_0", len(q.ConfigGroups))
	}
	fp4 := qwen35QuantArgs{Dynamic: false, NumBits: 4, Type: "float", GroupSize: 16}
	if g.Weights != fp4 || g.InputActivations != fp4 || !slices.Equal(g.Targets, []string{"Linear"}) {
		return fmt.Errorf("group_0 = %+v, want static FP4 group-16 weights and activations on Linear", g)
	}
	if (q.KVCacheScheme != qwen35QuantArgs{Dynamic: false, NumBits: 8, Type: "float"}) {
		return fmt.Errorf("kv_cache_scheme = %+v, want static 8-bit float", q.KVCacheScheme)
	}
	return nil
}

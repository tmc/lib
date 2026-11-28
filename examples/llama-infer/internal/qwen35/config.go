package qwen35

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

// Config holds the parsed text-model architecture and quantization metadata
// from a HuggingFace Qwen3.5 / Qwen3.8 config.json.
type Config struct {
	ModelType              string
	HiddenSize             int
	IntermediateSize       int
	NumExperts             int
	ExpertsPerToken        int
	ExpertIntermediateSize int
	NumHiddenLayers        int
	MTPNumHiddenLayers     int
	NumAttentionHeads      int
	NumKeyValueHeads       int
	HeadDim                int
	VocabSize              int
	RMSNormEps             float32
	MaxPositionEmbeddings  int
	BOSTokenID             int32
	EOSTokenID             int32
	TieWordEmbeddings      bool

	// Hybrid layer schedule: each entry is "linear_attention" or "full_attention".
	LayerTypes            []string
	FullAttentionInterval int

	// Full attention parameters.
	AttnOutputGate      bool
	OutputGateType      string
	PartialRotaryFactor float64
	RopeTheta           float64
	MRopeSection        []int

	// Gated DeltaNet (linear_attention) parameters.
	LinearConvKernelDim int
	LinearKeyHeadDim    int
	LinearNumKeyHeads   int
	LinearValueHeadDim  int
	LinearNumValueHeads int

	// Quantization metadata.
	Quant QuantConfig
}

// QuantConfig describes checkpoint-level quantization settings.
type QuantConfig struct {
	Method          string // "fp8", "modelopt", or ""
	Algo            string // e.g. "MIXED_PRECISION"
	Format          string // e.g. "e4m3"
	WeightBlockSize [2]int // e.g. [128, 128] for block-FP8
}

type rawConfigJSON struct {
	ModelType          string          `json:"model_type"`
	TieWordEmbeddings  *bool           `json:"tie_word_embeddings"`
	TextConfig         *rawTextConfig  `json:"text_config"`
	QuantizationConfig *rawQuantConfig `json:"quantization_config"`
	// Fallback fields if config.json is text-only (no text_config wrapper).
	rawTextConfig
}

type rawTextConfig struct {
	ModelType              string   `json:"model_type"`
	HiddenSize             int      `json:"hidden_size"`
	IntermediateSize       int      `json:"intermediate_size"`
	NumExperts             int      `json:"num_experts"`
	NormTopKProb           bool     `json:"norm_topk_prob"`
	DecoderSparseStep      int      `json:"decoder_sparse_step"`
	MLPOnlyLayers          []int    `json:"mlp_only_layers"`
	ExpertsPerToken        int      `json:"num_experts_per_tok"`
	ExpertIntermediateSize int      `json:"moe_intermediate_size"`
	SharedIntermediateSize int      `json:"shared_expert_intermediate_size"`
	NumHiddenLayers        int      `json:"num_hidden_layers"`
	MTPNumHiddenLayers     int      `json:"mtp_num_hidden_layers"`
	NumAttentionHeads      int      `json:"num_attention_heads"`
	NumKeyValueHeads       int      `json:"num_key_value_heads"`
	HeadDim                int      `json:"head_dim"`
	VocabSize              int      `json:"vocab_size"`
	RMSNormEps             float64  `json:"rms_norm_eps"`
	MaxPositionEmbeddings  int      `json:"max_position_embeddings"`
	BOSTokenID             int32    `json:"bos_token_id"`
	EOSTokenID             int32    `json:"eos_token_id"`
	TieWordEmbeddings      *bool    `json:"tie_word_embeddings"`
	LayerTypes             []string `json:"layer_types"`
	FullAttentionInterval  int      `json:"full_attention_interval"`
	AttnOutputGate         *bool    `json:"attn_output_gate"`
	OutputGateType         string   `json:"output_gate_type"`
	PartialRotaryFactor    float64  `json:"partial_rotary_factor"`
	RopeTheta              float64  `json:"rope_theta"`
	RopeParameters         *struct {
		PartialRotaryFactor float64 `json:"partial_rotary_factor"`
		RopeTheta           float64 `json:"rope_theta"`
		MRopeSection        []int   `json:"mrope_section"`
		MRopeInterleaved    bool    `json:"mrope_interleaved"`
	} `json:"rope_parameters"`
	LinearConvKernelDim int `json:"linear_conv_kernel_dim"`
	LinearKeyHeadDim    int `json:"linear_key_head_dim"`
	LinearNumKeyHeads   int `json:"linear_num_key_heads"`
	LinearValueHeadDim  int `json:"linear_value_head_dim"`
	LinearNumValueHeads int `json:"linear_num_value_heads"`
}

type rawQuantConfig struct {
	QuantMethod     string `json:"quant_method"`
	QuantAlgo       string `json:"quant_algo"`
	Fmt             string `json:"fmt"`
	WeightBlockSize []int  `json:"weight_block_size"`
}

// LoadConfig reads and validates config.json from modelDir.
func LoadConfig(modelDir string) (*Config, error) {
	data, err := os.ReadFile(filepath.Join(modelDir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("qwen35: read config.json: %w", err)
	}
	return ParseConfig(data)
}

// ParseConfig parses raw config.json bytes into a Config.
func ParseConfig(data []byte) (*Config, error) {
	var raw rawConfigJSON
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("qwen35: parse config.json: %w", err)
	}
	tc := raw.TextConfig
	if tc == nil {
		tc = &raw.rawTextConfig
	}

	cfg := &Config{
		ModelType:              tc.ModelType,
		HiddenSize:             tc.HiddenSize,
		IntermediateSize:       tc.IntermediateSize,
		NumExperts:             tc.NumExperts,
		ExpertsPerToken:        tc.ExpertsPerToken,
		ExpertIntermediateSize: tc.ExpertIntermediateSize,
		NumHiddenLayers:        tc.NumHiddenLayers,
		MTPNumHiddenLayers:     tc.MTPNumHiddenLayers,
		NumAttentionHeads:      tc.NumAttentionHeads,
		NumKeyValueHeads:       tc.NumKeyValueHeads,
		HeadDim:                tc.HeadDim,
		VocabSize:              tc.VocabSize,
		RMSNormEps:             float32(tc.RMSNormEps),
		MaxPositionEmbeddings:  tc.MaxPositionEmbeddings,
		BOSTokenID:             tc.BOSTokenID,
		EOSTokenID:             tc.EOSTokenID,
		LayerTypes:             append([]string(nil), tc.LayerTypes...),
		FullAttentionInterval:  tc.FullAttentionInterval,
		AttnOutputGate:         true,
		OutputGateType:         tc.OutputGateType,
		PartialRotaryFactor:    tc.PartialRotaryFactor,
		RopeTheta:              tc.RopeTheta,
		LinearConvKernelDim:    tc.LinearConvKernelDim,
		LinearKeyHeadDim:       tc.LinearKeyHeadDim,
		LinearNumKeyHeads:      tc.LinearNumKeyHeads,
		LinearValueHeadDim:     tc.LinearValueHeadDim,
		LinearNumValueHeads:    tc.LinearNumValueHeads,
	}
	if cfg.ModelType == "" {
		cfg.ModelType = raw.ModelType
	}
	if cfg.IsMoE() {
		cfg.IntermediateSize = tc.SharedIntermediateSize
	}
	if tc.TieWordEmbeddings != nil {
		cfg.TieWordEmbeddings = *tc.TieWordEmbeddings
	} else if raw.TieWordEmbeddings != nil {
		cfg.TieWordEmbeddings = *raw.TieWordEmbeddings
	}
	if tc.AttnOutputGate != nil {
		cfg.AttnOutputGate = *tc.AttnOutputGate
	}
	if tc.RopeParameters != nil {
		if tc.RopeParameters.PartialRotaryFactor > 0 {
			cfg.PartialRotaryFactor = tc.RopeParameters.PartialRotaryFactor
		}
		if tc.RopeParameters.RopeTheta > 0 {
			cfg.RopeTheta = tc.RopeParameters.RopeTheta
		}
		if len(tc.RopeParameters.MRopeSection) > 0 {
			cfg.MRopeSection = append([]int(nil), tc.RopeParameters.MRopeSection...)
		}
	}

	// Defaults matching HuggingFace Qwen3_5TextConfig.
	if cfg.RMSNormEps == 0 {
		cfg.RMSNormEps = 1e-6
	}
	if cfg.HeadDim == 0 && cfg.NumAttentionHeads > 0 {
		cfg.HeadDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}
	if cfg.PartialRotaryFactor == 0 {
		cfg.PartialRotaryFactor = 0.25
	}
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000000
	}
	if cfg.FullAttentionInterval == 0 {
		cfg.FullAttentionInterval = 4
	}
	if cfg.LinearConvKernelDim == 0 {
		cfg.LinearConvKernelDim = 4
	}
	if len(cfg.LayerTypes) == 0 && cfg.NumHiddenLayers > 0 {
		cfg.LayerTypes = make([]string, cfg.NumHiddenLayers)
		for i := range cfg.LayerTypes {
			if (i+1)%cfg.FullAttentionInterval == 0 {
				cfg.LayerTypes[i] = "full_attention"
			} else {
				cfg.LayerTypes[i] = "linear_attention"
			}
		}
	}

	if raw.QuantizationConfig != nil {
		cfg.Quant.Method = raw.QuantizationConfig.QuantMethod
		cfg.Quant.Algo = raw.QuantizationConfig.QuantAlgo
		cfg.Quant.Format = raw.QuantizationConfig.Fmt
		if len(raw.QuantizationConfig.WeightBlockSize) == 2 {
			cfg.Quant.WeightBlockSize = [2]int{
				raw.QuantizationConfig.WeightBlockSize[0],
				raw.QuantizationConfig.WeightBlockSize[1],
			}
		}
	}

	if cfg.isQwen3Next() && (!tc.NormTopKProb || tc.DecoderSparseStep != 1 || len(tc.MLPOnlyLayers) != 0) {
		return nil, fmt.Errorf("qwen35: unsupported qwen3_next router configuration")
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return cfg, nil
}

// IsMoE reports whether the model uses routed and shared experts.
func (c *Config) IsMoE() bool {
	return c.ModelType == "qwen3_5_moe" || c.ModelType == "qwen3_5_moe_text" || c.isQwen3Next()
}

func (c *Config) isQwen3Next() bool { return c.ModelType == "qwen3_next" }

// Validate checks that required architecture dimensions are consistent.
func (c *Config) Validate() error {
	if c.HiddenSize <= 0 || c.NumHiddenLayers <= 0 || c.VocabSize <= 0 {
		return fmt.Errorf("qwen35: invalid dimensions hidden=%d layers=%d vocab=%d",
			c.HiddenSize, c.NumHiddenLayers, c.VocabSize)
	}
	if c.IsMoE() {
		maxExperts, maxTop := 256, 8
		if c.isQwen3Next() {
			if c.Quant.Method != "fp8" || c.Quant.WeightBlockSize != [2]int{128, 128} ||
				c.HiddenSize%128 != 0 || c.ExpertIntermediateSize%128 != 0 {
				return fmt.Errorf("qwen35: qwen3_next needs aligned block-FP8 weights")
			}
			maxExperts, maxTop = 512, 16
		} else if c.Quant.Method != "modelopt" || c.Quant.Algo != "NVFP4" {
			return fmt.Errorf("qwen35: MoE needs a ModelOpt NVFP4 checkpoint")
		}
		if c.HeadDim != 256 || c.LinearKeyHeadDim != 128 || c.LinearValueHeadDim != 128 ||
			c.LinearConvKernelDim != 4 || !c.AttnOutputGate {
			return fmt.Errorf("qwen35: unsupported MoE attention dimensions")
		}
		if c.NumExperts < 1 || c.NumExperts > maxExperts || c.ExpertsPerToken < 1 ||
			c.ExpertsPerToken > maxTop || c.ExpertsPerToken > c.NumExperts ||
			c.ExpertIntermediateSize <= 0 || c.ExpertIntermediateSize%32 != 0 ||
			c.HiddenSize%32 != 0 || c.IntermediateSize <= 0 {
			return fmt.Errorf("qwen35: unsupported MoE dimensions: experts=%d per token=%d hidden=%d expert=%d shared=%d",
				c.NumExperts, c.ExpertsPerToken, c.HiddenSize, c.ExpertIntermediateSize, c.IntermediateSize)
		}
	}
	if len(c.LayerTypes) != c.NumHiddenLayers {
		return fmt.Errorf("qwen35: layer_types len %d != num_hidden_layers %d",
			len(c.LayerTypes), c.NumHiddenLayers)
	}
	for i, lt := range c.LayerTypes {
		if lt != "linear_attention" && lt != "full_attention" {
			return fmt.Errorf("qwen35: layer %d unsupported layer_type %q", i, lt)
		}
	}
	if c.NumKeyValueHeads <= 0 || c.NumAttentionHeads%c.NumKeyValueHeads != 0 {
		return fmt.Errorf("qwen35: invalid GQA heads q=%d kv=%d", c.NumAttentionHeads, c.NumKeyValueHeads)
	}
	if c.NumLinearAttnLayers() > 0 {
		if c.LinearNumKeyHeads <= 0 || c.LinearNumValueHeads <= 0 || c.LinearNumValueHeads%c.LinearNumKeyHeads != 0 {
			return fmt.Errorf("qwen35: invalid linear heads k=%d v=%d",
				c.LinearNumKeyHeads, c.LinearNumValueHeads)
		}
	}
	return nil
}

// IsLinearLayer reports whether layer i uses Gated DeltaNet linear attention.
func (c *Config) IsLinearLayer(i int) bool { return c.LayerTypes[i] == "linear_attention" }

// RotaryDim returns the number of head dimensions rotated by partial RoPE.
func (c *Config) RotaryDim() int { return int(float64(c.HeadDim) * c.PartialRotaryFactor) }

// LinearKeyDim returns linear_num_key_heads * linear_key_head_dim.
func (c *Config) LinearKeyDim() int { return c.LinearNumKeyHeads * c.LinearKeyHeadDim }

// LinearValueDim returns linear_num_value_heads * linear_value_head_dim.
func (c *Config) LinearValueDim() int { return c.LinearNumValueHeads * c.LinearValueHeadDim }

// LinearConvDim returns 2*LinearKeyDim + LinearValueDim.
func (c *Config) LinearConvDim() int { return 2*c.LinearKeyDim() + c.LinearValueDim() }

// LinearValueHeadsPerKeyHead returns linear_num_value_heads / linear_num_key_heads.
func (c *Config) LinearValueHeadsPerKeyHead() int {
	if c.LinearNumKeyHeads == 0 {
		return 1
	}
	return c.LinearNumValueHeads / c.LinearNumKeyHeads
}

// NumFullAttnLayers returns the count of full_attention layers.
func (c *Config) NumFullAttnLayers() int {
	n := 0
	for _, lt := range c.LayerTypes {
		if lt == "full_attention" {
			n++
		}
	}
	return n
}

// NumLinearAttnLayers returns the count of linear_attention layers.
func (c *Config) NumLinearAttnLayers() int {
	n := 0
	for _, lt := range c.LayerTypes {
		if lt == "linear_attention" {
			n++
		}
	}
	return n
}

// FullAttnLayerIndex maps a global layer index to its 0-based index among
// full_attention layers, or -1 if layerIdx is not full_attention.
func (c *Config) FullAttnLayerIndex(layerIdx int) int {
	if !c.IsLinearLayer(layerIdx) {
		idx := 0
		for i := 0; i < layerIdx; i++ {
			if c.LayerTypes[i] == "full_attention" {
				idx++
			}
		}
		return idx
	}
	return -1
}

// LinearAttnLayerIndex maps a global layer index to its 0-based index among
// linear_attention layers, or -1 if layerIdx is not linear_attention.
func (c *Config) LinearAttnLayerIndex(layerIdx int) int {
	if c.IsLinearLayer(layerIdx) {
		idx := 0
		for i := 0; i < layerIdx; i++ {
			if c.LayerTypes[i] == "linear_attention" {
				idx++
			}
		}
		return idx
	}
	return -1
}

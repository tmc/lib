package dfly

import "encoding/json"

// Config describes the DSV4.1 DFly2 drafter.
type Config struct {
	Architectures                    []string `json:"architectures"`
	AttentionType                    string   `json:"attention_type"`
	AttentiveCorrection              bool     `json:"attentive_correction"`
	AttentiveCorrectionBlockKeys     bool     `json:"attentive_correction_block_keys"`
	AttentiveCorrectionBlockKVIn     string   `json:"attentive_correction_block_kv_in"`
	AttentiveCorrectionBlockMode     string   `json:"attentive_correction_block_mode"`
	AttentiveCorrectionSourceLayer   int      `json:"attentive_correction_source_layer"`
	BetaFast                         float64  `json:"beta_fast"`
	BetaSlow                         float64  `json:"beta_slow"`
	BlockSize                        int      `json:"block_size"`
	CausalBlock                      bool     `json:"causal_block"`
	ConfidenceHeadWithMarkov         bool     `json:"confidence_head_with_markov"`
	ConfidenceOnPrenormHidden        bool     `json:"confidence_on_prenorm_hidden"`
	ContextLocalWindow               int      `json:"context_local_window"`
	DraftMLPType                     string   `json:"draft_mlp_type"`
	DSABackend                       string   `json:"dsa_backend"`
	EnableConfidenceHead             bool     `json:"enable_confidence_head"`
	EnableHiddenCorrection           bool     `json:"enable_hidden_correction"`
	HCEps                            float64  `json:"hc_eps"`
	HCMult                           int      `json:"hc_mult"`
	HCSinkhornIters                  int      `json:"hc_sinkhorn_iters"`
	HeadDim                          int      `json:"head_dim"`
	HiddenCorrectionIntermediateSize int      `json:"hidden_correction_intermediate_size"`
	HiddenSize                       int      `json:"hidden_size"`
	LayerArch                        string   `json:"layer_arch"`
	MarkovRank                       int      `json:"markov_rank"`
	MaskTokenID                      int      `json:"mask_token_id"`
	MaxPositionEmbeddings            int      `json:"max_position_embeddings"`
	ModelArch                        string   `json:"model_arch"`
	ModelType                        string   `json:"model_type"`
	MoEAuxFreeBiasUpdate             bool     `json:"moe_aux_free_bias_update"`
	MoEIntermediateSize              int      `json:"moe_intermediate_size"`
	MoERouterEnableExpertBias        bool     `json:"moe_router_enable_expert_bias"`
	MoERouterScoreFunc               string   `json:"moe_router_score_func"`
	MoESkipExpertInit                bool     `json:"moe_skip_expert_init"`
	MTPFusion                        string   `json:"mtp_fusion"`
	MTPFusionInit                    string   `json:"mtp_fusion_init"`
	NumAttentionHeads                int      `json:"num_attention_heads"`
	NumExperts                       int      `json:"num_experts"`
	NumExpertsPerTok                 int      `json:"num_experts_per_tok"`
	NumHiddenLayers                  int      `json:"num_hidden_layers"`
	NumSharedExperts                 int      `json:"num_shared_experts"`
	NumTargetLayers                  int      `json:"num_target_layers"`
	OGroups                          int      `json:"o_groups"`
	OLoRARank                        int      `json:"o_lora_rank"`
	OriginalSeqLen                   int      `json:"original_seq_len"`
	QLoRARank                        int      `json:"q_lora_rank"`
	QKRopeHeadDim                    int      `json:"qk_rope_head_dim"`
	RMSNormEps                       float64  `json:"rms_norm_eps"`
	RopeFactor                       float64  `json:"rope_factor"`
	RopeTheta                        float64  `json:"rope_theta"`
	RouteNorm                        bool     `json:"route_norm"`
	RouterScalingFactor              float64  `json:"router_scaling_factor"`
	SharedExpertSwigluClamp          bool     `json:"shared_expert_swiglu_clamp"`
	SwigluLimit                      float64  `json:"swiglu_limit"`
	TargetAttnInitLayers             []int    `json:"target_attn_init_layers"`
	TargetHCInitLayers               []int    `json:"target_hc_init_layers"`
	TargetHiddenSize                 int      `json:"target_hidden_size"`
	TargetIndexLayer                 []int    `json:"target_index_layer"`
	TargetIndexTopk                  int      `json:"target_index_topk"`
	TargetKVLayers                   []int    `json:"target_kv_layers"`
	TargetLayerIDs                   []int    `json:"target_layer_ids"`
	TargetMLPInitExperts             string   `json:"target_mlp_init_experts"`
	TargetMLPInitLayers              []int    `json:"target_mlp_init_layers"`
	TargetNumHiddenLayers            int      `json:"target_num_hidden_layers"`
	TieWordEmbeddings                bool     `json:"tie_word_embeddings"`
	VocabSize                        int      `json:"vocab_size"`
	exported                         bool
}

type exportConfig struct {
	Architectures []string `json:"architectures"`
	BosTokenID    int      `json:"bos_token_id"`
	DflyConfig    struct {
		AttentiveCorrection struct {
			BlockKeys     bool   `json:"block_keys"`
			BlockKVIn     string `json:"block_kv_in"`
			BlockMode     string `json:"block_mode"`
			MaxBlockSlots int    `json:"max_block_slots"`
			SourceLayer   int    `json:"source_layer"`
		} `json:"attentive_correction"`
		BlockSize        int    `json:"block_size"`
		CausalBlock      bool   `json:"causal_block"`
		DenseDtype       string `json:"dense_dtype"`
		HiddenCorrection struct {
			IntermediateSize int `json:"intermediate_size"`
		} `json:"hidden_correction"`
		IndexTopk   int    `json:"index_topk"`
		MaskTokenID int    `json:"mask_token_id"`
		MTPFusion   string `json:"mtp_fusion"`
		Rope        struct {
			BetaFast       float64 `json:"beta_fast"`
			BetaSlow       float64 `json:"beta_slow"`
			Factor         float64 `json:"factor"`
			OriginalSeqLen int     `json:"original_seq_len"`
			Theta          float64 `json:"theta"`
		} `json:"rope"`
		TargetIndexLayers []int `json:"target_index_layers"`
		TargetKVLayers    []int `json:"target_kv_layers"`
	} `json:"dfly_config"`
	Dtype              string `json:"dtype"`
	EosTokenID         int    `json:"eos_token_id"`
	ImageTokenID       int    `json:"image_token_id"`
	ModelType          string `json:"model_type"`
	PadTokenID         int    `json:"pad_token_id"`
	QuantizationConfig struct {
		ActivationScheme string   `json:"activation_scheme"`
		ExpertDtype      string   `json:"expert_dtype"`
		IgnoredLayers    []string `json:"ignored_layers"`
		QuantMethod      string   `json:"quant_method"`
		ScaleFmt         string   `json:"scale_fmt"`
		WeightBlockSize  []int    `json:"weight_block_size"`
	} `json:"quantization_config"`
	TextConfig struct {
		AttentionBias             bool    `json:"attention_bias"`
		AttentionDropout          float64 `json:"attention_dropout"`
		CandidateBlockSize        int     `json:"candidate_block_size"`
		CandidateSourceLayerID    int     `json:"candidate_source_layer_id"`
		CandidateTopkBlocks       int     `json:"candidate_topk_blocks"`
		CompressRatios            []int   `json:"compress_ratios"`
		CompressRopeTheta         int     `json:"compress_rope_theta"`
		EngramCompressedVocabSize int     `json:"engram_compressed_vocab_size"`
		EngramHeadDim             int     `json:"engram_head_dim"`
		EngramLayerIDs            []int   `json:"engram_layer_ids"`
		EngramMaxNgramSize        int     `json:"engram_max_ngram_size"`
		EngramNHeads              int     `json:"engram_n_heads"`
		EngramNumEmbeddings       []int   `json:"engram_num_embeddings"`
		EngramPadTokenID          int     `json:"engram_pad_token_id"`
		EngramVocabSize           int     `json:"engram_vocab_size"`
		HCEps                     float64 `json:"hc_eps"`
		HCMult                    int     `json:"hc_mult"`
		HCSinkhornIters           int     `json:"hc_sinkhorn_iters"`
		HeadDim                   int     `json:"head_dim"`
		HiddenAct                 string  `json:"hidden_act"`
		HiddenSize                int     `json:"hidden_size"`
		IndexHeadDim              int     `json:"index_head_dim"`
		IndexNHeads               int     `json:"index_n_heads"`
		IndexSourceLayerIDs       []int   `json:"index_source_layer_ids"`
		IndexTopk                 int     `json:"index_topk"`
		InitializerRange          float64 `json:"initializer_range"`
		KVSourceLayerIDs          []int   `json:"kv_source_layer_ids"`
		MaxPositionEmbeddings     int     `json:"max_position_embeddings"`
		ModelType                 string  `json:"model_type"`
		MoEIntermediateSize       int     `json:"moe_intermediate_size"`
		NRoutedExperts            int     `json:"n_routed_experts"`
		NSharedExperts            int     `json:"n_shared_experts"`
		NormTopkProb              bool    `json:"norm_topk_prob"`
		NumAttentionHeads         int     `json:"num_attention_heads"`
		NumExpertsPerTok          int     `json:"num_experts_per_tok"`
		NumHiddenLayers           int     `json:"num_hidden_layers"`
		NumKeyValueHeads          int     `json:"num_key_value_heads"`
		NumNextnPredictLayers     int     `json:"num_nextn_predict_layers"`
		OGroups                   int     `json:"o_groups"`
		OLoRARank                 int     `json:"o_lora_rank"`
		QLoRARank                 int     `json:"q_lora_rank"`
		QKRopeHeadDim             int     `json:"qk_rope_head_dim"`
		RMSNormEps                float64 `json:"rms_norm_eps"`
		RopeScaling               struct {
			BetaFast                      int    `json:"beta_fast"`
			BetaSlow                      int    `json:"beta_slow"`
			Factor                        int    `json:"factor"`
			OriginalMaxPositionEmbeddings int    `json:"original_max_position_embeddings"`
			RopeType                      string `json:"rope_type"`
		} `json:"rope_scaling"`
		RopeTheta           int     `json:"rope_theta"`
		RoutedScalingFactor float64 `json:"routed_scaling_factor"`
		ScoringFunc         string  `json:"scoring_func"`
		SlidingWindow       int     `json:"sliding_window"`
		SwigluLimit         float64 `json:"swiglu_limit"`
		TieWordEmbeddings   bool    `json:"tie_word_embeddings"`
		TopkMethod          string  `json:"topk_method"`
		UseCache            bool    `json:"use_cache"`
		VocabSize           int     `json:"vocab_size"`
	} `json:"text_config"`
	TransformersVersion string `json:"transformers_version"`
	VisionConfig        struct {
		DownsampleRatio   int             `json:"downsample_ratio"`
		HiddenSize        int             `json:"hidden_size"`
		IntermediateSize  int             `json:"intermediate_size"`
		MaxImageTokens    int             `json:"max_image_tokens"`
		MaxWhRatio        json.RawMessage `json:"max_wh_ratio"`
		MinPixels         int             `json:"min_pixels"`
		ModelType         string          `json:"model_type"`
		NumAttentionHeads int             `json:"num_attention_heads"`
		NumHiddenLayers   int             `json:"num_hidden_layers"`
		PatchSize         int             `json:"patch_size"`
		RopeTheta         int             `json:"rope_theta"`
	} `json:"vision_config"`
}

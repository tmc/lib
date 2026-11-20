package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/shape/rope"
)

// DType identifies the storage and compute element format for a tensor or topology.
type DType string

const (
	DTypeBF16    DType = "bf16"
	DTypeF32     DType = "f32"
	DTypeFP8E4M3 DType = "fp8_e4m3"
	DTypeMXFP8   DType = "mxfp8"
)

// ParseDType parses a case-insensitive dtype identifier into a canonical DType.
func ParseDType(s string) (DType, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "bf16", "bfloat16":
		return DTypeBF16, nil
	case "f32", "float32", "fp32":
		return DTypeF32, nil
	case "fp8", "fp8_e4m3", "e4m3", "float8_e4m3fn":
		return DTypeFP8E4M3, nil
	case "mxfp8", "mx_fp8", "mxfp8_e4m3":
		return DTypeMXFP8, nil
	default:
		return "", fmt.Errorf("unsupported dtype %q", s)
	}
}

// BytesPerElem returns the byte width of a single primary data element.
func (d DType) BytesPerElem() int64 {
	switch d {
	case DTypeF32:
		return 4
	case DTypeFP8E4M3, DTypeMXFP8:
		return 1
	case DTypeBF16:
		return 2
	default:
		return 2
	}
}

// IsBlockScaled reports whether the dtype carries per-block UE8M0 scale tensors.
func (d DType) IsBlockScaled() bool {
	return d == DTypeMXFP8
}

// AttentionKind distinguishes full-sequence causal attention from bounded ring/sliding-window attention.
type AttentionKind string

const (
	AttnFull    AttentionKind = "full"
	AttnSliding AttentionKind = "sliding"
)

// FFNKind distinguishes a dense feed-forward layer from a sparsely-routed Mixture-of-Experts layer.
type FFNKind string

const (
	FFNDense FFNKind = "dense"
	FFNMoE   FFNKind = "moe"
)

// ScoreKind specifies the router gating activation function for MoE layers.
type ScoreKind string

const (
	ScoreSoftmax ScoreKind = "softmax"
	ScoreSigmoid ScoreKind = "sigmoid"
)

// ActKind specifies the elementwise activation function inside feed-forward blocks.
type ActKind string

const (
	ActSiLU ActKind = "silu"
	// ActGELUTanh is GELU in its tanh approximation,
	// 0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3))), which transformers names
	// gelu_pytorch_tanh or gelu_new. mk does not implement the exact (erf)
	// GELU that transformers names gelu.
	ActGELUTanh ActKind = "gelu_tanh"
)

// LayerSpec describes the attention and feed-forward operator kinds for a single transformer block.
type LayerSpec struct {
	Index int           `json:"index"`
	Attn  AttentionKind `json:"attn"`
	FFN   FFNKind       `json:"ffn"`
}

// MoESpec describes a sparsely-routed Mixture-of-Experts configuration.
type MoESpec struct {
	NumExperts       int       `json:"num_experts"`
	TopK             int       `json:"top_k"`
	NumSharedExperts int       `json:"num_shared_experts"`
	ExpertInterSize  int       `json:"expert_inter_size"`
	NumDensePrefix   int       `json:"num_dense_prefix"`
	Score            ScoreKind `json:"score"`
	RouteNorm        bool      `json:"route_norm"`
	RouteScale       float32   `json:"route_scale"`
}

// QuantSpec describes block-scaled weight and activation quantization parameters.
type QuantSpec struct {
	Method      string `json:"method"`
	BlockSize   int    `json:"block_size"`
	DataFormat  string `json:"data_format"`
	ScaleFormat string `json:"scale_format"`
}

// DraftSpec describes a multi-layer hidden-state tap speculative drafter.
type DraftSpec struct {
	NumDraftTokens int   `json:"num_draft_tokens"`
	TapLayers      []int `json:"tap_layers"`
	HiddenSize     int   `json:"hidden_size"`
	NumLayers      int   `json:"num_layers"`
}

// ShardSpec describes Expert Parallel (EP) and Tensor Parallel (TP) partition coordinates.
type ShardSpec struct {
	EPRank   int `json:"ep_rank"`
	EPDegree int `json:"ep_degree"`
	TPRank   int `json:"tp_rank,omitempty"`
	TPDegree int `json:"tp_degree,omitempty"`
}

// Validate checks that the shard coordinates are consistent with the topology.
func (s ShardSpec) Validate(t *Topology) error {
	if s.EPDegree <= 0 {
		return fmt.Errorf("ep_degree must be positive, got %d", s.EPDegree)
	}
	if s.EPRank < 0 || s.EPRank >= s.EPDegree {
		return fmt.Errorf("ep_rank %d out of range [0, %d)", s.EPRank, s.EPDegree)
	}
	if s.TPDegree < 0 {
		return fmt.Errorf("tp_degree must be non-negative, got %d", s.TPDegree)
	}
	if s.TPDegree > 0 && (s.TPRank < 0 || s.TPRank >= s.TPDegree) {
		return fmt.Errorf("tp_rank %d out of range [0, %d)", s.TPRank, s.TPDegree)
	}
	if t != nil && t.MoE != nil && s.EPDegree > 1 {
		if t.MoE.NumExperts%s.EPDegree != 0 {
			return fmt.Errorf("num_experts %d is not divisible by ep_degree %d", t.MoE.NumExperts, s.EPDegree)
		}
	}
	return nil
}

// ExpertRange returns the half-open routed expert interval [start, end) assigned to EPRank.
func (s ShardSpec) ExpertRange(numExperts int) (start, end int, err error) {
	if s.EPDegree <= 0 {
		return 0, 0, fmt.Errorf("ep_degree must be positive, got %d", s.EPDegree)
	}
	if s.EPRank < 0 || s.EPRank >= s.EPDegree {
		return 0, 0, fmt.Errorf("ep_rank %d out of range [0, %d)", s.EPRank, s.EPDegree)
	}
	if numExperts <= 0 || numExperts%s.EPDegree != 0 {
		return 0, 0, fmt.Errorf("num_experts %d must be positive and divisible by ep_degree %d", numExperts, s.EPDegree)
	}
	perRank := numExperts / s.EPDegree
	return s.EPRank * perRank, (s.EPRank + 1) * perRank, nil
}

// RopeScaling describes rotary position embedding frequency scaling parameters.
type RopeScaling struct {
	RopeType                      string  `json:"rope_type,omitempty"`
	Type                          string  `json:"type,omitempty"`
	Factor                        float64 `json:"factor,omitempty"`
	LowFreqFactor                 float64 `json:"low_freq_factor,omitempty"`
	HighFreqFactor                float64 `json:"high_freq_factor,omitempty"`
	OriginalMaxPositionEmbeddings int     `json:"original_max_position_embeddings,omitempty"`
}

// Topology is a model-agnostic structural specification of a decoder workload.
type Topology struct {
	HiddenSize        int          `json:"hidden_size"`
	IntermediateSize  int          `json:"intermediate_size"`
	NumLayers         int          `json:"num_layers"`
	NumAttentionHeads int          `json:"num_attention_heads"`
	NumKeyValueHeads  int          `json:"num_key_value_heads"`
	HeadDim           int          `json:"head_dim"`
	VocabSize         int          `json:"vocab_size"`
	MaxSeqLen         int          `json:"max_seq_len"`
	RopeTheta         float64      `json:"rope_theta"`
	RopeScaling       *RopeScaling `json:"rope_scaling,omitempty"`
	NormEps           float64      `json:"norm_eps"`
	DType             DType        `json:"dtype"`
	// ComputeDType is the dtype of activations, KV cache and matrix
	// multiplies: bf16 (or empty), or f32 over bf16 weights.
	ComputeDType DType `json:"compute_dtype,omitempty"`
	// KVDType is the dtype of the KV cache. Empty means the compute
	// dtype. fp8_e4m3 holds e4m3 values with a ue8m0 scale per 32-element
	// block of head_dim. It is the single source of the KV dtype: a
	// serving policy may choose one only when it is empty.
	KVDType           DType       `json:"kv_dtype,omitempty"`
	Activation        ActKind     `json:"activation,omitempty"`
	TieWordEmbeddings bool        `json:"tie_word_embeddings,omitempty"`
	EOSTokenIDs       []int32     `json:"eos_token_ids,omitempty"`
	SlidingWindow     int         `json:"sliding_window,omitempty"`
	GlobalAttnEveryN  int         `json:"global_attn_every_n,omitempty"`
	Layers            []LayerSpec `json:"layers"`
	MoE               *MoESpec    `json:"moe,omitempty"`
	Quant             *QuantSpec  `json:"quant,omitempty"`
	Draft             *DraftSpec  `json:"draft,omitempty"`
}

// TensorSpec describes an expected checkpoint or runtime tensor on a specific EP rank.
type TensorSpec struct {
	Name       string `json:"name"`
	Shape      []int  `json:"shape"`
	DType      DType  `json:"dtype"`
	Layer      int    `json:"layer"`
	Expert     int    `json:"expert"`
	IsScale    bool   `json:"is_scale"`
	Replicated bool   `json:"replicated"`
	Bytes      int64  `json:"bytes"`
}

// FootprintReport summarizes parameter counts, weight and scale storage, hybrid KV cache
// memory, and per-rank HBM fit for a topology under a given dtype and EP degree.
type FootprintReport struct {
	DType               DType   `json:"dtype"`
	EPDegree            int     `json:"ep_degree"`
	BatchSize           int     `json:"batch_size"`
	SeqLen              int     `json:"seq_len"`
	TotalParams         int64   `json:"total_params"`
	ActiveParamsPerTok  int64   `json:"active_params_per_tok"`
	ReplicatedParams    int64   `json:"replicated_params"`
	RoutedParamsTotal   int64   `json:"routed_params_total"`
	RoutedParamsPerRank int64   `json:"routed_params_per_rank"`
	ReplicatedBytes     int64   `json:"replicated_bytes"`
	RoutedBytesPerRank  int64   `json:"routed_bytes_per_rank"`
	ScaleBytesPerRank   int64   `json:"scale_bytes_per_rank"`
	WeightBytesPerRank  int64   `json:"weight_bytes_per_rank"`
	KVCacheSlidingBytes int64   `json:"kv_cache_sliding_bytes"`
	KVCacheFullBytes    int64   `json:"kv_cache_full_bytes"`
	KVCacheBytes        int64   `json:"kv_cache_bytes"`
	KVDType             DType   `json:"kv_dtype"`
	KVCacheDenseEqBytes int64   `json:"kv_cache_dense_eq_bytes"`
	TotalBytesPerRank   int64   `json:"total_bytes_per_rank"`
	HBMBudgetBytes      int64   `json:"hbm_budget_bytes"`
	HeadroomBytes       int64   `json:"headroom_bytes"`
	FitsInHBM           bool    `json:"fits_in_hbm"`
	UtilizationPct      float64 `json:"utilization_pct"`
}

// rawConfigUnion captures both native mk Topology JSON keys and generic model config.json keys.
type rawConfigUnion struct {
	// Shared or native mk fields
	HiddenSize        int             `json:"hidden_size"`
	IntermediateSize  int             `json:"intermediate_size"`
	NumLayers         int             `json:"num_layers"`
	NumHiddenLayers   int             `json:"num_hidden_layers"`
	NLayer            int             `json:"n_layer"`
	NumAttentionHeads int             `json:"num_attention_heads"`
	NHead             int             `json:"n_head"`
	NumKeyValueHeads  int             `json:"num_key_value_heads"`
	HeadDim           int             `json:"head_dim"`
	VocabSize         int             `json:"vocab_size"`
	MaxSeqLen         int             `json:"max_seq_len"`
	MaxPosEmbeddings  int             `json:"max_position_embeddings"`
	RopeTheta         float64         `json:"rope_theta"`
	RopeScaling       *RopeScaling    `json:"rope_scaling"`
	NormEps           float64         `json:"norm_eps"`
	RMSNormEps        float64         `json:"rms_norm_eps"`
	LayerNormEps      float64         `json:"layer_norm_eps"`
	DType             string          `json:"dtype"`
	TorchDType        string          `json:"torch_dtype"`
	ComputeDType      string          `json:"compute_dtype"`
	KVDType           string          `json:"kv_dtype"`
	Activation        string          `json:"activation"`
	HiddenAct         string          `json:"hidden_act"`
	TieWordEmbeddings bool            `json:"tie_word_embeddings"`
	RawEOSTokenID     json.RawMessage `json:"eos_token_id"`
	EOSTokenIDs       []int32         `json:"eos_token_ids"`
	SlidingWindow     int             `json:"sliding_window"`
	GlobalAttnEveryN  int             `json:"global_attn_every_n"`
	GlobalAttnEveryNL int             `json:"global_attn_every_n_layers"`
	LayerTypes        []string        `json:"layer_types"`
	Layers            []LayerSpec     `json:"layers"`
	MoE               *MoESpec        `json:"moe"`
	Quant             *QuantSpec      `json:"quant"`
	Draft             *DraftSpec      `json:"draft"`

	// Generic flat MoE keys in config.json
	NumExperts        int     `json:"num_experts"`
	NumLocalExperts   int     `json:"num_local_experts"`
	NRoutedExperts    int     `json:"n_routed_experts"`
	NumExpertsPerTok  int     `json:"num_experts_per_tok"`
	TopK              int     `json:"top_k"`
	MoETopK           int     `json:"moe_top_k"`
	NumSharedExperts  int     `json:"num_shared_experts"`
	NSharedExperts    int     `json:"n_shared_experts"`
	MoEInterSize      int     `json:"moe_intermediate_size"`
	ExpertInterSize   int     `json:"expert_inter_size"`
	NumDenseLayers    int     `json:"num_dense_layers"`
	FirstKDense       int     `json:"first_k_dense_replace"`
	NumDensePrefix    int     `json:"num_dense_prefix"`
	ScoreFunc         string  `json:"score_func"`
	ScoringFunc       string  `json:"scoring_func"`
	RouteNorm         *bool   `json:"route_norm"`
	NormTopKProb      *bool   `json:"norm_topk_prob"`
	RouteScale        float32 `json:"route_scale"`
	RoutedScalingFact float32 `json:"routed_scaling_factor"`

	// Generic quantization_config object
	QuantizationConfig json.RawMessage `json:"quantization_config"`

	// Optional nested text_config for composite configs
	TextConfig *json.RawMessage `json:"text_config"`
}

// ParseTopologyJSON parses either a native mk Topology JSON document or infers a
// Topology automatically from a generic config.json structure without inspecting
// any model family name.
//
// A document with a "layers" key is native Topology JSON, and it is decoded
// strictly: an unknown or misspelled key is an error. Any other document is
// a model config.json, whose keys mk does not use are ignored. In both, an
// unrecognized dtype, activation or quantization method is an error, as is
// a dtype that contradicts the quantization.
func ParseTopologyJSON(r io.Reader) (*Topology, error) {
	if r == nil {
		return nil, errors.New("nil reader")
	}
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("read topology json: %w", err)
	}
	var keys map[string]json.RawMessage
	if err := json.Unmarshal(data, &keys); err != nil {
		return nil, fmt.Errorf("decode topology json: %w", err)
	}
	if _, native := keys["layers"]; native {
		dec := json.NewDecoder(bytes.NewReader(data))
		dec.DisallowUnknownFields()
		var strict Topology
		if err := dec.Decode(&strict); err != nil {
			return nil, fmt.Errorf("decode native topology json: %w", err)
		}
	}
	var raw rawConfigUnion
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("decode topology json: %w", err)
	}
	if raw.HiddenSize == 0 && raw.TextConfig != nil {
		if err := json.Unmarshal(*raw.TextConfig, &raw); err != nil {
			return nil, fmt.Errorf("decode nested text_config json: %w", err)
		}
	}

	t := &Topology{
		HiddenSize:        raw.HiddenSize,
		IntermediateSize:  raw.IntermediateSize,
		NumLayers:         firstPositive(raw.NumLayers, raw.NumHiddenLayers, raw.NLayer),
		NumAttentionHeads: firstPositive(raw.NumAttentionHeads, raw.NHead),
		NumKeyValueHeads:  raw.NumKeyValueHeads,
		HeadDim:           raw.HeadDim,
		VocabSize:         raw.VocabSize,
		MaxSeqLen:         firstPositive(raw.MaxSeqLen, raw.MaxPosEmbeddings, 4096),
		RopeTheta:         firstPositiveFloat(raw.RopeTheta, 10000.0),
		RopeScaling:       raw.RopeScaling,
		NormEps:           firstPositiveFloat(raw.NormEps, raw.RMSNormEps, raw.LayerNormEps, 1e-5),
		TieWordEmbeddings: raw.TieWordEmbeddings,
		EOSTokenIDs:       parseEOSTokenIDs(raw.RawEOSTokenID, raw.EOSTokenIDs),
		SlidingWindow:     raw.SlidingWindow,
		GlobalAttnEveryN:  firstPositive(raw.GlobalAttnEveryN, raw.GlobalAttnEveryNL),
		Layers:            raw.Layers,
		MoE:               raw.MoE,
		Quant:             raw.Quant,
		Draft:             raw.Draft,
	}

	if t.NumKeyValueHeads == 0 && t.NumAttentionHeads > 0 {
		t.NumKeyValueHeads = t.NumAttentionHeads
	}
	if t.HeadDim == 0 && t.HiddenSize > 0 && t.NumAttentionHeads > 0 {
		t.HeadDim = t.HiddenSize / t.NumAttentionHeads
	}

	act, err := parseActivation(firstNonEmpty(raw.Activation, raw.HiddenAct))
	if err != nil {
		return nil, err
	}
	t.Activation = act

	dtypeStr := firstNonEmpty(raw.DType, raw.TorchDType)
	if dtypeStr != "" {
		dt, err := ParseDType(dtypeStr)
		if err != nil {
			return nil, fmt.Errorf("dtype: %w", err)
		}
		t.DType = dt
	}
	if t.DType == "" {
		t.DType = DTypeBF16
	}
	if raw.ComputeDType != "" {
		dt, err := ParseDType(raw.ComputeDType)
		if err != nil {
			return nil, fmt.Errorf("compute_dtype: %w", err)
		}
		t.ComputeDType = dt
	}
	if raw.KVDType != "" {
		dt, err := ParseDType(raw.KVDType)
		if err != nil {
			return nil, fmt.Errorf("kv_dtype: %w", err)
		}
		t.KVDType = dt
	}

	if t.Quant == nil && len(raw.QuantizationConfig) > 0 {
		q, dt, err := parseQuantizationConfig(raw.QuantizationConfig)
		if err != nil {
			return nil, fmt.Errorf("quantization_config: %w", err)
		}
		t.Quant, t.DType = q, dt
	}
	if t.DType == DTypeMXFP8 && t.Quant == nil {
		t.Quant = &QuantSpec{
			Method:      "mxfp8",
			BlockSize:   32,
			DataFormat:  "e4m3",
			ScaleFormat: "ue8m0",
		}
	}
	if t.Quant != nil && strings.EqualFold(t.Quant.Method, "mxfp8") && raw.DType != "" && t.DType != DTypeMXFP8 {
		return nil, fmt.Errorf("dtype %q contradicts quant.method %q", raw.DType, t.Quant.Method)
	}
	if t.Quant != nil && strings.EqualFold(t.Quant.Method, "mxfp8") && raw.DType == "" {
		t.DType = DTypeMXFP8
		if t.Quant.BlockSize == 0 {
			t.Quant.BlockSize = 32
		}
		if t.Quant.DataFormat == "" {
			t.Quant.DataFormat = "e4m3"
		}
		if t.Quant.ScaleFormat == "" {
			t.Quant.ScaleFormat = "ue8m0"
		}
	}

	// Infer MoESpec from flat keys when not explicitly nested under "moe".
	numExperts := firstPositive(raw.NumExperts, raw.NumLocalExperts, raw.NRoutedExperts)
	if t.MoE == nil && numExperts > 0 {
		topK := firstPositive(raw.NumExpertsPerTok, raw.TopK, raw.MoETopK, 2)
		shared := firstPositive(raw.NumSharedExperts, raw.NSharedExperts)
		expertInter := firstPositive(raw.MoEInterSize, raw.ExpertInterSize, t.IntermediateSize)
		densePrefix := firstPositive(raw.NumDenseLayers, raw.FirstKDense, raw.NumDensePrefix)
		routeNorm := false
		if raw.RouteNorm != nil {
			routeNorm = *raw.RouteNorm
		} else if raw.NormTopKProb != nil {
			routeNorm = *raw.NormTopKProb
		}
		scoreStr := strings.ToLower(firstNonEmpty(raw.ScoreFunc, raw.ScoringFunc))
		score := ScoreSoftmax
		if scoreStr == "sigmoid" || (scoreStr == "" && routeNorm) {
			score = ScoreSigmoid
		}
		routeScale := raw.RouteScale
		if routeScale == 0 {
			routeScale = raw.RoutedScalingFact
		}
		if routeScale == 0 {
			routeScale = 1.0
		}
		t.MoE = &MoESpec{
			NumExperts:       numExperts,
			TopK:             topK,
			NumSharedExperts: shared,
			ExpertInterSize:  expertInter,
			NumDensePrefix:   densePrefix,
			Score:            score,
			RouteNorm:        routeNorm,
			RouteScale:       routeScale,
		}
	} else if t.MoE != nil {
		if t.MoE.Score == "" {
			t.MoE.Score = ScoreSigmoid
		}
		if t.MoE.RouteScale == 0 {
			t.MoE.RouteScale = 1.0
		}
	}

	t.populateLayersWithTypes(raw.LayerTypes)

	if t.Draft != nil {
		if len(t.Draft.TapLayers) == 0 && t.NumLayers >= 3 {
			taps := t.DefaultTapLayers()
			t.Draft.TapLayers = []int{taps[0], taps[1], taps[2]}
		}
		if t.Draft.HiddenSize == 0 {
			t.Draft.HiddenSize = t.HiddenSize
		}
		if t.Draft.NumLayers == 0 {
			t.Draft.NumLayers = 1
		}
		if t.Draft.NumDraftTokens == 0 {
			t.Draft.NumDraftTokens = 3
		}
	}

	return t, nil
}

// quantizationConfig is the subset of a config.json quantization_config
// that mk reads.
type quantizationConfig struct {
	QuantMethod       string          `json:"quant_method"`
	Method            string          `json:"method"`
	Mode              string          `json:"mode"`
	Bits              int             `json:"bits"`
	GroupSize         int             `json:"group_size"`
	BlockSize         int             `json:"block_size"`
	Fmt               string          `json:"fmt"`
	DataFormat        string          `json:"data_format"`
	ScaleFormat       string          `json:"scale_format"`
	ActivationScheme  string          `json:"activation_scheme"`
	WeightBlockSize   json.RawMessage `json:"weight_block_size"`
	WeightPerTensor   *bool           `json:"weight_per_tensor"`
	ActPerTensor      *bool           `json:"act_per_tensor"`
	ModulesNotConvert []string        `json:"modules_to_not_convert"`
}

// parseQuantizationConfig maps a config.json quantization_config to the
// QuantSpec and weight dtype mk executes, refusing any configuration mk
// cannot execute exactly: an unknown method or key, block- or
// channel-scaled fp8, fp8 activation quantization, and modules left
// unconverted. The method is quant_method, method or mode.
func parseQuantizationConfig(data json.RawMessage) (*QuantSpec, DType, error) {
	var qc quantizationConfig
	if err := json.Unmarshal(data, &qc); err != nil {
		return nil, "", err
	}
	method := strings.ToLower(firstNonEmpty(qc.QuantMethod, qc.Method, qc.Mode))
	switch method {
	case "mxfp8", "fp8":
	case "":
		return nil, "", fmt.Errorf("no quant_method, method or mode (bits %d, group_size %d); mk executes mxfp8 and per-tensor fp8", qc.Bits, qc.GroupSize)
	default:
		return nil, "", fmt.Errorf("unsupported method %q; mk executes mxfp8 and per-tensor fp8", method)
	}
	// A key mk does not know may change what the weights mean.
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(new(quantizationConfig)); err != nil {
		return nil, "", fmt.Errorf("%s: %w", method, err)
	}
	dataFmt := strings.ToLower(firstNonEmpty(qc.Fmt, qc.DataFormat))
	switch {
	case qc.Bits != 0 && qc.Bits != 8:
		return nil, "", fmt.Errorf("%s with bits %d: want 8", method, qc.Bits)
	case dataFmt != "" && dataFmt != "e4m3" && dataFmt != "float8_e4m3fn":
		return nil, "", fmt.Errorf("%s with data format %q: mk stores e4m3", method, dataFmt)
	case qc.ActivationScheme != "" || qc.ActPerTensor != nil:
		return nil, "", fmt.Errorf("%s with activation quantization (activation_scheme %q): mk does not quantize activations", method, qc.ActivationScheme)
	case len(qc.ModulesNotConvert) > 0:
		return nil, "", fmt.Errorf("%s with modules_to_not_convert: mk quantizes the tensors its topology names, not per-module exceptions", method)
	case len(qc.WeightBlockSize) > 0 && string(qc.WeightBlockSize) != "null":
		return nil, "", fmt.Errorf("%s with weight_block_size %s: block-scaled weights other than mxfp8 are not executed", method, qc.WeightBlockSize)
	}
	if method == "mxfp8" {
		block := firstPositive(qc.GroupSize, qc.BlockSize, 32)
		if block != 32 {
			return nil, "", fmt.Errorf("mxfp8 with group size %d: want 32", block)
		}
		if f := strings.ToLower(qc.ScaleFormat); f != "" && f != "ue8m0" && f != "e8m0" {
			return nil, "", fmt.Errorf("mxfp8 with scale format %q: want ue8m0", qc.ScaleFormat)
		}
		if qc.WeightPerTensor != nil {
			return nil, "", errors.New("mxfp8 with weight_per_tensor: mxfp8 scales are per 32-element block")
		}
		return &QuantSpec{Method: "mxfp8", BlockSize: 32, DataFormat: "e4m3", ScaleFormat: "ue8m0"}, DTypeMXFP8, nil
	}
	switch {
	case qc.WeightPerTensor != nil && !*qc.WeightPerTensor:
		return nil, "", errors.New("fp8 with per-channel weight scales (weight_per_tensor false): mk executes per-tensor fp8 scales only")
	case qc.GroupSize != 0 || qc.BlockSize != 0:
		return nil, "", fmt.Errorf("fp8 with group size %d: mk executes per-tensor fp8 scales only", firstPositive(qc.GroupSize, qc.BlockSize))
	case qc.ScaleFormat != "":
		return nil, "", fmt.Errorf("fp8 with scale format %q: no mk loader reads fp8 scale formats", qc.ScaleFormat)
	}
	return &QuantSpec{Method: "fp8", DataFormat: "e4m3"}, DTypeFP8E4M3, nil
}

// parseActivation maps an mk or transformers activation name to an ActKind.
// Empty means silu.
func parseActivation(s string) (ActKind, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "silu", "swish":
		return ActSiLU, nil
	case "gelu_tanh", "gelu_pytorch_tanh", "gelu_new":
		return ActGELUTanh, nil
	case "gelu":
		return "", errors.New(`activation "gelu" (exact, erf form) is not implemented; mk implements gelu_tanh`)
	default:
		return "", fmt.Errorf("unsupported activation %q", s)
	}
}

// PopulateLayers synthesizes the per-layer schedule if Layers is empty.
func (t *Topology) PopulateLayers() {
	t.populateLayersWithTypes(nil)
}

func (t *Topology) populateLayersWithTypes(layerTypes []string) {
	if len(t.Layers) > 0 || t.NumLayers <= 0 {
		return
	}
	t.Layers = make([]LayerSpec, t.NumLayers)
	for i := 0; i < t.NumLayers; i++ {
		attn := AttnFull
		if i < len(layerTypes) {
			lt := strings.ToLower(layerTypes[i])
			if strings.Contains(lt, "sliding") {
				attn = AttnSliding
			}
		} else if t.SlidingWindow > 0 {
			if t.GlobalAttnEveryN > 0 {
				if (i+1)%t.GlobalAttnEveryN != 0 {
					attn = AttnSliding
				}
			} else {
				attn = AttnSliding
			}
		}

		ffn := FFNDense
		if t.MoE != nil && t.MoE.NumExperts > 0 && i >= t.MoE.NumDensePrefix {
			ffn = FFNMoE
		}
		t.Layers[i] = LayerSpec{
			Index: i,
			Attn:  attn,
			FFN:   ffn,
		}
	}
}

// DefaultTapLayers returns the default 3-layer hidden-state tap indices [N-3, N-2, N-1]
// used for speculative draft conditioning when NumLayers >= 3.
func (t *Topology) DefaultTapLayers() [3]int {
	if t == nil || t.NumLayers <= 1 {
		return [3]int{0, 0, 0}
	}
	if t.NumLayers == 2 {
		return [3]int{0, 1, 1}
	}
	n := t.NumLayers
	return [3]int{n - 3, n - 2, n - 1}
}

func parseEOSTokenIDs(rawMsg json.RawMessage, explicit []int32) []int32 {
	if len(explicit) > 0 {
		return append([]int32(nil), explicit...)
	}
	if len(rawMsg) == 0 {
		return nil
	}
	var single int32
	if err := json.Unmarshal(rawMsg, &single); err == nil && single != 0 {
		return []int32{single}
	}
	var multiple []int32
	if err := json.Unmarshal(rawMsg, &multiple); err == nil && len(multiple) > 0 {
		return multiple
	}
	return nil
}

// IsEOS reports whether tok is one of the topology's configured end-of-sequence token IDs.
func (t *Topology) IsEOS(tok int32) bool {
	if t == nil {
		return false
	}
	for _, id := range t.EOSTokenIDs {
		if id == tok {
			return true
		}
	}
	return false
}

// RopeInvFreq returns the HeadDim/2 rotary inverse frequencies in float32,
// applying RopeScaling as transformers does (see [rope.Scaling]). It
// refuses a scaling type package rope does not implement.
func (t *Topology) RopeInvFreq() ([]float32, error) {
	if t == nil {
		return nil, errors.New("rope: nil topology")
	}
	dim := t.HeadDim
	if dim <= 0 && t.NumAttentionHeads > 0 {
		dim = t.HiddenSize / t.NumAttentionHeads
	}
	base := t.RopeTheta
	if base == 0 {
		base = 10000
	}
	inv, err := rope.InvFreq(base, dim)
	if err != nil {
		return nil, fmt.Errorf("rope: %w", err)
	}
	if rs := t.RopeScaling; rs != nil {
		s := rope.Scaling{
			Type:                          strings.ToLower(strings.TrimSpace(firstNonEmpty(rs.RopeType, rs.Type))),
			Factor:                        rs.Factor,
			LowFreqFactor:                 rs.LowFreqFactor,
			HighFreqFactor:                rs.HighFreqFactor,
			OriginalMaxPositionEmbeddings: rs.OriginalMaxPositionEmbeddings,
		}
		if err := s.Apply(inv); err != nil {
			return nil, fmt.Errorf("rope: %w", err)
		}
	}
	return inv, nil
}

// Validate checks structural, GQA, sharding, and block-32 MXFP8 hardware alignment invariants.
func (t *Topology) Validate() error {
	if t == nil {
		return errors.New("nil topology")
	}
	if t.HiddenSize <= 0 {
		return fmt.Errorf("hidden_size must be positive, got %d", t.HiddenSize)
	}
	if t.IntermediateSize <= 0 {
		return fmt.Errorf("intermediate_size must be positive, got %d", t.IntermediateSize)
	}
	if t.NumLayers <= 0 {
		return fmt.Errorf("num_layers must be positive, got %d", t.NumLayers)
	}
	if t.NumAttentionHeads <= 0 {
		return fmt.Errorf("num_attention_heads must be positive, got %d", t.NumAttentionHeads)
	}
	if t.NumKeyValueHeads <= 0 {
		return fmt.Errorf("num_key_value_heads must be positive, got %d", t.NumKeyValueHeads)
	}
	if t.NumKeyValueHeads > t.NumAttentionHeads || t.NumAttentionHeads%t.NumKeyValueHeads != 0 {
		return fmt.Errorf("num_attention_heads (%d) must be a positive multiple of num_key_value_heads (%d)",
			t.NumAttentionHeads, t.NumKeyValueHeads)
	}
	if t.HeadDim <= 0 {
		return fmt.Errorf("head_dim must be positive, got %d", t.HeadDim)
	}
	if t.VocabSize <= 0 {
		return fmt.Errorf("vocab_size must be positive, got %d", t.VocabSize)
	}
	if t.SlidingWindow < 0 {
		return fmt.Errorf("sliding_window must be non-negative, got %d", t.SlidingWindow)
	}
	if t.GlobalAttnEveryN < 0 {
		return fmt.Errorf("global_attn_every_n must be non-negative, got %d", t.GlobalAttnEveryN)
	}
	if t.GlobalAttnEveryN > 0 && t.SlidingWindow <= 0 {
		return fmt.Errorf("global_attn_every_n (%d) requires positive sliding_window (%d)",
			t.GlobalAttnEveryN, t.SlidingWindow)
	}

	if len(t.Layers) == 0 {
		t.PopulateLayers()
	}
	if len(t.Layers) != t.NumLayers {
		return fmt.Errorf("layers count (%d) does not match num_layers (%d)", len(t.Layers), t.NumLayers)
	}

	for i, l := range t.Layers {
		if l.Index != i {
			return fmt.Errorf("layer %d has mismatched index %d", i, l.Index)
		}
		if l.Attn != AttnFull && l.Attn != AttnSliding {
			return fmt.Errorf("layer %d has invalid attention kind %q", i, l.Attn)
		}
		if l.Attn == AttnSliding && t.SlidingWindow <= 0 {
			return fmt.Errorf("layer %d uses sliding attention but sliding_window is %d", i, t.SlidingWindow)
		}
		if l.FFN != FFNDense && l.FFN != FFNMoE {
			return fmt.Errorf("layer %d has invalid ffn kind %q", i, l.FFN)
		}
		if l.FFN == FFNMoE && t.MoE == nil {
			return fmt.Errorf("layer %d uses moe ffn but moe spec is nil", i)
		}
	}

	if t.MoE != nil {
		if t.MoE.NumExperts <= 0 {
			return fmt.Errorf("moe.num_experts must be positive, got %d", t.MoE.NumExperts)
		}
		if t.MoE.TopK <= 0 || t.MoE.TopK > t.MoE.NumExperts {
			return fmt.Errorf("moe.top_k (%d) must be in [1, %d]", t.MoE.TopK, t.MoE.NumExperts)
		}
		if t.MoE.ExpertInterSize <= 0 {
			return fmt.Errorf("moe.expert_inter_size must be positive, got %d", t.MoE.ExpertInterSize)
		}
		if t.MoE.NumSharedExperts < 0 {
			return fmt.Errorf("moe.num_shared_experts must be non-negative, got %d", t.MoE.NumSharedExperts)
		}
		if t.MoE.NumDensePrefix < 0 || t.MoE.NumDensePrefix > t.NumLayers {
			return fmt.Errorf("moe.num_dense_prefix (%d) out of range [0, %d]", t.MoE.NumDensePrefix, t.NumLayers)
		}
		if t.MoE.Score != ScoreSoftmax && t.MoE.Score != ScoreSigmoid {
			return fmt.Errorf("moe.score %q must be %q or %q", t.MoE.Score, ScoreSoftmax, ScoreSigmoid)
		}
	}

	if err := t.validateQuant(); err != nil {
		return err
	}
	switch t.ComputeDType {
	case "", DTypeBF16:
	case DTypeF32:
		if t.DType != DTypeBF16 {
			return fmt.Errorf("compute_dtype f32 needs dtype bf16, got %q", t.DType)
		}
	default:
		return fmt.Errorf("unsupported compute_dtype %q: want bf16 or f32", t.ComputeDType)
	}
	switch t.KVDType {
	case "", DTypeBF16:
	case DTypeF32:
		if t.ComputeDType != DTypeF32 {
			return errors.New("kv_dtype f32 needs compute_dtype f32")
		}
	case DTypeFP8E4M3:
		if t.HeadDim%32 != 0 {
			return fmt.Errorf("kv_dtype fp8_e4m3 needs head_dim (%d) divisible by 32", t.HeadDim)
		}
	default:
		return fmt.Errorf("unsupported kv_dtype %q: want bf16, f32 or fp8_e4m3", t.KVDType)
	}
	isMXFP8 := t.DType == DTypeMXFP8 || (t.Quant != nil && strings.EqualFold(t.Quant.Method, "mxfp8"))
	if isMXFP8 {
		if t.Quant != nil && t.Quant.BlockSize != 0 && t.Quant.BlockSize != 32 {
			return fmt.Errorf("mxfp8 requires block_size 32, got %d", t.Quant.BlockSize)
		}
		if t.HiddenSize%32 != 0 {
			return fmt.Errorf("mxfp8 requires hidden_size (%d) to be divisible by 32", t.HiddenSize)
		}
		if t.IntermediateSize%32 != 0 {
			return fmt.Errorf("mxfp8 requires intermediate_size (%d) to be divisible by 32", t.IntermediateSize)
		}
		qDim := t.NumAttentionHeads * t.HeadDim
		if qDim%32 != 0 {
			return fmt.Errorf("mxfp8 requires attention projection dim (%d) to be divisible by 32", qDim)
		}
		if t.MoE != nil && t.MoE.ExpertInterSize%32 != 0 {
			return fmt.Errorf("mxfp8 requires moe.expert_inter_size (%d) to be divisible by 32", t.MoE.ExpertInterSize)
		}
	}

	if t.Draft != nil {
		if t.Draft.NumDraftTokens <= 0 {
			return fmt.Errorf("draft.num_draft_tokens must be positive, got %d", t.Draft.NumDraftTokens)
		}
		for _, tap := range t.Draft.TapLayers {
			if tap < 0 || tap >= t.NumLayers {
				return fmt.Errorf("draft tap layer %d out of range [0, %d)", tap, t.NumLayers)
			}
		}
	}

	return nil
}

// NumSlidingLayers returns the number of layers configured with AttnSliding.
func (t *Topology) NumSlidingLayers() int {
	n := 0
	for _, l := range t.Layers {
		if l.Attn == AttnSliding {
			n++
		}
	}
	return n
}

// NumFullLayers returns the number of layers configured with AttnFull.
func (t *Topology) NumFullLayers() int {
	n := 0
	for _, l := range t.Layers {
		if l.Attn == AttnFull {
			n++
		}
	}
	return n
}

// NumDenseLayers returns the number of layers configured with FFNDense.
func (t *Topology) NumDenseLayers() int {
	n := 0
	for _, l := range t.Layers {
		if l.FFN == FFNDense {
			n++
		}
	}
	return n
}

// NumMoELayers returns the number of layers configured with FFNMoE.
func (t *Topology) NumMoELayers() int {
	n := 0
	for _, l := range t.Layers {
		if l.FFN == FFNMoE {
			n++
		}
	}
	return n
}

// ExpectedTensors enumerates all expected weight and block-scale tensors for rank epRank
// of epDegree. Routed experts are filtered to the contiguous partition
// [epRank*(NumExperts/epDegree), (epRank+1)*(NumExperts/epDegree)). When the topology uses
// MXFP8, each quantized linear projection is accompanied by a .weight_scale [N, K/32] tensor.
func (t *Topology) ExpectedTensors(epRank, epDegree int) ([]TensorSpec, error) {
	if err := t.Validate(); err != nil {
		return nil, err
	}
	shard := ShardSpec{EPRank: epRank, EPDegree: epDegree}
	if err := shard.Validate(t); err != nil {
		return nil, err
	}

	isMXFP8 := t.DType == DTypeMXFP8 || (t.Quant != nil && strings.EqualFold(t.Quant.Method, "mxfp8"))
	linearDType := t.DType
	if linearDType == "" {
		linearDType = DTypeBF16
	}
	nonQuantDType := DTypeBF16
	if t.DType == DTypeF32 {
		nonQuantDType = DTypeF32
	}

	var specs []TensorSpec

	addNonQuant := func(name string, shape []int, layer int) {
		elems := int64(1)
		for _, d := range shape {
			elems *= int64(d)
		}
		specs = append(specs, TensorSpec{
			Name:       name,
			Shape:      shape,
			DType:      nonQuantDType,
			Layer:      layer,
			Expert:     -1,
			IsScale:    false,
			Replicated: true,
			Bytes:      elems * nonQuantDType.BytesPerElem(),
		})
	}

	addLinear := func(prefix string, outDim, inDim, layer, expert int, replicated bool) {
		wBytes := int64(outDim) * int64(inDim) * linearDType.BytesPerElem()
		specs = append(specs, TensorSpec{
			Name:       prefix + ".weight",
			Shape:      []int{outDim, inDim},
			DType:      linearDType,
			Layer:      layer,
			Expert:     expert,
			IsScale:    false,
			Replicated: replicated,
			Bytes:      wBytes,
		})
		if isMXFP8 {
			scaleCols := inDim / 32
			specs = append(specs, TensorSpec{
				Name:       prefix + ".weight_scale",
				Shape:      []int{outDim, scaleCols},
				DType:      DTypeMXFP8,
				Layer:      layer,
				Expert:     expert,
				IsScale:    true,
				Replicated: replicated,
				Bytes:      int64(outDim) * int64(scaleCols),
			})
		}
	}

	// Token embedding table (replicated).
	addNonQuant("model.embed_tokens.weight", []int{t.VocabSize, t.HiddenSize}, -1)

	qDim := t.NumAttentionHeads * t.HeadDim
	kvDim := t.NumKeyValueHeads * t.HeadDim

	var expStart, expEnd int
	if t.MoE != nil {
		var err error
		expStart, expEnd, err = shard.ExpertRange(t.MoE.NumExperts)
		if err != nil {
			return nil, err
		}
	}

	for _, layer := range t.Layers {
		l := layer.Index
		p := fmt.Sprintf("model.layers.%d", l)

		addNonQuant(p+".input_layernorm.weight", []int{t.HiddenSize}, l)
		addLinear(p+".self_attn.q_proj", qDim, t.HiddenSize, l, -1, true)
		addLinear(p+".self_attn.k_proj", kvDim, t.HiddenSize, l, -1, true)
		addLinear(p+".self_attn.v_proj", kvDim, t.HiddenSize, l, -1, true)
		addLinear(p+".self_attn.o_proj", t.HiddenSize, qDim, l, -1, true)
		addNonQuant(p+".post_attention_layernorm.weight", []int{t.HiddenSize}, l)

		if layer.FFN == FFNDense {
			addLinear(p+".mlp.gate_proj", t.IntermediateSize, t.HiddenSize, l, -1, true)
			addLinear(p+".mlp.up_proj", t.IntermediateSize, t.HiddenSize, l, -1, true)
			addLinear(p+".mlp.down_proj", t.HiddenSize, t.IntermediateSize, l, -1, true)
		} else if t.MoE != nil {
			addNonQuant(p+".mlp.gate.weight", []int{t.MoE.NumExperts, t.HiddenSize}, l)
			if t.MoE.NumSharedExperts > 0 {
				sharedInter := t.MoE.NumSharedExperts * t.MoE.ExpertInterSize
				addLinear(p+".mlp.shared_experts.gate_proj", sharedInter, t.HiddenSize, l, -1, true)
				addLinear(p+".mlp.shared_experts.up_proj", sharedInter, t.HiddenSize, l, -1, true)
				addLinear(p+".mlp.shared_experts.down_proj", t.HiddenSize, sharedInter, l, -1, true)
			}
			for e := expStart; e < expEnd; e++ {
				ep := fmt.Sprintf("%s.mlp.experts.%d", p, e)
				addLinear(ep+".gate_proj", t.MoE.ExpertInterSize, t.HiddenSize, l, e, false)
				addLinear(ep+".up_proj", t.MoE.ExpertInterSize, t.HiddenSize, l, e, false)
				addLinear(ep+".down_proj", t.HiddenSize, t.MoE.ExpertInterSize, l, e, false)
			}
		}
	}

	addNonQuant("model.norm.weight", []int{t.HiddenSize}, -1)
	if !t.TieWordEmbeddings {
		addNonQuant("lm_head.weight", []int{t.VocabSize, t.HiddenSize}, -1)
	}

	return specs, nil
}

// EstimateFootprint computes parameter counts, replicated vs routed weight bytes, block-scale
// bytes, hybrid KV cache bytes (using SlidingWindow for AttnSliding layers and seqLen for
// AttnFull layers), and per-rank HBM fit.
func (t *Topology) EstimateFootprint(dtype DType, epDegree, batchSize, seqLen int, hbmBudgetBytes int64) FootprintReport {
	if dtype == "" {
		dtype = t.DType
	}
	if dtype == "" {
		dtype = DTypeBF16
	}
	if epDegree <= 0 {
		epDegree = 1
	}
	if batchSize <= 0 {
		batchSize = 1
	}
	if seqLen <= 0 {
		seqLen = t.MaxSeqLen
		if seqLen <= 0 {
			seqLen = 4096
		}
	}
	if len(t.Layers) == 0 && t.NumLayers > 0 {
		t.PopulateLayers()
	}

	nonQuantElemBytes := int64(2)
	if dtype == DTypeF32 {
		nonQuantElemBytes = 4
	}
	linearElemBytes := dtype.BytesPerElem()
	isBlockScaled := dtype.IsBlockScaled()

	// Embeddings + final norm + output head (replicated, non-quantized).
	embedParams := int64(t.VocabSize) * int64(t.HiddenSize)
	if !t.TieWordEmbeddings {
		embedParams *= 2
	}
	normParams := int64(2*len(t.Layers)+1) * int64(t.HiddenSize)

	qDim := int64(t.NumAttentionHeads) * int64(t.HeadDim)
	kvDim := int64(t.NumKeyValueHeads) * int64(t.HeadDim)
	attnLinearPerLayer := 2*qDim*int64(t.HiddenSize) + 2*kvDim*int64(t.HiddenSize)

	var (
		replicatedLinearParams int64
		routerGateParams       int64
		routedParamsTotal      int64
		activeRoutedPerTok     int64
	)

	for _, layer := range t.Layers {
		replicatedLinearParams += attnLinearPerLayer
		if layer.FFN == FFNDense {
			replicatedLinearParams += 3 * int64(t.HiddenSize) * int64(t.IntermediateSize)
		} else if t.MoE != nil {
			routerGateParams += int64(t.MoE.NumExperts) * int64(t.HiddenSize)
			if t.MoE.NumSharedExperts > 0 {
				sharedInter := int64(t.MoE.NumSharedExperts) * int64(t.MoE.ExpertInterSize)
				replicatedLinearParams += 3 * int64(t.HiddenSize) * sharedInter
			}
			expertParams := 3 * int64(t.HiddenSize) * int64(t.MoE.ExpertInterSize)
			routedParamsTotal += int64(t.MoE.NumExperts) * expertParams
			activeRoutedPerTok += int64(t.MoE.TopK) * expertParams
		}
	}

	if t.Draft != nil {
		draftH := int64(t.Draft.HiddenSize)
		if draftH <= 0 {
			draftH = int64(t.HiddenSize)
		}
		draftL := int64(t.Draft.NumLayers)
		if draftL <= 0 {
			draftL = 1
		}
		// Fusion projection [HiddenSize, 3*HiddenSize] + draft transformer block(s).
		replicatedLinearParams += 3*int64(t.HiddenSize)*draftH + draftL*(attnLinearPerLayer+3*draftH*int64(t.IntermediateSize))
	}

	replicatedNonQuantParams := embedParams + normParams + routerGateParams
	replicatedParams := replicatedNonQuantParams + replicatedLinearParams
	totalParams := replicatedParams + routedParamsTotal
	activeParamsPerTok := replicatedParams + activeRoutedPerTok
	routedParamsPerRank := routedParamsTotal / int64(epDegree)

	replicatedBytes := replicatedNonQuantParams*nonQuantElemBytes + replicatedLinearParams*linearElemBytes
	routedBytesPerRank := routedParamsPerRank * linearElemBytes

	var scaleBytesPerRank int64
	if isBlockScaled {
		blockSize := int64(32)
		if t.Quant != nil && t.Quant.BlockSize > 0 {
			blockSize = int64(t.Quant.BlockSize)
		}
		scaleBytesPerRank = (replicatedLinearParams + routedParamsPerRank) / blockSize
	}

	weightBytesPerRank := replicatedBytes + routedBytesPerRank + scaleBytesPerRank

	// Hybrid KV cache: 2 tensors (K and V) * batchSize * tokens * NumKeyValueHeads * HeadDim
	// elements of the effective KV dtype.
	kvDType := t.EffectiveKVDType()
	kvPerTokenPerLayer := kvCacheBytes(2*int64(batchSize)*kvDim, kvDType)

	var kvSlidingBytes, kvFullBytes int64
	for _, layer := range t.Layers {
		if layer.Attn == AttnSliding && t.SlidingWindow > 0 {
			effSeq := seqLen
			if t.SlidingWindow < effSeq {
				effSeq = t.SlidingWindow
			}
			kvSlidingBytes += int64(effSeq) * kvPerTokenPerLayer
		} else {
			kvFullBytes += int64(seqLen) * kvPerTokenPerLayer
		}
	}
	kvTotalBytes := kvSlidingBytes + kvFullBytes
	kvDenseEqBytes := int64(len(t.Layers)) * int64(seqLen) * kvPerTokenPerLayer

	totalBytesPerRank := weightBytesPerRank + kvTotalBytes
	var headroom int64
	fits := true
	var utilPct float64
	if hbmBudgetBytes > 0 {
		headroom = hbmBudgetBytes - totalBytesPerRank
		fits = totalBytesPerRank <= hbmBudgetBytes
		utilPct = float64(totalBytesPerRank) * 100.0 / float64(hbmBudgetBytes)
	}

	return FootprintReport{
		DType:               dtype,
		EPDegree:            epDegree,
		BatchSize:           batchSize,
		SeqLen:              seqLen,
		TotalParams:         totalParams,
		ActiveParamsPerTok:  activeParamsPerTok,
		ReplicatedParams:    replicatedParams,
		RoutedParamsTotal:   routedParamsTotal,
		RoutedParamsPerRank: routedParamsPerRank,
		ReplicatedBytes:     replicatedBytes,
		RoutedBytesPerRank:  routedBytesPerRank,
		ScaleBytesPerRank:   scaleBytesPerRank,
		WeightBytesPerRank:  weightBytesPerRank,
		KVCacheSlidingBytes: kvSlidingBytes,
		KVCacheFullBytes:    kvFullBytes,
		KVCacheBytes:        kvTotalBytes,
		KVDType:             kvDType,
		KVCacheDenseEqBytes: kvDenseEqBytes,
		TotalBytesPerRank:   totalBytesPerRank,
		HBMBudgetBytes:      hbmBudgetBytes,
		HeadroomBytes:       headroom,
		FitsInHBM:           fits,
		UtilizationPct:      utilPct,
	}
}

// LoadTopologyFile reads and parses a topology JSON or model config.json file from disk.
func LoadTopologyFile(path string) (*Topology, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open topology config %s: %w", path, err)
	}
	defer f.Close()
	return ParseTopologyJSON(f)
}

// PresetTopology returns a clean, model-agnostic structural topology preset by name
// ("small", "medium", or "extended").
func PresetTopology(name string) (*Topology, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "", "small", "tiny", "default":
		t := &Topology{
			HiddenSize:        256,
			IntermediateSize:  1024,
			NumLayers:         4,
			NumAttentionHeads: 8,
			NumKeyValueHeads:  2,
			HeadDim:           32,
			VocabSize:         4096,
			MaxSeqLen:         4096,
			RopeTheta:         10000.0,
			NormEps:           1e-5,
			DType:             DTypeMXFP8,
			Activation:        ActSiLU,
			SlidingWindow:     512,
			GlobalAttnEveryN:  2,
			MoE: &MoESpec{
				NumExperts:       8,
				TopK:             2,
				NumSharedExperts: 1,
				ExpertInterSize:  256,
				NumDensePrefix:   1,
				Score:            ScoreSigmoid,
				RouteNorm:        true,
				RouteScale:       1.0,
			},
			Quant: &QuantSpec{
				Method:      "mxfp8",
				BlockSize:   32,
				DataFormat:  "e4m3",
				ScaleFormat: "ue8m0",
			},
			Draft: &DraftSpec{
				NumDraftTokens: 3,
				TapLayers:      []int{1, 2, 3},
				HiddenSize:     256,
				NumLayers:      1,
			},
		}
		t.PopulateLayers()
		return t, nil

	case "medium":
		t := &Topology{
			HiddenSize:        2048,
			IntermediateSize:  8192,
			NumLayers:         24,
			NumAttentionHeads: 32,
			NumKeyValueHeads:  8,
			HeadDim:           64,
			VocabSize:         65536,
			MaxSeqLen:         32768,
			RopeTheta:         500000.0,
			NormEps:           1e-5,
			DType:             DTypeMXFP8,
			Activation:        ActSiLU,
			SlidingWindow:     4096,
			GlobalAttnEveryN:  4,
			MoE: &MoESpec{
				NumExperts:       64,
				TopK:             4,
				NumSharedExperts: 1,
				ExpertInterSize:  1024,
				NumDensePrefix:   2,
				Score:            ScoreSigmoid,
				RouteNorm:        true,
				RouteScale:       1.0,
			},
			Quant: &QuantSpec{
				Method:      "mxfp8",
				BlockSize:   32,
				DataFormat:  "e4m3",
				ScaleFormat: "ue8m0",
			},
			Draft: &DraftSpec{
				NumDraftTokens: 3,
				TapLayers:      []int{21, 22, 23},
				HiddenSize:     2048,
				NumLayers:      1,
			},
		}
		t.PopulateLayers()
		return t, nil

	case "extended", "large":
		t := &Topology{
			HiddenSize:        3072,
			IntermediateSize:  12288,
			NumLayers:         56,
			NumAttentionHeads: 48,
			NumKeyValueHeads:  8,
			HeadDim:           64,
			VocabSize:         131072,
			MaxSeqLen:         131072,
			RopeTheta:         1000000.0,
			NormEps:           1e-5,
			DType:             DTypeMXFP8,
			Activation:        ActSiLU,
			SlidingWindow:     4096,
			GlobalAttnEveryN:  4,
			MoE: &MoESpec{
				NumExperts:       256,
				TopK:             4,
				NumSharedExperts: 1,
				ExpertInterSize:  1536,
				NumDensePrefix:   4,
				Score:            ScoreSigmoid,
				RouteNorm:        true,
				RouteScale:       1.0,
			},
			Quant: &QuantSpec{
				Method:      "mxfp8",
				BlockSize:   32,
				DataFormat:  "e4m3",
				ScaleFormat: "ue8m0",
			},
			Draft: &DraftSpec{
				NumDraftTokens: 3,
				TapLayers:      []int{53, 54, 55},
				HiddenSize:     3072,
				NumLayers:      1,
			},
		}
		t.PopulateLayers()
		return t, nil

	default:
		return nil, fmt.Errorf("unknown topology preset %q (want small, medium, or extended)", name)
	}
}

// ResolveTopology loads a topology from configPath when non-empty, or falls back to
// PresetTopology(preset).
func ResolveTopology(configPath, preset string) (*Topology, error) {
	if strings.TrimSpace(configPath) != "" {
		return LoadTopologyFile(configPath)
	}
	return PresetTopology(preset)
}

func firstPositive(vals ...int) int {
	for _, v := range vals {
		if v > 0 {
			return v
		}
	}
	return 0
}

func firstPositiveFloat(vals ...float64) float64 {
	for _, v := range vals {
		if v > 0 {
			return v
		}
	}
	return 0
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}

// validateQuant checks that dtype and quant agree: mxfp8 storage is
// quant.method mxfp8 with e4m3 data and ue8m0 scales on 32-element blocks,
// and fp8_e4m3 storage is quant.method fp8.
func (t *Topology) validateQuant() error {
	switch {
	case t.DType != "" && t.DType != DTypeBF16 && t.DType != DTypeF32 && t.DType != DTypeFP8E4M3 && t.DType != DTypeMXFP8:
		return fmt.Errorf("unsupported dtype %q", t.DType)
	case t.Quant == nil:
		if t.DType == DTypeFP8E4M3 {
			return errors.New("dtype fp8_e4m3 needs quant.method fp8")
		}
		return nil
	}
	q := t.Quant
	switch strings.ToLower(q.Method) {
	case "mxfp8":
		if t.DType != DTypeMXFP8 {
			return fmt.Errorf("dtype %q contradicts quant.method mxfp8", t.DType)
		}
		if f := strings.ToLower(q.DataFormat); f != "" && f != "e4m3" {
			return fmt.Errorf("quant.data_format %q: mxfp8 stores e4m3", q.DataFormat)
		}
		if f := strings.ToLower(q.ScaleFormat); f != "" && f != "ue8m0" && f != "e8m0" {
			return fmt.Errorf("quant.scale_format %q: mxfp8 scales are ue8m0", q.ScaleFormat)
		}
	case "fp8":
		if t.DType != DTypeFP8E4M3 {
			return fmt.Errorf("dtype %q contradicts quant.method fp8", t.DType)
		}
		if f := strings.ToLower(q.DataFormat); f != "" && f != "e4m3" && f != "float8_e4m3fn" {
			return fmt.Errorf("quant.data_format %q: fp8 stores e4m3", q.DataFormat)
		}
		if q.ScaleFormat != "" {
			return fmt.Errorf("quant.scale_format %q: no mk loader reads fp8 scale formats", q.ScaleFormat)
		}
		if q.BlockSize != 0 {
			return fmt.Errorf("quant.block_size %d: mk executes per-tensor fp8 scales only", q.BlockSize)
		}
	default:
		return fmt.Errorf("unsupported quant.method %q", q.Method)
	}
	return nil
}

// EffectiveKVDType returns the dtype the KV cache is held in: kv_dtype,
// or else the compute dtype, bf16 unless compute_dtype is f32.
func (t *Topology) EffectiveKVDType() DType {
	if t.KVDType != "" {
		return t.KVDType
	}
	if t.ComputeDType == DTypeF32 {
		return DTypeF32
	}
	return DTypeBF16
}

// kvCacheBytes returns the bytes that elems KV cache elements of dtype dt
// occupy, for dt a KV dtype Topology.Validate accepts. fp8_e4m3 KV holds
// one byte per element and a ue8m0 scale byte per 32-element block.
func kvCacheBytes(elems int64, dt DType) int64 {
	switch dt {
	case DTypeF32:
		return 4 * elems
	case DTypeFP8E4M3:
		return elems + (elems+31)/32
	default:
		return 2 * elems
	}
}

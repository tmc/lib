package afmoe

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

const (
	// mxfp8BlockSize is the OCP Microscaling Formats (MX) v1.0 block size:
	// 32 E4M3 elements share one E8M0 power-of-two scale byte.
	mxfp8BlockSize = 32

	// afmoeHBM3eCapacityBytes is a single-device 288 GiB HBM3e capacity budget.
	gb300HBMBytes int64 = 288 * 1024 * 1024 * 1024

	// fp8E4M3MaxFinite is the largest finite normal number in OCP FP8 E4M3
	// (exponent=15, bias=7 -> 2^8 = 256, mantissa=6/8 = 0.75 -> 256 * 1.75 = 448).
	fp8E4M3MaxFinite float32 = 448.0

	// afmoeEP4Degree is the NVLink expert-parallel degree for 128 routed experts
	// (32 experts per rank across 4 ranks).
	afmoeEP4Degree = 4

	// afmoeEP4ExpertsPerRank is the number of routed experts owned by each EP4 rank.
	afmoeEP4ExpertsPerRank = 32
)

// AfmoeScaleProfile identifies an AFMoE model scale profile.
type AfmoeScaleProfile string

const (
	AfmoeProfileMini     AfmoeScaleProfile = "trinity-mini"
	AfmoeProfileExtended AfmoeScaleProfile = "afmoe-extended"
)

// IsMini reports whether p is the 32-layer Trinity-Mini profile.
func (p AfmoeScaleProfile) IsMini() bool {
	return p == AfmoeProfileMini
}

// IsExtended reports whether p is a scaled multi-GPU / quantized AFMoE profile.
func (p AfmoeScaleProfile) IsExtended() bool {
	return p == AfmoeProfileExtended
}

// AfmoeQuantConfig describes optional FP8 or OCP MXFP8 weight quantization in
// an AFMoE checkpoint config.json.
type AfmoeQuantConfig struct {
	QuantMethod string `json:"quant_method"`
	BlockSize   int    `json:"block_size"`
	DataFormat  string `json:"data_format,omitempty"`
	ScaleFormat string `json:"scale_format,omitempty"`
}

// ScaleProfile returns the AFMoE scale profile for c.
func (c *afmoeConfig) ScaleProfile() AfmoeScaleProfile {
	if c != nil && c.NumHiddenLayers == 32 && c.HiddenSize == 2048 {
		return AfmoeProfileMini
	}
	return AfmoeProfileExtended
}

// PreNormTapLayers returns the final 3 decoder layer indices ([N-3, N-2, N-1])
// whose pre-norm hidden states feed multi-layer speculative drafter tap heads.
func (c *afmoeConfig) PreNormTapLayers() [3]int {
	if c == nil || c.NumHiddenLayers < 3 {
		return [3]int{0, 0, 0}
	}
	n := c.NumHiddenLayers
	return [3]int{n - 3, n - 2, n - 1}
}

// NewTrinityMiniConfig returns the 32-layer Trinity-Mini configuration.
func NewTrinityMiniConfig() *afmoeConfig {
	cfg := &afmoeConfig{
		ModelConfig: ModelConfig{
			ModelType:         "afmoe",
			HiddenSize:        2048,
			IntermediateSize:  6144,
			NumHiddenLayers:   32,
			NumAttentionHeads: 32,
			NumKeyValueHeads:  4,
			ExplicitHeadDim:   128,
			VocabSize:         200192,
			MaxSeqLen:         131072,
			RopeTheta:         10000,
			RmsNormEps:        1e-5,
		},
		DType:                  "bfloat16",
		SlidingWindow:          2048,
		GlobalAttnEveryNLayers: 4,
		NumDenseLayers:         2,
		MoEIntermediateSize:    1024,
		NumExperts:             128,
		NumExpertsPerTok:       8,
		NumSharedExperts:       1,
		NumExpertGroups:        1,
		NumLimitedGroups:       1,
		NGroup:                 1,
		TopKGroup:              1,
		MupEnabled:             true,
		RouteNorm:              true,
		RouteScale:             2.826,
		ScoreFunc:              "sigmoid",
		HiddenAct:              "silu",
	}
	cfg.LayerTypes = makeAfmoeLayerTypes(cfg.NumHiddenLayers, cfg.GlobalAttnEveryNLayers)
	return cfg
}

// NewAfmoeExtendedConfig constructs a parameterized AFMoE configuration for
// multi-GPU EP4 and FP8/MXFP8 quantization testing and capacity planning.
func NewAfmoeExtendedConfig(numLayers, hidden, inter, moeInter, heads, kvHeads int, dtype string) *afmoeConfig {
	if dtype == "" {
		dtype = "mxfp8"
	}
	cfg := &afmoeConfig{
		ModelConfig: ModelConfig{
			ModelType:         "afmoe",
			HiddenSize:        hidden,
			IntermediateSize:  inter,
			NumHiddenLayers:   numLayers,
			NumAttentionHeads: heads,
			NumKeyValueHeads:  kvHeads,
			ExplicitHeadDim:   128,
			VocabSize:         200192,
			MaxSeqLen:         131072,
			RopeTheta:         10000,
			RmsNormEps:        1e-5,
		},
		DType:                  dtype,
		SlidingWindow:          2048,
		GlobalAttnEveryNLayers: 4,
		NumDenseLayers:         2,
		MoEIntermediateSize:    moeInter,
		NumExperts:             128,
		NumExpertsPerTok:       8,
		NumSharedExperts:       1,
		NumExpertGroups:        1,
		NumLimitedGroups:       1,
		NGroup:                 1,
		TopKGroup:              1,
		MupEnabled:             true,
		RouteNorm:              true,
		RouteScale:             2.826,
		ScoreFunc:              "sigmoid",
		HiddenAct:              "silu",
	}
	cfg.LayerTypes = makeAfmoeLayerTypes(cfg.NumHiddenLayers, cfg.GlobalAttnEveryNLayers)
	return cfg
}

func makeAfmoeLayerTypes(numLayers, globalEvery int) []string {
	if numLayers <= 0 || globalEvery <= 0 {
		return nil
	}
	out := make([]string, numLayers)
	for i := range numLayers {
		if (i+1)%globalEvery == 0 {
			out[i] = "full_attention"
		} else {
			out[i] = "sliding_attention"
		}
	}
	return out
}

// ParseAfmoeConfigAny parses an AFMoE configuration along with optional
// FP8, OCP MXFP8 or OCP MXFP4 quantization metadata.
func ParseAfmoeConfigAny(data []byte) (*afmoeConfig, *AfmoeQuantConfig, error) {
	return parseAfmoeConfigAny(data)
}

func parseAfmoeConfigAny(data []byte) (*afmoeConfig, *AfmoeQuantConfig, error) {
	var c afmoeConfig
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, nil, fmt.Errorf("afmoe config any: %w", err)
	}
	var extra map[string]json.RawMessage
	if err := json.Unmarshal(data, &extra); err != nil {
		return nil, nil, fmt.Errorf("afmoe config any: %w", err)
	}
	if c.ModelType != "afmoe" || c.HiddenAct != "silu" || c.TieWordEmbeddings || c.AttentionDropout != 0 {
		return nil, nil, fmt.Errorf("afmoe config any: requires untied afmoe with silu and no dropout")
	}
	switch c.DType {
	case "bfloat16", "float32", "fp8", "mxfp8", "mxfp4":
	default:
		return nil, nil, fmt.Errorf("afmoe config any: unsupported dtype %q", c.DType)
	}
	if raw, ok := extra["rope_scaling"]; ok && string(raw) != "null" {
		return nil, nil, fmt.Errorf("afmoe config any: scaled RoPE is not supported")
	}
	for _, key := range []string{"attention_bias", "mlp_bias"} {
		if raw, ok := extra[key]; ok && string(raw) != "false" {
			return nil, nil, fmt.Errorf("afmoe config any: unsupported %s", key)
		}
	}

	var qcfg *AfmoeQuantConfig
	if raw, ok := extra["quantization_config"]; ok && string(raw) != "null" {
		var parsed AfmoeQuantConfig
		if err := json.Unmarshal(raw, &parsed); err != nil {
			return nil, nil, fmt.Errorf("afmoe config any: invalid quantization_config: %w", err)
		}
		switch parsed.QuantMethod {
		case "mxfp8":
			if parsed.BlockSize == 0 {
				parsed.BlockSize = mxfp8BlockSize
			}
			if parsed.BlockSize != mxfp8BlockSize {
				return nil, nil, fmt.Errorf("afmoe config any: mxfp8 requires block_size=%d, got %d", mxfp8BlockSize, parsed.BlockSize)
			}
			if parsed.DataFormat == "" {
				parsed.DataFormat = "e4m3"
			}
			if parsed.ScaleFormat == "" {
				parsed.ScaleFormat = "e8m0"
			}
		case "mxfp4":
			if parsed.BlockSize == 0 {
				parsed.BlockSize = mxfp8BlockSize
			}
			if parsed.BlockSize != mxfp8BlockSize {
				return nil, nil, fmt.Errorf("afmoe config any: mxfp4 requires block_size=%d, got %d", mxfp8BlockSize, parsed.BlockSize)
			}
			if parsed.DataFormat == "" {
				parsed.DataFormat = "e2m1"
			}
			if parsed.ScaleFormat == "" {
				parsed.ScaleFormat = "e8m0"
			}
		case "fp8":
			if parsed.BlockSize < 0 {
				return nil, nil, fmt.Errorf("afmoe config any: invalid fp8 block_size %d", parsed.BlockSize)
			}
			if parsed.DataFormat == "" {
				parsed.DataFormat = "e4m3"
			}
		default:
			return nil, nil, fmt.Errorf("afmoe config any: unsupported quant_method %q", parsed.QuantMethod)
		}
		qcfg = &parsed
	} else if c.DType == "mxfp8" {
		qcfg = &AfmoeQuantConfig{
			QuantMethod: "mxfp8",
			BlockSize:   mxfp8BlockSize,
			DataFormat:  "e4m3",
			ScaleFormat: "e8m0",
		}
	} else if c.DType == "mxfp4" {
		qcfg = &AfmoeQuantConfig{
			QuantMethod: "mxfp4",
			BlockSize:   mxfp8BlockSize,
			DataFormat:  "e2m1",
			ScaleFormat: "e8m0",
		}
	} else if c.DType == "fp8" {
		qcfg = &AfmoeQuantConfig{
			QuantMethod: "fp8",
			BlockSize:   0,
			DataFormat:  "e4m3",
		}
	}

	if c.MaxSeqLen <= 0 || c.RopeTheta <= 0 || c.RmsNormEps <= 0 || !c.MupEnabled {
		return nil, nil, fmt.Errorf("afmoe config any: unsupported context, RoPE, norm or muP settings")
	}
	if c.NumExperts < afmoeEP4Degree || c.NumExperts%afmoeEP4Degree != 0 || c.NumExpertsPerTok <= 0 || c.NumExpertsPerTok > c.NumExperts || c.NumSharedExperts < 1 || c.ExplicitHeadDim <= 0 || c.ExplicitHeadDim%mxfp8BlockSize != 0 || c.VocabSize <= 0 {
		return nil, nil, fmt.Errorf("afmoe config any: unsupported expert, head_dim or vocab settings")
	}
	if c.ScoreFunc != "sigmoid" || !c.RouteNorm || c.RouteScale <= 0 || !afmoeFinite(c.RouteScale) || c.NumExpertGroups < 1 || c.NumLimitedGroups < 1 || c.NGroup < 1 || c.TopKGroup < 1 {
		return nil, nil, fmt.Errorf("afmoe config any: unsupported routing settings")
	}
	if c.SlidingWindow <= 0 || c.GlobalAttnEveryNLayers <= 0 {
		return nil, nil, fmt.Errorf("afmoe config any: unsupported sliding window or global attention interval")
	}
	if c.NumHiddenLayers < c.GlobalAttnEveryNLayers || c.NumHiddenLayers%c.GlobalAttnEveryNLayers != 0 {
		return nil, nil, fmt.Errorf("afmoe config any: num_hidden_layers %d must be a positive multiple of %d", c.NumHiddenLayers, c.GlobalAttnEveryNLayers)
	}
	if c.HiddenSize < 128 || c.HiddenSize%mxfp8BlockSize != 0 {
		return nil, nil, fmt.Errorf("afmoe config any: unsupported hidden_size %d", c.HiddenSize)
	}
	if c.MoEIntermediateSize < mxfp8BlockSize || c.MoEIntermediateSize%mxfp8BlockSize != 0 {
		return nil, nil, fmt.Errorf("afmoe config any: unsupported moe_intermediate_size %d", c.MoEIntermediateSize)
	}
	if c.IntermediateSize < c.MoEIntermediateSize || c.IntermediateSize%mxfp8BlockSize != 0 {
		return nil, nil, fmt.Errorf("afmoe config any: unsupported intermediate_size %d", c.IntermediateSize)
	}
	if c.NumDenseLayers < 0 || c.NumDenseLayers >= c.NumHiddenLayers {
		return nil, nil, fmt.Errorf("afmoe config any: unsupported num_dense_layers %d", c.NumDenseLayers)
	}
	if c.NumAttentionHeads <= 0 || c.NumKeyValueHeads <= 0 || c.NumAttentionHeads%c.NumKeyValueHeads != 0 {
		return nil, nil, fmt.Errorf("afmoe config any: unsupported attention heads %d/%d", c.NumAttentionHeads, c.NumKeyValueHeads)
	}
	if len(c.LayerTypes) == 0 {
		c.LayerTypes = makeAfmoeLayerTypes(c.NumHiddenLayers, c.GlobalAttnEveryNLayers)
	}
	if len(c.LayerTypes) != c.NumHiddenLayers {
		return nil, nil, fmt.Errorf("afmoe config any: layer_types length %d, want %d", len(c.LayerTypes), c.NumHiddenLayers)
	}
	for i, kind := range c.LayerTypes {
		want := "sliding_attention"
		if (i+1)%c.GlobalAttnEveryNLayers == 0 {
			want = "full_attention"
		}
		if kind != want {
			return nil, nil, fmt.Errorf("afmoe config any: layer %d is %q, want %q", i, kind, want)
		}
	}
	return &c, qcfg, nil
}

// AfmoeMemoryFootprint summarizes total and per-rank memory requirements for
// an AFMoE model under BF16, FP8, or MXFP8 quantization and expert parallelism.
type AfmoeMemoryFootprint struct {
	Profile              AfmoeScaleProfile
	QuantMethod          string
	EPDegree             int
	TotalParameters      int64
	RoutedParameters     int64
	ReplicatedParameters int64
	BF16TotalBytes       int64
	WeightTotalBytes     int64
	WeightBytesPerRank   int64
	RoutedBytesPerRank   int64
	ReplicatedBytes      int64
	ScaleBytesTotal      int64
	ScaleBytesPerRank    int64
	KVCacheBytesPerRank  int64
	TotalBytesPerRank    int64
	GB300LimitBytes      int64
	FitsSingleGB300      bool
	FitsPerRankGB300     bool
}

// EstimateAfmoeFootprint computes exact parameter counts, BF16/FP8/MXFP8
// weight bytes, block-scale bytes, and KV cache bytes across epDegree ranks,
// and reports whether the model fits within GB300's 288 GiB HBM3e budget.
func EstimateAfmoeFootprint(cfg *afmoeConfig, quantMethod string, epDegree int) AfmoeMemoryFootprint {
	if cfg == nil {
		return AfmoeMemoryFootprint{GB300LimitBytes: gb300HBMBytes}
	}
	if epDegree < 1 {
		epDegree = 1
	}
	method := quantMethod
	if method == "" {
		method = cfg.DType
	}
	switch method {
	case "", "bf16":
		method = "bfloat16"
	case "f32":
		method = "float32"
	}

	h := int64(cfg.HiddenSize)
	hd := int64(cfg.HeadDim())
	q := int64(cfg.NumAttentionHeads) * hd
	kv := int64(cfg.NumKeyValueHeads) * hd
	vocab := int64(cfg.VocabSize)
	layers := int64(cfg.NumHiddenLayers)
	denseLayers := int64(cfg.NumDenseLayers)
	moeLayers := layers - denseLayers
	inter := int64(cfg.IntermediateSize)
	moeInter := int64(cfg.MoEIntermediateSize)
	experts := int64(cfg.NumExperts)
	shared := int64(cfg.NumSharedExperts)

	// 1D norm and bias vectors (replicated on all ranks).
	vecParams := h + layers*(4*h+2*hd) + moeLayers*experts

	// Replicated 2D matrices kept in BF16 (or F32) for numerical sensitivity:
	// embed_tokens, lm_head, and router gate.
	embedAndRouter2D := 2*vocab*h + moeLayers*experts*h

	// Replicated 2D projection matrices eligible for FP8/MXFP8:
	// self_attn (q, k, v, o, gate), dense MLP, and shared experts.
	attnPerLayer := (3*q + 2*kv) * h
	denseMLPParams := denseLayers * 3 * inter * h
	sharedMLPParams := moeLayers * 3 * (shared * moeInter) * h
	replicatedQuant2D := layers*attnPerLayer + denseMLPParams + sharedMLPParams

	// Routed expert 2D matrices sharded across epDegree ranks.
	routedParams := moeLayers * experts * 3 * moeInter * h

	replicatedParams := vecParams + embedAndRouter2D + replicatedQuant2D
	totalParams := replicatedParams + routedParams
	bf16TotalBytes := totalParams * 2

	var (
		replicatedBytes   int64
		routedTotalBytes  int64
		scaleBytesTotal   int64
		scaleBytesPerRank int64
	)

	switch method {
	case "float32":
		replicatedBytes = replicatedParams * 4
		routedTotalBytes = routedParams * 4
	case "fp8":
		// 1 byte E4M3 per quantized 2D weight + per-block/row scale overhead,
		// while 1D vectors (4B) and embed/lm_head/router (2B) remain unquantized.
		replicatedScales := (replicatedQuant2D + int64(mxfp8BlockSize) - 1) / int64(mxfp8BlockSize)
		routedScales := (routedParams + int64(mxfp8BlockSize) - 1) / int64(mxfp8BlockSize)
		scaleBytesTotal = replicatedScales + routedScales
		scaleBytesPerRank = replicatedScales + (routedScales+int64(epDegree)-1)/int64(epDegree)
		replicatedBytes = vecParams*4 + embedAndRouter2D*2 + replicatedQuant2D + replicatedScales
		routedTotalBytes = routedParams + routedScales
	case "mxfp8":
		// OCP MXFP8: 1 byte E4M3 per element + 1 byte E8M0 scale per 32 elements.
		// Embeddings and LM head stay BF16 (2B); attention, dense MLP, shared
		// experts, and routed experts use MXFP8.
		replicatedScales := (replicatedQuant2D + int64(mxfp8BlockSize) - 1) / int64(mxfp8BlockSize)
		routedScales := (routedParams + int64(mxfp8BlockSize) - 1) / int64(mxfp8BlockSize)
		scaleBytesTotal = replicatedScales + routedScales
		scaleBytesPerRank = replicatedScales + (routedScales+int64(epDegree)-1)/int64(epDegree)
		replicatedBytes = vecParams*4 + embedAndRouter2D*2 + replicatedQuant2D + replicatedScales
		routedTotalBytes = routedParams + routedScales
	case "mxfp4":
		// OCP MXFP4: 2 E2M1 nibbles pack into 1 byte + 1 byte E8M0 scale per 32 elements,
		// while 1D vectors (4B) and embed/lm_head/router (2B BF16) remain unquantized.
		replicatedData := (replicatedQuant2D + 1) / 2
		routedData := (routedParams + 1) / 2
		replicatedScales := (replicatedQuant2D + int64(mxfp8BlockSize) - 1) / int64(mxfp8BlockSize)
		routedScales := (routedParams + int64(mxfp8BlockSize) - 1) / int64(mxfp8BlockSize)
		scaleBytesTotal = replicatedScales + routedScales
		scaleBytesPerRank = replicatedScales + (routedScales+int64(epDegree)-1)/int64(epDegree)
		replicatedBytes = vecParams*4 + embedAndRouter2D*2 + replicatedData + replicatedScales
		routedTotalBytes = routedData + routedScales
	default: // "bfloat16"
		replicatedBytes = vecParams*2 + (embedAndRouter2D+replicatedQuant2D)*2
		routedTotalBytes = routedParams * 2
	}

	routedBytesPerRank := (routedTotalBytes + int64(epDegree) - 1) / int64(epDegree)
	weightTotalBytes := replicatedBytes + routedTotalBytes
	weightBytesPerRank := replicatedBytes + routedBytesPerRank

	// Baseline serving KV cache footprint for 4096 active context positions
	// (K and V in BF16 across all layers).
	kvContext := int64(4096)
	if cfg.MaxSeqLen > 0 && int64(cfg.MaxSeqLen) < kvContext {
		kvContext = int64(cfg.MaxSeqLen)
	}
	kvCacheBytes := layers * 2 * kvContext * kv * 2
	totalPerRank := weightBytesPerRank + kvCacheBytes

	return AfmoeMemoryFootprint{
		Profile:              cfg.ScaleProfile(),
		QuantMethod:          method,
		EPDegree:             epDegree,
		TotalParameters:      totalParams,
		RoutedParameters:     routedParams,
		ReplicatedParameters: replicatedParams,
		BF16TotalBytes:       bf16TotalBytes,
		WeightTotalBytes:     weightTotalBytes,
		WeightBytesPerRank:   weightBytesPerRank,
		RoutedBytesPerRank:   routedBytesPerRank,
		ReplicatedBytes:      replicatedBytes,
		ScaleBytesTotal:      scaleBytesTotal,
		ScaleBytesPerRank:    scaleBytesPerRank,
		KVCacheBytesPerRank:  kvCacheBytes,
		TotalBytesPerRank:    totalPerRank,
		GB300LimitBytes:      gb300HBMBytes,
		FitsSingleGB300:      (weightTotalBytes + kvCacheBytes) <= gb300HBMBytes,
		FitsPerRankGB300:     totalPerRank <= gb300HBMBytes,
	}
}

// afmoeRoundBF16 rounds a float32 value to nearest-even BFloat16 and returns
// its exact float32 representation, matching AFMoE kernel boundary rounding.
func afmoeRoundBF16(v float32) float32 {
	return afmoeBF16(v)
}

// EncodeFP8E4M3 encodes a float32 value into OCP FP8 E4M3 (bias 7, no infinities,
// 0x7f/0xff = NaN, max finite magnitude = 448.0) with round-to-nearest-even.
func EncodeFP8E4M3(v float32) uint8 {
	return encodeFP8E4M3(v)
}

// DecodeFP8E4M3 decodes an OCP FP8 E4M3 byte into its exact float32 value.
func DecodeFP8E4M3(b uint8) float32 {
	return decodeFP8E4M3(b)
}

func encodeFP8E4M3(v float32) uint8 {
	if math.IsNaN(float64(v)) {
		return 0x7f
	}
	var sign uint8
	if math.Signbit(float64(v)) {
		sign = 0x80
		v = -v
	}
	if v <= 0 {
		return sign
	}
	if math.IsInf(float64(v), 0) || v >= fp8E4M3MaxFinite {
		return sign | 0x7e
	}
	// Subnormal threshold is 2^-6 = 0.015625; subnormal step is 2^-9 = 1/512.
	if v < 0.015625 {
		m := int(math.RoundToEven(float64(v) * 512.0))
		if m <= 0 {
			return sign
		}
		if m >= 8 {
			return sign | (1 << 3)
		}
		return sign | uint8(m)
	}
	frac, exp := math.Frexp(float64(v))
	unbiased := exp - 1
	sig := frac*2.0 - 1.0
	e := unbiased + 7
	m := int(math.RoundToEven(sig * 8.0))
	if m >= 8 {
		m = 0
		e++
	}
	if e <= 0 {
		return sign
	}
	if e > 15 || (e == 15 && m >= 7) {
		return sign | 0x7e
	}
	return sign | uint8(e<<3) | uint8(m)
}

func decodeFP8E4M3(b uint8) float32 {
	sign := float32(1.0)
	if (b & 0x80) != 0 {
		sign = -1.0
	}
	e := int((b >> 3) & 0x0f)
	m := int(b & 0x07)
	if e == 15 && m == 7 {
		return float32(math.NaN())
	}
	if e == 0 {
		if m == 0 {
			if sign < 0 {
				return float32(math.Copysign(0, -1))
			}
			return 0
		}
		return sign * float32(m) * (1.0 / 512.0)
	}
	mant := float32(1.0) + float32(m)*(1.0/8.0)
	return sign * float32(math.Ldexp(float64(mant), e-7))
}

func encodeE8M0FromAmax(amax float32) (uint8, float32) {
	if math.IsNaN(float64(amax)) || math.IsInf(float64(amax), 0) {
		return 0xff, float32(math.NaN())
	}
	if amax <= 0 {
		return 127, 1.0
	}
	// Choose the smallest power-of-two scale 2^k such that amax / 2^k <= 448.0.
	ratio := float64(amax) / float64(fp8E4M3MaxFinite)
	k := int(math.Ceil(math.Log2(ratio)))
	if k < -127 {
		k = -127
	} else if k > 127 {
		k = 127
	}
	// Verify that rounding doesn't push amax / 2^k above 448.0.
	scale := float32(math.Ldexp(1.0, k))
	if amax/scale > fp8E4M3MaxFinite && k < 127 {
		k++
		scale = float32(math.Ldexp(1.0, k))
	}
	return uint8(k + 127), scale
}

func decodeE8M0(u uint8) float32 {
	if u == 0xff {
		return float32(math.NaN())
	}
	return float32(math.Ldexp(1.0, int(u)-127))
}

// QuantizeBF16ToMXFP8 quantizes a slice of raw BFloat16 values into OCP MXFP8
// (E4M3 elements with one E8M0 shared exponent scale per 32 elements).
func QuantizeBF16ToMXFP8(bf16 []uint16) (dataE4M3 []uint8, scalesE8M0 []uint8) {
	f32 := make([]float32, len(bf16))
	for i, u := range bf16 {
		f32[i] = safetensors.BFloat16ToFloat32(u)
	}
	return QuantizeF32ToMXFP8(f32)
}

// QuantizeF32ToMXFP8 quantizes a slice of float32 values into OCP MXFP8
// (E4M3 elements with one E8M0 shared exponent scale per 32 elements).
func QuantizeF32ToMXFP8(f32 []float32) (dataE4M3 []uint8, scalesE8M0 []uint8) {
	n := len(f32)
	if n == 0 {
		return nil, nil
	}
	blocks := (n + mxfp8BlockSize - 1) / mxfp8BlockSize
	dataE4M3 = make([]uint8, n)
	scalesE8M0 = make([]uint8, blocks)
	for b := range blocks {
		start := b * mxfp8BlockSize
		end := min(start+mxfp8BlockSize, n)
		var amax float32
		hasNaN := false
		for i := start; i < end; i++ {
			v := f32[i]
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				hasNaN = true
				break
			}
			absV := float32(math.Abs(float64(v)))
			if absV > amax {
				amax = absV
			}
		}
		if hasNaN {
			scalesE8M0[b] = 0xff
			for i := start; i < end; i++ {
				dataE4M3[i] = 0x7f
			}
			continue
		}
		u, scale := encodeE8M0FromAmax(amax)
		scalesE8M0[b] = u
		invScale := 1.0 / scale
		for i := start; i < end; i++ {
			dataE4M3[i] = encodeFP8E4M3(f32[i] * invScale)
		}
	}
	return dataE4M3, scalesE8M0
}

// DequantizeMXFP8ToF32 reconstructs float32 values from OCP MXFP8 E4M3 data
// and E8M0 block-32 shared scales into out.
func DequantizeMXFP8ToF32(dataE4M3 []uint8, scalesE8M0 []uint8, out []float32) {
	n := min(len(dataE4M3), len(out))
	for i := range n {
		b := i / mxfp8BlockSize
		if b >= len(scalesE8M0) {
			out[i] = 0
			continue
		}
		scale := decodeE8M0(scalesE8M0[b])
		out[i] = decodeFP8E4M3(dataE4M3[i]) * scale
	}
}

// MXFP8LinearCPU computes y = W * x for a [rows, cols] matrix stored in OCP
// MXFP8 (wE4M3 + scalesE8M0 with block size 32) and input vector x of length
// cols, rounding each output element to BF16 via afmoeRoundBF16.
func MXFP8LinearCPU(x []float32, wE4M3 []uint8, scalesE8M0 []uint8, rows, cols int) []float32 {
	if rows <= 0 || cols <= 0 || len(x) < cols || len(wE4M3) < rows*cols {
		return nil
	}
	reqBlocks := (rows*cols + mxfp8BlockSize - 1) / mxfp8BlockSize
	if len(scalesE8M0) < reqBlocks {
		return nil
	}
	xBF16 := make([]float32, cols)
	for c := range cols {
		xBF16[c] = afmoeRoundBF16(x[c])
	}
	out := make([]float32, rows)
	for r := range rows {
		rowBase := r * cols
		var sum float32
		for c := range cols {
			idx := rowBase + c
			scale := decodeE8M0(scalesE8M0[idx/mxfp8BlockSize])
			wVal := afmoeRoundBF16(decodeFP8E4M3(wE4M3[idx]) * scale)
			sum += wVal * xBF16[c]
		}
		out[r] = afmoeRoundBF16(sum)
	}
	return out
}

// AfmoeEP4Topology describes the 4-rank NVLink expert-parallel topology for
// partitioning 128 routed experts (32 experts per rank).
type AfmoeEP4Topology struct {
	EPDegree           int
	TotalExperts       int
	ExpertsPerRank     int
	ExpertRangePerRank [afmoeEP4Degree][2]int
	NVLinkPeerMatrix   [afmoeEP4Degree][afmoeEP4Degree]bool
	MultimemSupported  bool
	P2PBandwidthGBps   float64
}

// AfmoeEP4RankShard lists the replicated and rank-local routed expert tensors
// assigned to one EP4 rank.
type AfmoeEP4RankShard struct {
	Rank              int
	ExpertStart       int
	ExpertEnd         int
	ReplicatedTensors []afmoeTensor
	RoutedTensors     []afmoeTensor
	AllTensors        []afmoeTensor
}

// AfmoeEP4CommStep describes one NVLink P2P or multimem all-to-all step in the
// EP4 token dispatch or expert combine schedule.
type AfmoeEP4CommStep struct {
	Phase     string
	SrcRank   int
	DstRank   int
	Transport string
}

// AfmoeEP4ShardPlan holds the complete EP4 tensor partition and NVLink
// communication schedule for an AFMoE model.
type AfmoeEP4ShardPlan struct {
	Profile      AfmoeScaleProfile
	Topology     AfmoeEP4Topology
	Ranks        [afmoeEP4Degree]AfmoeEP4RankShard
	CommSchedule []AfmoeEP4CommStep
	PreNormTaps  [3]int
}

// ExpertOwnerRank returns the EP4 rank (0..3) and rank-local expert index
// (0..31) that owns global expertID (0..127).
func (p *AfmoeEP4ShardPlan) ExpertOwnerRank(expertID int) (rank, localIdx int, err error) {
	if expertID < 0 || expertID >= 128 {
		return 0, 0, fmt.Errorf("afmoe ep4: expert ID %d out of range [0, 128)", expertID)
	}
	return expertID / afmoeEP4ExpertsPerRank, expertID % afmoeEP4ExpertsPerRank, nil
}

// PlanAfmoeEP4Shards partitions an AFMoE model's 128 routed experts across
// 4 NVLink ranks (rank r owns experts [32r, 32r+32)) while replicating
// embeddings, norms, self-attention, router gates/biases, dense MLPs, and
// shared experts on all 4 ranks.
func PlanAfmoeEP4Shards(cfg *afmoeConfig) (*AfmoeEP4ShardPlan, error) {
	if cfg == nil {
		return nil, fmt.Errorf("afmoe ep4 plan: nil config")
	}
	if cfg.NumExperts != 128 || cfg.NumExperts%afmoeEP4Degree != 0 {
		return nil, fmt.Errorf("afmoe ep4 plan: requires 128 routed experts divisible by %d, got %d", afmoeEP4Degree, cfg.NumExperts)
	}
	if cfg.HiddenSize < 1 || cfg.NumHiddenLayers < 1 || cfg.MoEIntermediateSize < 1 {
		return nil, fmt.Errorf("afmoe ep4 plan: invalid model dimensions")
	}

	topo := AfmoeEP4Topology{
		EPDegree:          afmoeEP4Degree,
		TotalExperts:      cfg.NumExperts,
		ExpertsPerRank:    afmoeEP4ExpertsPerRank,
		MultimemSupported: true,
		P2PBandwidthGBps:  900.0, // NVLink 5 bidirectional per-GPU bandwidth on GB300
	}
	for r := range afmoeEP4Degree {
		topo.ExpertRangePerRank[r] = [2]int{r * afmoeEP4ExpertsPerRank, (r + 1) * afmoeEP4ExpertsPerRank}
		for peer := range afmoeEP4Degree {
			topo.NVLinkPeerMatrix[r][peer] = true
		}
	}

	h := cfg.HiddenSize
	q := cfg.NumAttentionHeads * cfg.HeadDim()
	kv := cfg.NumKeyValueHeads * cfg.HeadDim()

	var replicated []afmoeTensor
	addRep := func(name string, shape ...int) {
		replicated = append(replicated, afmoeTensor{Name: name, Shape: shape})
	}
	addRep("model.embed_tokens.weight", cfg.VocabSize, h)
	addRep("lm_head.weight", cfg.VocabSize, h)
	addRep("model.norm.weight", h)

	for layer := range cfg.NumHiddenLayers {
		pre := fmt.Sprintf("model.layers.%d.", layer)
		for _, norm := range []string{"input_layernorm", "post_attention_layernorm", "pre_mlp_layernorm", "post_mlp_layernorm"} {
			addRep(pre+norm+".weight", h)
		}
		for _, p := range []struct {
			name string
			n, k int
		}{{"q_proj", q, h}, {"k_proj", kv, h}, {"v_proj", kv, h}, {"o_proj", h, q}, {"gate_proj", q, h}} {
			addRep(pre+"self_attn."+p.name+".weight", p.n, p.k)
		}
		addRep(pre+"self_attn.q_norm.weight", cfg.HeadDim())
		addRep(pre+"self_attn.k_norm.weight", cfg.HeadDim())

		if layer < cfg.NumDenseLayers {
			addRep(pre+"mlp.gate_proj.weight", cfg.IntermediateSize, h)
			addRep(pre+"mlp.up_proj.weight", cfg.IntermediateSize, h)
			addRep(pre+"mlp.down_proj.weight", h, cfg.IntermediateSize)
			continue
		}
		addRep(pre+"mlp.router.gate.weight", cfg.NumExperts, h)
		addRep(pre+"mlp.expert_bias", cfg.NumExperts)
		sharedW := cfg.NumSharedExperts * cfg.MoEIntermediateSize
		addRep(pre+"mlp.shared_experts.gate_proj.weight", sharedW, h)
		addRep(pre+"mlp.shared_experts.up_proj.weight", sharedW, h)
		addRep(pre+"mlp.shared_experts.down_proj.weight", h, sharedW)
	}
	sortAfmoeTensors(replicated)

	var ranks [afmoeEP4Degree]AfmoeEP4RankShard
	for r := range afmoeEP4Degree {
		startExp := r * afmoeEP4ExpertsPerRank
		endExp := (r + 1) * afmoeEP4ExpertsPerRank
		var routed []afmoeTensor
		for layer := cfg.NumDenseLayers; layer < cfg.NumHiddenLayers; layer++ {
			pre := fmt.Sprintf("model.layers.%d.", layer)
			for expert := startExp; expert < endExp; expert++ {
				ep := fmt.Sprintf("%smlp.experts.%d.", pre, expert)
				routed = append(routed,
					afmoeTensor{Name: ep + "gate_proj.weight", Shape: []int{cfg.MoEIntermediateSize, h}},
					afmoeTensor{Name: ep + "up_proj.weight", Shape: []int{cfg.MoEIntermediateSize, h}},
					afmoeTensor{Name: ep + "down_proj.weight", Shape: []int{h, cfg.MoEIntermediateSize}},
				)
			}
		}
		sortAfmoeTensors(routed)
		repCopy := slices.Clone(replicated)
		all := make([]afmoeTensor, 0, len(repCopy)+len(routed))
		all = append(all, repCopy...)
		all = append(all, routed...)
		sortAfmoeTensors(all)
		ranks[r] = AfmoeEP4RankShard{
			Rank:              r,
			ExpertStart:       startExp,
			ExpertEnd:         endExp,
			ReplicatedTensors: repCopy,
			RoutedTensors:     routed,
			AllTensors:        all,
		}
	}

	var schedule []AfmoeEP4CommStep
	for _, phase := range []string{"dispatch_all_to_all", "combine_all_to_all"} {
		for src := range afmoeEP4Degree {
			for dst := range afmoeEP4Degree {
				transport := "nvlink_p2p"
				if src == dst {
					transport = "nvlink_local"
				}
				schedule = append(schedule, AfmoeEP4CommStep{
					Phase:     phase,
					SrcRank:   src,
					DstRank:   dst,
					Transport: transport,
				})
			}
		}
	}

	return &AfmoeEP4ShardPlan{
		Profile:      cfg.ScaleProfile(),
		Topology:     topo,
		Ranks:        ranks,
		CommSchedule: schedule,
		PreNormTaps:  cfg.PreNormTapLayers(),
	}, nil
}

func sortAfmoeTensors(ts []afmoeTensor) {
	slices.SortFunc(ts, func(a, b afmoeTensor) int {
		if a.Name < b.Name {
			return -1
		}
		if a.Name > b.Name {
			return 1
		}
		return 0
	})
}

// afmoeRouteChoice pairs a selected global expert ID with its post-routing weight.
type afmoeRouteChoice struct {
	ExpertID int
	Weight   float32
}

// afmoeExpertFullF32 holds one SwiGLU expert's gate, up, and down projection
// matrices in row-major float32 (representing BF16-rounded weights).
type afmoeExpertFullF32 struct {
	GateProj []float32
	UpProj   []float32
	DownProj []float32
	Hidden   int
	Inter    int
}

func (e afmoeExpertFullF32) forwardBF16(x []float32) ([]float32, error) {
	h := len(x)
	if h == 0 {
		return nil, fmt.Errorf("afmoe expert: empty token")
	}
	if e.Hidden > 0 && e.Hidden != h {
		return nil, fmt.Errorf("afmoe expert: token hidden %d, want %d", h, e.Hidden)
	}
	if len(e.GateProj) == 0 || len(e.GateProj)%h != 0 || len(e.UpProj) != len(e.GateProj) || len(e.DownProj) != len(e.GateProj) {
		return nil, fmt.Errorf("afmoe expert: invalid gate/up/down matrix lengths (%d, %d, %d) for hidden %d", len(e.GateProj), len(e.UpProj), len(e.DownProj), h)
	}
	inter := len(e.GateProj) / h
	if e.Inter > 0 && e.Inter != inter {
		return nil, fmt.Errorf("afmoe expert: intermediate %d, want %d", inter, e.Inter)
	}

	xBF16 := make([]float32, h)
	for j, v := range x {
		if !afmoeFinite(v) {
			return nil, fmt.Errorf("afmoe expert: non-finite input at %d", j)
		}
		xBF16[j] = afmoeRoundBF16(v)
	}

	act := make([]float32, inter)
	for r := range inter {
		rowOff := r * h
		var gSum, uSum float32
		for c := range h {
			inVal := xBF16[c]
			gSum += afmoeRoundBF16(e.GateProj[rowOff+c]) * inVal
			uSum += afmoeRoundBF16(e.UpProj[rowOff+c]) * inVal
		}
		g := afmoeRoundBF16(gSum)
		u := afmoeRoundBF16(uSum)
		silu := afmoeRoundBF16(g / float32(1.0+math.Exp(-float64(g))))
		act[r] = afmoeRoundBF16(silu * u)
	}

	out := make([]float32, h)
	for j := range h {
		rowOff := j * inter
		var dSum float32
		for r := range inter {
			dSum += afmoeRoundBF16(e.DownProj[rowOff+r]) * act[r]
		}
		out[j] = afmoeRoundBF16(dSum)
	}
	return out, nil
}

// AfmoeEP4Stats records dispatch/combine routing statistics across the 4 NVLink ranks.
type AfmoeEP4Stats struct {
	Tokens                     int
	TopK                       int
	TotalDispatchedAssignments int
	CrossRankAssignments       int
	DispatchedTokensPerRank    [afmoeEP4Degree]int
	ExpertHitsPerRank          [afmoeEP4Degree]int
	P2PBytesSent               [afmoeEP4Degree][afmoeEP4Degree]int64
	NVLinkDispatchBytes        int64
	NVLinkCombineBytes         int64
}

// AfmoeEP4Dispatcher manages 4-rank expert-parallel token dispatch, local
// expert evaluation, and deterministic combine over NVLink.
type AfmoeEP4Dispatcher struct {
	Plan        *AfmoeEP4ShardPlan
	RankExperts [afmoeEP4Degree][]afmoeExpertFullF32
	Shared      afmoeExpertFullF32
}

// PartitionExpertsEP4 splits 128 global experts into 4 rank-local slices of 32
// experts each: rank r receives experts [32r, 32r+32).
func PartitionExpertsEP4(allExperts []afmoeExpertFullF32) ([afmoeEP4Degree][]afmoeExpertFullF32, error) {
	var sharded [afmoeEP4Degree][]afmoeExpertFullF32
	if len(allExperts) != 128 {
		return sharded, fmt.Errorf("afmoe ep4 partition: requires 128 experts, got %d", len(allExperts))
	}
	for r := range afmoeEP4Degree {
		start := r * afmoeEP4ExpertsPerRank
		end := (r + 1) * afmoeEP4ExpertsPerRank
		sharded[r] = slices.Clone(allExperts[start:end])
	}
	return sharded, nil
}

// NewAfmoeEP4Dispatcher creates an EP4 dispatcher by partitioning the 128
// routed experts across 4 ranks (32 per rank) and replicating the shared expert.
func NewAfmoeEP4Dispatcher(plan *AfmoeEP4ShardPlan, allExperts []afmoeExpertFullF32, shared afmoeExpertFullF32) (*AfmoeEP4Dispatcher, error) {
	sharded, err := PartitionExpertsEP4(allExperts)
	if err != nil {
		return nil, err
	}
	return &AfmoeEP4Dispatcher{
		Plan:        plan,
		RankExperts: sharded,
		Shared:      shared,
	}, nil
}

// DispatchAndCombine executes the EP4 all-to-all dispatch, rank-local expert
// evaluation, and deterministic combine.
func (d *AfmoeEP4Dispatcher) DispatchAndCombine(tokens [][]float32, routes [][]afmoeRouteChoice) ([][]float32, AfmoeEP4Stats, error) {
	if d == nil {
		return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 dispatcher: nil dispatcher")
	}
	return DispatchAndCombineEP4CPU(tokens, routes, d.RankExperts, d.Shared)
}

// DispatchAndCombineEP1CPU runs single-rank (EP=1) MoE execution with all 128
// experts resident on rank 0 as a bitwise reference for EP=4.
func DispatchAndCombineEP1CPU(tokens [][]float32, routes [][]afmoeRouteChoice, allExperts []afmoeExpertFullF32, shared afmoeExpertFullF32) ([][]float32, error) {
	sharded, err := PartitionExpertsEP4(allExperts)
	if err != nil {
		return nil, err
	}
	out, _, err := DispatchAndCombineEP4CPU(tokens, routes, sharded, shared)
	return out, err
}

type ep4DispatchPacket struct {
	tokenIdx    int
	slotIdx     int
	srcRank     int
	dstRank     int
	globalExpID int
	localExpID  int
	weight      float32
	payload     []float32
}

// DispatchAndCombineEP4CPU executes 4-rank expert-parallel MoE dispatch and
// combine on the CPU reference path:
//  1. Each token t (originating on home rank t%4) dispatches its top-k routed
//     requests to owner rank r = expertID / 32 (local expert index expertID % 32).
//  2. Each rank r independently evaluates only its local 32 experts [32r, 32r+32)
//     on the tokens dispatched to it.
//  3. Expert outputs return over NVLink to the home rank, where they are
//     weighted in BF16 and combined with the replicated shared expert output
//     in increasing global expert-ID order via afmoeCombineExperts, guaranteeing
//     bit-identical results to single-rank EP=1 execution.
func DispatchAndCombineEP4CPU(tokens [][]float32, routes [][]afmoeRouteChoice, rankExperts [afmoeEP4Degree][]afmoeExpertFullF32, shared afmoeExpertFullF32) ([][]float32, AfmoeEP4Stats, error) {
	if len(tokens) == 0 || len(tokens) != len(routes) {
		return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 dispatch: empty or mismatched tokens (%d) and routes (%d)", len(tokens), len(routes))
	}
	for r := range afmoeEP4Degree {
		if len(rankExperts[r]) != afmoeEP4ExpertsPerRank {
			return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 dispatch: rank %d has %d experts, want %d", r, len(rankExperts[r]), afmoeEP4ExpertsPerRank)
		}
	}
	h := len(tokens[0])
	if h == 0 {
		return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 dispatch: empty token vector")
	}
	topK := len(routes[0])
	if topK == 0 {
		return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 dispatch: empty route choices")
	}

	stats := AfmoeEP4Stats{
		Tokens: len(tokens),
		TopK:   topK,
	}

	// Phase 1: All-to-All Dispatch into 4 rank queues.
	var rankQueues [afmoeEP4Degree][]ep4DispatchPacket
	for t, tok := range tokens {
		if len(tok) != h {
			return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 dispatch: token %d has length %d, want %d", t, len(tok), h)
		}
		if len(routes[t]) != topK {
			return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 dispatch: token %d has %d routes, want %d", t, len(routes[t]), topK)
		}
		srcRank := t % afmoeEP4Degree
		seenOnRank := [afmoeEP4Degree]bool{}
		seenExp := make(map[int]bool, topK)
		for s, choice := range routes[t] {
			if choice.ExpertID < 0 || choice.ExpertID >= 128 {
				return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 dispatch: token %d slot %d expert ID %d out of range [0, 128)", t, s, choice.ExpertID)
			}
			if seenExp[choice.ExpertID] {
				return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 dispatch: token %d duplicate expert ID %d", t, choice.ExpertID)
			}
			if !afmoeFinite(choice.Weight) {
				return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 dispatch: token %d slot %d non-finite weight", t, s)
			}
			seenExp[choice.ExpertID] = true
			dstRank := choice.ExpertID / afmoeEP4ExpertsPerRank
			localID := choice.ExpertID % afmoeEP4ExpertsPerRank

			pkt := ep4DispatchPacket{
				tokenIdx:    t,
				slotIdx:     s,
				srcRank:     srcRank,
				dstRank:     dstRank,
				globalExpID: choice.ExpertID,
				localExpID:  localID,
				weight:      choice.Weight,
				payload:     slices.Clone(tok),
			}
			rankQueues[dstRank] = append(rankQueues[dstRank], pkt)
			stats.TotalDispatchedAssignments++
			stats.ExpertHitsPerRank[dstRank]++
			if !seenOnRank[dstRank] {
				seenOnRank[dstRank] = true
				stats.DispatchedTokensPerRank[dstRank]++
			}
			payloadBytes := int64(h * 2) // BF16 activation payload over NVLink
			stats.NVLinkDispatchBytes += payloadBytes
			stats.NVLinkCombineBytes += payloadBytes
			if srcRank != dstRank {
				stats.CrossRankAssignments++
				stats.P2PBytesSent[srcRank][dstRank] += payloadBytes
				stats.P2PBytesSent[dstRank][srcRank] += payloadBytes
			}
		}
	}

	// Phase 2: Independent Rank-Local Expert Execution on each of the 4 ranks.
	routedOutputs := make([][][]float32, len(tokens))
	for t := range tokens {
		routedOutputs[t] = make([][]float32, topK)
	}
	for r := range afmoeEP4Degree {
		for _, pkt := range rankQueues[r] {
			expert := rankExperts[r][pkt.localExpID]
			y, err := expert.forwardBF16(pkt.payload)
			if err != nil {
				return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 rank %d local expert %d (global %d): %w", r, pkt.localExpID, pkt.globalExpID, err)
			}
			routedOutputs[pkt.tokenIdx][pkt.slotIdx] = y
		}
	}

	// Phase 3: Replicated Shared Expert + All-to-All Combine in increasing
	// global expert-ID order.
	combinedBatch := make([][]float32, len(tokens))
	for t, tok := range tokens {
		sharedOut, err := shared.forwardBF16(tok)
		if err != nil {
			return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 shared expert token %d: %w", t, err)
		}
		ids := make([]int, topK)
		weights := make([]float32, topK)
		for s, choice := range routes[t] {
			ids[s] = choice.ExpertID
			weights[s] = choice.Weight
		}
		weighted, err := afmoeWeightedExperts(routedOutputs[t], weights)
		if err != nil {
			return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 weight experts token %d: %w", t, err)
		}
		combined, err := afmoeCombineExperts(sharedOut, weighted, ids, false)
		if err != nil {
			return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 combine experts token %d: %w", t, err)
		}
		combinedBatch[t] = combined
	}

	return combinedBatch, stats, nil
}

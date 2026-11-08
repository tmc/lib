package qualify

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
)

// EstimateLevel identifies the fidelity tier of a [ServingConfigCostModel] evaluation.
type EstimateLevel int

const (
	// EstimateLevelHardwareSpec uses datasheet / architectural peak bandwidth,
	// FLOP/s, and capacity formulas (Level 1).
	EstimateLevelHardwareSpec EstimateLevel = 1

	// EstimateLevelMeasuredMicrobench combines a measured cudaroofline Ceiling
	// with per-operator microbenchmark timings (Level 2).
	EstimateLevelMeasuredMicrobench EstimateLevel = 2

	// EstimateLevelMeasuredE2E incorporates end-to-end serving step and ABBA
	// measurements and compares them against Level 2 microbenchmark sums to flag
	// uncaptured gaps as agent optimization targets (Level 3).
	EstimateLevelMeasuredE2E EstimateLevel = 3
)

func (l EstimateLevel) String() string {
	switch l {
	case EstimateLevelHardwareSpec:
		return "L1_hardware_spec"
	case EstimateLevelMeasuredMicrobench:
		return "L2_measured_microbench"
	case EstimateLevelMeasuredE2E:
		return "L3_measured_e2e"
	default:
		return fmt.Sprintf("L%d_unknown", int(l))
	}
}

// ServingConfigTuple is the 5-tuple of single-GPU serving engine knobs scored
// by [ServingConfigCostModel].
type ServingConfigTuple struct {
	Name             string `json:"name,omitempty"`
	BatchCap         int    `json:"batch_cap"`
	PrefillChunkSize int    `json:"prefill_chunk_size"`
	KVPageSize       int    `json:"kv_page_size"`
	GraphBuckets     []int  `json:"graph_buckets"`
	SpecDecodeK      int    `json:"spec_decode_k"`
}

// Validate checks that every parameter of t is positive and well-ordered.
func (t ServingConfigTuple) Validate() error {
	if t.BatchCap <= 0 {
		return fmt.Errorf("serving config: batch_cap (%d) must be > 0", t.BatchCap)
	}
	if t.PrefillChunkSize <= 0 {
		return fmt.Errorf("serving config: prefill_chunk_size (%d) must be > 0", t.PrefillChunkSize)
	}
	if t.KVPageSize <= 0 {
		return fmt.Errorf("serving config: kv_page_size (%d) must be > 0", t.KVPageSize)
	}
	if len(t.GraphBuckets) == 0 {
		return errors.New("serving config: graph_buckets must be non-empty")
	}
	prev := 0
	for _, b := range t.GraphBuckets {
		if b <= prev {
			return fmt.Errorf("serving config: graph_buckets %v must be strictly increasing positive integers", t.GraphBuckets)
		}
		prev = b
	}
	if t.SpecDecodeK < 0 {
		return fmt.Errorf("serving config: spec_decode_k (%d) must be >= 0", t.SpecDecodeK)
	}
	return nil
}

// PaddedGraphBucket returns the smallest captured CUDA Graph bucket >= activeRows,
// and reports false if activeRows exceeds the largest captured bucket (falling
// back to eager stream launch).
func (t ServingConfigTuple) PaddedGraphBucket(activeRows int) (bucket int, captured bool) {
	if activeRows <= 0 {
		activeRows = 1
	}
	for _, b := range t.GraphBuckets {
		if b >= activeRows {
			return b, true
		}
	}
	return activeRows, false
}

// HardwareSpecParams holds Level 1 architectural and model dimensions for a
// single-GPU serving deployment.
type HardwareSpecParams struct {
	Device               string  `json:"device"`
	PeakBandwidthGBs     float64 `json:"peak_bandwidth_gbs"`
	PeakTFLOPS           float64 `json:"peak_tflops"`
	L2CacheBytes         int64   `json:"l2_cache_bytes"`
	VRAMBytes            int64   `json:"vram_bytes"`
	NumLayers            int     `json:"num_layers"`
	HiddenSize           int     `json:"hidden_size"`
	IntermediateSize     int     `json:"intermediate_size"`
	NumAttentionHeads    int     `json:"num_attention_heads"`
	NumKeyValueHeads     int     `json:"num_key_value_heads"`
	HeadDim              int     `json:"head_dim"`
	VocabSize            int     `json:"vocab_size"`
	WeightBytesPerParam  float64 `json:"weight_bytes_per_param"`
	MeanISL              int     `json:"mean_isl"`
	MeanOSL              int     `json:"mean_osl"`
	ActiveBatch          int     `json:"active_batch"`
	SpecAcceptanceAlpha  float64 `json:"spec_acceptance_alpha"`
	MaxGapRatioThreshold float64 `json:"max_gap_ratio_threshold"`
}

func (p HardwareSpecParams) withDefaults() HardwareSpecParams {
	if p.Device == "" {
		p.Device = "NVIDIA GB10"
	}
	if p.PeakBandwidthGBs <= 0 {
		p.PeakBandwidthGBs = 273.0
	}
	if p.PeakTFLOPS <= 0 {
		p.PeakTFLOPS = 62.0
	}
	if p.L2CacheBytes <= 0 {
		p.L2CacheBytes = 24 << 20
	}
	if p.VRAMBytes <= 0 {
		p.VRAMBytes = 16 << 30
	}
	if p.NumLayers <= 0 {
		p.NumLayers = 16
	}
	if p.HiddenSize <= 0 {
		p.HiddenSize = 2048
	}
	if p.IntermediateSize <= 0 {
		p.IntermediateSize = 8192
	}
	if p.NumAttentionHeads <= 0 {
		p.NumAttentionHeads = 32
	}
	if p.NumKeyValueHeads <= 0 {
		p.NumKeyValueHeads = 8
	}
	if p.HeadDim <= 0 {
		p.HeadDim = 64
	}
	if p.VocabSize <= 0 {
		p.VocabSize = 128256
	}
	if p.WeightBytesPerParam <= 0 {
		p.WeightBytesPerParam = 2.0
	}
	if p.MeanISL <= 0 {
		p.MeanISL = 256
	}
	if p.MeanOSL <= 0 {
		p.MeanOSL = 128
	}
	if p.ActiveBatch <= 0 {
		p.ActiveBatch = 8
	}
	if p.SpecAcceptanceAlpha <= 0 || p.SpecAcceptanceAlpha > 1.0 {
		p.SpecAcceptanceAlpha = 0.72
	}
	if p.MaxGapRatioThreshold <= 0 {
		p.MaxGapRatioThreshold = 0.12
	}
	return p
}

// OpMicrobenchmarks holds Level 2 measured cudaroofline ceilings and per-op
// device kernel timings (in nanoseconds) at a reference batch size.
type OpMicrobenchmarks struct {
	MeasuredCeiling       Ceiling `json:"measured_ceiling"`
	ReferenceBatch        int     `json:"reference_batch"`
	RMSNormNsPerLayer     float64 `json:"rmsnorm_ns_per_layer"`
	QKVGemmNsPerLayer     float64 `json:"qkv_gemm_ns_per_layer"`
	RoPEAttnNsPerLayer    float64 `json:"rope_attn_ns_per_layer"`
	OProjGemmNsPerLayer   float64 `json:"o_proj_gemm_ns_per_layer"`
	MLPGateUpSwiGLUNs     float64 `json:"mlp_gate_up_swiglu_ns"`
	MLPDownGemmNs         float64 `json:"mlp_down_gemm_ns"`
	LMHeadGemmNs          float64 `json:"lm_head_gemm_ns"`
	GraphReplayOverheadNs float64 `json:"graph_replay_overhead_ns"`
	EagerLaunchOverheadNs float64 `json:"eager_launch_overhead_ns"`
}

// E2EMeasurement holds Level 3 measured end-to-end serving step latency and
// throughput for a specific [ServingConfigTuple].
type E2EMeasurement struct {
	DecodeStepNs       float64 `json:"decode_step_ns"`
	PrefillChunkNs     float64 `json:"prefill_chunk_ns"`
	TTFTMedianMs       float64 `json:"ttft_median_ms"`
	TPOTMedianMs       float64 `json:"tpot_median_ms"`
	GoodputReqPerSec   float64 `json:"goodput_req_per_sec"`
	DominantGapHint    string  `json:"dominant_gap_hint,omitempty"`
	UnattributedHostNs float64 `json:"unattributed_host_ns,omitempty"`
}

// ServingConfigScore holds the cost-model evaluation of a [ServingConfigTuple]
// at one [EstimateLevel], including gap analysis when both Level 2 and Level 3
// are available.
type ServingConfigScore struct {
	Config                 ServingConfigTuple `json:"config"`
	Level                  EstimateLevel      `json:"level"`
	EffectiveDecodeRows    int                `json:"effective_decode_rows"`
	PaddedGraphBucket      int                `json:"padded_graph_bucket"`
	GraphCaptured          bool               `json:"graph_captured"`
	BucketPaddingWasteFrac float64            `json:"bucket_padding_waste_frac"`
	DecodeStepNs           float64            `json:"decode_step_ns"`
	PrefillChunkNs         float64            `json:"prefill_chunk_ns"`
	ExpectedTokensPerStep  float64            `json:"expected_tokens_per_step"`
	EffectiveTPOTMs        float64            `json:"effective_tpot_ms"`
	EffectiveTTFTMs        float64            `json:"effective_ttft_ms"`
	EstimatedTokPerSec     float64            `json:"estimated_tok_per_sec"`
	MicrobenchStepNs       float64            `json:"microbench_step_ns,omitempty"`
	MeasuredE2EStepNs      float64            `json:"measured_e2e_step_ns,omitempty"`
	MicroToE2EGapRatio     float64            `json:"micro_to_e2e_gap_ratio,omitempty"`
	AgentTargetFlagged     bool               `json:"agent_target_flagged"`
	DominantGapSource      string             `json:"dominant_gap_source,omitempty"`
	RecommendedAgentAction string             `json:"recommended_agent_action,omitempty"`
}

// ServingConfigCostModel scores single-GPU serving configurations across three
// estimate levels (L1 hardware spec, L2 measured cudaroofline + per-op
// microbenchmarks, and L3 measured E2E) and flags microbenchmark-vs-E2E gaps.
type ServingConfigCostModel struct {
	spec   HardwareSpecParams
	micro  *OpMicrobenchmarks
	e2eMap map[string]E2EMeasurement
}

// NewServingConfigCostModel constructs a [ServingConfigCostModel] initialized
// with Level 1 hardware and model specifications.
func NewServingConfigCostModel(spec HardwareSpecParams) *ServingConfigCostModel {
	return &ServingConfigCostModel{
		spec:   spec.withDefaults(),
		e2eMap: make(map[string]E2EMeasurement),
	}
}

// SetMicrobenchmarks attaches Level 2 measured cudaroofline ceilings and per-op
// microbenchmark timings.
func (m *ServingConfigCostModel) SetMicrobenchmarks(micro OpMicrobenchmarks) error {
	if err := micro.MeasuredCeiling.check(); err != nil {
		return fmt.Errorf("serving config cost model: %w", err)
	}
	m.micro = &micro
	return nil
}

// RecordE2E attaches a Level 3 end-to-end measurement for cfg.
func (m *ServingConfigCostModel) RecordE2E(cfg ServingConfigTuple, meas E2EMeasurement) {
	if m.e2eMap == nil {
		m.e2eMap = make(map[string]E2EMeasurement)
	}
	m.e2eMap[configKey(cfg)] = meas
}

func configKey(c ServingConfigTuple) string {
	if c.Name != "" {
		return c.Name
	}
	return fmt.Sprintf("b%d_ch%d_kv%d_gb%v_sk%d",
		c.BatchCap, c.PrefillChunkSize, c.KVPageSize, c.GraphBuckets, c.SpecDecodeK)
}

// Score evaluates cfg at the requested [EstimateLevel].
func (m *ServingConfigCostModel) Score(cfg ServingConfigTuple, level EstimateLevel) (*ServingConfigScore, error) {
	if m == nil {
		return nil, errors.New("serving config cost model: nil model")
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	activeBatch := min(m.spec.ActiveBatch, cfg.BatchCap)
	if activeBatch <= 0 {
		activeBatch = 1
	}
	verifyMult := 1 + cfg.SpecDecodeK
	effectiveRows := activeBatch * verifyMult
	paddedBucket, graphCaptured := cfg.PaddedGraphBucket(effectiveRows)
	paddingWaste := float64(paddedBucket-effectiveRows) / float64(max(paddedBucket, 1))

	expectedTokensPerStep := 1.0
	if cfg.SpecDecodeK > 0 {
		alpha := m.spec.SpecAcceptanceAlpha
		expectedTokensPerStep = (1.0 - math.Pow(alpha, float64(cfg.SpecDecodeK+1))) / (1.0 - alpha)
	}

	l1DecodeNs, l1PrefillChunkNs := m.estimateLevel1Ns(cfg, paddedBucket, graphCaptured)
	var l2DecodeNs, l2PrefillChunkNs float64
	if level >= EstimateLevelMeasuredMicrobench {
		if m.micro == nil {
			return nil, errors.New("serving config cost model: Level 2 requested but no OpMicrobenchmarks configured")
		}
		l2DecodeNs, l2PrefillChunkNs = m.estimateLevel2Ns(cfg, paddedBucket, graphCaptured)
	}

	score := &ServingConfigScore{
		Config:                 cfg,
		Level:                  level,
		EffectiveDecodeRows:    effectiveRows,
		PaddedGraphBucket:      paddedBucket,
		GraphCaptured:          graphCaptured,
		BucketPaddingWasteFrac: paddingWaste,
		ExpectedTokensPerStep:  expectedTokensPerStep,
	}

	switch level {
	case EstimateLevelHardwareSpec:
		score.DecodeStepNs = l1DecodeNs
		score.PrefillChunkNs = l1PrefillChunkNs

	case EstimateLevelMeasuredMicrobench:
		score.DecodeStepNs = l2DecodeNs
		score.PrefillChunkNs = l2PrefillChunkNs
		score.MicrobenchStepNs = l2DecodeNs

	case EstimateLevelMeasuredE2E:
		e2e, ok := m.e2eMap[configKey(cfg)]
		if !ok || e2e.DecodeStepNs <= 0 {
			return nil, fmt.Errorf("serving config cost model: Level 3 requested for %s but no E2EMeasurement recorded", configKey(cfg))
		}
		score.DecodeStepNs = e2e.DecodeStepNs
		score.PrefillChunkNs = e2e.PrefillChunkNs
		if score.PrefillChunkNs <= 0 {
			score.PrefillChunkNs = l2PrefillChunkNs
		}
		score.MicrobenchStepNs = l2DecodeNs
		score.MeasuredE2EStepNs = e2e.DecodeStepNs
		if l2DecodeNs > 0 {
			gap := (e2e.DecodeStepNs - l2DecodeNs) / l2DecodeNs
			score.MicroToE2EGapRatio = gap
			if math.Abs(gap) > m.spec.MaxGapRatioThreshold {
				score.AgentTargetFlagged = true
				score.DominantGapSource, score.RecommendedAgentAction = m.classifyGap(cfg, score, e2e)
			}
		}

	default:
		return nil, fmt.Errorf("serving config cost model: unsupported EstimateLevel %d", int(level))
	}

	// Derive EffectiveTPOTMs, EffectiveTTFTMs, and EstimatedTokPerSec.
	score.EffectiveTPOTMs = (score.DecodeStepNs / 1e6) / expectedTokensPerStep
	numChunks := math.Ceil(float64(m.spec.MeanISL) / float64(cfg.PrefillChunkSize))
	score.EffectiveTTFTMs = numChunks * (score.PrefillChunkNs / 1e6)
	totalDecodeSec := (float64(m.spec.MeanOSL) * score.EffectiveTPOTMs) / 1000.0
	totalReqSec := (score.EffectiveTTFTMs / 1000.0) + totalDecodeSec
	if totalReqSec > 0 {
		score.EstimatedTokPerSec = float64(activeBatch*m.spec.MeanOSL) / totalReqSec
	}
	return score, nil
}

func (m *ServingConfigCostModel) estimateLevel1Ns(cfg ServingConfigTuple, paddedBucket int, graphCaptured bool) (decodeNs, prefillChunkNs float64) {
	s := m.spec
	qDim := s.NumAttentionHeads * s.HeadDim
	kvDim := s.NumKeyValueHeads * s.HeadDim
	qkvDim := qDim + 2*kvDim
	layerParams := float64(s.HiddenSize*qkvDim + qDim*s.HiddenSize + 2*s.HiddenSize*s.IntermediateSize + s.IntermediateSize*s.HiddenSize)
	totalLayerBytes := float64(s.NumLayers) * layerParams * s.WeightBytesPerParam
	headBytes := float64(s.HiddenSize*s.VocabSize) * s.WeightBytesPerParam

	kvContextLen := float64(s.MeanISL + s.MeanOSL/2)
	kvPageWaste := 1.0 + float64(cfg.KVPageSize)/float64(2*max(s.MeanISL, 64))
	kvBytesRead := float64(s.NumLayers*paddedBucket) * kvContextLen * float64(2*kvDim) * s.WeightBytesPerParam * kvPageWaste

	totalDecodeBytes := totalLayerBytes + headBytes + kvBytesRead
	totalDecodeFLOPs := 2.0 * float64(paddedBucket) * (float64(s.NumLayers)*layerParams + float64(s.HiddenSize*s.VocabSize))

	memDecodeNs := totalDecodeBytes / s.PeakBandwidthGBs
	cmpDecodeNs := (totalDecodeFLOPs / (s.PeakTFLOPS * 1e12)) * 1e9
	decodeNs = max(memDecodeNs, cmpDecodeNs)
	if !graphCaptured {
		decodeNs += float64(s.NumLayers*9+3) * 3500.0
	} else {
		decodeNs += 12_000.0
	}

	chunkToks := float64(min(cfg.PrefillChunkSize, max(s.MeanISL, 64)))
	prefillFLOPs := 2.0 * chunkToks * (float64(s.NumLayers)*layerParams + float64(s.HiddenSize*s.VocabSize))
	prefillBytes := totalLayerBytes + headBytes + chunkToks*float64(s.NumLayers*s.HiddenSize)*4.0
	prefillChunkNs = max(prefillBytes/s.PeakBandwidthGBs, (prefillFLOPs/(s.PeakTFLOPS*1e12))*1e9)
	return decodeNs, prefillChunkNs
}

func (m *ServingConfigCostModel) estimateLevel2Ns(cfg ServingConfigTuple, paddedBucket int, graphCaptured bool) (decodeNs, prefillChunkNs float64) {
	s := m.spec
	mb := m.micro
	refBatch := max(mb.ReferenceBatch, 1)
	batchScale := 1.0 + 0.08*float64(max(0, paddedBucket-refBatch))/float64(refBatch)

	// KV page size effect on attention microbenchmark: overly small (<16) or overly large (>32) pages add TLB/fragmentation overhead.
	pageFactor := 1.0
	if cfg.KVPageSize < 16 {
		pageFactor = 1.12
	} else if cfg.KVPageSize > 32 {
		pageFactor = 1.08
	}

	perLayerNs := (2.0*mb.RMSNormNsPerLayer +
		mb.QKVGemmNsPerLayer*batchScale +
		mb.RoPEAttnNsPerLayer*batchScale*pageFactor +
		mb.OProjGemmNsPerLayer*batchScale +
		mb.MLPGateUpSwiGLUNs*batchScale +
		mb.MLPDownGemmNs*batchScale)

	decodeNs = float64(s.NumLayers)*perLayerNs + mb.LMHeadGemmNs*batchScale
	if graphCaptured {
		decodeNs += mb.GraphReplayOverheadNs
	} else {
		decodeNs += float64(s.NumLayers*9+3) * mb.EagerLaunchOverheadNs
	}

	// Scale prefill chunk from measured ceiling and Level 1 roofline ratio.
	l1Dec, l1Pre := m.estimateLevel1Ns(cfg, paddedBucket, graphCaptured)
	bwRatio := s.PeakBandwidthGBs / mb.MeasuredCeiling.BandwidthGBs
	flopsRatio := (s.PeakTFLOPS * 1e12) / mb.MeasuredCeiling.FLOPS
	_ = l1Dec
	prefillChunkNs = l1Pre * max(bwRatio, flopsRatio)
	return decodeNs, prefillChunkNs
}

func (m *ServingConfigCostModel) classifyGap(cfg ServingConfigTuple, score *ServingConfigScore, e2e E2EMeasurement) (source, action string) {
	if e2e.DominantGapHint != "" {
		source = e2e.DominantGapHint
	} else if !score.GraphCaptured {
		source = "uncaptured_eager_stream_launch_bubble"
	} else if score.BucketPaddingWasteFrac >= 0.35 {
		source = "cuda_graph_bucket_padding_waste"
	} else if e2e.UnattributedHostNs > 0 {
		source = "host_scheduler_or_sync_stall"
	} else {
		source = "inter_kernel_l2_flush_or_barrier_stall"
	}

	switch source {
	case "uncaptured_eager_stream_launch_bubble":
		action = fmt.Sprintf("extend graph_buckets %v to cover effective decode batch %d", cfg.GraphBuckets, score.EffectiveDecodeRows)
	case "cuda_graph_bucket_padding_waste":
		action = fmt.Sprintf("insert intermediate CUDA graph bucket at %d between %v to eliminate %.0f%% padding waste",
			score.EffectiveDecodeRows, cfg.GraphBuckets, score.BucketPaddingWasteFrac*100)
	case "host_scheduler_or_sync_stall":
		action = "eliminate per-step stream synchronization and fuse host token staging into device graph"
	default:
		action = "fuse RMSNorm + GateUp + SwiGLU or enable split-KV FlashDecoding to close microbench-vs-E2E gap"
	}
	return source, action
}

// RankConfigs scores all candidates at level and returns them sorted in
// descending EstimatedTokPerSec order.
func (m *ServingConfigCostModel) RankConfigs(configs []ServingConfigTuple, level EstimateLevel) ([]ServingConfigScore, error) {
	out := make([]ServingConfigScore, 0, len(configs))
	for _, c := range configs {
		sc, err := m.Score(c, level)
		if err != nil {
			return nil, err
		}
		out = append(out, *sc)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].EstimatedTokPerSec != out[j].EstimatedTokPerSec {
			return out[i].EstimatedTokPerSec > out[j].EstimatedTokPerSec
		}
		return out[i].DecodeStepNs < out[j].DecodeStepNs
	})
	return slices.Clone(out), nil
}

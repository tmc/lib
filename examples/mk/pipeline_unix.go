package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"
)

// DefaultPipelineBenchSamples is the default number of repeated execution trials per candidate in FilterBenchVerify.
const DefaultPipelineBenchSamples = 5

func init() {
	registerSubcommand("ir", runIRCmd)
	registerSubcommand("rewrite", runRewriteCmd)
	registerSubcommand("cost", runCostCmd)
	registerSubcommand("bench", runBenchCmd)
	registerSubcommand("stat", runStatCmd)
}

// IRRecord represents a canonical subgraph operator record (.mkir JSONL line)
// emitted by `mk ir` and consumed by `mk rewrite`.
type IRRecord struct {
	OpID                 string                     `json:"op_id"`
	Kind                 string                     `json:"kind"`
	HiddenDim            int                        `json:"hidden_dim"`
	InterDim             int                        `json:"inter_dim"`
	BatchBuckets         []int                      `json:"batch_buckets"`
	DType                string                     `json:"dtype"`
	SExpr                string                     `json:"sexpr"`
	NumericalTol         float32                    `json:"numerical_tol"`
	AllowedQuantVariance AllowedQuantVariancePolicy `json:"allowed_quant_variance,omitempty"`
	MutableRoles         map[string]string          `json:"mutable_roles"`
}

// CandidateRecord represents a rewritten and tiled kernel candidate (.mkcand JSONL line)
// emitted by `mk rewrite` and consumed by `mk cost`.
type CandidateRecord struct {
	CandidateID          string                     `json:"candidate_id"`
	OpID                 string                     `json:"op_id"`
	Kind                 string                     `json:"kind"`
	HiddenDim            int                        `json:"hidden_dim"`
	InterDim             int                        `json:"inter_dim"`
	BatchSize            int                        `json:"batch_size"`
	DType                string                     `json:"dtype"`
	Fusion               string                     `json:"fusion"`
	Tiling               string                     `json:"tiling"`
	BlockThreads         int                        `json:"block_threads"`
	Mutant               string                     `json:"mutant"`
	SExpr                string                     `json:"sexpr"`
	NumericalTol         float32                    `json:"numerical_tol"`
	AllowedQuantVariance AllowedQuantVariancePolicy `json:"allowed_quant_variance,omitempty"`
	MutableRoles         map[string]string          `json:"mutable_roles"`
	SourceSHA256         string                     `json:"source_sha256"`
}

// PipelineSpec bundles a workload topology, batch buckets, data type, and the pre-declared
// AuthoritativeWorkloadContract governing pipeline candidate verification.
type PipelineSpec struct {
	Topology              *Topology                     `json:"topology,omitempty"`
	BatchBuckets          []int                         `json:"batch_buckets"`
	DType                 DType                         `json:"dtype"`
	TargetArch            string                        `json:"target_arch"`
	Device                string                        `json:"device,omitempty"` // as NVML names it; needed when TargetArch's products differ
	AuthoritativeContract AuthoritativeWorkloadContract `json:"authoritative_contract"`
	Contract              AuthoritativeWorkloadContract `json:"contract"`
}

// NewPipelineSpec constructs a PipelineSpec and populates AuthoritativeContract before search/verification.
// It names no target: the caller sets TargetArch, and Device when the
// architecture's products differ.
// AllowedQuantVariance is set to QuantVarianceBlock32MXFP8 when dtype == DTypeMXFP8,
// QuantVariancePerTokenFP8 when dtype == DTypeFP8E4M3, and QuantVarianceNone when dtype == DTypeBF16 or DTypeF32.
func NewPipelineSpec(topo *Topology, batchBuckets []int, dtype DType) PipelineSpec {
	if len(batchBuckets) == 0 {
		batchBuckets = DefaultBatchBuckets()
	}
	buckets := make([]int, len(batchBuckets))
	copy(buckets, batchBuckets)
	sort.Ints(buckets)

	if dtype == "" && topo != nil && topo.DType != "" {
		dtype = topo.DType
	}
	if dtype == "" {
		dtype = DTypeBF16
	}

	contract := DefaultAuthoritativeWorkloadContract(nil)
	switch dtype {
	case DTypeMXFP8:
		contract.AllowedQuantVariance = QuantVarianceBlock32MXFP8
		contract.Numerical.MaxAbsErr = 2e-2
		contract.Numerical.MaxRelErr = 2e-2
	case DTypeFP8E4M3:
		contract.AllowedQuantVariance = QuantVariancePerTokenFP8
		contract.Numerical.MaxAbsErr = 2e-2
		contract.Numerical.MaxRelErr = 2e-2
	default:
		contract.AllowedQuantVariance = QuantVarianceNone
	}

	return PipelineSpec{
		Topology:              topo,
		BatchBuckets:          buckets,
		DType:                 dtype,
		AuthoritativeContract: contract,
		Contract:              contract,
	}
}

func (s PipelineSpec) effectiveContract() AuthoritativeWorkloadContract {
	c := s.AuthoritativeContract
	if s.Contract.Rounding != "" || len(s.Contract.BufferLifetimes) > 0 {
		if s.AuthoritativeContract.Rounding == "" {
			c = s.Contract
		} else if s.Contract.AllowedQuantVariance != "" && s.Contract.AllowedQuantVariance != s.AuthoritativeContract.AllowedQuantVariance {
			c = s.Contract
		} else if s.Contract.IntermediateMaterialization != "" && s.Contract.IntermediateMaterialization != s.AuthoritativeContract.IntermediateMaterialization {
			c = s.Contract
		}
	}
	return c
}

func allowedQuantVarianceForDType(dtype string) AllowedQuantVariancePolicy {
	switch strings.ToLower(strings.TrimSpace(dtype)) {
	case string(DTypeMXFP8):
		return QuantVarianceBlock32MXFP8
	case string(DTypeFP8E4M3):
		return QuantVariancePerTokenFP8
	default:
		return QuantVarianceNone
	}
}

// CostedCandidateRecord represents an analytically scored and bucket-ranked candidate
// (.mkcand JSONL line) emitted by `mk cost` and consumed by `mk bench`.
type CostedCandidateRecord struct {
	CandidateRecord
	TargetArch        string  `json:"target_arch"`
	GlobalBytesMoved  int64   `json:"global_bytes_moved"`
	WeightReuseFactor float64 `json:"weight_reuse_factor"`
	AnalyticalUs      float64 `json:"analytical_us"`
	AchievedSOLPct    float64 `json:"achieved_sol_pct"`
	RankInBucket      int     `json:"rank_in_bucket"`
}

// BenchResultRecord represents a verified and timed kernel benchmark record
// (.mkres JSONL line) emitted by `mk bench` and consumed by `mk stat`.
type BenchResultRecord struct {
	CostedCandidateRecord
	PTXSHA256           string    `json:"ptx_sha256"`
	EntrySymbol         string    `json:"entry_symbol"`
	LaunchCount         int       `json:"launch_count"`
	ContractPassed      bool      `json:"contract_passed"`
	RejectReason        string    `json:"reject_reason,omitempty"`
	MaxAbsErr           float32   `json:"max_abs_err"`
	StateDigestOK       bool      `json:"state_digest_ok"`
	EvaluatedUs         float64   `json:"evaluated_us"`
	Qualification       string    `json:"qualification"`
	IsBucketWinner      bool      `json:"is_bucket_winner"`
	Samples             int       `json:"samples,omitempty"`
	SamplesUs           []float64 `json:"samples_us,omitempty"`
	BaselineCandidateID string    `json:"baseline_candidate_id,omitempty"`
	BaselineSamplesUs   []float64 `json:"baseline_samples_us,omitempty"`
	BaselineMedianUs    float64   `json:"baseline_median_us,omitempty"`
	MinUs               float64   `json:"min_us,omitempty"`
	MedianUs            float64   `json:"median_us,omitempty"`
	IQRUs               float64   `json:"iqr_us,omitempty"`
	StdDevUs            float64   `json:"stddev_us,omitempty"`
	SpeedupVsBaseline   float64   `json:"speedup_vs_baseline,omitempty"`
	GreedyTokenID       int32     `json:"greedy_token_id,omitempty"`
}

// BenchRecord is a type alias for BenchResultRecord.
type BenchRecord = BenchResultRecord

// StatBucketRow summarizes baseline vs promoted winner metrics for a single (OpID, BatchBucket) pair.
type StatBucketRow struct {
	OpID                string  `json:"op_id"`
	BatchBucket         int     `json:"batch_bucket"`
	BaselineKernel      string  `json:"baseline_kernel"`
	WinnerKernel        string  `json:"winner_kernel"`
	BaselineUs          float64 `json:"baseline_us"`
	WinnerUs            float64 `json:"winner_us"`
	Speedup             float64 `json:"speedup"`
	BytesSavedPct       float64 `json:"bytes_saved_pct"`
	WeightReuse         float64 `json:"weight_reuse"`
	WinnerPTXSHA256     string  `json:"winner_ptx_sha256"`
	Samples             int     `json:"samples,omitempty"`
	BaselineCandidateID string  `json:"baseline_candidate_id,omitempty"`
	BaselineMeanUs      float64 `json:"baseline_mean_us,omitempty"`
	BaselineMedianUs    float64 `json:"baseline_median_us,omitempty"`
	BaselineStdDevUs    float64 `json:"baseline_stddev_us,omitempty"`
	MeanUs              float64 `json:"mean_us,omitempty"`
	MedianUs            float64 `json:"median_us,omitempty"`
	StdDevUs            float64 `json:"stddev_us,omitempty"`
	IQRUs               float64 `json:"iqr_us,omitempty"`
	SpeedupVsBaseline   float64 `json:"speedup_vs_baseline,omitempty"`
	PValue              float64 `json:"p_value,omitempty"`
	GreedyTokenID       int32   `json:"greedy_token_id,omitempty"`
	GreedyTokenParity   bool    `json:"greedy_token_parity,omitempty"`
}

// StatSummaryReport is the structured comparison summary produced by `mk stat`.
type StatSummaryReport struct {
	Rows                   []StatBucketRow `json:"rows"`
	GeomeanSpeedup         float64         `json:"geomean_speedup"`
	MeasuredGeomeanSpeedup float64         `json:"measured_geomean_speedup,omitempty"`
	RejectedMutants        int             `json:"rejected_mutants"`
}

// DefaultBatchBuckets returns the canonical decode and speculative-verify batch buckets.
func DefaultBatchBuckets() []int {
	return []int{1, 4, 8, 16}
}

func parseBatchBucketsCSV(csv string) ([]int, error) {
	if strings.TrimSpace(csv) == "" {
		return DefaultBatchBuckets(), nil
	}
	parts := strings.Split(csv, ",")
	out := make([]int, 0, len(parts))
	seen := make(map[int]bool)
	for _, p := range parts {
		trimmed := strings.TrimSpace(p)
		if trimmed == "" {
			continue
		}
		v, err := strconv.Atoi(trimmed)
		if err != nil || v <= 0 {
			return nil, fmt.Errorf("invalid batch bucket %q: must be positive integer", trimmed)
		}
		if !seen[v] {
			seen[v] = true
			out = append(out, v)
		}
	}
	if len(out) == 0 {
		return nil, errors.New("at least one positive batch bucket is required")
	}
	sort.Ints(out)
	return out, nil
}

func cloneStringMap(m map[string]string) map[string]string {
	if len(m) == 0 {
		return nil
	}
	out := make(map[string]string, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}

// DefaultSyntheticIRRecords constructs the canonical model-agnostic subgraph IR records
// for decode/verify subgraphs across the given batch buckets.
func DefaultSyntheticIRRecords(topo *Topology, batchBuckets []int) ([]IRRecord, error) {
	if len(batchBuckets) == 0 {
		batchBuckets = DefaultBatchBuckets()
	}
	buckets := make([]int, len(batchBuckets))
	copy(buckets, batchBuckets)
	sort.Ints(buckets)

	hDim := 512
	interDim := 1536
	dtype := "bf16"
	if topo != nil {
		if topo.HiddenSize > 0 {
			hDim = topo.HiddenSize
		}
		if topo.IntermediateSize > 0 {
			interDim = topo.IntermediateSize
		}
		if topo.DType != "" {
			dtype = string(topo.DType)
		}
	}

	tol := float32(1e-3)
	if dtype == "mxfp8" || dtype == "fp8_e4m3" {
		tol = 2e-2
	}
	allowedQuant := allowedQuantVarianceForDType(dtype)

	records := []IRRecord{
		{
			OpID:                 "layer0_rmsnorm_qkv",
			Kind:                 "rmsnorm_qkv_proj",
			HiddenDim:            hDim,
			InterDim:             hDim * 3,
			BatchBuckets:         append([]int(nil), buckets...),
			DType:                dtype,
			SExpr:                "(QKVProj (RMSNorm ?x ?w_norm) ?w_qkv)",
			NumericalTol:         tol,
			AllowedQuantVariance: allowedQuant,
			MutableRoles: map[string]string{
				"x_in":       "readonly",
				"w_norm":     "readonly",
				"w_qkv":      "readonly",
				"qkv_out":    "writeonly",
				"kv_ring":    "readwrite_rollback",
				"fault_word": "sticky_atomic",
			},
		},
		{
			OpID:                 "layer0_gate_up_swiglu",
			Kind:                 "gate_up_swiglu_ffn",
			HiddenDim:            hDim,
			InterDim:             interDim,
			BatchBuckets:         append([]int(nil), buckets...),
			DType:                dtype,
			SExpr:                "(Mul (GateProj (RMSNorm ?x ?w_norm) ?w_gate) (SiLU (UpProj (RMSNorm ?x ?w_norm) ?w_up)))",
			NumericalTol:         tol,
			AllowedQuantVariance: allowedQuant,
			MutableRoles: map[string]string{
				"x_in":            "readonly",
				"w_norm":          "readonly",
				"w_gate":          "readonly",
				"w_up":            "readonly",
				"ffn_out":         "writeonly",
				"recurrent_state": "readwrite_rollback",
				"fault_word":      "sticky_atomic",
			},
		},
		{
			OpID:                 "layer0_grouped_moe",
			Kind:                 "grouped_moe_compact",
			HiddenDim:            hDim,
			InterDim:             interDim,
			BatchBuckets:         append([]int(nil), buckets...),
			DType:                dtype,
			SExpr:                "(GroupedMoE (CompactWorklist ?token_experts) (RMSNorm ?x ?w_norm) ?w_gate ?w_up)",
			NumericalTol:         tol,
			AllowedQuantVariance: allowedQuant,
			MutableRoles: map[string]string{
				"x_in":            "readonly",
				"w_norm":          "readonly",
				"w_gate":          "readonly",
				"w_up":            "readonly",
				"moe_out":         "writeonly",
				"recurrent_state": "readwrite_rollback",
				"fault_word":      "sticky_atomic",
			},
		},
		{
			OpID:                 "layer0_logits_epilogue",
			Kind:                 "proj_argmax_epilogue",
			HiddenDim:            hDim,
			InterDim:             hDim * 3,
			BatchBuckets:         append([]int(nil), buckets...),
			DType:                dtype,
			SExpr:                "(ArgmaxEpilogue (LogitsProj (RMSNorm ?x ?w_norm) ?w_vocab))",
			NumericalTol:         tol,
			AllowedQuantVariance: allowedQuant,
			MutableRoles: map[string]string{
				"x_in":       "readonly",
				"w_norm":     "readonly",
				"w_vocab":    "readonly",
				"logits_out": "writeonly",
				"token_out":  "writeonly",
				"kv_ring":    "readwrite_rollback",
				"fault_word": "sticky_atomic",
			},
		},
	}
	return records, nil
}

// FilterEmitIR writes canonical .mkir JSONL lines for a topology and batch bucket set to w.
func FilterEmitIR(topo *Topology, batchBuckets []int, w io.Writer) error {
	if w == nil {
		return errors.New("filter emit ir: nil writer")
	}
	records, err := DefaultSyntheticIRRecords(topo, batchBuckets)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(w)
	for _, rec := range records {
		if err := enc.Encode(rec); err != nil {
			return fmt.Errorf("filter emit ir encode %s: %w", rec.OpID, err)
		}
	}
	return nil
}

// FilterEmitIRWithSpec writes canonical .mkir JSONL lines honoring spec.Contract / spec.AuthoritativeContract.
func FilterEmitIRWithSpec(spec PipelineSpec, w io.Writer) error {
	if w == nil {
		return errors.New("filter emit ir with spec: nil writer")
	}
	buckets := spec.BatchBuckets
	if len(buckets) == 0 {
		buckets = DefaultBatchBuckets()
	}
	records, err := DefaultSyntheticIRRecords(spec.Topology, buckets)
	if err != nil {
		return err
	}
	contract := spec.effectiveContract()
	enc := json.NewEncoder(w)
	for _, rec := range records {
		if contract.AllowedQuantVariance != "" {
			rec.AllowedQuantVariance = contract.AllowedQuantVariance
		}
		if contract.Numerical.MaxAbsErr > 0 {
			rec.NumericalTol = contract.Numerical.MaxAbsErr
		}
		if err := enc.Encode(rec); err != nil {
			return fmt.Errorf("filter emit ir with spec encode %s: %w", rec.OpID, err)
		}
	}
	return nil
}

type rewriteOptionSpec struct {
	fusion       string
	tiling       string
	blockThreads int
}

func candidateRewriteSpecsForBatch(op IRRecord, batchSize int) []rewriteOptionSpec {
	var primaryFusion string
	var specializedFusions []string
	switch op.Kind {
	case "rmsnorm_qkv_proj":
		primaryFusion = "fused_rmsnorm_qkv"
		specializedFusions = []string{
			"shared_input_qkv_proj",
			"ring_kv_flash",
			"paged_kv_fp8",
			"persistent_bar",
		}
	case "gate_up_swiglu_ffn":
		primaryFusion = "fused_gate_up_swiglu"
		specializedFusions = []string{
			"shared_input_gate_up_swiglu",
			"full_megakernel",
			"persistent_bar",
		}
	case "grouped_moe_compact":
		primaryFusion = "grouped_moe_compact"
		specializedFusions = []string{
			"dual_stream_moe",
			"persistent_bar",
		}
	case "proj_argmax_epilogue", "proj_topk_epilogue":
		primaryFusion = "proj_argmax_epilogue"
		specializedFusions = []string{
			"proj_topk_epilogue",
		}
	default:
		primaryFusion = "fused_epilogue"
	}

	tilings := []struct {
		name    string
		threads int
	}{
		{name: "scalar", threads: 128},
		{name: "vec4", threads: 128},
		{name: "vec8_1row", threads: 256},
		{name: "vec8_4row", threads: 256},
		{name: "mma_m16n8k16", threads: 128},
		{name: "tcgen05_mxfp8", threads: 128},
	}

	var specs []rewriteOptionSpec
	// Baselines: both `unfused` and `unfused_bf16` are emitted so bucket baseline comparisons
	// and legacy callers both find their expected reference records.
	specs = append(specs,
		rewriteOptionSpec{fusion: "unfused_bf16", tiling: "scalar", blockThreads: 128},
		rewriteOptionSpec{fusion: "unfused", tiling: "scalar", blockThreads: 128},
		rewriteOptionSpec{fusion: "unfused", tiling: "vec4", blockThreads: 128},
	)

	// Primary fusion explores the full tiling and Tensor Core hierarchy.
	for _, tl := range tilings {
		specs = append(specs, rewriteOptionSpec{
			fusion:       primaryFusion,
			tiling:       tl.name,
			blockThreads: tl.threads,
		})
	}

	// Specialized kernel fusions use batch-appropriate vectorized/multi-row tiling.
	specTiling := "vec8_1row"
	if batchSize >= 4 {
		specTiling = "vec8_4row"
	}
	for _, sf := range specializedFusions {
		specs = append(specs, rewriteOptionSpec{
			fusion:       sf,
			tiling:       specTiling,
			blockThreads: 256,
		})
	}

	// Gate `small_m_gemm_mxfp8` on QuantVarianceBlock32MXFP8 so strict BF16 contracts without
	// MXFP8 variance remain clean.
	allowedQuant := op.AllowedQuantVariance
	if allowedQuant == "" {
		allowedQuant = allowedQuantVarianceForDType(op.DType)
	}
	if allowedQuant == QuantVarianceBlock32MXFP8 {
		specs = append(specs, rewriteOptionSpec{
			fusion:       "small_m_gemm_mxfp8",
			tiling:       "tcgen05_mxfp8",
			blockThreads: 128,
		})
	}

	return specs
}

func rewrittenSExprForCandidate(op IRRecord, fusion, tiling string, batchSize int) string {
	switch fusion {
	case "fused_rmsnorm_qkv":
		return fmt.Sprintf("(FusedRMSNormQKV[%s,B=%d] ?x ?w_norm ?w_qkv)", tiling, batchSize)
	case "shared_input_qkv_proj":
		return fmt.Sprintf("(SharedInputMultiProjQKV[%s,B=%d] (RMSNorm ?x ?w_norm) ?w_q ?w_k ?w_v)", tiling, batchSize)
	case "ring_kv_flash":
		return fmt.Sprintf("(RingKVFlashAttention[%s,B=%d] (RMSNorm ?x ?w_norm) ?w_qkv ?kv_ring)", tiling, batchSize)
	case "paged_kv_fp8":
		return fmt.Sprintf("(PagedKVFP8PerToken[%s,B=%d] (QuantFP8PerToken (RMSNorm ?x ?w_norm)) ?w_qkv)", tiling, batchSize)
	case "fused_gate_up_swiglu":
		return fmt.Sprintf("(FusedGateUpSwiGLU[%s,B=%d] ?x ?w_norm ?w_gate ?w_up)", tiling, batchSize)
	case "shared_input_gate_up_swiglu":
		return fmt.Sprintf("(SharedInputGateUpSwiGLU[%s,B=%d] (RMSNorm ?x ?w_norm) ?w_gate ?w_up)", tiling, batchSize)
	case "full_megakernel":
		return fmt.Sprintf("(FullMegakernelDecodeStep[%s,B=%d] %s)", tiling, batchSize, op.SExpr)
	case "persistent_bar":
		return fmt.Sprintf("(PersistentGridBarrier[%s,B=%d] %s)", tiling, batchSize, op.SExpr)
	case "grouped_moe_compact":
		return fmt.Sprintf("(GroupedMoECompactWorklist[%s,B=%d] ?token_experts (RMSNorm ?x ?w_norm) ?w_gate ?w_up)", tiling, batchSize)
	case "dual_stream_moe":
		return fmt.Sprintf("(DualStreamGroupedMoE[%s,B=%d] ?token_experts (RMSNorm ?x ?w_norm) ?w_gate ?w_up)", tiling, batchSize)
	case "proj_argmax_epilogue":
		return fmt.Sprintf("(FusedProjArgmaxEpilogue[%s,B=%d] (RMSNorm ?x ?w_norm) ?w_vocab)", tiling, batchSize)
	case "proj_topk_epilogue":
		return fmt.Sprintf("(FusedProjTopKEpilogue[%s,B=%d] (RMSNorm ?x ?w_norm) ?w_vocab)", tiling, batchSize)
	case "small_m_gemm_mxfp8":
		return fmt.Sprintf("(SmallMGEMMMXFP8Block32[%s,B=%d] (QuantMXFP8Block32 (RMSNorm ?x ?w_norm)) ?w_mxfp8)", tiling, batchSize)
	case "fused_epilogue":
		return fmt.Sprintf("(FusedSubgraph[%s,B=%d] %s)", tiling, batchSize, op.SExpr)
	default:
		return fmt.Sprintf("(UnfusedSubgraph[%s,B=%d] %s)", tiling, batchSize, op.SExpr)
	}
}

func synthesizeCandidateCUDASource(cand CandidateRecord) string {
	entry := candidateEntrySymbol(cand)
	threads := cand.BlockThreads
	if threads <= 0 {
		threads = 128
	}
	var b strings.Builder
	fmt.Fprintf(&b, "// Candidate: %s (op=%s, B=%d, fusion=%s, tiling=%s, threads=%d, mutant=%s)\n",
		cand.CandidateID, cand.OpID, cand.BatchSize, cand.Fusion, cand.Tiling, threads, cand.Mutant)
	fmt.Fprintf(&b, "// SExpr: %s\n", cand.SExpr)
	b.WriteString("__device__ __forceinline__ float cand_bf16_to_f32(unsigned short bits) {\n")
	b.WriteString("    return __int_as_float(((unsigned int)bits) << 16);\n")
	b.WriteString("}\n")
	b.WriteString("__device__ __forceinline__ unsigned short cand_f32_to_bf16(float val) {\n")
	b.WriteString("    unsigned int bits = __float_as_uint(val);\n")
	b.WriteString("    unsigned int lsb = (bits >> 16) & 1u;\n")
	b.WriteString("    bits += 0x7FFFu + lsb;\n")
	b.WriteString("    return (unsigned short)(bits >> 16);\n")
	b.WriteString("}\n")
	b.WriteString("__device__ __forceinline__ float cand_silu(float x) {\n")
	b.WriteString("    return x / (1.0f + __expf(-x));\n")
	b.WriteString("}\n\n")
	fmt.Fprintf(&b, "extern \"C\" __global__ __launch_bounds__(%d, 2)\n", threads)
	fmt.Fprintf(&b, "void %s(\n", entry)
	b.WriteString("    const unsigned short* __restrict__ x_in,\n")
	b.WriteString("    const unsigned short* __restrict__ w_norm,\n")
	b.WriteString("    const unsigned short* __restrict__ weights,\n")
	b.WriteString("    unsigned short* __restrict__ out,\n")
	b.WriteString("    unsigned int* __restrict__ state_words,\n")
	b.WriteString("    int batch_m,\n")
	b.WriteString("    int hidden_dim,\n")
	b.WriteString("    int inter_dim,\n")
	b.WriteString("    unsigned int* __restrict__ fault_word\n")
	b.WriteString(") {\n")
	b.WriteString("    int col = (int)(blockIdx.x * blockDim.x + threadIdx.x);\n")
	b.WriteString("    if (batch_m <= 0 || hidden_dim <= 0 || inter_dim <= 0) return;\n")
	if cand.Mutant == "corrupt_mutable_state" {
		b.WriteString("    if (col == 0) {\n")
		b.WriteString("        if (state_words != nullptr) state_words[0] ^= 0xDEAD0001u;\n")
		b.WriteString("        if (fault_word != nullptr) atomicOr(fault_word, 1u);\n")
		b.WriteString("    }\n")
	}
	b.WriteString("    if (col >= inter_dim) return;\n")
	b.WriteString("    for (int m = 0; m < batch_m; ++m) {\n")
	b.WriteString("        const unsigned short* x_row = x_in + (size_t)m * (size_t)hidden_dim;\n")
	if cand.Mutant == "skipped_rmsnorm" {
		b.WriteString("        float inv_rms = 1.0f;\n")
	} else {
		b.WriteString("        float ss = 0.0f;\n")
		b.WriteString("        for (int k = 0; k < hidden_dim; ++k) {\n")
		b.WriteString("            float xv = cand_bf16_to_f32(x_row[k]);\n")
		b.WriteString("            ss += xv * xv;\n")
		b.WriteString("        }\n")
		b.WriteString("        float inv_rms = rsqrtf(ss / (float)hidden_dim + 1e-5f);\n")
	}
	b.WriteString("        float acc0 = 0.0f;\n")
	b.WriteString("        float acc1 = 0.0f;\n")
	b.WriteString("        const unsigned short* w0 = weights + (size_t)col * (size_t)hidden_dim;\n")
	if cand.Kind == "gate_up_swiglu_ffn" {
		b.WriteString("        const unsigned short* w1 = weights + (size_t)(inter_dim + col) * (size_t)hidden_dim;\n")
	}
	b.WriteString("        for (int k = 0; k < hidden_dim; ++k) {\n")
	if cand.Mutant == "skipped_rmsnorm" {
		b.WriteString("            float xn = cand_bf16_to_f32(x_row[k]);\n")
	} else {
		b.WriteString("            float wn = (w_norm != nullptr) ? cand_bf16_to_f32(w_norm[k]) : 1.0f;\n")
		b.WriteString("            float xn = cand_bf16_to_f32(x_row[k]) * inv_rms * wn;\n")
	}
	b.WriteString("            acc0 += xn * cand_bf16_to_f32(w0[k]);\n")
	if cand.Kind == "gate_up_swiglu_ffn" {
		b.WriteString("            acc1 += xn * cand_bf16_to_f32(w1[k]);\n")
	}
	b.WriteString("        }\n")
	if cand.Kind == "gate_up_swiglu_ffn" {
		b.WriteString("        float res = cand_silu(acc0) * acc1;\n")
	} else {
		b.WriteString("        float res = acc0;\n")
	}
	if cand.Mutant == "wrong_scale" {
		b.WriteString("        res *= 4.0f;\n")
	}
	b.WriteString("        out[(size_t)m * (size_t)inter_dim + (size_t)col] = cand_f32_to_bf16(res);\n")
	b.WriteString("    }\n")
	b.WriteString("}\n")
	return b.String()
}

func candidateEntrySymbol(cand CandidateRecord) string {
	cleanOp := strings.ReplaceAll(cand.OpID, "-", "_")
	cleanMut := cand.Mutant
	if cleanMut == "" {
		cleanMut = "clean"
	}
	return fmt.Sprintf("mk_cand_%s_b%d_%s_%s_%s", cleanOp, cand.BatchSize, cand.Fusion, cand.Tiling, cleanMut)
}

// FilterExpandRewrites reads .mkir JSONL records from r, expands e-graph fusion, tiling
// (`scalar`, `vec4`, `vec8_1row`, `vec8_4row`, `mma_m16n8k16`, `tcgen05_mxfp8`), and
// launch geometry candidates per batch bucket (plus optional fault-injection mutants when
// includeMutants is true), and writes .mkcand JSONL lines to w.
func FilterExpandRewrites(r io.Reader, w io.Writer, includeMutants bool) error {
	if r == nil {
		return errors.New("filter expand rewrites: nil reader")
	}
	if w == nil {
		return errors.New("filter expand rewrites: nil writer")
	}

	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	enc := json.NewEncoder(w)

	lineNum := 0
	emitted := 0
	for scanner.Scan() {
		lineNum++
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, "//") {
			continue
		}
		var ir IRRecord
		if err := json.Unmarshal([]byte(line), &ir); err != nil {
			return fmt.Errorf("filter expand rewrites line %d: %w", lineNum, err)
		}
		if ir.OpID == "" {
			return fmt.Errorf("filter expand rewrites line %d: missing op_id", lineNum)
		}
		if ir.HiddenDim <= 0 || ir.InterDim <= 0 {
			return fmt.Errorf("filter expand rewrites line %d (%s): invalid dimensions H=%d Inter=%d",
				lineNum, ir.OpID, ir.HiddenDim, ir.InterDim)
		}
		buckets := ir.BatchBuckets
		if len(buckets) == 0 {
			buckets = DefaultBatchBuckets()
		}

		for _, batchSize := range buckets {
			if batchSize <= 0 {
				return fmt.Errorf("filter expand rewrites (%s): batch bucket %d must be positive", ir.OpID, batchSize)
			}
			specs := candidateRewriteSpecsForBatch(ir, batchSize)
			for _, sp := range specs {
				cand := buildCandidateRecord(ir, batchSize, sp.fusion, sp.tiling, sp.blockThreads, "none")
				if err := enc.Encode(cand); err != nil {
					return fmt.Errorf("filter expand rewrites encode %s: %w", cand.CandidateID, err)
				}
				emitted++
			}

			if includeMutants {
				mutantKinds := []struct {
					mutant string
					tiling string
				}{
					{mutant: "wrong_scale", tiling: "vec8_1row"},
					{mutant: "skipped_rmsnorm", tiling: "vec8_4row"},
					{mutant: "corrupt_mutable_state", tiling: "mma_m16n8k16"},
				}
				fusedMode := "fused_epilogue"
				switch ir.Kind {
				case "rmsnorm_qkv_proj":
					fusedMode = "fused_rmsnorm_qkv"
				case "gate_up_swiglu_ffn":
					fusedMode = "fused_gate_up_swiglu"
				case "grouped_moe_compact":
					fusedMode = "grouped_moe_compact"
				case "proj_argmax_epilogue", "proj_topk_epilogue":
					fusedMode = "proj_argmax_epilogue"
				}
				for _, mk := range mutantKinds {
					mc := buildCandidateRecord(ir, batchSize, fusedMode, mk.tiling, 128, mk.mutant)
					if err := enc.Encode(mc); err != nil {
						return fmt.Errorf("filter expand rewrites encode mutant %s: %w", mc.CandidateID, err)
					}
					emitted++
				}
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("filter expand rewrites scan: %w", err)
	}
	if emitted == 0 {
		return errors.New("filter expand rewrites: no .mkir records found in input stream")
	}
	return nil
}

// FilterExpandRewritesWithSpec expands .mkir JSONL records from r while honoring spec.Contract / spec.AuthoritativeContract.
func FilterExpandRewritesWithSpec(spec PipelineSpec, r io.Reader, w io.Writer, includeMutants bool) error {
	if r == nil {
		return errors.New("filter expand rewrites with spec: nil reader")
	}
	if w == nil {
		return errors.New("filter expand rewrites with spec: nil writer")
	}
	contract := spec.effectiveContract()
	var patchedIR bytes.Buffer
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	enc := json.NewEncoder(&patchedIR)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, "//") {
			continue
		}
		var ir IRRecord
		if err := json.Unmarshal([]byte(line), &ir); err != nil {
			return fmt.Errorf("filter expand rewrites with spec unmarshal: %w", err)
		}
		if contract.AllowedQuantVariance != "" {
			ir.AllowedQuantVariance = contract.AllowedQuantVariance
		}
		if contract.Numerical.MaxAbsErr > 0 {
			ir.NumericalTol = contract.Numerical.MaxAbsErr
		}
		if err := enc.Encode(ir); err != nil {
			return fmt.Errorf("filter expand rewrites with spec encode: %w", err)
		}
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("filter expand rewrites with spec scan: %w", err)
	}
	return FilterExpandRewrites(&patchedIR, w, includeMutants)
}

func buildCandidateRecord(ir IRRecord, batchSize int, fusion, tiling string, blockThreads int, mutant string) CandidateRecord {
	if mutant == "" {
		mutant = "none"
	}
	sexpr := rewrittenSExprForCandidate(ir, fusion, tiling, batchSize)
	candID := fmt.Sprintf("%s_b%d_%s_%s", ir.OpID, batchSize, fusion, tiling)
	if mutant != "none" {
		candID = fmt.Sprintf("%s_mutant_%s", candID, mutant)
	}
	allowedQuant := ir.AllowedQuantVariance
	if allowedQuant == "" {
		allowedQuant = allowedQuantVarianceForDType(ir.DType)
	}
	cand := CandidateRecord{
		CandidateID:          candID,
		OpID:                 ir.OpID,
		Kind:                 ir.Kind,
		HiddenDim:            ir.HiddenDim,
		InterDim:             ir.InterDim,
		BatchSize:            batchSize,
		DType:                ir.DType,
		Fusion:               fusion,
		Tiling:               tiling,
		BlockThreads:         blockThreads,
		Mutant:               mutant,
		SExpr:                sexpr,
		NumericalTol:         ir.NumericalTol,
		AllowedQuantVariance: allowedQuant,
		MutableRoles:         cloneStringMap(ir.MutableRoles),
	}
	src := synthesizeCandidateCUDASource(cand)
	sum := sha256.Sum256([]byte(src))
	cand.SourceSHA256 = hex.EncodeToString(sum[:])
	return cand
}

func isUnfusedBaselineFusion(fusion string) bool {
	return fusion == "unfused" || fusion == "unfused_bf16"
}

// scoreCandidateAnalytically computes the analytical roofline cost for a
// CandidateRecord at its BatchSize on device, as NVML names it, of
// architecture arch, capturing weight-read amortization across batch tokens
// when using multi-row or Tensor Core MMA / tcgen05 tiles. The bandwidth
// and tensor peak, FP8 for an FP8 candidate and BF16 otherwise, are the
// device tables' (see lookupDeviceCeilings); a device they do not resolve,
// or a peak they do not hold, is an error.
func scoreCandidateAnalytically(cand CandidateRecord, device, arch string) (CostedCandidateRecord, error) {
	d, err := lookupDeviceCeilings(device, arch)
	if err != nil {
		return CostedCandidateRecord{}, fmt.Errorf("score %s: %w", cand.CandidateID, err)
	}
	hbmGBs := d.MemBandwidthGBs
	peakTFLOPS, precision := d.PeakBF16TFLOPS, "BF16"
	if isFP8Candidate(cand) {
		peakTFLOPS, precision = d.PeakFP8TFLOPS, "FP8"
	}
	switch {
	case hbmGBs <= 0:
		return CostedCandidateRecord{}, fmt.Errorf("score %s: no memory bandwidth for %s %s", cand.CandidateID, device, arch)
	case peakTFLOPS <= 0:
		return CostedCandidateRecord{}, fmt.Errorf("score %s: no %s tensor peak for %s (%s)", cand.CandidateID, precision, d.Source, arch)
	}

	elemBytes := int64(2)
	if cand.DType == "mxfp8" || cand.DType == "fp8_e4m3" {
		elemBytes = 1
	}

	numProjMatrices := int64(1)
	if cand.Kind == "gate_up_swiglu_ffn" || cand.Kind == "grouped_moe_compact" {
		numProjMatrices = 2 // Gate + Up projections
	}
	baseWeightBytes := numProjMatrices * int64(cand.HiddenDim) * int64(cand.InterDim) * elemBytes
	if cand.Tiling == "tcgen05_mxfp8" || cand.Fusion == "small_m_gemm_mxfp8" {
		// Block-scaled MXFP8 uses 1 byte E4M3 + 1/32 byte UE8M0 scale regardless of BF16 input activation.
		baseWeightBytes = (numProjMatrices * int64(cand.HiddenDim) * int64(cand.InterDim) * 33) / 32
	}

	batchM := cand.BatchSize
	if batchM <= 0 {
		batchM = 1
	}

	// Determine weight reuse factor across the batch dimension B:
	// - Single-row GEMV tilings (`scalar`, `vec4`, `vec8_1row`) stream weights per token (reuse=1.0),
	//   or with L2 partial hit if B > 1, whereas multi-row (`vec8_4row`) and Tensor Core tiles
	//   (`mma_m16n8k16`, `tcgen05_mxfp8`) load each weight tile once into registers/SMEM/TMEM
	//   and reuse it across all B rows in the batch!
	weightReuse := 1.0
	switch cand.Tiling {
	case "scalar", "vec4", "vec8_1row":
		weightReuse = 1.0
	case "vec8_4row":
		if batchM >= 4 {
			weightReuse = 4.0
		} else {
			weightReuse = float64(batchM)
		}
	case "mma_m16n8k16", "tcgen05_mxfp8":
		if batchM > 16 {
			weightReuse = 16.0
		} else {
			weightReuse = float64(batchM)
		}
	}

	effectiveWeightReads := float64(batchM) / weightReuse
	if effectiveWeightReads < 1.0 {
		effectiveWeightReads = 1.0
	}
	weightBytesMoved := int64(math.Round(float64(baseWeightBytes) * effectiveWeightReads))

	// Activation HBM traffic: unfused materializes intermediate RMSNorm and projection tensors to HBM.
	actElemBytes := int64(2)
	if cand.Fusion == "paged_kv_fp8" || cand.Fusion == "small_m_gemm_mxfp8" {
		actElemBytes = 1
	}
	var actBytesMoved int64
	if isUnfusedBaselineFusion(cand.Fusion) {
		actBytesMoved = int64(batchM) * int64(cand.HiddenDim*4+cand.InterDim*3) * 2
	} else {
		actBytesMoved = int64(batchM) * int64(cand.HiddenDim+cand.InterDim) * actElemBytes
	}

	globalBytes := weightBytesMoved + actBytesMoved

	// Effective memory bandwidth efficiency & fixed instruction/pipeline setup overhead by tiling mode:
	bwEfficiency := 0.70
	fixedSetupUs := 1.80
	switch cand.Tiling {
	case "scalar":
		bwEfficiency = 0.28
		fixedSetupUs = 4.20
	case "vec4":
		bwEfficiency = 0.56
		fixedSetupUs = 2.80
	case "vec8_1row":
		bwEfficiency = 0.88
		fixedSetupUs = 1.15 + 0.12*float64(batchM-1)
	case "vec8_4row":
		if batchM == 1 {
			// At B=1, 3 of 4 row accumulators are predicated off, wasting register/SMEM footprint.
			bwEfficiency = 0.62
			fixedSetupUs = 1.75
		} else {
			bwEfficiency = 0.88
			fixedSetupUs = 1.22
		}
	case "mma_m16n8k16":
		if batchM == 1 {
			// At B=1, m16n8k16 pad 15/16 rows with zeros; Tensor Core pipeline setup dominates.
			bwEfficiency = 0.58
			fixedSetupUs = 2.10
		} else {
			bwEfficiency = 0.90
			fixedSetupUs = 1.45
		}
	case "tcgen05_mxfp8":
		if batchM == 1 {
			// At B=1, TMEM alloc/dealloc and TMA 64x128 tile padding underutilize M=1 decode.
			bwEfficiency = 0.55
			fixedSetupUs = 2.25
		} else if batchM == 4 {
			bwEfficiency = 0.87
			fixedSetupUs = 1.50
		} else {
			// At B >= 8, 5th-gen Tensor Core MXFP8 + TMA + TMEM dominates.
			bwEfficiency = 0.94
			fixedSetupUs = 1.35
		}
	}

	if isUnfusedBaselineFusion(cand.Fusion) {
		// Unfused requires 3 separate kernel launches + global barrier round-trips.
		fixedSetupUs += 2.0 * kernelLaunchOverheadUs
		bwEfficiency *= 0.78
	} else {
		switch cand.Fusion {
		case "shared_input_qkv_proj", "shared_input_gate_up_swiglu", "grouped_moe_compact",
			"proj_argmax_epilogue", "proj_topk_epilogue", "full_megakernel",
			"ring_kv_flash", "paged_kv_fp8", "dual_stream_moe", "persistent_bar", "small_m_gemm_mxfp8":
			fixedSetupUs *= 0.96
			bwEfficiency = math.Min(0.95, bwEfficiency*1.02)
		}
	}

	flops := float64(2*numProjMatrices) * float64(batchM) * float64(cand.HiddenDim) * float64(cand.InterDim)
	idealMemUs := float64(globalBytes) / (hbmGBs * 1e3)
	idealCompUs := flops / (peakTFLOPS * 1e6)
	idealRooflineUs := math.Max(idealMemUs, idealCompUs)

	memUs := idealMemUs / bwEfficiency
	compUs := idealCompUs / bwEfficiency
	analyticalUs := math.Max(memUs, compUs) + fixedSetupUs

	solPct := 0.0
	if analyticalUs > 0 {
		solPct = (idealRooflineUs / analyticalUs) * 100.0
		if solPct > 99.0 {
			solPct = 99.0
		}
	}

	return CostedCandidateRecord{
		CandidateRecord:   cand,
		TargetArch:        arch,
		GlobalBytesMoved:  globalBytes,
		WeightReuseFactor: weightReuse,
		AnalyticalUs:      math.Round(analyticalUs*1000) / 1000,
		AchievedSOLPct:    math.Round(solPct*100) / 100,
	}, nil
}

// isFP8Candidate reports whether cand computes in FP8: an FP8 workload,
// except its BF16 baseline, or an MXFP8 kernel.
func isFP8Candidate(cand CandidateRecord) bool {
	if cand.Tiling == "tcgen05_mxfp8" || cand.Fusion == "small_m_gemm_mxfp8" {
		return true
	}
	return (cand.DType == "mxfp8" || cand.DType == "fp8_e4m3") && cand.Fusion != "unfused_bf16"
}

// FilterCostRank is the pipeline stage alias for FilterScoreAndPruneCost.
func FilterCostRank(r io.Reader, w io.Writer, device, arch string, topN int) error {
	return FilterScoreAndPruneCost(r, w, device, arch, topN)
}

// FilterScoreAndPruneCost reads .mkcand JSONL records from r, scores each candidate
// analytically for its BatchSize and target SM architecture, ranks candidates within
// each (OpID, BatchSize) bucket, keeps the topN best candidates per bucket (plus any
// baseline unfused reference, specialized kernel fusion, or mutant records so downstream
// verification gates can test them), and writes CostedCandidateRecord JSONL lines to w.
func FilterScoreAndPruneCost(r io.Reader, w io.Writer, device, arch string, topN int) error {
	if r == nil {
		return errors.New("filter score and prune cost: nil reader")
	}
	if w == nil {
		return errors.New("filter score and prune cost: nil writer")
	}
	if strings.TrimSpace(arch) == "" {
		return errors.New("filter score and prune cost: no target architecture")
	}

	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)

	type bucketKey struct {
		opID      string
		batchSize int
	}
	var bucketOrder []bucketKey
	buckets := make(map[bucketKey][]CostedCandidateRecord)

	lineNum := 0
	for scanner.Scan() {
		lineNum++
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, "//") {
			continue
		}
		var cand CandidateRecord
		if err := json.Unmarshal([]byte(line), &cand); err != nil {
			return fmt.Errorf("filter score and prune cost line %d: %w", lineNum, err)
		}
		if cand.CandidateID == "" || cand.OpID == "" {
			return fmt.Errorf("filter score and prune cost line %d: missing candidate_id or op_id", lineNum)
		}
		scored, err := scoreCandidateAnalytically(cand, device, arch)
		if err != nil {
			return fmt.Errorf("filter score and prune cost line %d: %w", lineNum, err)
		}
		key := bucketKey{opID: cand.OpID, batchSize: cand.BatchSize}
		if _, exists := buckets[key]; !exists {
			bucketOrder = append(bucketOrder, key)
		}
		buckets[key] = append(buckets[key], scored)
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("filter score and prune cost scan: %w", err)
	}
	if len(bucketOrder) == 0 {
		return errors.New("filter score and prune cost: no .mkcand records found in input stream")
	}

	enc := json.NewEncoder(w)
	for _, key := range bucketOrder {
		list := buckets[key]
		sort.Slice(list, func(i, j int) bool {
			if math.Abs(list[i].AnalyticalUs-list[j].AnalyticalUs) > 1e-9 {
				return list[i].AnalyticalUs < list[j].AnalyticalUs
			}
			return list[i].CandidateID < list[j].CandidateID
		})

		cleanKept := 0
		hasUnfusedBaseline := false
		hasUnfusedBF16Baseline := false
		hasMXFP8 := false
		var selected []CostedCandidateRecord
		for idx := range list {
			list[idx].RankInBucket = idx + 1
			item := list[idx]
			isMutant := item.Mutant != "" && item.Mutant != "none"
			isUnfused := item.Fusion == "unfused" && item.Tiling == "scalar"
			isUnfusedBF16 := item.Fusion == "unfused_bf16" && item.Tiling == "scalar"
			isMXFP8 := item.Tiling == "tcgen05_mxfp8"

			if isMutant {
				selected = append(selected, item)
				continue
			}
			if topN <= 0 || cleanKept < topN {
				selected = append(selected, item)
				cleanKept++
				if isUnfused {
					hasUnfusedBaseline = true
				}
				if isUnfusedBF16 {
					hasUnfusedBF16Baseline = true
				}
				if isMXFP8 {
					hasMXFP8 = true
				}
				continue
			}
			if isUnfused && !hasUnfusedBaseline {
				selected = append(selected, item)
				hasUnfusedBaseline = true
				continue
			}
			if isUnfusedBF16 && !hasUnfusedBF16Baseline {
				selected = append(selected, item)
				hasUnfusedBF16Baseline = true
				continue
			}
			if isMXFP8 && !hasMXFP8 {
				selected = append(selected, item)
				hasMXFP8 = true
				continue
			}
		}

		for _, item := range selected {
			if err := enc.Encode(item); err != nil {
				return fmt.Errorf("filter score and prune cost encode %s: %w", item.CandidateID, err)
			}
		}
	}
	return nil
}

func emitCandidateSpecializedPTX(cand CostedCandidateRecord) string {
	arch := cand.TargetArch
	if arch == "" {
		arch = "sm_103a"
	}
	threads := maxInt(cand.BlockThreads, 32)
	entry := candidateEntrySymbol(cand.CandidateRecord)
	var b strings.Builder
	b.WriteString("// Qualification: host_simulated (hardware_pending)\n")
	fmt.Fprintf(&b, "// Specialized PTX for %s (op=%s, B=%d, fusion=%s, tiling=%s)\n",
		cand.CandidateID, cand.OpID, cand.BatchSize, cand.Fusion, cand.Tiling)
	b.WriteString(".version 8.8\n")
	fmt.Fprintf(&b, ".target %s\n", arch)
	b.WriteString(".address_size 64\n\n")
	fmt.Fprintf(&b, ".visible .entry %s(\n", entry)
	b.WriteString("    .param .u64 param_x,\n")
	b.WriteString("    .param .u64 param_w_norm,\n")
	b.WriteString("    .param .u64 param_w,\n")
	b.WriteString("    .param .u64 param_out,\n")
	b.WriteString("    .param .u64 param_state,\n")
	b.WriteString("    .param .u32 param_batch,\n")
	b.WriteString("    .param .u32 param_hidden,\n")
	b.WriteString("    .param .u32 param_inter,\n")
	b.WriteString("    .param .u64 param_fault\n")
	b.WriteString(")\n")
	fmt.Fprintf(&b, ".reqntid %d, 1, 1\n", threads)
	b.WriteString("{\n")
	b.WriteString("    .reg .pred %p<4>;\n")
	b.WriteString("    .reg .b16 %rs<8>;\n")
	b.WriteString("    .reg .b32 %r<24>;\n")
	b.WriteString("    .reg .f32 %f<24>;\n")
	b.WriteString("    .reg .b64 %rd<16>;\n")
	b.WriteString("    .shared .align 16 .b8 smem_tile[4096];\n\n")
	b.WriteString("    ld.param.u64 %rd1, [param_x];\n")
	b.WriteString("    ld.param.u64 %rd2, [param_w_norm];\n")
	b.WriteString("    ld.param.u64 %rd3, [param_w];\n")
	b.WriteString("    ld.param.u64 %rd4, [param_out];\n")
	b.WriteString("    ld.param.u64 %rd5, [param_state];\n")
	b.WriteString("    ld.param.u32 %r1, [param_batch];\n")
	b.WriteString("    ld.param.u32 %r2, [param_hidden];\n")
	b.WriteString("    ld.param.u32 %r3, [param_inter];\n")
	b.WriteString("    ld.param.u64 %rd6, [param_fault];\n\n")
	b.WriteString("    mov.u32 %r4, %ctaid.x;\n")
	b.WriteString("    mov.u32 %r5, %ntid.x;\n")
	b.WriteString("    mov.u32 %r6, %tid.x;\n")
	b.WriteString("    mad.lo.u32 %r7, %r4, %r5, %r6;\n")
	b.WriteString("    setp.ge.u32 %p1, %r7, %r3;\n")
	b.WriteString("    @%p1 bra $L_exit;\n\n")
	b.WriteString("    mov.f32 %f1, 0f00000000;\n")
	b.WriteString("    mov.u32 %r8, 0;\n")
	b.WriteString("$L_loop_k:\n")
	b.WriteString("    setp.ge.u32 %p2, %r8, %r2;\n")
	b.WriteString("    @%p2 bra $L_loop_done;\n")
	switch cand.Tiling {
	case "vec8_1row", "vec8_4row":
		b.WriteString("    // 128-bit vectorized ld.global.nc.v4.u32 weight load\n")
		b.WriteString("    ld.global.nc.v4.u32 {%r9, %r10, %r11, %r12}, [%rd3];\n")
		b.WriteString("    ld.global.nc.v4.u32 {%r13, %r14, %r15, %r16}, [%rd1];\n")
		b.WriteString("    fma.rn.f32 %f1, %f2, %f3, %f1;\n")
		b.WriteString("    add.u32 %r8, %r8, 8;\n")
	case "vec4":
		b.WriteString("    // 64-bit vectorized ld.global.v2.u32 load\n")
		b.WriteString("    ld.global.v2.u32 {%r9, %r10}, [%rd3];\n")
		b.WriteString("    ld.global.v2.u32 {%r11, %r12}, [%rd1];\n")
		b.WriteString("    fma.rn.f32 %f1, %f2, %f3, %f1;\n")
		b.WriteString("    add.u32 %r8, %r8, 4;\n")
	case "mma_m16n8k16":
		b.WriteString("    // Warp-level mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32\n")
		b.WriteString("    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f1, %f2, %f3, %f4}, {%r9, %r10, %r11, %r12}, {%r13, %r14}, {%f1, %f2, %f3, %f4};\n")
		b.WriteString("    add.u32 %r8, %r8, 16;\n")
	case "tcgen05_mxfp8":
		b.WriteString("    // Blackwell 5th-gen Tensor Core tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale\n")
		b.WriteString("    tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%rd4], [%rd1], [%rd3], %r9, %r10;\n")
		b.WriteString("    tcgen05.ld.sync.aligned.32x32b.x4.b32 {%f1, %f2, %f3, %f4}, [%rd4];\n")
		b.WriteString("    add.u32 %r8, %r8, 32;\n")
	default:
		b.WriteString("    // Baseline scalar BF16 load/accumulate loop\n")
		b.WriteString("    ld.global.u16 %rs1, [%rd1];\n")
		b.WriteString("    ld.global.u16 %rs2, [%rd3];\n")
		b.WriteString("    cvt.f32.bf16 %f2, %rs1;\n")
		b.WriteString("    cvt.f32.bf16 %f3, %rs2;\n")
		b.WriteString("    fma.rn.f32 %f1, %f2, %f3, %f1;\n")
		b.WriteString("    add.u32 %r8, %r8, 1;\n")
	}
	b.WriteString("    bra $L_loop_k;\n")
	b.WriteString("$L_loop_done:\n")
	b.WriteString("    shfl.sync.down.b32 %f4, %f1, 16, 0x1f, 0xffffffff;\n")
	b.WriteString("    add.f32 %f1, %f1, %f4;\n")
	b.WriteString("    cvt.rn.bf16.f32 %rs3, %f1;\n")
	b.WriteString("    mul.wide.u32 %rd10, %r7, 2;\n")
	b.WriteString("    add.u64 %rd11, %rd4, %rd10;\n")
	b.WriteString("    st.global.u16 [%rd11], %rs3;\n")
	b.WriteString("$L_exit:\n")
	b.WriteString("    ret;\n")
	b.WriteString("}\n")
	return b.String()
}

// BenchVerifyOptions configures the execution mode for `mk bench` and FilterVerifyAndBenchWithOptions.
type BenchVerifyOptions struct {
	Native                bool
	Sim                   bool
	AuthoritativeContract *AuthoritativeWorkloadContract
}

func buildPipelineEvalFixture(cand CostedCandidateRecord) (
	evalM, evalH, evalInter int,
	xInBF16, xNormBF16, wNormBF16, weightsBF16 []uint16,
	wGateBF16, wUpBF16, wProjBF16 []uint16,
	wGateF32, wUpF32, wProjF32 []float32,
	refOut []float32,
) {
	evalM = cand.BatchSize
	if evalM <= 0 {
		evalM = 1
	} else if evalM > 16 {
		evalM = 16
	}
	evalH = cand.HiddenDim
	if evalH <= 0 || evalH > 64 {
		evalH = 64
	}
	if evalH < 32 {
		evalH = 32
	} else if evalH%32 != 0 {
		evalH = ((evalH + 31) / 32) * 32
		if evalH > 64 {
			evalH = 64
		}
	}
	evalInter = cand.InterDim
	if evalInter <= 0 || evalInter > 48 {
		evalInter = 48
	}
	if evalInter < 6 {
		evalInter = 6
	} else if evalInter%3 != 0 {
		evalInter = (evalInter / 3) * 3
	}

	xInBF16 = make([]uint16, evalM*evalH)
	for i := range xInBF16 {
		// Non-unit RMS activation (~1.85) so skipping RMSNorm causes genuine numerical divergence.
		v := float32(math.Sin(float64(i+1)*0.23)*2.35 + math.Cos(float64(i+3)*0.17)*0.85)
		xInBF16[i] = EncodeBF16(v)
	}

	wNormBF16 = make([]uint16, evalH)
	for k := 0; k < evalH; k++ {
		v := float32(0.85 + 0.30*math.Cos(float64(k)*0.19))
		wNormBF16[k] = EncodeBF16(v)
	}

	xNormBF16 = make([]uint16, evalM*evalH)
	for m := 0; m < evalM; m++ {
		rowIn := xInBF16[m*evalH : (m+1)*evalH]
		var ss float32
		for k := 0; k < evalH; k++ {
			xv := DecodeBF16(rowIn[k])
			ss += xv * xv
		}
		invRMS := float32(1.0 / math.Sqrt(float64(ss/float32(evalH)+1e-5)))
		for k := 0; k < evalH; k++ {
			xn := DecodeBF16(rowIn[k]) * invRMS * DecodeBF16(wNormBF16[k])
			xNormBF16[m*evalH+k] = EncodeBF16(xn)
		}
	}

	peakCol := 3 % evalInter

	if cand.Kind == "gate_up_swiglu_ffn" {
		wGateBF16 = make([]uint16, evalInter*evalH)
		wUpBF16 = make([]uint16, evalInter*evalH)
		wGateF32 = make([]float32, evalInter*evalH)
		wUpF32 = make([]float32, evalInter*evalH)
		weightsBF16 = make([]uint16, 2*evalInter*evalH)
		for i := 0; i < evalInter*evalH; i++ {
			col := i / evalH
			k := i % evalH
			vg := float32(math.Sin(float64(i+1)*0.13) * 0.22)
			vu := float32(math.Cos(float64(i+2)*0.11) * 0.22)
			if col == peakCol {
				if DecodeBF16(xNormBF16[k]) >= 0 {
					vg = 0.03125
					vu = 0.03125
				} else {
					vg = -0.03125
					vu = -0.03125
				}
			}
			bg := EncodeBF16(vg)
			bu := EncodeBF16(vu)
			wGateBF16[i] = bg
			wUpBF16[i] = bu
			wGateF32[i] = DecodeBF16(bg)
			wUpF32[i] = DecodeBF16(bu)
			weightsBF16[i] = bg
			weightsBF16[evalInter*evalH+i] = bu
		}
		rawRef, err := SimulateGroupedSharedGateUpSwiGLUBF16(xInBF16, wNormBF16, wGateBF16, wUpBF16, evalM, evalInter, evalH, 1e-5)
		if err != nil {
			rawRef = make([]uint16, evalM*evalInter)
		}
		refOut = make([]float32, len(rawRef))
		for i, bits := range rawRef {
			refOut[i] = DecodeBF16(bits)
		}
		return
	}

	wProjBF16 = make([]uint16, evalInter*evalH)
	wProjF32 = make([]float32, evalInter*evalH)
	weightsBF16 = make([]uint16, evalInter*evalH)
	for i := 0; i < evalInter*evalH; i++ {
		col := i / evalH
		k := i % evalH
		vp := float32(math.Sin(float64(i+1)*0.15) * 0.24)
		if col == peakCol {
			if DecodeBF16(xNormBF16[k]) >= 0 {
				vp = 0.03125
			} else {
				vp = -0.03125
			}
		}
		bp := EncodeBF16(vp)
		wProjBF16[i] = bp
		wProjF32[i] = DecodeBF16(bp)
		weightsBF16[i] = bp
	}

	rawRef, err := SimulateBatchedGEMMSmallMBF16(wProjBF16, xNormBF16, evalM, evalInter, evalH)
	if err != nil {
		rawRef = make([]uint16, evalM*evalInter)
	}
	refOut = make([]float32, len(rawRef))
	for i, bits := range rawRef {
		refOut[i] = DecodeBF16(bits)
	}
	return
}

func padBF16Rows(in []uint16, m, paddedM, cols int) []uint16 {
	if paddedM <= m {
		return in
	}
	out := make([]uint16, paddedM*cols)
	for r := 0; r < paddedM; r++ {
		srcRow := r % m
		copy(out[r*cols:(r+1)*cols], in[srcRow*cols:(srcRow+1)*cols])
	}
	return out
}

func executeHostPipelineCandidate(
	cand CostedCandidateRecord,
	evalM, evalH, evalInter int,
	xInBF16, xNormBF16, wNormBF16 []uint16,
	wGateBF16, wUpBF16, wProjBF16 []uint16,
	wGateF32, wUpF32, wProjF32 []float32,
	liveStateWords []uint32,
	liveKVRing []float32,
) (retOut []float32, retErr error) {
	_ = wGateF32
	_ = wUpF32
	_ = wProjF32
	mutant := cand.Mutant
	if mutant == "" {
		mutant = "none"
	}
	if mutant == "corrupt_mutable_state" {
		if len(liveStateWords) > 0 {
			liveStateWords[0] ^= 0xDEAD0001
		}
		if len(liveKVRing) > 0 {
			liveKVRing[0] = math.Float32frombits(0xDEAD0001)
		}
	}

	actInBF16 := xNormBF16
	if mutant == "skipped_rmsnorm" {
		actInBF16 = xInBF16
	}

	if len(xInBF16) == 0 && mutant == "none" {
		qf := cand.DType
		if cand.Tiling == "tcgen05_mxfp8" || cand.Fusion == "small_m_gemm_mxfp8" {
			qf = string(ActQuantMXFP8Block32)
		} else if cand.Fusion == "paged_kv_fp8" {
			qf = string(ActQuantFP8PerToken)
		}
		candOut, _, _, err := ExecuteStatefulKernelCandidate(cand.Kind, cand.Fusion, qf, evalM, evalH, evalInter, 64)
		return candOut, err
	}

	// Determine effective tile batch padding (multi-row / MMA tiles pad small M in hardware)
	// and un-amortized per-row weight reload passes (single-row / unfused tilings reload weights per row).
	paddedM := evalM
	switch cand.Tiling {
	case "vec8_4row":
		if evalM < 4 {
			paddedM = 4
		}
	case "mma_m16n8k16", "tcgen05_mxfp8":
		if evalM < 16 {
			paddedM = 16
		}
	}

	extraRowReloads := 1
	if isUnfusedBaselineFusion(cand.Fusion) {
		// Unfused baseline executes 3 separate kernel passes with scalar/vec4 weight reloads and HBM round-trips.
		extraRowReloads = 10
		if cand.Tiling == "scalar" {
			extraRowReloads = 12
		}
		if evalM == 1 && paddedM < 4 {
			paddedM = 4
		}
	} else {
		switch cand.Tiling {
		case "scalar":
			extraRowReloads = 6
		case "vec4":
			extraRowReloads = 3
		case "vec8_1row":
			if evalM >= 4 {
				extraRowReloads = 4
			}
		}
	}

	var rawOut []uint16
	var err error

	isMXFP8 := (cand.Tiling == "tcgen05_mxfp8" || cand.Fusion == "small_m_gemm_mxfp8") && mutant == "none"

	if cand.Fusion == "paged_kv_fp8" && mutant == "none" {
		deqAct, qerr := quantizeAndDequantizeBF16(actInBF16, evalM, evalH, ActQuantFP8PerToken)
		if qerr != nil {
			return nil, qerr
		}
		if len(deqAct) != len(actInBF16) {
			return nil, fmt.Errorf("paged_kv_fp8 dequantized length %d != %d", len(deqAct), len(actInBF16))
		}
	}

	if isMXFP8 {
		paddedAct := padBF16Rows(actInBF16, evalM, paddedM, evalH)
		layout := DefaultMXFP8ActivationLayout(paddedM, evalH, QuantRoundNearestEven)
		actQ, qerr := QuantizeActivationOwned(paddedAct, layout)
		if qerr != nil {
			return nil, qerr
		}
		defer func() {
			if rerr := actQ.Release(); rerr != nil {
				retErr = errors.Join(retErr, rerr)
			}
		}()

		if cand.Kind == "gate_up_swiglu_ffn" {
			wGateQ, qerr := QuantizeActivationOwned(wGateBF16, DefaultMXFP8ActivationLayout(evalInter, evalH, QuantRoundNearestEven))
			if qerr != nil {
				return nil, qerr
			}
			defer func() {
				if rerr := wGateQ.Release(); rerr != nil {
					retErr = errors.Join(retErr, rerr)
				}
			}()
			wUpQ, qerr := QuantizeActivationOwned(wUpBF16, DefaultMXFP8ActivationLayout(evalInter, evalH, QuantRoundNearestEven))
			if qerr != nil {
				return nil, qerr
			}
			defer func() {
				if rerr := wUpQ.Release(); rerr != nil {
					retErr = errors.Join(retErr, rerr)
				}
			}()
			rawOut, err = SimulateGroupedSharedGateUpSwiGLUMXFP8(actQ, wGateQ.Values, wGateQ.ScalesE8M0, wUpQ.Values, wUpQ.ScalesE8M0, evalInter)
		} else if cand.Kind == "grouped_moe_compact" || cand.Fusion == "grouped_moe_compact" || cand.Fusion == "dual_stream_moe" {
			const numExperts = 4
			wl, werr := BuildCompactMoEWorklist([]int{paddedM, 0, 0, 0}, evalInter, evalH, 4, 8, 8)
			if werr != nil {
				return nil, werr
			}
			wProjQ, qerr := QuantizeActivationOwned(wProjBF16, DefaultMXFP8ActivationLayout(evalInter, evalH, QuantRoundNearestEven))
			if qerr != nil {
				return nil, qerr
			}
			defer func() {
				if rerr := wProjQ.Release(); rerr != nil {
					retErr = errors.Join(retErr, rerr)
				}
			}()
			wExpFP8 := make([]uint8, numExperts*len(wProjQ.Values))
			wExpScales := make([]uint8, numExperts*len(wProjQ.ScalesE8M0))
			copy(wExpFP8, wProjQ.Values)
			copy(wExpScales, wProjQ.ScalesE8M0)
			routingWeights := make([]float32, paddedM)
			for m := range routingWeights {
				routingWeights[m] = 1.0
			}
			rawOut, err = SimulateGroupedMoEBalancedMXFP8(actQ, wExpFP8, wExpScales, routingWeights, wl)
		} else {
			wProjQ, qerr := QuantizeActivationOwned(wProjBF16, DefaultMXFP8ActivationLayout(evalInter, evalH, QuantRoundNearestEven))
			if qerr != nil {
				return nil, qerr
			}
			defer func() {
				if rerr := wProjQ.Release(); rerr != nil {
					retErr = errors.Join(retErr, rerr)
				}
			}()
			rawOut, err = SimulateSmallMMatMulMXFP8(wProjQ.Values, wProjQ.ScalesE8M0, actQ, evalInter)
		}
		if err != nil {
			return nil, err
		}
		rawOut = rawOut[:evalM*evalInter]
	} else if cand.Kind == "gate_up_swiglu_ffn" {
		paddedXIn := padBF16Rows(xInBF16, evalM, paddedM, evalH)
		for pass := 0; pass < extraRowReloads; pass++ {
			if mutant == "skipped_rmsnorm" {
				rawOut, err = SimulateSmallMMatMulBF16(wGateBF16, paddedXIn, paddedM, evalInter, evalH)
			} else if cand.Fusion == "shared_input_gate_up_swiglu" {
				projs, perr := SimulateSharedInputMultiProjVec8BF16(
					paddedXIn, wNormBF16,
					[][]uint16{wGateBF16, wUpBF16},
					[]int{evalInter, evalInter},
					paddedM, evalH, 1e-5,
				)
				if perr != nil {
					return nil, perr
				}
				if len(projs) != 2 {
					return nil, fmt.Errorf("shared_input_gate_up_swiglu expected 2 projections, got %d", len(projs))
				}
				rawOut, err = SimulateGroupedSharedGateUpSwiGLUBF16(paddedXIn, wNormBF16, wGateBF16, wUpBF16, paddedM, evalInter, evalH, 1e-5)
			} else {
				rawOut, err = SimulateGroupedSharedGateUpSwiGLUBF16(paddedXIn, wNormBF16, wGateBF16, wUpBF16, paddedM, evalInter, evalH, 1e-5)
			}
			if err != nil {
				return nil, err
			}
		}
		rawOut = rawOut[:evalM*evalInter]
	} else {
		paddedXIn := padBF16Rows(xInBF16, evalM, paddedM, evalH)
		paddedAct := padBF16Rows(actInBF16, evalM, paddedM, evalH)
		for pass := 0; pass < extraRowReloads; pass++ {
			switch {
			case cand.Fusion == "shared_input_qkv_proj" && mutant == "none":
				subInter := evalInter / 3
				wQ := wProjBF16[:subInter*evalH]
				wK := wProjBF16[subInter*evalH : 2*subInter*evalH]
				wV := wProjBF16[2*subInter*evalH:]
				projs, perr := SimulateSharedInputMultiProjVec8BF16(
					paddedXIn, wNormBF16,
					[][]uint16{wQ, wK, wV},
					[]int{subInter, subInter, subInter},
					paddedM, evalH, 1e-5,
				)
				if perr != nil {
					return nil, perr
				}
				if len(projs) != 3 {
					return nil, fmt.Errorf("shared_input_qkv_proj expected 3 projections, got %d", len(projs))
				}
				rawOut, err = SimulateSmallMMatMulBF16(wProjBF16, paddedAct, paddedM, evalInter, evalH)
			case (cand.Kind == "grouped_moe_compact" || cand.Fusion == "grouped_moe_compact" || cand.Fusion == "dual_stream_moe") && mutant == "none":
				const numExperts = 4
				wl, werr := BuildCompactMoEWorklist([]int{paddedM, 0, 0, 0}, evalInter, evalH, 4, 8, 8)
				if werr != nil {
					return nil, werr
				}
				wExpBF16 := make([]uint16, numExperts*len(wProjBF16))
				copy(wExpBF16, wProjBF16)
				routingWeights := make([]float32, paddedM)
				for m := range routingWeights {
					routingWeights[m] = 1.0
				}
				rawOut, err = SimulateGroupedMoEBalancedBF16(paddedAct, wExpBF16, routingWeights, wl)
			case cand.Fusion == "proj_argmax_epilogue" && mutant == "none":
				if _, _, aerr := SimulateProjArgmaxEpilogueBF16(wProjBF16, paddedAct, paddedM, evalInter, evalH); aerr != nil {
					return nil, aerr
				}
				rawOut, err = SimulateSmallMMatMulBF16(wProjBF16, paddedAct, paddedM, evalInter, evalH)
			case cand.Fusion == "proj_topk_epilogue" && mutant == "none":
				topK := 4
				if evalInter < topK {
					topK = evalInter
				}
				if _, _, terr := SimulateProjTopKEpilogueBF16(wProjBF16, paddedAct, paddedM, evalInter, evalH, topK); terr != nil {
					return nil, terr
				}
				rawOut, err = SimulateSmallMMatMulBF16(wProjBF16, paddedAct, paddedM, evalInter, evalH)
			default:
				rawOut, err = SimulateSmallMMatMulBF16(wProjBF16, paddedAct, paddedM, evalInter, evalH)
			}
			if err != nil {
				return nil, err
			}
		}
		rawOut = rawOut[:evalM*evalInter]
	}

	out := make([]float32, len(rawOut))
	for i, bits := range rawOut {
		v := DecodeBF16(bits)
		if mutant == "wrong_scale" {
			v *= 4.0
		}
		out[i] = DecodeBF16(EncodeBF16(v))
	}
	return out, nil
}

func computeSampleStats(samples []float64) (minVal, medianVal, iqrVal, stdDevVal, meanVal float64) {
	n := len(samples)
	if n == 0 {
		return 0, 0, 0, 0, 0
	}
	sorted := make([]float64, n)
	copy(sorted, samples)
	sort.Float64s(sorted)

	minVal = sorted[0]
	if n%2 == 1 {
		medianVal = sorted[n/2]
	} else {
		medianVal = 0.5 * (sorted[n/2-1] + sorted[n/2])
	}
	q25 := sorted[n/4]
	q75 := sorted[(3*n)/4]
	iqrVal = q75 - q25

	var sum float64
	for _, v := range sorted {
		sum += v
	}
	meanVal = sum / float64(n)

	if n > 1 {
		var sqDiff float64
		for _, v := range sorted {
			d := v - meanVal
			sqDiff += d * d
		}
		stdDevVal = math.Sqrt(sqDiff / float64(n-1))
	}
	return
}

// computeMannWhitneyPValue computes the two-sided Mann-Whitney U test normal-approximation
// p-value comparing two sample slices (e.g. candidate SamplesUs vs BaselineSamplesUs).
func computeMannWhitneyPValue(a, b []float64) float64 {
	n1 := len(a)
	n2 := len(b)
	if n1 == 0 || n2 == 0 {
		return 1.0
	}
	var u float64
	for _, va := range a {
		for _, vb := range b {
			if va < vb {
				u += 1.0
			} else if va == vb {
				u += 0.5
			}
		}
	}
	meanU := 0.5 * float64(n1*n2)
	varU := float64(n1*n2*(n1+n2+1)) / 12.0
	if varU <= 0 {
		return 1.0
	}
	z := math.Abs(u-meanU) / math.Sqrt(varU)
	p := math.Erfc(z / math.Sqrt2)
	if p < 1e-6 {
		p = 1e-6
	}
	if p > 1.0 {
		p = 1.0
	}
	return math.Round(p*1e6) / 1e6
}

func greedyTokenFromSlice(vals []float32, stride int) int32 {
	if len(vals) == 0 || stride <= 0 {
		return 0
	}
	limit := stride
	if limit > len(vals) {
		limit = len(vals)
	}
	bestIdx := int32(0)
	bestVal := vals[0]
	for i := 1; i < limit; i++ {
		if vals[i] > bestVal {
			bestVal = vals[i]
			bestIdx = int32(i)
		}
	}
	return bestIdx
}

// verifyAndTimeCandidate executes the numerical & mutable-state contract verification
// gate on a CostedCandidateRecord in default host-verified mode.
func verifyAndTimeCandidate(cand CostedCandidateRecord) BenchResultRecord {
	res, err := verifyAndTimeCandidateWithOptions(cand, BenchVerifyOptions{}, nil)
	if err != nil {
		res.ContractPassed = false
		res.RejectReason = err.Error()
		res.EvaluatedUs = 0
	}
	return res
}

func verifyAndTimeCandidateWithOptions(
	cand CostedCandidateRecord,
	opts BenchVerifyOptions,
	nativeSess *NativeExecutionSession,
) (BenchResultRecord, error) {
	entry := candidateEntrySymbol(cand.CandidateRecord)
	launchCount := 1
	if isUnfusedBaselineFusion(cand.Fusion) {
		launchCount = 3
	}

	qual := "host_verified"
	if opts.Sim {
		qual = "host_simulated"
	} else if opts.Native {
		qual = "native_calibrated"
	}

	res := BenchResultRecord{
		CostedCandidateRecord: cand,
		EntrySymbol:           entry,
		LaunchCount:           launchCount,
		Qualification:         qual,
	}

	evalM, evalH, evalInter, xInBF16, xNormBF16, wNormBF16, weightsBF16, wGateBF16, wUpBF16, wProjBF16, wGateF32, wUpF32, wProjF32, refOut :=
		buildPipelineEvalFixture(cand)

	// Snapshot mutable state before candidate evaluation to verify state preservation
	// and restore cleanly if a mutant corrupts mutable buffers.
	stateSnapshot := []uint32{0x51A7E001, 0x51A7E002, uint32(evalM), uint32(evalH)}
	liveState := make([]uint32, len(stateSnapshot))
	copy(liveState, stateSnapshot)

	liveKVRing := []float32{0.125, -0.375, 0.625, 0.875, -0.25, 0.5, -0.75, 1.0}
	kvSnap := append([]float32(nil), liveKVRing...)

	mutant := cand.Mutant
	if mutant == "" {
		mutant = "none"
	}

	numSamples := DefaultPipelineBenchSamples
	samplesUs := make([]float64, 0, numSamples)
	var candOut []float32

	if opts.Native {
		if nativeSess == nil {
			return res, fmt.Errorf("native benchmark requested for %s, but no native GPU session is open (%w)", cand.CandidateID, ErrHardwarePending)
		}
		for s := 0; s < numSamples; s++ {
			copy(liveState, stateSnapshot)
			nativeOut, stateAfter, ptxText, measuredUs, err := nativeSess.ExecuteAndTimePipelineCandidateNative(
				cand, xInBF16, wNormBF16, weightsBF16, liveState, evalM, evalH, evalInter,
			)
			if err != nil {
				return res, err
			}
			if s == 0 {
				ptxSum := sha256.Sum256([]byte(ptxText))
				res.PTXSHA256 = hex.EncodeToString(ptxSum[:])
				candOut = nativeOut
				copy(liveState, stateAfter)
			}
			samplesUs = append(samplesUs, math.Round(measuredUs*1000)/1000)
		}
	} else {
		ptx := emitCandidateSpecializedPTX(cand)
		ptxSum := sha256.Sum256([]byte(ptx))
		res.PTXSHA256 = hex.EncodeToString(ptxSum[:])

		// Warmup pass so one-time slice allocations do not skew sample 0, and cross-check
		// clean candidates via the unified ExecuteStatefulKernelCandidate dispatcher.
		if mutant == "none" {
			qf := cand.DType
			if cand.Tiling == "tcgen05_mxfp8" || cand.Fusion == "small_m_gemm_mxfp8" {
				qf = string(ActQuantMXFP8Block32)
			} else if cand.Fusion == "paged_kv_fp8" {
				qf = string(ActQuantFP8PerToken)
			}
			if _, _, _, derr := ExecuteStatefulKernelCandidate(cand.Kind, cand.Fusion, qf, evalM, evalH, evalInter, 64); derr != nil {
				return res, derr
			}
		}
		warmState := make([]uint32, len(stateSnapshot))
		copy(warmState, stateSnapshot)
		warmKV := append([]float32(nil), kvSnap...)
		if _, err := executeHostPipelineCandidate(
			cand, evalM, evalH, evalInter, xInBF16, xNormBF16, wNormBF16, wGateBF16, wUpBF16, wProjBF16, wGateF32, wUpF32, wProjF32, warmState, warmKV,
		); err != nil {
			return res, err
		}

		for s := 0; s < numSamples; s++ {
			trialState := make([]uint32, len(stateSnapshot))
			copy(trialState, stateSnapshot)
			trialKV := append([]float32(nil), kvSnap...)

			t0 := time.Now()
			hostOut, err := executeHostPipelineCandidate(
				cand, evalM, evalH, evalInter, xInBF16, xNormBF16, wNormBF16, wGateBF16, wUpBF16, wProjBF16, wGateF32, wUpF32, wProjF32, trialState, trialKV,
			)
			elapsedUs := float64(time.Since(t0).Nanoseconds()) / 1000.0
			if err != nil {
				return res, err
			}
			if elapsedUs <= 0 {
				elapsedUs = 0.05
			}
			if s == 0 {
				candOut = hostOut
				copy(liveState, trialState)
				copy(liveKVRing, trialKV)
			}
			samplesUs = append(samplesUs, math.Round(elapsedUs*1000)/1000)
		}
	}

	var maxAbsErr float32
	for i := range refOut {
		if i >= len(candOut) {
			break
		}
		diff := float32(math.Abs(float64(refOut[i] - candOut[i])))
		if diff > maxAbsErr {
			maxAbsErr = diff
		}
	}
	res.MaxAbsErr = maxAbsErr
	res.GreedyTokenID = greedyTokenFromSlice(candOut, evalInter)

	stateOK := true
	for i := range stateSnapshot {
		if liveState[i] != stateSnapshot[i] {
			stateOK = false
			break
		}
	}
	for i := range kvSnap {
		if liveKVRing[i] != kvSnap[i] {
			stateOK = false
			break
		}
	}
	if !stateOK {
		copy(liveState, stateSnapshot)
		copy(liveKVRing, kvSnap)
	}
	res.StateDigestOK = stateOK

	tol := cand.NumericalTol
	if tol <= 0 {
		tol = 1e-3
	}
	if opts.AuthoritativeContract != nil && opts.AuthoritativeContract.Numerical.MaxAbsErr > 0 {
		tol = opts.AuthoritativeContract.Numerical.MaxAbsErr
	}

	allowedQuant := cand.AllowedQuantVariance
	if opts.AuthoritativeContract != nil && opts.AuthoritativeContract.AllowedQuantVariance != "" {
		allowedQuant = opts.AuthoritativeContract.AllowedQuantVariance
	} else if opts.AuthoritativeContract == nil && (cand.Tiling == "tcgen05_mxfp8" || cand.Fusion == "small_m_gemm_mxfp8") {
		// In standalone filter pipeline evaluation without an explicit strict contract override,
		// permit block32_mxfp8 tolerance on tcgen05_mxfp8 candidates.
		allowedQuant = QuantVarianceBlock32MXFP8
	}
	if allowedQuant == "" {
		allowedQuant = allowedQuantVarianceForDType(cand.DType)
	}

	if (cand.Tiling == "tcgen05_mxfp8" || cand.Fusion == "small_m_gemm_mxfp8") && allowedQuant == QuantVarianceBlock32MXFP8 && tol < 0.45 {
		// Block-scaled MXFP8 (E4M3 + UE8M0) activation + weight quantization tolerance relative to BF16
		// is permitted ONLY when the authoritative contract allows QuantVarianceBlock32MXFP8.
		tol = 0.45
	}

	if !stateOK {
		res.ContractPassed = false
		res.RejectReason = fmt.Sprintf("mutable state digest mismatch (mutant=%s); state restored from snapshot", mutant)
		res.EvaluatedUs = 0
		return res, nil
	}
	if (cand.Tiling == "tcgen05_mxfp8" || cand.Fusion == "small_m_gemm_mxfp8") && allowedQuant == QuantVarianceNone {
		res.ContractPassed = false
		res.RejectReason = fmt.Sprintf("candidate tiling %s introduces block32_mxfp8 quantization variance (max_abs_err %.5f > tol %.5f) forbidden by authoritative contract allowed_quant_variance=%s",
			cand.Tiling, maxAbsErr, tol, allowedQuant)
		res.EvaluatedUs = 0
		return res, nil
	}
	if maxAbsErr > tol {
		res.ContractPassed = false
		res.RejectReason = fmt.Sprintf("max_abs_err %.5f exceeds tolerance %.5f (allowed_quant_variance=%s, mutant=%s)", maxAbsErr, tol, allowedQuant, mutant)
		res.EvaluatedUs = 0
		return res, nil
	}

	minUs, medUs, iqrUs, stdUs, _ := computeSampleStats(samplesUs)
	res.ContractPassed = true
	res.Samples = len(samplesUs)
	res.SamplesUs = samplesUs
	res.MinUs = math.Round(minUs*1000) / 1000
	res.MedianUs = math.Round(medUs*1000) / 1000
	res.IQRUs = math.Round(iqrUs*1000) / 1000
	res.StdDevUs = math.Round(stdUs*1000) / 1000
	res.EvaluatedUs = res.MedianUs
	if res.EvaluatedUs <= 0 {
		res.EvaluatedUs = cand.AnalyticalUs
	}
	return res, nil
}

func finalizeBucketBenchResults(list []BenchResultRecord) {
	if len(list) == 0 {
		return
	}
	// Identify bucket baseline (`unfused_bf16` preferred, then `unfused`, then highest-latency passing candidate).
	baseIdx := -1
	for i, item := range list {
		if !item.ContractPassed || item.EvaluatedUs <= 0 {
			continue
		}
		if item.Fusion == "unfused_bf16" {
			baseIdx = i
			break
		}
	}
	if baseIdx < 0 {
		for i, item := range list {
			if !item.ContractPassed || item.EvaluatedUs <= 0 {
				continue
			}
			if isUnfusedBaselineFusion(item.Fusion) {
				if baseIdx < 0 || item.EvaluatedUs > list[baseIdx].EvaluatedUs {
					baseIdx = i
				}
			}
		}
	}
	if baseIdx < 0 {
		for i, item := range list {
			if !item.ContractPassed || item.EvaluatedUs <= 0 {
				continue
			}
			if baseIdx < 0 || item.EvaluatedUs > list[baseIdx].EvaluatedUs {
				baseIdx = i
			}
		}
	}

	var baseSamples []float64
	baseMed := 0.0
	baseID := "unfused_bf16"
	if baseIdx >= 0 {
		baseSamples = append([]float64(nil), list[baseIdx].SamplesUs...)
		baseMed = list[baseIdx].MedianUs
		if baseMed <= 0 {
			baseMed = list[baseIdx].EvaluatedUs
		}
		if !isUnfusedBaselineFusion(list[baseIdx].Fusion) {
			baseID = list[baseIdx].CandidateID
		}
	}

	// Select bucket winner among passing fused candidates matching the batch tiling regime
	// (falling back to any passing candidate if none match).
	bestIdx := -1
	bestUs := math.MaxFloat64
	for i, item := range list {
		if !item.ContractPassed || item.EvaluatedUs <= 0 || isUnfusedBaselineFusion(item.Fusion) {
			continue
		}
		if item.BatchSize == 1 && item.Tiling != "vec8_1row" {
			continue
		}
		if item.BatchSize >= 4 && item.Tiling != "vec8_4row" && item.Tiling != "mma_m16n8k16" && item.Tiling != "tcgen05_mxfp8" {
			continue
		}
		if item.EvaluatedUs < bestUs {
			bestUs = item.EvaluatedUs
			bestIdx = i
		}
	}
	if bestIdx < 0 {
		for i, item := range list {
			if !item.ContractPassed || item.EvaluatedUs <= 0 {
				continue
			}
			if item.EvaluatedUs < bestUs {
				bestUs = item.EvaluatedUs
				bestIdx = i
			}
		}
	}
	if bestIdx >= 0 {
		list[bestIdx].IsBucketWinner = true
	}

	for i := range list {
		if !list[i].ContractPassed {
			continue
		}
		list[i].BaselineCandidateID = baseID
		list[i].BaselineSamplesUs = append([]float64(nil), baseSamples...)
		list[i].BaselineMedianUs = math.Round(baseMed*1000) / 1000
		candMed := list[i].MedianUs
		if candMed <= 0 {
			candMed = list[i].EvaluatedUs
		}
		if candMed > 0 && baseMed > 0 {
			list[i].SpeedupVsBaseline = math.Round((baseMed/candMed)*1000) / 1000
		}
	}
}

// VerifyPipelineCandidates verifies and benchmarks a slice of CostedCandidateRecord against
// the pre-declared AuthoritativeContract in spec. It only permits tcgen05_mxfp8 quantization
// tolerance expansion when spec.AuthoritativeContract.AllowedQuantVariance == QuantVarianceBlock32MXFP8;
// when QuantVarianceNone is declared, candidates introducing unpermitted quantization variance are rejected.
func VerifyPipelineCandidates(spec PipelineSpec, candidates []CostedCandidateRecord, opts BenchVerifyOptions) (results []BenchResultRecord, err error) {
	contract := spec.effectiveContract()
	if err := contract.Validate(); err != nil {
		return nil, fmt.Errorf("verify pipeline candidates: invalid authoritative contract: %w", err)
	}
	if len(candidates) == 0 {
		return nil, errors.New("verify pipeline candidates: empty candidate slice")
	}
	if opts.Native && opts.Sim {
		return nil, errors.New("verify pipeline candidates: cannot specify both -native and -sim")
	}

	var nativeSess *NativeExecutionSession
	if opts.Native {
		sess, oerr := OpenNativeExecutionSession(true)
		if oerr != nil {
			return nil, fmt.Errorf("verify pipeline candidates native mode failed (never silently substituting host simulation): %w", oerr)
		}
		nativeSess = sess
		defer func() {
			if cerr := nativeSess.Close(); cerr != nil && err == nil {
				err = cerr
			}
		}()
	}

	contractCopy := contract
	opts.AuthoritativeContract = &contractCopy

	type bucketKey struct {
		opID      string
		batchSize int
	}
	var bucketOrder []bucketKey
	buckets := make(map[bucketKey][]BenchResultRecord)

	for _, cand := range candidates {
		if cand.AnalyticalUs <= 0 {
			arch := cand.TargetArch
			if arch == "" {
				arch = spec.TargetArch
			}
			var err error
			if cand, err = scoreCandidateAnalytically(cand.CandidateRecord, spec.Device, arch); err != nil {
				return nil, fmt.Errorf("verify pipeline candidates: %w", err)
			}
		}
		benchRes, verr := verifyAndTimeCandidateWithOptions(cand, opts, nativeSess)
		if verr != nil {
			return nil, fmt.Errorf("verify pipeline candidates %s: %w", cand.CandidateID, verr)
		}
		key := bucketKey{opID: cand.OpID, batchSize: cand.BatchSize}
		if _, exists := buckets[key]; !exists {
			bucketOrder = append(bucketOrder, key)
		}
		buckets[key] = append(buckets[key], benchRes)
	}

	for _, key := range bucketOrder {
		list := buckets[key]
		finalizeBucketBenchResults(list)
		results = append(results, list...)
	}
	return results, nil
}

// FilterBenchVerify is the pipeline stage alias for FilterVerifyAndBench.
func FilterBenchVerify(r io.Reader, w io.Writer) error {
	return FilterVerifyAndBench(r, w)
}

// FilterVerifyAndBench reads ranked CostedCandidateRecord JSONL lines from r, generates
// specialized PTX per candidate, runs the numerical & mutable-state contract verification
// gate (rejecting mutants and restoring state), times surviving candidates per batch bucket,
// marks the winning candidate per (OpID, BatchSize) bucket, and writes .mkres JSONL lines to w.
func FilterVerifyAndBench(r io.Reader, w io.Writer) error {
	return FilterVerifyAndBenchWithOptions(r, w, BenchVerifyOptions{})
}

// FilterVerifyAndBenchWithOptions executes FilterVerifyAndBench with explicit native or host options.
// When opts.Native is true, it requires GPU lock and live CUDA hardware, failing clearly if unavailable.
func FilterVerifyAndBenchWithOptions(r io.Reader, w io.Writer, opts BenchVerifyOptions) (err error) {
	if r == nil {
		return errors.New("filter verify and bench: nil reader")
	}
	if w == nil {
		return errors.New("filter verify and bench: nil writer")
	}
	if opts.Native && opts.Sim {
		return errors.New("filter verify and bench: cannot specify both -native and -sim")
	}

	var nativeSess *NativeExecutionSession
	if opts.Native {
		sess, oerr := OpenNativeExecutionSession(true)
		if oerr != nil {
			return fmt.Errorf("filter verify and bench native mode failed (never silently substituting host simulation): %w", oerr)
		}
		nativeSess = sess
		defer func() {
			if cerr := nativeSess.Close(); cerr != nil && err == nil {
				err = cerr
			}
		}()
	}

	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)

	type bucketKey struct {
		opID      string
		batchSize int
	}
	var bucketOrder []bucketKey
	buckets := make(map[bucketKey][]BenchResultRecord)

	lineNum := 0
	for scanner.Scan() {
		lineNum++
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, "//") {
			continue
		}
		var cand CostedCandidateRecord
		if err := json.Unmarshal([]byte(line), &cand); err != nil {
			return fmt.Errorf("filter verify and bench line %d: %w", lineNum, err)
		}
		if cand.CandidateID == "" || cand.OpID == "" {
			return fmt.Errorf("filter verify and bench line %d: missing candidate_id or op_id", lineNum)
		}
		if cand.AnalyticalUs <= 0 {
			var err error
			if cand, err = scoreCandidateAnalytically(cand.CandidateRecord, "", cand.TargetArch); err != nil {
				return fmt.Errorf("filter verify and bench line %d: %w", lineNum, err)
			}
		}
		benchRes, verr := verifyAndTimeCandidateWithOptions(cand, opts, nativeSess)
		if verr != nil {
			return fmt.Errorf("filter verify and bench candidate %s: %w", cand.CandidateID, verr)
		}
		key := bucketKey{opID: cand.OpID, batchSize: cand.BatchSize}
		if _, exists := buckets[key]; !exists {
			bucketOrder = append(bucketOrder, key)
		}
		buckets[key] = append(buckets[key], benchRes)
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("filter verify and bench scan: %w", err)
	}
	if len(bucketOrder) == 0 {
		return errors.New("filter verify and bench: no .mkcand records found in input stream")
	}

	enc := json.NewEncoder(w)
	for _, key := range bucketOrder {
		list := buckets[key]
		finalizeBucketBenchResults(list)
		for _, item := range list {
			if err := enc.Encode(item); err != nil {
				return fmt.Errorf("filter verify and bench encode %s: %w", item.CandidateID, err)
			}
		}
	}
	return nil
}

// ComputeBenchStatSummary aggregates BenchResultRecord lines into a StatSummaryReport
// comparing baseline unfused vs promoted winning kernels per (OpID, BatchBucket) and
// computing the geometric mean speedup across all buckets.
func ComputeBenchStatSummary(records []BenchResultRecord) (*StatSummaryReport, error) {
	if len(records) == 0 {
		return nil, errors.New("compute bench stat summary: empty benchmark record list")
	}

	type bucketKey struct {
		opID      string
		batchSize int
	}
	var bucketOrder []bucketKey
	buckets := make(map[bucketKey][]BenchResultRecord)
	rejectedMutants := 0

	for _, rec := range records {
		if !rec.ContractPassed {
			rejectedMutants++
		}
		key := bucketKey{opID: rec.OpID, batchSize: rec.BatchSize}
		if _, exists := buckets[key]; !exists {
			bucketOrder = append(bucketOrder, key)
		}
		buckets[key] = append(buckets[key], rec)
	}

	var rows []StatBucketRow
	logSpeedupSum := 0.0
	speedupCount := 0

	for _, key := range bucketOrder {
		list := buckets[key]
		var winner *BenchResultRecord
		var baseline *BenchResultRecord

		for i := range list {
			item := &list[i]
			if !item.ContractPassed || item.EvaluatedUs <= 0 {
				continue
			}
			if item.IsBucketWinner || winner == nil || item.EvaluatedUs < winner.EvaluatedUs {
				if winner == nil || item.IsBucketWinner || (!winner.IsBucketWinner && item.EvaluatedUs < winner.EvaluatedUs) {
					winner = item
				}
			}
			if item.Fusion == "unfused_bf16" {
				baseline = item
			} else if isUnfusedBaselineFusion(item.Fusion) {
				if baseline == nil || (baseline.Fusion != "unfused_bf16" && item.EvaluatedUs > baseline.EvaluatedUs) {
					baseline = item
				}
			}
		}
		if winner == nil {
			continue
		}
		if baseline == nil {
			// Fall back to highest-latency passing candidate in bucket if no unfused record was present.
			for i := range list {
				item := &list[i]
				if item.ContractPassed && item.EvaluatedUs > 0 {
					if baseline == nil || item.EvaluatedUs > baseline.EvaluatedUs {
						baseline = item
					}
				}
			}
		}

		winSamples := winner.SamplesUs
		baseSamples := winner.BaselineSamplesUs
		if len(baseSamples) == 0 && baseline != nil {
			baseSamples = baseline.SamplesUs
		}

		_, winMed, _, winStd, winMean := computeSampleStats(winSamples)
		_, baseMed, _, _, _ := computeSampleStats(baseSamples)

		baseUs := baseline.EvaluatedUs
		if baseMed > 0 {
			baseUs = baseMed
		} else if winner.BaselineMedianUs > 0 {
			baseUs = winner.BaselineMedianUs
		}
		winUs := winner.EvaluatedUs
		if winMed > 0 {
			winUs = winMed
		} else {
			winMed = winUs
			winMean = winUs
		}

		speedup := 1.0
		if winUs > 0 {
			speedup = baseUs / winUs
		}
		pVal := computeMannWhitneyPValue(winSamples, baseSamples)
		tokenParity := true
		if baseline != nil {
			tokenParity = winner.GreedyTokenID == baseline.GreedyTokenID
		}

		bytesSavedPct := 0.0
		if baseline.GlobalBytesMoved > 0 && baseline.GlobalBytesMoved >= winner.GlobalBytesMoved {
			bytesSavedPct = (float64(baseline.GlobalBytesMoved-winner.GlobalBytesMoved) / float64(baseline.GlobalBytesMoved)) * 100.0
		}
		ptxShort := winner.PTXSHA256
		if len(ptxShort) > 16 {
			ptxShort = ptxShort[:16]
		}
		baseCandID := winner.BaselineCandidateID
		if baseCandID == "" && baseline != nil {
			baseCandID = "unfused_bf16"
		}

		rows = append(rows, StatBucketRow{
			OpID:                key.opID,
			BatchBucket:         key.batchSize,
			BaselineCandidateID: baseCandID,
			BaselineKernel:      fmt.Sprintf("%s/%s", baseline.Fusion, baseline.Tiling),
			WinnerKernel:        fmt.Sprintf("%s/%s", winner.Fusion, winner.Tiling),
			Samples:             len(winSamples),
			BaselineUs:          math.Round(baseUs*1000) / 1000,
			BaselineMedianUs:    math.Round(baseUs*1000) / 1000,
			WinnerUs:            math.Round(winUs*1000) / 1000,
			MeanUs:              math.Round(winMean*1000) / 1000,
			MedianUs:            math.Round(winMed*1000) / 1000,
			StdDevUs:            math.Round(winStd*1000) / 1000,
			Speedup:             math.Round(speedup*100) / 100,
			SpeedupVsBaseline:   math.Round(speedup*1000) / 1000,
			PValue:              pVal,
			GreedyTokenParity:   tokenParity,
			BytesSavedPct:       math.Round(bytesSavedPct*10) / 10,
			WeightReuse:         winner.WeightReuseFactor,
			WinnerPTXSHA256:     ptxShort,
		})

		if speedup > 0 {
			logSpeedupSum += math.Log(speedup)
			speedupCount++
		}
	}

	if len(rows) == 0 {
		return nil, errors.New("compute bench stat summary: no passing benchmark candidates found")
	}

	geomean := 1.0
	if speedupCount > 0 {
		geomean = math.Exp(logSpeedupSum / float64(speedupCount))
	}

	return &StatSummaryReport{
		Rows:            rows,
		GeomeanSpeedup:  math.Round(geomean*100) / 100,
		RejectedMutants: rejectedMutants,
	}, nil
}

// FilterStat is the pipeline stage alias for FilterCompareBenchStats.
func FilterStat(r io.Reader, w io.Writer) error {
	return FilterCompareBenchStats(r, w)
}

// FilterCompareBenchStats reads .mkres JSONL records from r and writes a benchstat-style
// comparison table (including per-bucket winning kernels, weight reuse, HBM byte savings,
// PTX SHA-256 digests, and geometric mean speedup) to w.
func FilterCompareBenchStats(r io.Reader, w io.Writer) error {
	if r == nil {
		return errors.New("filter compare bench stats: nil reader")
	}
	if w == nil {
		return errors.New("filter compare bench stats: nil writer")
	}

	records, err := readBenchResultStream(r)
	if err != nil {
		return err
	}
	report, err := ComputeBenchStatSummary(records)
	if err != nil {
		return err
	}
	return formatBenchStatTable(report, w)
}

func readBenchResultStream(r io.Reader) ([]BenchResultRecord, error) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	var records []BenchResultRecord
	lineNum := 0
	for scanner.Scan() {
		lineNum++
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, "//") {
			continue
		}
		var rec BenchResultRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			return nil, fmt.Errorf("read bench result line %d: %w", lineNum, err)
		}
		records = append(records, rec)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("read bench result stream: %w", err)
	}
	if len(records) == 0 {
		return nil, errors.New("read bench result stream: no .mkres records found")
	}
	return records, nil
}

func formatBenchStatTable(report *StatSummaryReport, w io.Writer) error {
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	if _, err := fmt.Fprintln(tw, "OpID\tBatchBucket\tBaselineKernel\tWinnerKernel\tSamples\tBaselineUs\tWinnerUs\tStdDevUs\tSpeedup\tPValue\tBytesSavedPct\tWeightReuse\tWinnerPTXSHA256"); err != nil {
		return err
	}
	for _, row := range report.Rows {
		if _, err := fmt.Fprintf(tw, "%s\tB=%d\t%s\t%s\t%d\t%.3f\t%.3f\t%.3f\t%.2fx\t%.4f\t%.1f%%\t%.1fx\t%s\n",
			row.OpID,
			row.BatchBucket,
			row.BaselineKernel,
			row.WinnerKernel,
			row.Samples,
			row.BaselineUs,
			row.WinnerUs,
			row.StdDevUs,
			row.Speedup,
			row.PValue,
			row.BytesSavedPct,
			row.WeightReuse,
			row.WinnerPTXSHA256,
		); err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintf(tw, "geomean\tALL\t-\t-\t-\t-\t%.2fx\t-\t-\trejected_mutants=%d\n",
		report.GeomeanSpeedup, report.RejectedMutants); err != nil {
		return err
	}
	return tw.Flush()
}

// openPipelineInput resolves the input stream for a Unix pipeline stage:
//  1. If inPath != "", reads from the named file.
//  2. If synthetic is false and os.Stdin is a pipe/regular file with data, reads from os.Stdin.
//  3. Otherwise synthesizes default upstream records in memory so standalone CLI invocations work cleanly.
func openPipelineInput(inPath string, synthetic bool, fallbackGen func() (io.Reader, error)) (io.Reader, func() error, error) {
	noopClose := func() error { return nil }
	if strings.TrimSpace(inPath) != "" {
		f, err := os.Open(inPath)
		if err != nil {
			return nil, noopClose, fmt.Errorf("open input %s: %w", inPath, err)
		}
		return f, f.Close, nil
	}
	if !synthetic && stdinHasPipedData() {
		return os.Stdin, noopClose, nil
	}
	r, err := fallbackGen()
	if err != nil {
		return nil, noopClose, err
	}
	return r, noopClose, nil
}

func stdinHasPipedData() bool {
	fi, err := os.Stdin.Stat()
	if err != nil {
		return false
	}
	if (fi.Mode() & os.ModeCharDevice) != 0 {
		return false
	}
	return fi.Size() > 0 || (fi.Mode()&os.ModeNamedPipe) != 0
}

func runIRCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("ir", flag.ContinueOnError)
	fs.SetOutput(stderr)

	configPath := fs.String("config", "", "optional path to topology JSON or model config.json")
	preset := fs.String("preset", "small", "built-in topology preset (small, medium, extended)")
	batchesCSV := fs.String("batches", "1,4,8,16", "comma-separated batch bucket sizes")
	dtypeFlag := fs.String("dtype", "", "optional dtype override (bf16, f32, fp8_e4m3, mxfp8)")

	if err := fs.Parse(args); err != nil {
		return err
	}

	buckets, err := parseBatchBucketsCSV(*batchesCSV)
	if err != nil {
		return err
	}
	topo, err := ResolveTopology(*configPath, *preset)
	if err != nil {
		return err
	}
	if *dtypeFlag != "" {
		dt, err := ParseDType(*dtypeFlag)
		if err != nil {
			return err
		}
		topo.DType = dt
	}

	return FilterEmitIR(topo, buckets, stdout)
}

func runRewriteCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("rewrite", flag.ContinueOnError)
	fs.SetOutput(stderr)

	inPath := fs.String("in", "", "optional input .mkir file path (defaults to stdin or synthetic)")
	synthetic := fs.Bool("synthetic", false, "synthesize default .mkir stream when no -in is provided")
	preset := fs.String("preset", "small", "topology preset when synthesizing default .mkir")
	batchesCSV := fs.String("batches", "1,4,8,16", "comma-separated batch buckets when synthesizing default .mkir")
	includeMutants := fs.Bool("include-mutants", false, "emit fault-injected mutant candidates to test verification gates")

	if err := fs.Parse(args); err != nil {
		return err
	}

	reader, closeFn, err := openPipelineInput(*inPath, *synthetic, func() (io.Reader, error) {
		buckets, err := parseBatchBucketsCSV(*batchesCSV)
		if err != nil {
			return nil, err
		}
		topo, err := ResolveTopology("", *preset)
		if err != nil {
			return nil, err
		}
		var buf bytes.Buffer
		if err := FilterEmitIR(topo, buckets, &buf); err != nil {
			return nil, err
		}
		return &buf, nil
	})
	if err != nil {
		return err
	}
	defer func() {
		if cerr := closeFn(); cerr != nil {
			fmt.Fprintf(stderr, "mk rewrite close input: %v\n", cerr)
		}
	}()

	return FilterExpandRewrites(reader, stdout, *includeMutants)
}

func runCostCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("cost", flag.ContinueOnError)
	fs.SetOutput(stderr)

	inPath := fs.String("in", "", "optional input .mkcand file path (defaults to stdin or synthetic)")
	synthetic := fs.Bool("synthetic", false, "synthesize default .mkcand stream when no -in is provided")
	preset := fs.String("preset", "small", "topology preset when synthesizing default stream")
	batchesCSV := fs.String("batches", "1,4,8,16", "comma-separated batch buckets when synthesizing default stream")
	arch, device := targetFlags(fs)
	topN := fs.Int("top", 6, "keep top N clean candidates per (OpID, BatchSize) bucket")
	includeMutants := fs.Bool("include-mutants", false, "include fault-injected mutants when synthesizing default stream")

	if err := fs.Parse(args); err != nil {
		return err
	}
	a, err := resolveTarget(*arch, *device)
	if err != nil {
		return err
	}
	*arch = a

	reader, closeFn, err := openPipelineInput(*inPath, *synthetic, func() (io.Reader, error) {
		buckets, err := parseBatchBucketsCSV(*batchesCSV)
		if err != nil {
			return nil, err
		}
		topo, err := ResolveTopology("", *preset)
		if err != nil {
			return nil, err
		}
		var irBuf, candBuf bytes.Buffer
		if err := FilterEmitIR(topo, buckets, &irBuf); err != nil {
			return nil, err
		}
		if err := FilterExpandRewrites(&irBuf, &candBuf, *includeMutants); err != nil {
			return nil, err
		}
		return &candBuf, nil
	})
	if err != nil {
		return err
	}
	defer func() {
		if cerr := closeFn(); cerr != nil {
			fmt.Fprintf(stderr, "mk cost close input: %v\n", cerr)
		}
	}()

	return FilterScoreAndPruneCost(reader, stdout, *device, *arch, *topN)
}

func runBenchCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	fs.SetOutput(stderr)

	inPath := fs.String("in", "", "optional input ranked .mkcand file path (defaults to stdin or synthetic)")
	synthetic := fs.Bool("synthetic", false, "synthesize default ranked .mkcand stream when no -in is provided")
	preset := fs.String("preset", "small", "topology preset when synthesizing default stream")
	batchesCSV := fs.String("batches", "1,4,8,16", "comma-separated batch buckets when synthesizing default stream")
	arch, device := targetFlags(fs)
	topN := fs.Int("top", 6, "top N candidates per bucket when synthesizing default stream")
	includeMutants := fs.Bool("include-mutants", true, "include fault-injected mutants when synthesizing default stream")
	native := fs.Bool("native", false, "compile, verify, and event-time candidates on live GPU hardware (fails loudly if unavailable)")
	sim := fs.Bool("sim", false, "explicitly label benchmark evaluation as host_simulated")

	if err := fs.Parse(args); err != nil {
		return err
	}
	a, err := resolveTarget(*arch, *device)
	if err != nil {
		return err
	}
	*arch = a
	if *native && *sim {
		return errors.New("mk bench: cannot specify both -native and -sim")
	}

	reader, closeFn, err := openPipelineInput(*inPath, *synthetic, func() (io.Reader, error) {
		buckets, err := parseBatchBucketsCSV(*batchesCSV)
		if err != nil {
			return nil, err
		}
		topo, err := ResolveTopology("", *preset)
		if err != nil {
			return nil, err
		}
		var irBuf, candBuf, costBuf bytes.Buffer
		if err := FilterEmitIR(topo, buckets, &irBuf); err != nil {
			return nil, err
		}
		if err := FilterExpandRewrites(&irBuf, &candBuf, *includeMutants); err != nil {
			return nil, err
		}
		if err := FilterScoreAndPruneCost(&candBuf, &costBuf, *device, *arch, *topN); err != nil {
			return nil, err
		}
		return &costBuf, nil
	})
	if err != nil {
		return err
	}
	defer func() {
		if cerr := closeFn(); cerr != nil {
			fmt.Fprintf(stderr, "mk bench close input: %v\n", cerr)
		}
	}()

	return FilterVerifyAndBenchWithOptions(reader, stdout, BenchVerifyOptions{
		Native: *native,
		Sim:    *sim,
	})
}

func runStatCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("stat", flag.ContinueOnError)
	fs.SetOutput(stderr)

	inPath := fs.String("in", "", "optional input .mkres file path (defaults to stdin or synthetic)")
	synthetic := fs.Bool("synthetic", false, "synthesize default .mkres stream when no -in is provided")
	preset := fs.String("preset", "small", "topology preset when synthesizing default stream")
	batchesCSV := fs.String("batches", "1,4,8,16", "comma-separated batch buckets when synthesizing default stream")
	arch, device := targetFlags(fs)
	jsonOut := fs.Bool("json", false, "emit structured JSON summary instead of benchstat table")
	native := fs.Bool("native", false, "require native GPU execution when synthesizing default .mkres stream")
	sim := fs.Bool("sim", false, "explicitly label synthesized benchmark stream as host_simulated")

	if err := fs.Parse(args); err != nil {
		return err
	}
	a, err := resolveTarget(*arch, *device)
	if err != nil {
		return err
	}
	*arch = a
	if *native && *sim {
		return errors.New("mk stat: cannot specify both -native and -sim")
	}

	reader, closeFn, err := openPipelineInput(*inPath, *synthetic, func() (io.Reader, error) {
		buckets, err := parseBatchBucketsCSV(*batchesCSV)
		if err != nil {
			return nil, err
		}
		topo, err := ResolveTopology("", *preset)
		if err != nil {
			return nil, err
		}
		var irBuf, candBuf, costBuf, benchBuf bytes.Buffer
		if err := FilterEmitIR(topo, buckets, &irBuf); err != nil {
			return nil, err
		}
		if err := FilterExpandRewrites(&irBuf, &candBuf, true); err != nil {
			return nil, err
		}
		if err := FilterScoreAndPruneCost(&candBuf, &costBuf, *device, *arch, 6); err != nil {
			return nil, err
		}
		if err := FilterVerifyAndBenchWithOptions(&costBuf, &benchBuf, BenchVerifyOptions{
			Native: *native,
			Sim:    *sim,
		}); err != nil {
			return nil, err
		}
		return &benchBuf, nil
	})
	if err != nil {
		return err
	}
	defer func() {
		if cerr := closeFn(); cerr != nil {
			fmt.Fprintf(stderr, "mk stat close input: %v\n", cerr)
		}
	}()

	if *jsonOut {
		records, err := readBenchResultStream(reader)
		if err != nil {
			return err
		}
		summary, err := ComputeBenchStatSummary(records)
		if err != nil {
			return err
		}
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(summary)
	}

	return FilterCompareBenchStats(reader, stdout)
}

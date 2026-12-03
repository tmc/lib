package main

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/ianlancetaylor/demangle"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/iteration"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

const deltaUsage = "usage: cudaprof delta [-ops FILE|default|ds4] [-marker [ENGINE=]REGEX ...] [-token-kernel [ENGINE=]REGEX ...] [-digest ARM=DIGEST ...] [-position-start [ARM=]N ...] [-census] [-prefill-index N] [-servebench FILE] [-uncaptured ARM=FILE ...] [-kernels REGEX] [-gaps] [-ncu DIR] [-otlp FILE] [-otlp-file FILE] [-gate] [-allow-untrusted] [-json] A.pprof[,A2.pprof...] B.pprof[,B2.pprof...] [C.pprof[,C2.pprof...]...]"

// A deltaEngineRule is what cudaprof delta assumes about one engine's
// captures by default.
type deltaEngineRule struct {
	// Marker matches the kernel that opens each step.
	Marker string
	// Tokens matches the kernel whose grid x is the step's token count.
	Tokens string
	// Ops names the built-in op rules for the engine when -ops is not
	// given; empty means ops_default.txt.
	Ops string
	// Bench marks a benchmark workload rather than a server: one prompt
	// prefilled, then decode. Its first steps are not server warm-up, and a
	// prefill-only capture is valid, gated on its prefill steps.
	Bench bool
}

var defaultDeltaEngines = map[string]deltaEngineRule{
	"ours": {
		Marker: `^ServeEmbed$`,
		Tokens: `^ServeRoPEStore$`,
	},
	"vllm": {
		Marker: `^triton_red_fused__to_copy_embedding_rms_norm`,
		Tokens: `reshape_and_cache`,
	},
	"sglang": {
		Marker: `indexSelectSmallIndex|vectorized_gather_kernel`,
		Tokens: `store_kvcache`,
	},
	// ds4 (the C engine, DeepSeek V4 Flash): embed_token_hc_kernel opens
	// each decode token and embed_tokens_hc_kernel each prefill chunk, in
	// 11e8cad and b3f50180 alike. fp8_kv_quantize_kernel's grid x is the
	// rows whose KV it quantizes, which is the step's tokens for the batch
	// KV and 1 for a compressed row; the first launch in a step is the
	// batch one. Both choices come from the source, not from a capture:
	// check them against a pilot capture's launch histogram.
	"ds4": {
		Marker: `^embed_tokens?_hc_kernel$`,
		Tokens: `^fp8_kv_quantize_kernel$`,
		Ops:    ds4Ops,
		Bench:  true,
	},
}

// deltaEngine returns the defaults for engine, or those of "ours".
func deltaEngine(engine string) deltaEngineRule {
	if rule, ok := defaultDeltaEngines[engine]; ok {
		return rule
	}
	return defaultDeltaEngines["ours"]
}

type multiStringFlag []string

func (m *multiStringFlag) String() string { return strings.Join(*m, ",") }
func (m *multiStringFlag) Set(v string) error {
	*m = append(*m, v)
	return nil
}

type deltaOptions struct {
	opsPath        string
	markers        multiStringFlag
	tokenKernels   multiStringFlag
	digests        multiStringFlag
	positionStarts multiStringFlag
	census         bool
	prefillIndex   int
	servebench     multiStringFlag
	uncaptured     multiStringFlag
	kernelsRegex   string
	gaps           bool
	ncuDir         string
	otlpEndpoint   string
	otlpFile       string
	gate           bool
	allowUntrusted bool
	json           bool
	maxRecords     int64
	journalBytes   int64
	limits         cudaprof.Limits
}

// DeltaReport is the JSON and structured output of "cudaprof delta".
// DeltaOTLPExport records one offline JSONL export.
type DeltaOTLPExport struct {
	Kind  string `json:"kind"`
	Path  string `json:"path"`
	Spans int    `json:"spans"`
}

type DeltaReport struct {
	OTLPExports []DeltaOTLPExport `json:"otlp_exports,omitempty"`
	// Trusted qualifies capture completeness and timing attribution only; it does
	// not establish computation equivalence. Inspect Computation for that verdict.
	Trusted               bool                      `json:"trusted"`
	Validity              DeltaValidity             `json:"validity"`
	Arms                  []*DeltaArm               `json:"arms"`
	DecodeWaterfall       []DeltaWaterfallRow       `json:"decode_waterfall"`
	PrefillWaterfall      []DeltaWaterfallRow       `json:"prefill_waterfall,omitempty"`
	PrefillComparable     bool                      `json:"prefill_comparable"`
	PrefillNote           string                    `json:"prefill_note,omitempty"`
	WindowComparable      bool                      `json:"window_comparable"`
	WindowNote            string                    `json:"window_note,omitempty"`
	PrefixCacheComparable bool                      `json:"prefix_cache_comparable"`
	PrefixCacheNote       string                    `json:"prefix_cache_note,omitempty"`
	ProfilerAsymmetry     *DeltaAsymmetryWarning    `json:"profiler_asymmetry,omitempty"`
	Repeats               *DeltaRepeatsSummary      `json:"repeats,omitempty"`
	KernelDurations       map[string]*DeltaKDurArm  `json:"kernel_durations,omitempty"`
	IntraStepGaps         map[string]*DeltaGapsArm  `json:"intra_step_gaps,omitempty"`
	NCUJoined             map[string][]*DeltaNCURow `json:"ncu_joined,omitempty"`
	OTLPFile              string                    `json:"otlp_file,omitempty"`
	OTLPSpans             int                       `json:"otlp_spans,omitempty"`
	Gate                  *DeltaGateResult          `json:"gate,omitempty"`
	// Computation says, for each arm after the first, whether it ran the
	// same computation as the first, by output digest. It is empty when no
	// arm has a digest.
	Computation []DeltaComputation `json:"computation,omitempty"`
	// Census is the launches per step by kernel, with -census.
	Census *DeltaCensus `json:"census,omitempty"`
	// Positions holds each arm's position axis and the matched-position
	// comparison, with -position-start.
	Positions *DeltaPositionReport `json:"positions,omitempty"`
}

// DeltaGateResult summarizes the ABBA regression and register-spill gate
// evaluated when "cudaprof delta -gate" is invoked.
type DeltaGateResult struct {
	Passed          bool                  `json:"passed"`
	TargetArm       string                `json:"target_arm"`
	BaselineArm     string                `json:"baseline_arm"`
	Regressions     []DeltaGateRegression `json:"regressions,omitempty"`
	SpillViolations []string              `json:"spill_violations,omitempty"`
	Summary         string                `json:"summary"`
}

// DeltaGateRegression records a steady-decode category with >= 5% step share
// that regressed with paired ABBA sign-test p < 0.05 beyond the measured A/A
// noise floor.
type DeltaGateRegression struct {
	Metric         string  `json:"metric"`
	TargetMS       float64 `json:"target_ms"`
	BaselineMS     float64 `json:"baseline_ms"`
	DeltaMS        float64 `json:"delta_ms"`
	StepSharePct   float64 `json:"step_share_pct"`
	AANoiseFloorMS float64 `json:"aa_noise_floor_ms"`
	ABBASignTestP  float64 `json:"abba_sign_test_p"`
	Pairs          int     `json:"pairs"`
	PositiveDiffs  int     `json:"positive_diffs"`
	NegativeDiffs  int     `json:"negative_diffs"`
}

type DeltaValidity struct {
	Trusted  bool                   `json:"trusted"`
	Summary  string                 `json:"summary"`
	Captures []DeltaCaptureValidity `json:"captures"`
	Failures []string               `json:"failures,omitempty"`
}

type DeltaCaptureValidity struct {
	Arm                      string            `json:"arm"`
	Capture                  string            `json:"capture"`
	Engine                   string            `json:"engine"`
	Valid                    bool              `json:"valid"`
	Outcome                  string            `json:"outcome"`
	RunCompleteness          string            `json:"run_completeness"`
	DroppedRecords           uint64            `json:"dropped_records"`
	UntimedKernels           int               `json:"untimed_kernels"`
	UnmatchedPctOfKernelTime float64           `json:"unmatched_pct_of_kernel_time"`
	UnmatchedCorePct         float64           `json:"unmatched_core_pct_of_kernel_time"`
	OpsSumOverBusy           float64           `json:"ops_sum_over_busy"`
	CrosscheckIterations     DeltaCrosscheck   `json:"crosscheck_cudaprof_iterations"`
	Contended                bool              `json:"contended"`
	Servebench               *DeltaServebench  `json:"servebench,omitempty"`
	PrefixCache              *DeltaPrefixCache `json:"prefix_cache,omitempty"`
	PCSamplingUncoveredHot   []string          `json:"pc_sampling_uncovered_hot_kernels,omitempty"`
	GateSteps                string            `json:"gate_steps,omitempty"` // benchmark engines only: steady_decode, or prefill without decode
	Checks                   map[string]bool   `json:"checks"`
	Failures                 []string          `json:"failures,omitempty"`
}

type DeltaCrosscheck struct {
	Matched            int            `json:"matched"`
	Unmatched          int            `json:"unmatched"`
	MaxWallDiffNs      int64          `json:"max_wall_diff_ns"`
	MaxBusyDiffNs      int64          `json:"max_busy_diff_ns"`
	MeanWallMSSteps    float64        `json:"mean_wall_ms_steps"`
	MeanWallMSCudaprof float64        `json:"mean_wall_ms_cudaprof"`
	MeanBusyMSSteps    float64        `json:"mean_busy_ms_steps"`
	MeanBusyMSCudaprof float64        `json:"mean_busy_ms_cudaprof"`
	LaunchesCudaprof   map[string]int `json:"launches_cudaprof,omitempty"`
}

type DeltaPrefixCache struct {
	Required       bool    `json:"required"`
	RequiredBy     string  `json:"required_by,omitempty"`
	Available      bool    `json:"available"`
	Reason         string  `json:"reason,omitempty"`
	Metric         string  `json:"metric,omitempty"`
	Hits           float64 `json:"hits"`
	Queries        float64 `json:"queries"`
	CachedTokens   float64 `json:"cached_tokens,omitempty"`
	TotalSeqTokens float64 `json:"total_seq_tokens,omitempty"`
	HitRate        float64 `json:"hit_rate"`
	Bucket         string  `json:"bucket,omitempty"`
}

// DeltaServebench is a servebench point joined to a capture.
// WallMinusITLP50 and WallMismatchPct compare the median steady decode step
// wall with the point's ITL p50.
type DeltaServebench struct {
	TPOTMeanMS      float64           `json:"tpot_mean_ms"`
	TPOTP50MS       float64           `json:"tpot_p50_ms"`
	ITLP50MS        float64           `json:"itl_p50_ms"`
	ITLP99MS        float64           `json:"itl_p99_ms"`
	TTFTP50MS       float64           `json:"ttft_p50_ms"`
	OutputTokS      float64           `json:"output_tok_s"`
	WallMinusITLP50 float64           `json:"wall_minus_itl_p50_ms"`
	WallMismatchPct float64           `json:"wall_mismatch_pct"`
	Valid           bool              `json:"valid"`
	Contended       bool              `json:"contended"`
	PrefixCache     *DeltaPrefixCache `json:"prefix_cache,omitempty"`
}

type DeltaUncaptured struct {
	TPOTMeanMS         float64           `json:"tpot_mean_ms"`
	TPOTP50MS          float64           `json:"tpot_p50_ms"`
	ITLP50MS           float64           `json:"itl_p50_ms"`
	ITLP99MS           float64           `json:"itl_p99_ms"`
	TTFTP50MS          float64           `json:"ttft_p50_ms"`
	OutputTokS         float64           `json:"output_tok_s"`
	CaptureCostWallMS  float64           `json:"capture_cost_wall_ms"`
	CaptureCostWallP50 float64           `json:"capture_cost_wall_p50_ms"`
	CaptureCostTPOTP50 float64           `json:"capture_cost_tpot_p50_ms"`
	CaptureCostITLP50  float64           `json:"capture_cost_itl_p50_ms"`
	UncapturedIdleMS   float64           `json:"uncaptured_idle_ms"`
	UncapturedIdleP50  float64           `json:"uncaptured_idle_p50_ms"`
	Valid              bool              `json:"valid"`
	Contended          bool              `json:"contended"`
	PrefixCache        *DeltaPrefixCache `json:"prefix_cache,omitempty"`
}

type DeltaArm struct {
	Name                     string                           `json:"name"`
	Engine                   string                           `json:"engine"`
	Marker                   string                           `json:"marker"`
	TokenKernel              string                           `json:"token_kernel"`
	Captures                 []string                         `json:"captures"`
	PID                      string                           `json:"pid"`
	KernelsByPID             map[string]int                   `json:"kernels_by_pid,omitempty"`
	StepCounts               DeltaStepCounts                  `json:"step_counts"`
	Window                   DeltaWindow                      `json:"window"`
	WarmupRule               string                           `json:"warmup_rule"`
	DecodeStep               DeltaDecodeStep                  `json:"decode_step"`
	Prefill                  *DeltaPrefillStep                `json:"prefill,omitempty"`
	Uncaptured               *DeltaUncaptured                 `json:"uncaptured,omitempty"`
	TopKernels               []DeltaTopKernel                 `json:"top_kernels,omitempty"`
	UnmatchedPctOfKernelTime float64                          `json:"unmatched_pct_of_kernel_time"`
	GraphReplay              bool                             `json:"graph_replay"`
	APIOverheadPerLaunchUS   float64                          `json:"api_overhead_per_launch_us"`
	IdleAdjustedMS           float64                          `json:"idle_adjusted_ms"`
	OpKernelDetails          map[string][]DeltaOpKernelDetail `json:"op_kernel_details,omitempty"`
	PrefillOpKernelDetails   map[string][]DeltaOpKernelDetail `json:"prefill_op_kernel_details,omitempty"`
	RepeatRuns               []*DeltaCaptureRun               `json:"repeat_runs,omitempty"`
	// OutputDigest is the digest every capture of the arm recorded, or
	// gave with -digest; empty when unknown.
	OutputDigest string `json:"output_digest,omitempty"`
}

type DeltaOpKernelDetail struct {
	Name                 string             `json:"name"`
	Op                   string             `json:"op"`
	Launches             int                `json:"launches"`
	PerStep              float64            `json:"per_step"`
	TotalMS              float64            `json:"total_ms"`
	MeanUS               float64            `json:"mean_us"`
	Grid                 string             `json:"grid,omitempty"`
	Block                string             `json:"block,omitempty"`
	CTAs                 int                `json:"ctas,omitempty"`
	DRAMThroughputPct    *float64           `json:"dram_throughput_pct,omitempty"`
	SMThroughputPct      *float64           `json:"sm_throughput_pct,omitempty"`
	L2HitRatePct         *float64           `json:"l2_hit_rate_pct,omitempty"`
	AchievedOccupancyPct *float64           `json:"achieved_occupancy_pct,omitempty"`
	AchievedGBps         *float64           `json:"achieved_gbps,omitempty"`
	PctMemCeiling        *float64           `json:"pct_mem_ceiling,omitempty"`
	Bound                string             `json:"bound,omitempty"`
	RegistersPerThread   *int64             `json:"registers_per_thread,omitempty"`
	PeakGPR              int                `json:"peak_gpr,omitempty"`
	LocalSpills          int                `json:"local_spills,omitempty"`
	WarpSkewNs           uint64             `json:"warp_skew_ns,omitempty"`
	StallSharesPct       map[string]float64 `json:"stall_shares_pct,omitempty"`
	SASSHot              []DeltaSASSHot     `json:"sass_hot,omitempty"`
}

type DeltaStepCounts struct {
	Total        int `json:"total"`
	Warmup       int `json:"warmup"`
	SteadyDecode int `json:"steady_decode"`
	Prefill      int `json:"prefill"`
	PrePrefill   int `json:"pre_prefill"`
}

type DeltaWindow struct {
	DecodeTokenGrid int `json:"decode_token_grid"`
	FirstStep       int `json:"first_step"`
	Steps           int `json:"steps"`
	DecodeSteps     int `json:"decode_steps"`
}

type DeltaDecodeStep struct {
	WallMS             float64            `json:"wall_ms"`
	BusyMS             float64            `json:"busy_ms"`
	IdleMS             float64            `json:"idle_ms"`
	OverlapMS          float64            `json:"overlap_ms"`
	GemmAllFiveMS      float64            `json:"gemm_all_five_ms"`
	Kernels            float64            `json:"kernels"`
	Ops                map[string]float64 `json:"ops"`
	Steps              int                `json:"steps"`
	Statistic          string             `json:"statistic"`
	Median             DeltaDecodeMedian  `json:"median"`
	OpsSumOverBusy     float64            `json:"ops_sum_over_busy"`
	StepBoundary       string             `json:"step_boundary,omitempty"`
	Crosscheck         *DeltaCrosscheck   `json:"crosscheck_cudaprof_iterations,omitempty"`
	Servebench         *DeltaServebench   `json:"servebench,omitempty"`
	Uncaptured         *DeltaUncaptured   `json:"uncaptured,omitempty"`
	DraftTokens        *int               `json:"draft_tokens,omitempty"`
	AcceptedTokens     *int               `json:"accepted_tokens,omitempty"`
	SpecAlgo           string             `json:"spec_algo,omitempty"`
	SpecStage          string             `json:"spec_stage,omitempty"`
	NSPerStep          *float64           `json:"ns_per_step,omitempty"`
	NSPerAcceptedToken *float64           `json:"ns_per_accepted_token,omitempty"`
}

type DeltaDecodeMedian struct {
	WallMS        float64            `json:"wall_ms"`
	BusyMS        float64            `json:"busy_ms"`
	IdleMS        float64            `json:"idle_ms"`
	GemmAllFiveMS float64            `json:"gemm_all_five_ms"`
	Kernels       float64            `json:"kernels"`
	Ops           map[string]float64 `json:"ops"`
}

type DeltaPrefillStep struct {
	TokenGrid        int                `json:"token_grid"`
	PrefillIndex     int                `json:"prefill_index"`
	Selection        string             `json:"selection"`
	Comparable       bool               `json:"comparable"`
	MS               float64            `json:"ms"`
	BusyMS           float64            `json:"busy_ms"`
	IdleMS           float64            `json:"idle_ms"`
	GemmAllFiveMS    float64            `json:"gemm_all_five_ms"`
	USToken          float64            `json:"us_per_token,omitempty"`
	BusyUSToken      float64            `json:"busy_us_per_token,omitempty"`
	Ops              map[string]float64 `json:"ops"`
	OpsUSToken       map[string]float64 `json:"ops_us_per_token,omitempty"`
	PrefillsInWindow int                `json:"prefills_in_window"`
	StepIndex        int                `json:"step_index"`
	Note             string             `json:"note"`
}

type DeltaTopKernel struct {
	Name    string  `json:"name"`
	Op      string  `json:"op"`
	Count   int     `json:"count"`
	TotalMS float64 `json:"total_ms"`
	MeanUS  float64 `json:"mean_us"`
}

type DeltaWaterfallRow struct {
	Metric              string             `json:"metric"`
	IsHeader            bool               `json:"is_header,omitempty"`
	MeanByArm           map[string]float64 `json:"mean_by_arm"`
	MedianByArm         map[string]float64 `json:"median_by_arm,omitempty"`
	DeltasVsArm0        map[string]float64 `json:"deltas_vs_arm0"`
	USTokenByArm        map[string]float64 `json:"us_per_token_by_arm,omitempty"`
	DeltasUSTokenVsArm0 map[string]float64 `json:"deltas_us_per_token_vs_arm0,omitempty"`
	WithinAA            bool               `json:"within_aa,omitempty"`
	SignFlips           bool               `json:"sign_flips,omitempty"`
}

type DeltaAsymmetryWarning struct {
	IdleDeltaMS             float64 `json:"idle_delta_ms"`
	TargetArm               string  `json:"target_arm"`
	BaselineArm             string  `json:"baseline_arm"`
	TargetLaunchesPerStep   float64 `json:"target_launches_per_step"`
	BaselineLaunchesPerStep float64 `json:"baseline_launches_per_step"`
	APIOverheadPerLaunchUS  float64 `json:"api_overhead_per_launch_us"`
	EstimatedOverheadMS     float64 `json:"estimated_overhead_ms"`
	TargetIdleAdjustedMS    float64 `json:"target_idle_adjusted_ms"`
	BaselineIdleAdjustedMS  float64 `json:"baseline_idle_adjusted_ms"`
	AdjustedIdleDeltaMS     float64 `json:"adjusted_idle_delta_ms"`
	Message                 string  `json:"message"`
}

type DeltaRepeatsSummary struct {
	ArmSpreads map[string]map[string][2]float64 `json:"arm_spreads"` // arm -> op -> [min, max]
	AASpread   map[string]float64               `json:"aa_spread"`   // op -> max(spread across arms)
	DeltaBands map[string][2]float64            `json:"delta_bands"` // "op arm0-armB" -> [min_delta, max_delta]
	SameSign   map[string]bool                  `json:"same_sign"`   // "op arm0-armB" -> true if sign holds across all repeat pairs
}

type DeltaKDurArm struct {
	Steps   int                        `json:"steps"`
	Kernels map[string]DeltaKDurMetric `json:"kernels"`
}

type DeltaKDurMetric struct {
	Launches int     `json:"launches"`
	PerStep  float64 `json:"per_step"`
	MeanUS   float64 `json:"mean_us"`
	MedianUS float64 `json:"median_us"`
	P10US    float64 `json:"p10_us"`
	P90US    float64 `json:"p90_us"`
}

type DeltaGapsArm struct {
	DecodeSteps int            `json:"decode_steps"`
	IdleUSStep  float64        `json:"idle_us_per_step"`
	Pairs       []DeltaGapPair `json:"pairs"`
}

type DeltaGapPair struct {
	PrevKernel string  `json:"prev_kernel"`
	NextKernel string  `json:"next_kernel"`
	USStep     float64 `json:"us_per_step"`
	PctOfIdle  float64 `json:"pct_of_idle"`
}

type DeltaNCURow struct {
	KernelName           string             `json:"kernel_name"`
	Op                   string             `json:"op"`
	Grid                 string             `json:"grid"`
	Block                string             `json:"block"`
	NCUID                int                `json:"ncu_id"`
	NCUDurationUS        *float64           `json:"ncu_duration_us,omitempty"`
	TimingJoined         bool               `json:"timing_joined"`
	TimingLaunches       int                `json:"timing_launches,omitempty"`
	TimingDurationUSP50  *float64           `json:"timing_duration_us_p50,omitempty"`
	DRAMReadBytes        *int64             `json:"dram_read_bytes,omitempty"`
	DRAMWriteBytes       *int64             `json:"dram_write_bytes,omitempty"`
	L2HitRatePct         *float64           `json:"l2_hit_rate_pct,omitempty"`
	SMThroughputPct      *float64           `json:"sm_throughput_pct,omitempty"`
	DRAMThroughputPct    *float64           `json:"dram_throughput_pct,omitempty"`
	AchievedOccupancyPct *float64           `json:"achieved_occupancy_pct,omitempty"`
	WarpsActiveAvg       *float64           `json:"warps_active_avg,omitempty"`
	TensorPipePct        *float64           `json:"tensor_pipe_pct,omitempty"`
	RegistersPerThread   *int64             `json:"registers_per_thread,omitempty"`
	StaticSharedBytes    *int64             `json:"static_shared_bytes,omitempty"`
	DynamicSharedBytes   *int64             `json:"dynamic_shared_bytes,omitempty"`
	AchievedGBps         *float64           `json:"achieved_gbps,omitempty"`
	PctMemCeiling        *float64           `json:"pct_mem_ceiling,omitempty"`
	MemCeilingSource     string             `json:"mem_ceiling_source,omitempty"`
	Bound                string             `json:"bound,omitempty"`
	Samples              int                `json:"samples,omitempty"`
	StallSharesPct       map[string]float64 `json:"stall_shares_pct,omitempty"`
	SASSHot              []DeltaSASSHot     `json:"sass_hot,omitempty"`
}

type DeltaSASSHot struct {
	PCOffset       string  `json:"pc_offset"`
	SASS           string  `json:"sass"`
	StallReason    string  `json:"stall_reason,omitempty"`
	SourceFile     string  `json:"source_file,omitempty"`
	SourceLine     int     `json:"source_line,omitempty"`
	Samples        int     `json:"samples"`
	SampleSharePct float64 `json:"sample_share_pct"`
}

// DeltaCaptureRun holds the decomposition of a single capture file.
type DeltaCaptureRun struct {
	ArmName      string               `json:"arm_name"`
	CapturePath  string               `json:"capture_path"`
	Tag          string               `json:"tag"`
	Engine       string               `json:"engine"`
	Marker       string               `json:"marker"`
	TokenKernel  string               `json:"token_kernel"`
	PID          string               `json:"pid"`
	KernelsByPID map[string]int       `json:"kernels_by_pid"`
	StepCounts   DeltaStepCounts      `json:"step_counts"`
	Window       DeltaWindow          `json:"window"`
	WarmupRule   string               `json:"warmup_rule"`
	DecodeStep   DeltaDecodeStep      `json:"decode_step"`
	Prefill      *DeltaPrefillStep    `json:"prefill,omitempty"`
	TopKernels   []DeltaTopKernel     `json:"top_kernels,omitempty"`
	Validity     DeltaCaptureValidity `json:"validity"`
	PrefillMean  float64              `json:"prefill_wall_mean_ms,omitempty"`
	PrefillP50   float64              `json:"prefill_wall_p50_ms,omitempty"`
	PrefillSteps int                  `json:"prefill_steps_total,omitempty"`
	OutputDigest string               `json:"output_digest,omitempty"`
	// Device is the GPU the capture ran on, from its capture-provenance.json.
	Device captureDevice `json:"device,omitzero"`
	// OutputDigestError says why a requested digest was not recorded.
	OutputDigestError string `json:"output_digest_error,omitempty"`

	// Internal step and activity slices for drill-downs (-kernels, -gaps, -ncu, -otlp, advise).
	steps                  []deltaStep
	steadyDecodeIndices    []int
	activities             []deltaActivity
	wallClockOffset        int64
	graphReplay            bool
	apiOverheadPerLaunchUS float64
	opKernelDetails        map[string][]DeltaOpKernelDetail
	prefillOpKernelDetails map[string][]DeltaOpKernelDetail
	spillViolations        []string
	// gate holds the steps the validity gates ran on, and gateName says
	// which they are; the census counts launches over them.
	gate     []deltaStep
	gateName string
	bench    bool
}

type deltaActivity struct {
	timeline.Activity
	key     string
	op      string
	matched bool
}

type deltaStep struct {
	Index      int
	Start      int64
	End        int64
	Wall       int64
	Busy       int64
	Kernels    int
	Tokens     int
	Class      string // "warmup", "steady_decode", "prefill", "pre_prefill"
	Ops        map[string]int64
	PhaseOps   map[string]int64
	Kern       map[string][2]int64 // "key\trole" -> [count, ns]
	WinRecords []deltaStepRecord
}

type deltaStepRecord struct {
	act   deltaActivity
	role  string
	start int64
	end   int64
}

func runDeltaCommand(rawArgs []string, stdout, stderr io.Writer) error {
	opts, armSpecs, err := parseDeltaArgs(rawArgs, stdout)
	if err != nil || len(armSpecs) == 0 {
		return err
	}
	report, err := executeDelta(opts, armSpecs)
	if err != nil {
		return fmt.Errorf("delta: %w", err)
	}
	if opts.json {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(report); err != nil {
			return err
		}
	} else {
		if err := writeDeltaText(stdout, report, opts); err != nil {
			return err
		}
	}
	if !report.Trusted && !opts.allowUntrusted {
		return &exitCodeError{
			Code: 2,
			Err:  fmt.Errorf("delta: UNTRUSTED: %s", strings.Join(report.Validity.Failures, "; ")),
		}
	}
	if opts.gate && report.Gate != nil && !report.Gate.Passed {
		return &exitCodeError{
			Code: 3,
			Err:  fmt.Errorf("delta: GATE FAILED: %s", report.Gate.Summary),
		}
	}
	return nil
}

func parseDeltaArgs(rawArgs []string, stdout io.Writer) (deltaOptions, []string, error) {
	var opts deltaOptions
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return opts, nil, fmt.Errorf("delta: %w", err)
	}
	opts.limits = limits
	opts.prefillIndex = -1

	fs := flag.NewFlagSet("delta", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&opts.opsPath, "ops", "", "file of `regex op` lines mapping kernel names to ops (default: built-in why-slower rules)")
	fs.Var(&opts.markers, "marker", "override the step kernel regex (`ENGINE=REGEX`, ARM=REGEX or REGEX)")
	fs.Var(&opts.tokenKernels, "token-kernel", "override the regex of the kernel whose grid x is a step's token count (`ENGINE=REGEX`, ARM=REGEX or REGEX)")
	fs.Var(&opts.digests, "digest", "output digest of an arm's captures (`ARM=DIGEST`), for captures that did not record one")
	fs.Var(&opts.positionStarts, "position-start", "token position of the first step's first token (`ARM=N` or N); turns on the position axis")
	fs.BoolVar(&opts.census, "census", false, "report launches per step by kernel and their change between arms")
	fs.IntVar(&opts.prefillIndex, "prefill-index", -1, "select the `N`-th prefill step in the measured window")
	fs.Var(&opts.servebench, "servebench", "join servebench JSON (`FILE`, `DIR`, or `ARM=FILE`) and check the median decode step wall against ITL p50 within 1%")
	fs.Var(&opts.uncaptured, "uncaptured", "join uncaptured servebench JSON (`FILE`, `DIR`, or `ARM=FILE`) and report measured capture cost")
	fs.StringVar(&opts.kernelsRegex, "kernels", "", "report per-launch duration stats for steady-decode kernels matching `REGEX`")
	fs.BoolVar(&opts.gaps, "gaps", false, "report intra-step (prev_kernel -> next_kernel) idle gaps in steady decode steps")
	fs.StringVar(&opts.ncuDir, "ncu", "", "join Nsight Compute CSV exports from `DIR` onto steady-decode kernels")
	fs.StringVar(&opts.otlpEndpoint, "otlp", "", "write comparison OTLP span JSONL to `FILE`")
	fs.StringVar(&opts.otlpFile, "otlp-file", "", "write capture-step OTLP span JSONL to `FILE`")
	fs.BoolVar(&opts.gate, "gate", false, "exit 3 if any steady-decode category with >= 5% step share regresses with ABBA sign-test p < 0.05 beyond the A/A noise floor or any kernel introduces STL/LDL spills")
	fs.BoolVar(&opts.allowUntrusted, "allow-untrusted", false, "exit 0 even when the validity block marks the comparison UNTRUSTED")
	fs.BoolVar(&opts.json, "json", false, "write the delta report as JSON")
	fs.Int64Var(&opts.maxRecords, "max-records", 0, "maximum journal records to decode")
	fs.Int64Var(&opts.journalBytes, "journal-bytes", 0, "maximum decompressed bytes per journal")

	// Allow flags to appear after positional arguments as well.
	var flagArgs, posArgs []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if !strings.HasPrefix(a, "-") || a == "-" {
			posArgs = append(posArgs, a)
			continue
		}
		flagArgs = append(flagArgs, a)
		name := strings.TrimLeft(a, "-")
		if strings.Contains(name, "=") {
			continue
		}
		switch name {
		case "ops", "marker", "token-kernel", "digest", "position-start", "prefill-index", "servebench", "uncaptured", "kernels", "ncu", "otlp", "otlp-file", "max-records", "journal-bytes":
			if i+1 < len(args) {
				i++
				flagArgs = append(flagArgs, args[i])
			}
		}
	}
	if err := fs.Parse(flagArgs); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, deltaUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return opts, nil, nil
		}
		return opts, nil, fmt.Errorf("delta: %w\n%s", err, deltaUsage)
	}
	posArgs = append(posArgs, fs.Args()...)
	if len(posArgs) < 2 {
		return opts, nil, fmt.Errorf("delta: want at least two capture arms\n%s", deltaUsage)
	}
	return opts, posArgs, nil
}

// loadDeltaOpRules loads the op rules from path, the built-in ops_default.txt
// when path is empty or "default", or the built-in ops_ds4.txt for "ds4".
func loadDeltaOpRules(path string) (opRules, error) {
	switch path {
	case "", defaultOps:
		rules, _, err := parseOpsFile(strings.NewReader(defaultDeltaOpsText))
		return rules, err
	case ds4Ops:
		rules, _, err := parseOpsFile(strings.NewReader(ds4DeltaOpsText))
		return rules, err
	}
	rules, _, err := readOpsFile(path)
	if err == nil {
		err = rules.requireNames()
	}
	return rules, err
}

var gemmAllFiveRoles = []string{
	"gemm_qkv",
	"gemm_o",
	"gemm_gate_up",
	"gemm_down",
	"lm_head",
	"gemm",
	"gemm_unplaced",
}

func sumGemmOps(ops map[string]float64) float64 {
	var total float64
	for _, role := range gemmAllFiveRoles {
		total += ops[role]
	}
	return round4(total)
}

// stepsKey reduces a demangled C++ symbol to its kernel key exactly as
// why-slower's steps.py key(d) does:
//  1. Replace "(anonymous namespace)" with "{anonymous}".
//  2. Cut at the first top-level '(' (outside '<...>').
//  3. Remove all '<...>' template argument groups.
//  4. Strip leading "void ".
func stepsKey(d string) string {
	s := strings.ReplaceAll(d, "(anonymous namespace)", "{anonymous}")
	depth := 0
	cut := len(s)
	for j := 0; j < len(s); j++ {
		switch s[j] {
		case '<':
			depth++
		case '>':
			if depth > 0 {
				depth--
			}
		case '(':
			if depth == 0 {
				cut = j
				j = len(s)
			}
		}
	}
	s = s[:cut]
	var out strings.Builder
	out.Grow(len(s))
	depth = 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '<':
			depth++
		case '>':
			if depth > 0 {
				depth--
			}
		default:
			if depth == 0 {
				out.WriteByte(s[i])
			}
		}
	}
	res := strings.TrimSpace(out.String())
	res = strings.TrimPrefix(res, "void ")
	return strings.TrimSpace(res)
}

// deltaKernelKey demangles name (as c++filt does) and applies stepsKey.
func deltaKernelKey(name string) string {
	name = strings.TrimSpace(name)
	if name == "" {
		return ""
	}
	if d, err := demangle.ToString(name); err == nil && d != "" {
		return stepsKey(d)
	}
	return stepsKey(name)
}

// isPyTorchGenericElementwise reports whether key is one of PyTorch's generic
// elementwise kernels (at::native::*elementwise_kernel) that why-slower's
// ops.txt leaves in "other" (up to 1.61% of kernel time at c=16).
func isPyTorchGenericElementwise(key string) bool {
	if strings.HasPrefix(key, "at::native::") && strings.Contains(key, "elementwise") {
		return true
	}
	if strings.HasPrefix(key, "at_cuda_detail::cub::") || strings.HasPrefix(key, "{anonymous}::elementwise") {
		return true
	}
	switch key {
	case "_gather_block_tables_kernel", "_post_update_kernel", "_compute_slot_mappings_kernel",
		"_prepare_pos_seq_lens_kernel", "_apply_write_kernel", "create_flashinfer_kv_indices_triton",
		"_small_copy_kernel", "sglang::clamp_position_kernel",
		"at::native::{anonymous}::CatArrayBatchedCopy_alignedK_contig":
		return true
	}
	return false
}

// splitGEMMs assigns each contiguous run of "gemm" ops in a step its
// transformer layer role based on the nearest non-GEMM ops before and after it,
// matching why-slower's steps.py split_gemms(ops) identically.
func splitGEMMs(ops []string) []string {
	out := slices.Clone(ops)
	n := len(ops)
	isIgnoredNeighbor := func(op string) bool {
		return op == "gemm" || op == "memcpy/memset" || op == "other"
	}
	for i := 0; i < n; {
		if ops[i] != "gemm" {
			i++
			continue
		}
		j := i
		for j < n && ops[j] == "gemm" {
			j++
		}
		prev := ""
		for k := i - 1; k >= 0; k-- {
			if !isIgnoredNeighbor(ops[k]) {
				prev = ops[k]
				break
			}
		}
		nxt := ""
		for k := j; k < n; k++ {
			if !isIgnoredNeighbor(ops[k]) {
				nxt = ops[k]
				break
			}
		}
		var role string
		switch {
		case prev == "attention_decode" || prev == "attention_prefill" || (prev == "kv_write" && nxt == "rmsnorm"):
			role = "gemm_o"
		case prev == "swiglu_act":
			role = "gemm_down"
		case nxt == "rope" || nxt == "kv_write" || nxt == "attention_decode" || nxt == "attention_prefill":
			role = "gemm_qkv"
		case nxt == "swiglu_act":
			role = "gemm_gate_up"
		case nxt == "sampling" || nxt == "" || nxt == "embedding":
			role = "lm_head"
		default:
			role = "gemm_unplaced"
		}
		for k := i; k < j; k++ {
			out[k] = role
		}
		i = j
	}
	return out
}

func phaseStepOps(ops map[string]int64, attentionName string) map[string]int64 {
	out := make(map[string]int64, len(ops))
	for k, v := range ops {
		if strings.HasPrefix(k, "attention_") {
			out[attentionName] += v
		} else {
			out[k] += v
		}
	}
	return out
}

var pidJournalRegex = regexp.MustCompile(`process-(\d+)-`)

func journalPIDKey(journalName string) string {
	base := filepath.Base(journalName)
	if m := pidJournalRegex.FindStringSubmatch(base); len(m) == 2 {
		return m[1]
	}
	return base
}

func inferEngineName(armName, path string, kernelKeys []string) string {
	for _, k := range kernelKeys {
		switch {
		case k == "ServeEmbed" || k == "ServeRMSNorm" || k == "ServeAttention":
			return "ours"
		case k == "embed_token_hc_kernel" || k == "embed_tokens_hc_kernel" || strings.HasPrefix(k, "hc_split_") || strings.HasPrefix(k, "indexer_score"):
			return "ds4"
		case strings.HasPrefix(k, "triton_red_fused__to_copy_embedding_rms_norm") || strings.HasPrefix(k, "vllm::"):
			return "vllm"
		case strings.Contains(k, "store_kvcache") || strings.HasPrefix(k, "flashinfer::") || strings.HasPrefix(k, "sglang::"):
			return "sglang"
		}
	}
	for _, s := range []string{strings.ToLower(armName), strings.ToLower(filepath.Base(path)), strings.ToLower(path)} {
		switch {
		case strings.Contains(s, "ds4"):
			return "ds4"
		case strings.Contains(s, "vllm"):
			return "vllm"
		case strings.Contains(s, "sglang"):
			return "sglang"
		case strings.Contains(s, "ours") || strings.Contains(s, "llama-infer"):
			return "ours"
		}
	}
	return "ours"
}

func inferCaptureTag(path string) string {
	base := filepath.Base(filepath.Clean(path))
	base = strings.TrimSuffix(base, ".pprof")
	base = strings.TrimPrefix(base, "x-")
	return base
}

func parseMarkerOverrides(markers []string) (global string, byKey map[string]string) {
	byKey = make(map[string]string)
	for _, m := range markers {
		if k, v, ok := strings.Cut(m, "="); ok && k != "" && !strings.ContainsAny(k, "^$*+?()[]{}|\\") {
			byKey[strings.ToLower(strings.TrimSpace(k))] = v
		} else {
			global = m
		}
	}
	return global, byKey
}

func resolveMarkerAndTokens(armName, engine, globalMarker string, markerMap map[string]string, tokenOverrides []string) (markerStr, tokensStr string) {
	rule := deltaEngine(engine)
	globalTokens, tokenMap := parseMarkerOverrides(tokenOverrides)
	return resolveOverride(armName, engine, rule.Marker, globalMarker, markerMap),
		resolveOverride(armName, engine, rule.Tokens, globalTokens, tokenMap)
}

// resolveOverride returns def overridden by a global value, then by the
// value byKey holds for engine, then by the one it holds for armName.
func resolveOverride(armName, engine, def, global string, byKey map[string]string) string {
	v := def
	if global != "" {
		v = global
	}
	if o, ok := byKey[strings.ToLower(engine)]; ok {
		v = o
	}
	if o, ok := byKey[strings.ToLower(armName)]; ok {
		v = o
	}
	return v
}

func round4(x float64) float64 {
	return math.RoundToEven(x*1e4) / 1e4
}

func round3(x float64) float64 {
	return math.RoundToEven(x*1e3) / 1e3
}

func round2(x float64) float64 {
	return math.RoundToEven(x*1e2) / 1e2
}

func medianFloat64(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	s := slices.Clone(vals)
	slices.Sort(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2.0
}

func medianInt64(vals []int64) float64 {
	if len(vals) == 0 {
		return 0
	}
	s := slices.Clone(vals)
	slices.Sort(s)
	n := len(s)
	if n%2 == 1 {
		return float64(s[n/2])
	}
	return float64(s[n/2-1]+s[n/2]) / 2.0
}

func openDeltaCapture(path string, limits cudaprof.Limits) (*cudaprof.Capture, string, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, "", err
	}
	cap, err := readCapturePathLimits(abs, limits)
	if err == nil {
		return cap, abs, nil
	}
	// Fallback for extracted directory without gpu.pprof (e.g. raw journal + capture-status.json fixture).
	fi, statErr := os.Stat(abs)
	if statErr == nil && fi.IsDir() {
		entries, readErr := os.ReadDir(abs)
		if readErr == nil {
			files := make(map[string][]byte)
			for _, e := range entries {
				if e.IsDir() {
					continue
				}
				data, fErr := os.ReadFile(filepath.Join(abs, e.Name()))
				if fErr == nil {
					files[e.Name()] = data
				}
			}
			if len(files) > 0 {
				return &cudaprof.Capture{Files: files}, abs, nil
			}
		}
	}
	return nil, abs, err
}

func decodeCaptureAllowIncomplete(cap *cudaprof.Capture, maxRecords, journalBytes int64) (captureResult, timeline.Records, []string, error) {
	var failures []string
	var status captureResult
	if data, ok := cap.Files["capture-status.json"]; ok {
		var envelope struct {
			Status captureResult `json:"status"`
		}
		if err := json.Unmarshal(data, &envelope); err != nil {
			failures = append(failures, fmt.Sprintf("invalid capture-status.json: %v", err))
		} else {
			status = envelope.Status
		}
	} else {
		failures = append(failures, "missing capture-status.json")
	}

	completeness := status.RunCompleteness
	if completeness == "" {
		completeness = runCompletenessOf(status.TransportReady, status.CollectorFinalized, status.UnqualifiedGenerations, status.DroppedRecords, status.ActivityRecords)
	}
	if completeness != runComplete {
		failures = append(failures, fmt.Sprintf("run_completeness=%q (want %q)", completeness, runComplete))
	}
	if status.Outcome != "" && status.Outcome != captureOutcomeCollected {
		failures = append(failures, fmt.Sprintf("outcome=%q (want %q)", status.Outcome, captureOutcomeCollected))
	}
	if !status.CaptureSuccess {
		failures = append(failures, "capture_success=false")
	}
	if status.DroppedRecords != 0 {
		failures = append(failures, fmt.Sprintf("dropped_records=%d", status.DroppedRecords))
	}
	if l := status.RecordLoss; l != nil && l.Offered != l.Retained {
		failures = append(failures, fmt.Sprintf("record_loss offered=%d retained=%d", l.Offered, l.Retained))
	}
	if pc := status.PCSampling; pc != nil && len(pc.UncoveredHotKernels) > 0 {
		failures = append(failures, fmt.Sprintf("pc_sampling uncovered hot kernels: %s", strings.Join(pc.UncoveredHotKernels, ", ")))
	}
	if hw := status.HWTrace; hw != nil && hw.Requested && !hw.Active {
		reason := hw.FallbackReason
		if reason == "" {
			reason = hw.EnableError
		}
		if reason == "" {
			reason = "inactive"
		}
		failures = append(failures, fmt.Sprintf("hw_trace fallback: %s", reason))
	}

	journals := make(map[string][]byte)
	for name, data := range cap.Files {
		if cudaprof.IsJournalName(name) {
			journals[name] = data
		}
	}
	if len(journals) == 0 {
		return status, timeline.Records{}, failures, errors.New("capture contains no journal files")
	}
	maxRecords, journalBytes = decodeLimits(cap, maxRecords, journalBytes)
	records, err := timeline.Decode(journals, maxRecords, journalBytes)
	if err != nil {
		failures = append(failures, fmt.Sprintf("journal decode: %v", err))
		return status, timeline.Records{}, failures, nil
	}
	if err := records.CheckTimed(); err != nil {
		failures = append(failures, err.Error())
	}
	return status, records, failures, nil
}

// analyzeDeltaCapture decomposes one capture into forward steps and checks its validity.
func analyzeDeltaCapture(armName, rawPath string, rules opRules, opts deltaOptions, globalMarker string, markerMap map[string]string, servebenchPath string) (*DeltaCaptureRun, error) {
	if servebenchPath != "" {
		opts.servebench = multiStringFlag{servebenchPath}
	}
	return analyzeDeltaCaptureIndexed(armName, rawPath, rules, opts, globalMarker, markerMap, 0, 1, true)
}

func analyzeDeltaCaptureIndexed(armName, rawPath string, rules opRules, opts deltaOptions, globalMarker string, markerMap map[string]string, armIndex, totalArms int, uniqueEngine bool) (*DeltaCaptureRun, error) {
	cap, absPath, err := openDeltaCapture(rawPath, opts.limits)
	if err != nil {
		return nil, fmt.Errorf("read capture %s: %w", rawPath, err)
	}
	status, records, statusFailures, err := decodeCaptureAllowIncomplete(cap, opts.maxRecords, opts.journalBytes)
	if err != nil {
		return nil, fmt.Errorf("decode capture %s: %w", rawPath, err)
	}

	tag := inferCaptureTag(rawPath)
	run := &DeltaCaptureRun{
		ArmName:      armName,
		CapturePath:  absPath,
		Tag:          tag,
		KernelsByPID: make(map[string]int),
	}
	if status.WallClock != nil {
		run.wallClockOffset = status.WallClock.UnixNanos - int64(status.WallClock.MonotonicNanos)
	}

	// Group activities by PID (matching steps.py load(extract)).
	byPID := make(map[string][]timeline.Activity)
	for _, a := range records.Activities {
		if a.Subtype != "kernel" && a.Subtype != "memcpy" && a.Subtype != "memset" {
			continue
		}
		pid := journalPIDKey(a.Journal)
		byPID[pid] = append(byPID[pid], a)
		if a.Subtype == "kernel" {
			run.KernelsByPID[pid]++
		}
	}

	bestPID := ""
	bestCount := -1
	for pid, cnt := range run.KernelsByPID {
		if cnt > bestCount || (cnt == bestCount && (bestPID == "" || pid < bestPID)) {
			bestPID = pid
			bestCount = cnt
		}
	}
	// Match only kernel nodes of the same replay. Eager work, a node
	// from a different journal, or another replay of the same graph does
	// not establish this replay's launch census.
	if len(records.Graphs) != 0 {
		type replay struct {
			journal            string
			graph, correlation uint32
		}
		nodes := make(map[replay]bool)
		for _, a := range records.Activities {
			if a.Subtype == "kernel" && a.GraphID != 0 && a.Correlation != 0 {
				nodes[replay{a.Journal, a.GraphID, a.Correlation}] = true
			}
		}
		for _, g := range records.Graphs {
			if !nodes[replay{g.Journal, g.GraphID, g.Correlation}] {
				return nil, fmt.Errorf("capture contains graph replay envelopes without kernel records; recapture with --graph-trace=node")
			}
		}
	}
	rawActs := byPID[bestPID]
	sort.SliceStable(rawActs, func(i, j int) bool {
		if rawActs[i].Start != rawActs[j].Start {
			return rawActs[i].Start < rawActs[j].Start
		}
		return rawActs[i].End < rawActs[j].End
	})
	run.PID = bestPID

	// Demangle unique kernel names and classify ops.
	uniqueNames := make(map[string]string)
	for _, a := range rawActs {
		if a.Subtype == "kernel" && a.Name != "" {
			if _, ok := uniqueNames[a.Name]; !ok {
				uniqueNames[a.Name] = deltaKernelKey(a.Name)
			}
		}
	}
	kernelKeys := make([]string, 0, len(uniqueNames))
	for _, k := range uniqueNames {
		kernelKeys = append(kernelKeys, k)
	}
	sort.Strings(kernelKeys)

	run.Engine = inferEngineName(armName, rawPath, kernelKeys)
	run.OutputDigest, run.OutputDigestError = status.OutputDigest, status.OutputDigestError
	eng := deltaEngine(run.Engine)
	run.Marker, run.TokenKernel = resolveMarkerAndTokens(armName, run.Engine, globalMarker, markerMap, opts.tokenKernels)
	if opts.opsPath == "" && eng.Ops != "" {
		if rules, err = loadDeltaOpRules(eng.Ops); err != nil {
			return nil, err
		}
	}

	markerRx, err := regexp.Compile(run.Marker)
	if err != nil {
		return nil, fmt.Errorf("invalid marker regex %q: %w", run.Marker, err)
	}
	tokenRx, err := regexp.Compile(run.TokenKernel)
	if err != nil {
		return nil, fmt.Errorf("invalid token regex %q: %w", run.TokenKernel, err)
	}

	acts := make([]deltaActivity, len(rawActs))
	for i, a := range rawActs {
		da := deltaActivity{Activity: a}
		switch a.Subtype {
		case "memcpy", "memset":
			da.op = "memcpy/memset"
			da.matched = true
		case "kernel":
			da.key = uniqueNames[a.Name]
			op, ruleIdx := rules.kernelOp(da.key)
			if ruleIdx < 0 || op == unmatchedOp {
				da.op = "other"
				da.matched = false
			} else {
				da.op = op
				da.matched = true
			}
			if a.GraphID != 0 {
				run.graphReplay = true
			}
		}
		acts[i] = da
	}
	run.activities = acts

	// Find marker indices.
	var marks []int
	for i, a := range acts {
		if a.Subtype == "kernel" && markerRx.MatchString(a.key) {
			marks = append(marks, i)
		}
	}

	// Build steps between consecutive markers (steps.py main()).
	var totalKernelNanos, unmatchedKernelNanos, unmatchedCoreNanos int64
	steps := make([]deltaStep, 0, max(0, len(marks)-1))
	for idx := 0; idx+1 < len(marks); idx++ {
		a, b := marks[idx], marks[idx+1]
		t0, t1 := acts[a].Start, acts[b].Start
		win := acts[a:b]

		intervals := make([]timeline.Interval, len(win))
		rawOps := make([]string, len(win))
		for j, r := range win {
			endClip := min(r.End, t1)
			if endClip < r.Start {
				endClip = r.Start
			}
			intervals[j] = timeline.Interval{Start: uint64(r.Start), End: uint64(endClip)}
			rawOps[j] = r.op
		}
		busy := int64(timeline.Union(intervals))
		roles := splitGEMMs(rawOps)

		opns := make(map[string]int64)
		kern := make(map[string][2]int64)
		winRecs := make([]deltaStepRecord, len(win))
		kernelsInStep := 0
		tokens := 0
		foundTokens := false
		for j, r := range win {
			dur := int64(intervals[j].End) - int64(intervals[j].Start)
			role := roles[j]
			opns[role] += dur
			if r.Subtype == "kernel" {
				kernelsInStep++
				totalKernelNanos += dur
				if !r.matched {
					unmatchedKernelNanos += dur
					if !isPyTorchGenericElementwise(r.key) {
						unmatchedCoreNanos += dur
					}
				}
				if !foundTokens && tokenRx.MatchString(r.key) {
					tokens = r.Grid[0]
					foundTokens = true
				}
			}
			kName := r.key
			if kName == "" {
				kName = r.Subtype
			}
			kk := kName + "\t" + role
			cur := kern[kk]
			kern[kk] = [2]int64{cur[0] + 1, cur[1] + dur}
			winRecs[j] = deltaStepRecord{
				act:   r,
				role:  role,
				start: int64(intervals[j].Start),
				end:   int64(intervals[j].End),
			}
		}

		steps = append(steps, deltaStep{
			Index:      idx,
			Start:      t0,
			End:        t1,
			Wall:       t1 - t0,
			Busy:       busy,
			Kernels:    kernelsInStep,
			Tokens:     tokens,
			Ops:        opns,
			Kern:       kern,
			WinRecords: winRecs,
		})
	}

	if totalKernelNanos > 0 {
		run.Validity.UnmatchedPctOfKernelTime = round3(100.0 * float64(unmatchedKernelNanos) / float64(totalKernelNanos))
		run.Validity.UnmatchedCorePct = round3(100.0 * float64(unmatchedCoreNanos) / float64(totalKernelNanos))
	}

	// Determine mode (most common token-grid value) and warm-up cutoff (summarize.py).
	mode := 0
	if len(steps) > 0 {
		tokenCounts := make(map[int]int)
		for _, s := range steps {
			tokenCounts[s.Tokens]++
		}
		bestTokenCount := -1
		for tok, c := range tokenCounts {
			if c > bestTokenCount || (c == bestTokenCount && tok < mode) {
				bestTokenCount = c
				mode = tok
			}
		}
	}

	var preIndices []int
	preSet := make(map[int]bool)
	nxtPre := make(map[int]bool)
	for i, s := range steps {
		if s.Tokens > mode {
			preIndices = append(preIndices, i)
			preSet[i] = true
			if i > 0 {
				nxtPre[i-1] = true
			}
		}
	}

	// Warm-up skip rule from analyze.sh + summarize.py:
	// At concurrency 1 (mode <= 2), skip = 4 (begins at pre[4] when len(pre) > 4, else 0).
	// At higher concurrency (mode > 2, e.g. c=16), skip = -1 (begins after the last sub-batch step before first full-batch decode step).
	// A benchmark has no server warm-up: its first steps are the prompt.
	firstStep := 0
	run.bench = eng.Bench
	if eng.Bench {
		run.WarmupRule = warmupBenchmark
	}
	if len(steps) > 0 && !eng.Bench {
		if mode <= 2 {
			const skip = 4
			if len(preIndices) > skip {
				firstStep = preIndices[skip]
				run.WarmupRule = warmupSkipPrefills
			} else {
				firstStep = 0
				run.WarmupRule = warmupTooFewPrefills
			}
		} else {
			run.WarmupRule = warmupSubBatch
			m0 := 0
			for i, s := range steps {
				if s.Tokens == mode {
					m0 = i
					break
				}
			}
			lastSub := -1
			for i := 0; i < m0; i++ {
				if steps[i].Tokens > 0 && steps[i].Tokens < mode {
					lastSub = i
				}
			}
			firstStep = lastSub + 1
		}
	}

	// Classify steps and collect steady_decode and window prefill steps.
	var decSteps []deltaStep
	var wpreSteps []deltaStep
	var allPrefillWallsMS []float64
	for _, idx := range preIndices {
		allPrefillWallsMS = append(allPrefillWallsMS, float64(steps[idx].Wall)/1e6)
	}
	if len(allPrefillWallsMS) > 0 {
		var sum float64
		for _, w := range allPrefillWallsMS {
			sum += w
		}
		run.PrefillSteps = len(allPrefillWallsMS)
		run.PrefillMean = round4(sum / float64(len(allPrefillWallsMS)))
		run.PrefillP50 = round4(medianFloat64(allPrefillWallsMS))
	}

	for i := range steps {
		s := &steps[i]
		if i < firstStep {
			s.Class = "warmup"
			if s.Tokens > mode {
				s.PhaseOps = phaseStepOps(s.Ops, "attention_prefill")
			} else {
				s.PhaseOps = phaseStepOps(s.Ops, "attention_decode")
			}
			run.StepCounts.Warmup++
			continue
		}
		switch {
		case s.Tokens > mode:
			s.Class = "prefill"
			s.PhaseOps = phaseStepOps(s.Ops, "attention_prefill")
			run.StepCounts.Prefill++
			wpreSteps = append(wpreSteps, *s)
		case s.Tokens == mode && !nxtPre[i] && i != len(steps)-1:
			s.Class = "steady_decode"
			s.PhaseOps = phaseStepOps(s.Ops, "attention_decode")
			run.StepCounts.SteadyDecode++
			run.steadyDecodeIndices = append(run.steadyDecodeIndices, i)
			decSteps = append(decSteps, *s)
		default:
			s.Class = "pre_prefill"
			s.PhaseOps = phaseStepOps(s.Ops, "attention_decode")
			run.StepCounts.PrePrefill++
		}
	}
	run.StepCounts.Total = len(steps)
	run.steps = steps
	run.Window = DeltaWindow{
		DecodeTokenGrid: mode,
		FirstStep:       firstStep,
		Steps:           max(0, len(steps)-firstStep),
		DecodeSteps:     len(decSteps),
	}

	// Summarize steady_decode steps (summarize.py parity).
	const ms = 1e-6
	if len(decSteps) > 0 {
		n := float64(len(decSteps))
		opsSum := make(map[string]float64)
		var wallSum, busySum, kernelsSum float64
		walls := make([]int64, len(decSteps))
		busys := make([]int64, len(decSteps))
		idles := make([]int64, len(decSteps))
		kerns := make([]int64, len(decSteps))

		for i, s := range decSteps {
			wallSum += float64(s.Wall)
			busySum += float64(s.Busy)
			kernelsSum += float64(s.Kernels)
			walls[i] = s.Wall
			busys[i] = s.Busy
			idles[i] = s.Wall - s.Busy
			kerns[i] = int64(s.Kernels)
			for k, v := range s.PhaseOps {
				opsSum[k] += float64(v)
			}
		}
		wallMean := wallSum / n
		busyMean := busySum / n
		opMean := make(map[string]float64, len(opsSum))
		opMedian := make(map[string]float64, len(opsSum))
		var totalOpsNanos float64
		for k, v := range opsSum {
			totalOpsNanos += v
			opMean[k] = round4(v / n * ms)
			perStep := make([]int64, len(decSteps))
			for i, s := range decSteps {
				perStep[i] = s.PhaseOps[k]
			}
			opMedian[k] = round4(medianInt64(perStep) * ms)
		}
		opsSumOverBusy := 0.0
		if busyMean > 0 {
			opsSumOverBusy = round4((totalOpsNanos / n) / busyMean)
		}
		run.DecodeStep = DeltaDecodeStep{
			WallMS:         round4(wallMean * ms),
			BusyMS:         round4(busyMean * ms),
			IdleMS:         round4((wallMean - busyMean) * ms),
			OverlapMS:      round4((totalOpsNanos/n - busyMean) * ms),
			Kernels:        round2(kernelsSum / n),
			GemmAllFiveMS:  sumGemmOps(opMean),
			Ops:            opMean,
			Steps:          len(decSteps),
			Statistic:      "mean over steps",
			OpsSumOverBusy: opsSumOverBusy,
			StepBoundary:   fmt.Sprintf("marker kernel %s: one step from each launch to the next", run.Marker),
			Median: DeltaDecodeMedian{
				WallMS:        round4(medianInt64(walls) * ms),
				BusyMS:        round4(medianInt64(busys) * ms),
				IdleMS:        round4(medianInt64(idles) * ms),
				Kernels:       medianInt64(kerns),
				GemmAllFiveMS: sumGemmOps(opMedian),
				Ops:           opMedian,
			},
		}
		if len(records.Ranges) > 0 && len(decSteps) > 0 {
			winStart, winEnd := decSteps[0].Start, decSteps[len(decSteps)-1].End
			meta, _ := advise.ExtractSpecMetadataFromRanges(records.Ranges, func(start, end int64) bool {
				return end >= winStart && start <= winEnd
			})
			run.DecodeStep.DraftTokens = meta.DraftTokens
			run.DecodeStep.AcceptedTokens = meta.AcceptedTokens
			run.DecodeStep.SpecAlgo = meta.SpecAlgo
			run.DecodeStep.SpecStage = meta.SpecStage
			if meta.AcceptedTokens != nil && *meta.AcceptedTokens > 0 {
				nsStep := wallMean
				nsAcc := (wallMean * n) / float64(*meta.AcceptedTokens)
				run.DecodeStep.NSPerStep = &nsStep
				run.DecodeStep.NSPerAcceptedToken = &nsAcc
			}
		}
	}

	// Select and summarize prefill step (summarize.py + analyze.sh parity).
	pidx := opts.prefillIndex
	if pidx < 0 {
		pidx = defaultPrefillIndex(eng.Bench, mode, len(wpreSteps))
	}
	summarizePrefill(run, pidx)

	// Build top_kernels over the measured window (summarize.py lines 85-93).
	if firstStep < len(steps) {
		agg := make(map[string][2]int64)
		for _, s := range steps[firstStep:] {
			for k, v := range s.Kern {
				cur := agg[k]
				agg[k] = [2]int64{cur[0] + v[0], cur[1] + v[1]}
			}
		}
		type kv struct {
			key string
			val [2]int64
		}
		sortedAgg := make([]kv, 0, len(agg))
		for k, v := range agg {
			sortedAgg = append(sortedAgg, kv{k, v})
		}
		sort.Slice(sortedAgg, func(i, j int) bool {
			if sortedAgg[i].val[1] != sortedAgg[j].val[1] {
				return sortedAgg[i].val[1] > sortedAgg[j].val[1]
			}
			return sortedAgg[i].key < sortedAgg[j].key
		})
		for _, item := range sortedAgg[:min(10, len(sortedAgg))] {
			name, role, _ := strings.Cut(item.key, "\t")
			c, ns := item.val[0], item.val[1]
			run.TopKernels = append(run.TopKernels, DeltaTopKernel{
				Name:    name,
				Op:      role,
				Count:   int(c),
				TotalMS: round3(float64(ns) * ms),
				MeanUS:  round3(float64(ns) / float64(c) / 1e3),
			})
		}
	}

	// Build per-op kernel details in steady_decode steps (with grid/block/CTA summary for advise).
	run.opKernelDetails = buildOpKernelDetails(decSteps, false)
	enrichRunEvidenceFromCapture(run, cap, absPath)

	// Estimate API launch overhead per kernel launch for profiler-asymmetry calculation.
	run.apiOverheadPerLaunchUS = estimateAPIOverheadUS(records, decSteps)

	// The validity gates run on the steady decode steps. A benchmark capture
	// holding no decode, such as a prefill-only run, is gated on its prefill
	// steps instead: for a server that is a broken capture, for a benchmark
	// it is the workload.
	gate, gateName := decSteps, "steady_decode"
	opsSumOverBusy := run.DecodeStep.OpsSumOverBusy
	if len(decSteps) == 0 && eng.Bench && len(wpreSteps) > 0 {
		gate, gateName = wpreSteps, "prefill"
		opsSumOverBusy = stepsOpsOverBusy(wpreSteps)
	}
	run.gate, run.gateName = gate, gateName

	// Crosscheck against cudaprof iterations (crosscheck.py parity).
	xc := crosscheckWithIterations(records, markerRx, gate, uniqueNames)
	run.DecodeStep.Crosscheck = &xc

	// Join servebench if provided.
	servebenchPath := resolveServebenchPath(opts.servebench, armName, run.Tag, run.Engine, armIndex, totalArms, uniqueEngine, false)
	var sb *DeltaServebench
	var pc *DeltaPrefixCache
	if servebenchPath != "" {
		sbLoaded, sbErr := loadServebenchForRun(servebenchPath, run.Tag, run.DecodeStep.Median.WallMS)
		if sbErr != nil {
			statusFailures = append(statusFailures, fmt.Sprintf("servebench: %v", sbErr))
		} else {
			sb = sbLoaded
			pc = sb.PrefixCache
			run.DecodeStep.Servebench = sb
		}
	}

	// Join uncaptured servebench if provided.
	uncapturedPath := resolveServebenchPath(opts.uncaptured, armName, run.Tag, run.Engine, armIndex, totalArms, uniqueEngine, true)
	if uncapturedPath != "" {
		uncapLoaded, uncapErr := loadUncapturedForRun(uncapturedPath, run.Tag, &run.DecodeStep)
		if uncapErr != nil {
			statusFailures = append(statusFailures, fmt.Sprintf("uncaptured: %v", uncapErr))
		} else {
			run.DecodeStep.Uncaptured = uncapLoaded
			if pc == nil && uncapLoaded.PrefixCache != nil {
				pc = uncapLoaded.PrefixCache
			}
		}
	}

	if pc == nil {
		pc = extractCapturePrefixCache(cap)
	}

	// Populate validity checks.
	iso := captureIsolation(cap)
	contended := iso.State == "contended" || (sb != nil && sb.Contended) || (run.DecodeStep.Uncaptured != nil && run.DecodeStep.Uncaptured.Contended)
	kernelFieldsOK, kernelFieldsErr := checkStepKernelFields(gate)
	// Idle is wall minus busy by definition, so there is no busy + idle ==
	// wall check: nothing could fail it. wall_crosscheck compares wall and
	// busy with the iteration analysis, which computes them separately.
	checks := map[string]bool{
		"capture_complete":      len(statusFailures) == 0 && status.DroppedRecords == 0,
		"hw_trace":              status.HWTrace == nil || !status.HWTrace.Requested || status.HWTrace.Active,
		"kernels_present":       len(gate) > 0 && (gateName != "steady_decode" || run.DecodeStep.Kernels > 0),
		"kernel_fields_present": kernelFieldsOK,
		"wall_crosscheck":       len(gate) > 0 && xc.Matched == len(gate) && xc.Unmatched == 0 && xc.MaxWallDiffNs == 0 && xc.MaxBusyDiffNs == 0,
		"ops_sum":               len(gate) > 0 && math.Abs(opsSumOverBusy-1.0) <= 0.02 && opsSumOverBusy >= 0.995,
		"ops_unmatched":         run.Validity.UnmatchedCorePct <= 0.5 && run.Validity.UnmatchedPctOfKernelTime <= 2.0,
		"uncontended":           !contended,
	}
	if sb != nil {
		checks["servebench_valid"] = sb.Valid
		checks["servebench_wall_match"] = sb.WallMismatchPct <= 1.0
	}
	if pc != nil {
		checks["prefix_cache"] = checkPrefixCacheClean(pc, run.Engine)
	}

	var failures []string
	failures = append(failures, statusFailures...)
	if !checks["kernels_present"] {
		what := "steady_decode"
		if eng.Bench {
			what = "steady_decode or prefill"
		}
		failures = append(failures, fmt.Sprintf("0 %s steps matched marker %q", what, run.Marker))
	} else if !checks["kernel_fields_present"] {
		failures = append(failures, fmt.Sprintf("kernel_fields_present failed: %s", kernelFieldsErr))
	}
	if !checks["wall_crosscheck"] {
		failures = append(failures, fmt.Sprintf("iterations crosscheck failed (matched=%d/%d, unmatched=%d, max_wall_diff_ns=%d, max_busy_diff_ns=%d)",
			xc.Matched, len(gate), xc.Unmatched, xc.MaxWallDiffNs, xc.MaxBusyDiffNs))
	}
	if !checks["ops_sum"] {
		failures = append(failures, fmt.Sprintf("ops_sum_over_busy=%.4f outside [0.995, 1.02]", opsSumOverBusy))
	}
	if !checks["ops_unmatched"] {
		failures = append(failures, fmt.Sprintf("unmatched kernel time %.3f%% (core %.3f%%) exceeds 0.5%% threshold",
			run.Validity.UnmatchedPctOfKernelTime, run.Validity.UnmatchedCorePct))
	}
	if !checks["uncontended"] {
		failures = append(failures, "capture marked contended")
	}
	if sb != nil {
		if !checks["servebench_valid"] {
			failures = append(failures, "servebench point valid=false")
		}
		if !checks["servebench_wall_match"] {
			failures = append(failures, fmt.Sprintf("servebench ITL p50 mismatch %.2f%% > 1.0%% (median step wall %.4f ms vs ITL p50 %.3f ms)",
				sb.WallMismatchPct, run.DecodeStep.Median.WallMS, sb.ITLP50MS))
		}
	}
	if pc != nil && !checks["prefix_cache"] {
		failures = append(failures, fmt.Sprintf("prefix_cache hit_rate=%.4f (hits=%.0f, queries=%.0f, metric=%s)",
			pc.HitRate, pc.Hits, pc.Queries, pc.Metric))
	}

	valid := len(failures) == 0
	for _, ok := range checks {
		if !ok {
			valid = false
		}
	}

	completeness := status.RunCompleteness
	if completeness == "" {
		completeness = runCompletenessOf(status.TransportReady, status.CollectorFinalized, status.UnqualifiedGenerations, status.DroppedRecords, status.ActivityRecords)
	}
	var uncoveredHot []string
	if status.PCSampling != nil {
		uncoveredHot = status.PCSampling.UncoveredHotKernels
	}
	run.Validity = DeltaCaptureValidity{
		Arm:                      armName,
		Capture:                  absPath,
		Engine:                   run.Engine,
		Valid:                    valid,
		Outcome:                  status.Outcome,
		RunCompleteness:          completeness,
		DroppedRecords:           status.DroppedRecords,
		UntimedKernels:           records.UntimedKernels,
		UnmatchedPctOfKernelTime: run.Validity.UnmatchedPctOfKernelTime,
		UnmatchedCorePct:         run.Validity.UnmatchedCorePct,
		OpsSumOverBusy:           opsSumOverBusy,
		CrosscheckIterations:     xc,
		Contended:                contended,
		PrefixCache:              pc,
		Servebench:               sb,
		PCSamplingUncoveredHot:   uncoveredHot,
		Checks:                   checks,
		GateSteps:                benchGate(eng, gateName),
		Failures:                 failures,
	}

	return run, nil
}

// benchGate returns gateName for a benchmark engine and "" otherwise, so a
// server's validity block reads as it did before benchmarks were gated.
func benchGate(eng deltaEngineRule, gateName string) string {
	if eng.Bench {
		return gateName
	}
	return ""
}

// The warm-up rules, as DeltaCaptureRun.WarmupRule names them. All but
// warmupTooFewPrefills exclude server warm-up from the measured window;
// that one leaves it in, so its window is not comparable with the others.
const (
	warmupBenchmark      = "benchmark: no warm-up"
	warmupSkipPrefills   = "skip 4 prefills"
	warmupTooFewPrefills = "4 or fewer prefills: no warm-up skipped"
	warmupSubBatch       = "skip to the last sub-batch step"
)

// defaultPrefillIndex returns the prefill step analyze.sh compares in a
// window holding prefills prefill steps: index 10 at c=1 when there are more
// than 10, and otherwise -1, the step of median token grid.
func defaultPrefillIndex(bench bool, mode, prefills int) int {
	if !bench && mode <= 2 && prefills > 10 {
		return 10
	}
	return -1
}

// pairPrefillIndex returns the one prefill index used for every run: index,
// if the caller chose one, or else 10 when every run would choose 10 alone
// and -1, the median, when any would not.
func pairPrefillIndex(runs []*DeltaCaptureRun, index int) int {
	if index >= 0 {
		return index
	}
	for _, r := range runs {
		prefills := 0
		for _, s := range r.steps {
			if s.Class == "prefill" {
				prefills++
			}
		}
		if defaultPrefillIndex(r.bench, r.Window.DecodeTokenGrid, prefills) < 0 {
			return -1
		}
	}
	return 10
}

// summarizePrefill sets run.Prefill to the pidx-th prefill step of the
// measured window, or to the step of median token grid when pidx is out of
// range. It leaves run.Prefill nil when the window holds no prefill.
func summarizePrefill(run *DeltaCaptureRun, pidx int) {
	run.Prefill, run.prefillOpKernelDetails = nil, nil
	var wpreSteps []deltaStep
	for _, s := range run.steps {
		if s.Class == "prefill" {
			wpreSteps = append(wpreSteps, s)
		}
	}
	if len(wpreSteps) == 0 {
		return
	}
	const ms = 1e-6
	var p deltaStep
	selection := fmt.Sprintf("index %d", pidx)
	if pidx >= 0 && pidx < len(wpreSteps) {
		p = wpreSteps[pidx]
	} else {
		type indexedStep struct {
			pos  int
			step deltaStep
		}
		sortedPre := make([]indexedStep, len(wpreSteps))
		for i, s := range wpreSteps {
			sortedPre[i] = indexedStep{pos: i, step: s}
		}
		sort.SliceStable(sortedPre, func(i, j int) bool {
			return sortedPre[i].step.Tokens < sortedPre[j].step.Tokens
		})
		chosen := sortedPre[len(sortedPre)/2]
		p = chosen.step
		pidx = chosen.pos
		selection = "median token grid"
	}
	pOps := make(map[string]float64, len(p.PhaseOps))
	pOpsUSTok := make(map[string]float64, len(p.PhaseOps))
	for k, v := range p.PhaseOps {
		pOps[k] = round4(float64(v) * ms)
		if p.Tokens > 0 {
			pOpsUSTok[k] = round2(float64(v) / 1e3 / float64(p.Tokens))
		}
	}
	var usTok, busyUSTok float64
	if p.Tokens > 0 {
		usTok = round2(float64(p.Wall) / 1e3 / float64(p.Tokens))
		busyUSTok = round2(float64(p.Busy) / 1e3 / float64(p.Tokens))
	}
	run.Prefill = &DeltaPrefillStep{
		TokenGrid:        p.Tokens,
		Comparable:       true,
		PrefillIndex:     pidx,
		Selection:        selection,
		MS:               round4(float64(p.Wall) * ms),
		BusyMS:           round4(float64(p.Busy) * ms),
		IdleMS:           round4(float64(p.Wall-p.Busy) * ms),
		GemmAllFiveMS:    sumGemmOps(pOps),
		USToken:          usTok,
		BusyUSToken:      busyUSTok,
		Ops:              pOps,
		OpsUSToken:       pOpsUSTok,
		PrefillsInWindow: len(wpreSteps),
		StepIndex:        p.Index,
		Note:             "one step holding the prefill: wall from its marker to the next",
	}
	run.prefillOpKernelDetails = buildOpKernelDetails([]deltaStep{p}, true)
}

// stepsOpsOverBusy returns the ops-over-busy ratio of steps, as the decode
// summary computes it.
func stepsOpsOverBusy(steps []deltaStep) float64 {
	var busy, ops float64
	for _, s := range steps {
		busy += float64(s.Busy)
		for _, v := range s.PhaseOps {
			ops += float64(v)
		}
	}
	if busy == 0 {
		return 0
	}
	return round4(ops / busy)
}

func checkStepKernelFields(steps []deltaStep) (bool, string) {
	if len(steps) == 0 {
		return false, "no steady_decode steps to check kernel fields"
	}
	for _, s := range steps {
		for _, wr := range s.WinRecords {
			if wr.act.Subtype != "kernel" {
				continue
			}
			a := wr.act.Activity
			if a.Name == "" {
				return false, fmt.Sprintf("step %d kernel record missing name", s.Index)
			}
			if a.Start <= 0 || a.End < a.Start {
				return false, fmt.Sprintf("step %d kernel %q has invalid timestamps start=%d end=%d", s.Index, a.Name, a.Start, a.End)
			}
			if a.Grid[0] <= 0 || a.Grid[1] <= 0 || a.Grid[2] <= 0 {
				return false, fmt.Sprintf("step %d kernel %q has zeroed grid dimensions %v", s.Index, a.Name, a.Grid)
			}
			if a.Block[0] <= 0 || a.Block[1] <= 0 || a.Block[2] <= 0 {
				return false, fmt.Sprintf("step %d kernel %q has zeroed block dimensions %v", s.Index, a.Name, a.Block)
			}
		}
	}
	return true, ""
}

func buildOpKernelDetails(steps []deltaStep, isPrefill bool) map[string][]DeltaOpKernelDetail {
	if len(steps) == 0 {
		return nil
	}
	type kKey struct {
		op    string
		name  string
		grid  [3]int
		block [3]int
	}
	type kStat struct {
		launches int
		ns       int64
	}
	counts := make(map[kKey]*kStat)
	for _, s := range steps {
		for _, wr := range s.WinRecords {
			if wr.act.Subtype != "kernel" {
				continue
			}
			role := wr.role
			if strings.HasPrefix(role, "attention_") {
				if isPrefill {
					role = "attention_prefill"
				} else {
					role = "attention_decode"
				}
			}
			kk := kKey{
				op:    role,
				name:  wr.act.key,
				grid:  wr.act.Grid,
				block: wr.act.Block,
			}
			st := counts[kk]
			if st == nil {
				st = &kStat{}
				counts[kk] = st
			}
			st.launches++
			st.ns += wr.end - wr.start
		}
	}
	out := make(map[string][]DeltaOpKernelDetail)
	nSteps := float64(len(steps))
	for kk, st := range counts {
		ctas := max(1, kk.grid[0]) * max(1, kk.grid[1]) * max(1, kk.grid[2])
		gridStr := fmt.Sprintf("%dx%dx%d", kk.grid[0], kk.grid[1], kk.grid[2])
		blockStr := fmt.Sprintf("%dx%dx%d", kk.block[0], kk.block[1], kk.block[2])
		out[kk.op] = append(out[kk.op], DeltaOpKernelDetail{
			Name:     kk.name,
			Op:       kk.op,
			Launches: st.launches,
			PerStep:  round2(float64(st.launches) / nSteps),
			TotalMS:  round3(float64(st.ns) / 1e6),
			MeanUS:   round3(float64(st.ns) / float64(st.launches) / 1e3),
			Grid:     gridStr,
			Block:    blockStr,
			CTAs:     ctas,
		})
	}
	for op := range out {
		sort.Slice(out[op], func(i, j int) bool {
			if out[op][i].TotalMS != out[op][j].TotalMS {
				return out[op][i].TotalMS > out[op][j].TotalMS
			}
			return out[op][i].Name < out[op][j].Name
		})
	}
	return out
}

func estimateAPIOverheadUS(records timeline.Records, decSteps []deltaStep) float64 {
	if len(decSteps) == 0 {
		return 0.0
	}
	var durs []float64
	for _, s := range decSteps {
		for _, wr := range s.WinRecords {
			if wr.act.Subtype != "kernel" || wr.act.Correlation == 0 {
				continue
			}
			if api, ok := records.APIs[wr.act.Correlation]; ok && api.End > api.Start {
				durs = append(durs, float64(api.End-api.Start)/1e3)
			}
		}
	}
	if len(durs) > 0 {
		med := medianFloat64(durs)
		if med > 0 && med < 50 {
			return round2(med)
		}
	}
	// Default CUPTI per-launch callback overhead (~1.5 us/launch).
	return 1.5
}

func crosscheckWithIterations(records timeline.Records, markerRx *regexp.Regexp, decSteps []deltaStep, uniqueNames map[string]string) DeltaCrosscheck {
	if len(decSteps) == 0 {
		return DeltaCrosscheck{}
	}
	iterRecs := records
	iterActs := make([]timeline.Activity, len(records.Activities))
	copy(iterActs, records.Activities)
	for i := range iterActs {
		if iterActs[i].Subtype == "kernel" {
			k, ok := uniqueNames[iterActs[i].Name]
			if !ok {
				k = deltaKernelKey(iterActs[i].Name)
			}
			if markerRx.MatchString(k) && !markerRx.MatchString(iterActs[i].Name) {
				iterActs[i].Name = k
			}
		}
	}
	iterRecs.Activities = iterActs

	rep, err := iteration.Analyze(iterRecs, iteration.Options{
		Marker: markerRx,
		Skip:   1,
	})
	if err != nil || rep == nil {
		return DeltaCrosscheck{Unmatched: len(decSteps)}
	}
	byStart := make(map[int64]iteration.Iteration, len(rep.Iterations))
	for _, it := range rep.Iterations {
		byStart[it.Start] = it
	}
	var matched, unmatched int
	var maxWallDiff, maxBusyDiff int64
	var sumWallSteps, sumWallIter, sumBusySteps, sumBusyIter float64
	launchHist := make(map[string]int)
	for _, s := range decSteps {
		it, ok := byStart[s.Start]
		if !ok {
			unmatched++
			continue
		}
		matched++
		dw := abs64(s.Wall - it.WindowNanos)
		db := abs64(s.Busy - it.BusyNanos)
		if dw > maxWallDiff {
			maxWallDiff = dw
		}
		if db > maxBusyDiff {
			maxBusyDiff = db
		}
		sumWallSteps += float64(s.Wall)
		sumWallIter += float64(it.WindowNanos)
		sumBusySteps += float64(s.Busy)
		sumBusyIter += float64(it.BusyNanos)
		launchHist[strconv.Itoa(it.Launches)]++
	}
	xc := DeltaCrosscheck{
		Matched:          matched,
		Unmatched:        unmatched,
		MaxWallDiffNs:    maxWallDiff,
		MaxBusyDiffNs:    maxBusyDiff,
		LaunchesCudaprof: launchHist,
	}
	if matched > 0 {
		n := float64(matched)
		xc.MeanWallMSSteps = sumWallSteps / n / 1e6
		xc.MeanWallMSCudaprof = sumWallIter / n / 1e6
		xc.MeanBusyMSSteps = sumBusySteps / n / 1e6
		xc.MeanBusyMSCudaprof = sumBusyIter / n / 1e6
	}
	return xc
}

func cleanServebenchStem(base string) string {
	s := strings.TrimSuffix(base, ".json")
	s = strings.TrimPrefix(s, "x-")
	for _, suf := range []string{"-timing", "-nocap", "-uncaptured"} {
		s = strings.TrimSuffix(s, suf)
	}
	return s
}

func resolveServebenchPath(specs []string, armName, tag, engine string, armIndex, totalArms int, uniqueEngine, isUncaptured bool) string {
	var parts []string
	for _, raw := range specs {
		for _, part := range strings.Split(raw, ",") {
			part = strings.TrimSpace(part)
			if part != "" {
				parts = append(parts, part)
			}
		}
	}
	if len(parts) == 0 {
		return ""
	}

	// 1. Explicit key=value matches.
	for _, part := range parts {
		if k, v, ok := strings.Cut(part, "="); ok {
			k = strings.TrimSpace(k)
			v = strings.TrimSpace(v)
			if strings.EqualFold(k, armName) || strings.EqualFold(k, tag) ||
				strings.EqualFold(k, cleanServebenchStem(tag)) ||
				(uniqueEngine && strings.EqualFold(k, engine)) {
				return v
			}
		}
	}

	// 2. Directory matches.
	var plainFiles []string
	for _, part := range parts {
		if strings.Contains(part, "=") {
			continue
		}
		fi, err := os.Stat(part)
		if err == nil && fi.IsDir() {
			var suffixes []string
			if isUncaptured {
				suffixes = []string{"-nocap.json", "-uncaptured.json", ".json"}
			} else {
				suffixes = []string{"-timing.json", ".json"}
			}
			keys := []string{tag, armName}
			if uniqueEngine && engine != "" {
				keys = append(keys, engine)
			}
			for _, suf := range suffixes {
				for _, key := range keys {
					if key == "" {
						continue
					}
					cand := filepath.Join(part, key+suf)
					if _, err := os.Stat(cand); err == nil {
						return cand
					}
				}
			}
			continue
		}
		plainFiles = append(plainFiles, part)
	}

	// 3. Plain file matches: first by filename stem, then positionally by armIndex.
	for _, f := range plainFiles {
		stem := cleanServebenchStem(filepath.Base(f))
		if strings.EqualFold(stem, tag) || strings.EqualFold(stem, armName) {
			return f
		}
	}
	if uniqueEngine && engine != "" {
		for _, f := range plainFiles {
			stem := strings.ToLower(cleanServebenchStem(filepath.Base(f)))
			eng := strings.ToLower(engine)
			if stem == eng || strings.HasPrefix(stem, eng+"-") {
				return f
			}
		}
	}
	if len(plainFiles) == totalArms && armIndex >= 0 && armIndex < len(plainFiles) {
		return plainFiles[armIndex]
	}
	if totalArms == 1 && len(plainFiles) == 1 {
		return plainFiles[0]
	}
	return ""
}

type rawPrefixCacheStep struct {
	CachedTokens   float64 `json:"cached_tokens"`
	TotalSeqTokens float64 `json:"total_seq_tokens"`
}

type rawServebenchFile struct {
	Contended       bool                 `json:"contended"`
	PrefixCacheHits *float64             `json:"prefix_cache_hits"`
	CachedTokens    *float64             `json:"cached_tokens"`
	TotalSeqTokens  *float64             `json:"total_seq_tokens"`
	HitRate         *float64             `json:"hit_rate"`
	PrefixCache     *DeltaPrefixCache    `json:"prefix_cache"`
	Steps           []rawPrefixCacheStep `json:"steps"`
	Points          []struct {
		Valid           bool                 `json:"valid"`
		PrefixCacheHits *float64             `json:"prefix_cache_hits"`
		CachedTokens    *float64             `json:"cached_tokens"`
		TotalSeqTokens  *float64             `json:"total_seq_tokens"`
		HitRate         *float64             `json:"hit_rate"`
		PrefixCache     *DeltaPrefixCache    `json:"prefix_cache"`
		Steps           []rawPrefixCacheStep `json:"steps"`
		Summary         struct {
			OutputThroughput float64 `json:"output_throughput"`
			TPOT             struct {
				Mean float64 `json:"mean"`
				P50  float64 `json:"p50"`
			} `json:"tpot"`
			ITL struct {
				P50 float64 `json:"p50"`
				P99 float64 `json:"p99"`
			} `json:"itl"`
			TTFT struct {
				P50 float64 `json:"p50"`
			} `json:"ttft"`
		} `json:"summary"`
	} `json:"points"`
}

var promMetricSuffixRegex = regexp.MustCompile(`(_total)?(\{.*\})?$`)

func readPromMetricsFile(path string) map[string]float64 {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	out := make(map[string]float64)
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		v, err := strconv.ParseFloat(fields[len(fields)-1], 64)
		if err != nil {
			continue
		}
		name := promMetricSuffixRegex.ReplaceAllString(fields[0], "")
		out[name] += v
	}
	return out
}

func scrapeMetricsPrefixCache(sbPath, tag string) *DeltaPrefixCache {
	if tag == "" {
		return nil
	}
	baseDirs := []string{
		filepath.Dir(sbPath),
		filepath.Dir(filepath.Dir(sbPath)),
	}
	for _, base := range baseDirs {
		for _, sub := range []string{"logs", "."} {
			beforePath := filepath.Join(base, sub, tag+".metrics-before.txt")
			afterPath := filepath.Join(base, sub, tag+".metrics-after.txt")
			a := readPromMetricsFile(beforePath)
			b := readPromMetricsFile(afterPath)
			if a == nil || b == nil {
				continue
			}
			for _, pair := range [][2]string{
				{"vllm:prefix_cache_hits", "vllm:prefix_cache_queries"},
				{"sglang:cached_tokens", "sglang:total_seq_tokens"},
				{"sglang:cached_tokens", "sglang:prompt_tokens"},
				{"cached_tokens", "total_seq_tokens"},
				{"llamaserver:prefix_cache_hits", "llamaserver:prefix_cache_queries"},
			} {
				hKey, qKey := pair[0], pair[1]
				if _, ok := b[qKey]; ok || b[hKey] > 0 {
					q := b[qKey] - a[qKey]
					h := b[hKey] - a[hKey]
					rate := 0.0
					if q > 0 {
						rate = h / q
					} else if h > 0 {
						rate = 1.0
					}
					return &DeltaPrefixCache{
						Available:      true,
						Metric:         hKey,
						Hits:           h,
						Queries:        q,
						CachedTokens:   h,
						TotalSeqTokens: q,
						HitRate:        rate,
						Bucket:         advise.PrefixCacheBucket(rate),
					}
				}
			}
		}
	}
	return nil
}

func extractPrefixCache(rec *rawServebenchFile, sbPath, tag string) *DeltaPrefixCache {
	var pc *DeltaPrefixCache
	fromFields := func(hits, cached, totalSeq, hitRate *float64, steps []rawPrefixCacheStep) *DeltaPrefixCache {
		if hits == nil && cached == nil && totalSeq == nil && hitRate == nil && len(steps) == 0 {
			return nil
		}
		out := &DeltaPrefixCache{Available: true, Metric: "servebench:prefix_cache"}
		if hits != nil {
			out.Hits = *hits
		}
		if cached != nil {
			out.CachedTokens = *cached
		}
		if totalSeq != nil {
			out.TotalSeqTokens = *totalSeq
		}
		if len(steps) > 0 && out.CachedTokens == 0 && out.TotalSeqTokens == 0 {
			for _, st := range steps {
				out.CachedTokens += st.CachedTokens
				out.TotalSeqTokens += st.TotalSeqTokens
			}
			if out.TotalSeqTokens > 0 {
				out.Metric = "cached_tokens/total_seq_tokens"
			}
		}
		if out.CachedTokens > 0 || out.TotalSeqTokens > 0 {
			if out.Hits == 0 {
				out.Hits = out.CachedTokens
			}
			if out.Queries == 0 {
				out.Queries = out.TotalSeqTokens
			}
			if out.Metric == "servebench:prefix_cache" {
				out.Metric = "cached_tokens/total_seq_tokens"
			}
		}
		if hitRate != nil {
			out.HitRate = *hitRate
		}
		return out
	}
	if len(rec.Points) > 0 {
		pt := rec.Points[0]
		if pt.PrefixCache != nil {
			cp := *pt.PrefixCache
			pc = &cp
		} else {
			pc = fromFields(pt.PrefixCacheHits, pt.CachedTokens, pt.TotalSeqTokens, pt.HitRate, pt.Steps)
		}
	}
	if pc == nil {
		if rec.PrefixCache != nil {
			cp := *rec.PrefixCache
			pc = &cp
		} else {
			pc = fromFields(rec.PrefixCacheHits, rec.CachedTokens, rec.TotalSeqTokens, rec.HitRate, rec.Steps)
		}
	}
	if scraped := scrapeMetricsPrefixCache(sbPath, tag); scraped != nil {
		if pc == nil || (!pc.Available && scraped.Available) || scraped.HitRate > pc.HitRate || scraped.Hits > pc.Hits {
			pc = scraped
		}
	}
	if pc != nil {
		if pc.TotalSeqTokens > 0 && pc.HitRate == 0 && pc.CachedTokens > 0 {
			pc.HitRate = pc.CachedTokens / pc.TotalSeqTokens
		} else if pc.Queries > 0 && pc.HitRate == 0 && pc.Hits > 0 {
			pc.HitRate = pc.Hits / pc.Queries
		} else if pc.Queries == 0 && pc.TotalSeqTokens == 0 && (pc.Hits > 0 || pc.CachedTokens > 0) && pc.HitRate == 0 {
			pc.HitRate = 1.0
		}
		if pc.Available && pc.Bucket == "" {
			pc.Bucket = advise.PrefixCacheBucket(pc.HitRate)
		}
	}
	return pc
}

func extractCapturePrefixCache(cap *cudaprof.Capture) *DeltaPrefixCache {
	if cap == nil || len(cap.Files) == 0 {
		return nil
	}
	tel := advise.ExtractPrefixCacheTelemetry(cap.Files)
	if tel == nil || !tel.Available {
		return nil
	}
	return &DeltaPrefixCache{
		Available:      true,
		Metric:         tel.Source,
		Hits:           tel.CachedTokens,
		Queries:        tel.TotalSeqTokens,
		CachedTokens:   tel.CachedTokens,
		TotalSeqTokens: tel.TotalSeqTokens,
		HitRate:        tel.HitRate,
		Bucket:         tel.Bucket,
	}
}

func checkPrefixCacheClean(pc *DeltaPrefixCache, engine string) bool {
	if pc == nil {
		return true
	}
	if pc.Required && !pc.Available && engine != "ours" {
		return false
	}
	rate := pc.HitRate
	if rate == 0 && pc.TotalSeqTokens > 0 && pc.CachedTokens > 0 {
		rate = pc.CachedTokens / pc.TotalSeqTokens
	}
	// SGLang's radix tree counts the 1 shared BOS token per prompt in sglang:cached_tokens* (~0.4% <= 1%).
	if (strings.HasPrefix(pc.Metric, "sglang:cached_tokens") || pc.Metric == "cached_tokens/total_seq_tokens") &&
		(pc.Queries > 0 || pc.TotalSeqTokens > 0) {
		return rate <= 0.01
	}
	return pc.Hits <= 0 && pc.CachedTokens <= 0 && rate <= 0
}

// loadServebenchForRun reads the servebench point at path and compares its
// ITL p50 with wallMedianMS, the median steady decode step wall: a median
// with a median. A point without an ITL p50 is an error, not a match.
func loadServebenchForRun(path, tag string, wallMedianMS float64) (*DeltaServebench, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var rec rawServebenchFile
	if err := json.Unmarshal(data, &rec); err != nil {
		return nil, err
	}
	if len(rec.Points) == 0 {
		return nil, errors.New("servebench JSON has no points")
	}
	pt := rec.Points[0]
	s := pt.Summary
	itlP50 := round3(s.ITL.P50 * 1e3)
	if itlP50 <= 0 {
		return nil, errors.New("servebench point has no itl p50")
	}
	tpotMean := round3(s.TPOT.Mean * 1e3)
	tpotP50 := round3(s.TPOT.P50 * 1e3)
	pc := extractPrefixCache(&rec, path, tag)
	return &DeltaServebench{
		TPOTMeanMS:      tpotMean,
		TPOTP50MS:       tpotP50,
		ITLP50MS:        itlP50,
		ITLP99MS:        round3(s.ITL.P99 * 1e3),
		TTFTP50MS:       round3(s.TTFT.P50 * 1e3),
		OutputTokS:      round2(s.OutputThroughput),
		WallMinusITLP50: round3(wallMedianMS - itlP50),
		WallMismatchPct: round2(math.Abs(wallMedianMS-itlP50) / itlP50 * 100),
		Valid:           pt.Valid,
		Contended:       rec.Contended,
		PrefixCache:     pc,
	}, nil
}

func loadUncapturedForRun(path, tag string, decode *DeltaDecodeStep) (*DeltaUncaptured, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var rec rawServebenchFile
	if err := json.Unmarshal(data, &rec); err != nil {
		return nil, err
	}
	if len(rec.Points) == 0 {
		return nil, errors.New("uncaptured servebench JSON has no points")
	}
	pt := rec.Points[0]
	s := pt.Summary
	tpotMean := round3(s.TPOT.Mean * 1e3)
	tpotP50 := round3(s.TPOT.P50 * 1e3)
	itlP50 := round3(s.ITL.P50 * 1e3)
	itlP99 := round3(s.ITL.P99 * 1e3)
	ttftP50 := round3(s.TTFT.P50 * 1e3)
	outTokS := round2(s.OutputThroughput)

	capTPOTP50 := decode.Median.WallMS
	capITLP50 := decode.Median.WallMS
	if decode.Servebench != nil {
		capTPOTP50 = decode.Servebench.TPOTP50MS
		capITLP50 = decode.Servebench.ITLP50MS
	}

	pc := extractPrefixCache(&rec, path, tag)
	return &DeltaUncaptured{
		TPOTMeanMS:         tpotMean,
		TPOTP50MS:          tpotP50,
		ITLP50MS:           itlP50,
		ITLP99MS:           itlP99,
		TTFTP50MS:          ttftP50,
		OutputTokS:         outTokS,
		CaptureCostWallMS:  round4(decode.WallMS - itlP50),
		CaptureCostWallP50: round4(decode.Median.WallMS - itlP50),
		CaptureCostTPOTP50: round3(capTPOTP50 - tpotP50),
		CaptureCostITLP50:  round3(capITLP50 - itlP50),
		UncapturedIdleMS:   round4(itlP50 - decode.BusyMS),
		UncapturedIdleP50:  round4(itlP50 - decode.Median.BusyMS),
		Valid:              pt.Valid,
		Contended:          rec.Contended,
		PrefixCache:        pc,
	}, nil
}

func parseArmSpec(spec string, idx int) (name string, paths []string) {
	if k, v, ok := strings.Cut(spec, "="); ok && k != "" && !strings.ContainsAny(k, "/\\") {
		name = strings.TrimSpace(k)
		spec = v
	}
	for _, p := range strings.Split(spec, ",") {
		p = strings.TrimSpace(p)
		if p != "" {
			paths = append(paths, p)
		}
	}
	if name == "" && len(paths) > 0 {
		name = inferCaptureTag(paths[0])
	}
	if name == "" {
		name = fmt.Sprintf("arm%d", idx)
	}
	return name, paths
}

func executeDelta(opts deltaOptions, armSpecs []string) (*DeltaReport, error) {
	rules, err := loadDeltaOpRules(opts.opsPath)
	if err != nil {
		return nil, err
	}
	globalMarker, markerMap := parseMarkerOverrides(opts.markers)
	digests, err := parseArmValues("-digest", opts.digests)
	if err != nil {
		return nil, err
	}
	positionStarts, err := parsePositionStarts(opts.positionStarts)
	if err != nil {
		return nil, err
	}

	report := &DeltaReport{
		Trusted: true,
	}
	var allValCaptures []DeltaCaptureValidity
	var allValFailures []string
	hasRepeats := false

	// Check which arms have a unique inferred engine among armSpecs.
	engineCounts := make(map[string]int)
	for armIdx, spec := range armSpecs {
		oName, oPaths := parseArmSpec(spec, armIdx)
		if len(oPaths) > 0 {
			engineCounts[inferEngineName(oName, oPaths[0], nil)]++
		}
	}

	usedNames := make(map[string]int)
	for armIdx, spec := range armSpecs {
		armName, paths := parseArmSpec(spec, armIdx)
		if len(paths) == 0 {
			return nil, fmt.Errorf("empty capture path in %q", spec)
		}
		if len(paths) > 1 {
			hasRepeats = true
		}
		engGuess := inferEngineName(armName, paths[0], nil)
		uniqueEngine := engineCounts[engGuess] == 1

		var runs []*DeltaCaptureRun
		for _, p := range paths {
			run, err := analyzeDeltaCaptureIndexed(armName, p, rules, opts, globalMarker, markerMap, armIdx, len(armSpecs), uniqueEngine)
			if err != nil {
				return nil, err
			}
			runs = append(runs, run)
			allValCaptures = append(allValCaptures, run.Validity)
			if !run.Validity.Valid {
				report.Trusted = false
				for _, f := range run.Validity.Failures {
					allValFailures = append(allValFailures, fmt.Sprintf("%s: %s", run.Tag, f))
				}
			}
		}

		// Disambiguate arm name if needed.
		primary := runs[0]
		if armName == primary.Tag && len(armSpecs) <= 3 {
			// If each arm is a distinct engine (ours, vllm, sglang), use the short engine name if unique.
			eng := primary.Engine
			uniqueEngActual := true
			for otherIdx, otherSpec := range armSpecs {
				if otherIdx == armIdx {
					continue
				}
				oName, oPaths := parseArmSpec(otherSpec, otherIdx)
				if len(oPaths) > 0 && inferEngineName(oName, oPaths[0], nil) == eng {
					uniqueEngActual = false
					break
				}
			}
			if uniqueEngActual && !strings.Contains(spec, "=") {
				armName = eng
			}
		}
		if usedNames[armName] > 0 {
			usedNames[armName]++
			armName = fmt.Sprintf("%s#%d", armName, usedNames[armName])
		} else {
			usedNames[armName] = 1
		}
		for _, r := range runs {
			r.ArmName = armName
		}

		idleAdj := primary.DecodeStep.IdleMS
		if primary.apiOverheadPerLaunchUS > 0 && primary.DecodeStep.IdleMS > 0.1 {
			overheadMS := primary.DecodeStep.Kernels * primary.apiOverheadPerLaunchUS / 1e3
			idleAdj = round4(max(0, primary.DecodeStep.IdleMS-overheadMS))
		}

		arm := &DeltaArm{
			Name:                     armName,
			Engine:                   primary.Engine,
			Marker:                   primary.Marker,
			TokenKernel:              primary.TokenKernel,
			Captures:                 paths,
			PID:                      primary.PID,
			KernelsByPID:             primary.KernelsByPID,
			StepCounts:               primary.StepCounts,
			Window:                   primary.Window,
			WarmupRule:               primary.WarmupRule,
			DecodeStep:               primary.DecodeStep,
			Uncaptured:               primary.DecodeStep.Uncaptured,
			Prefill:                  primary.Prefill,
			TopKernels:               primary.TopKernels,
			UnmatchedPctOfKernelTime: primary.Validity.UnmatchedPctOfKernelTime,
			GraphReplay:              primary.graphReplay,
			APIOverheadPerLaunchUS:   primary.apiOverheadPerLaunchUS,
			IdleAdjustedMS:           idleAdj,
			OpKernelDetails:          primary.opKernelDetails,
			PrefillOpKernelDetails:   primary.prefillOpKernelDetails,
			RepeatRuns:               runs,
		}
		digest, err := armDigest(arm, digests)
		if err != nil {
			report.Trusted = false
			allValFailures = append(allValFailures, err.Error())
		}
		arm.OutputDigest = digest
		report.Arms = append(report.Arms, arm)
	}

	// Every run is compared under one window rule.
	var allRuns []*DeltaCaptureRun
	for _, arm := range report.Arms {
		allRuns = append(allRuns, arm.RepeatRuns...)
	}
	report.WindowComparable, report.WindowNote = alignDeltaRuns(allRuns, opts.prefillIndex)
	for _, arm := range report.Arms {
		arm.Prefill = arm.RepeatRuns[0].Prefill
		arm.PrefillOpKernelDetails = arm.RepeatRuns[0].prefillOpKernelDetails
	}

	// Summarize validity.
	passedCount := 0
	for _, vc := range allValCaptures {
		if vc.Valid {
			passedCount++
		}
	}
	statusWord := "TRUSTED"
	if !report.Trusted {
		statusWord = "UNTRUSTED"
	}
	report.Validity = DeltaValidity{
		Trusted:  report.Trusted,
		Summary:  fmt.Sprintf("%s (%d/%d captures passed all validity checks)", statusWord, passedCount, len(allValCaptures)),
		Captures: allValCaptures,
		Failures: allValFailures,
	}

	report.Computation = buildComputation(report.Arms)
	if opts.census {
		report.Census = buildCensus(report.Arms)
	}
	if len(positionStarts) > 0 {
		report.Positions = buildPositions(report.Arms, positionStarts)
	}

	// Compute repeats & A/A spread if any arm has multiple captures.
	if hasRepeats {
		report.Repeats = buildRepeatsSummary(report.Arms)
	}

	// Check window, prefill, and prefix-cache stratification comparability across arms.
	report.PrefixCacheComparable, report.PrefixCacheNote = checkPrefixCacheStratification(report.Arms)
	prefillComparable, prefillNote := checkPrefillComparable(report.Arms)
	if prefillComparable && !report.WindowComparable {
		prefillComparable, prefillNote = false, report.WindowNote
	}
	report.PrefillComparable = prefillComparable
	report.PrefillNote = prefillNote
	for _, arm := range report.Arms {
		if arm.Prefill != nil {
			arm.Prefill.Comparable = prefillComparable
		}
	}

	// Build decode & prefill waterfall tables.
	report.DecodeWaterfall = buildDecodeWaterfall(report.Arms, report.Repeats)
	report.PrefillWaterfall = buildPrefillWaterfall(report.Arms)

	// Check profiler-asymmetry warning when |idle_delta| > 0.05 ms/step.
	if len(report.Arms) >= 2 {
		a0, a1 := report.Arms[0], report.Arms[1]
		idleDelta := round4(a0.DecodeStep.IdleMS - a1.DecodeStep.IdleMS)
		if math.Abs(idleDelta) > 0.05 {
			apiUS := max(a0.APIOverheadPerLaunchUS, a1.APIOverheadPerLaunchUS)
			estOverhead := round4(a0.DecodeStep.Kernels * apiUS / 1e3)
			adjDelta := round4(a0.IdleAdjustedMS - a1.IdleAdjustedMS)
			report.ProfilerAsymmetry = &DeltaAsymmetryWarning{
				IdleDeltaMS:             idleDelta,
				TargetArm:               a0.Name,
				BaselineArm:             a1.Name,
				TargetLaunchesPerStep:   a0.DecodeStep.Kernels,
				BaselineLaunchesPerStep: a1.DecodeStep.Kernels,
				APIOverheadPerLaunchUS:  apiUS,
				EstimatedOverheadMS:     estOverhead,
				TargetIdleAdjustedMS:    a0.IdleAdjustedMS,
				BaselineIdleAdjustedMS:  a1.IdleAdjustedMS,
				AdjustedIdleDeltaMS:     adjDelta,
				Message: fmt.Sprintf("idle delta is %+.4f ms/step (%s %.4f vs %s %.4f ms/step); profiler capture-mode asymmetry (whole-process vs cudaProfilerApi range, ~%.1f us/launch over %.0f launches/step = %.4f ms/step) and host step turnaround (DtoH->HtoD->%s sync) account for this gap (idle_adj: %s %.4f vs %s %.4f ms/step, delta %+.4f ms/step)",
					idleDelta, a0.Name, a0.DecodeStep.IdleMS, a1.Name, a1.DecodeStep.IdleMS,
					apiUS, a0.DecodeStep.Kernels, estOverhead, strings.Trim(a0.Marker, "^$"),
					a0.Name, a0.IdleAdjustedMS, a1.Name, a1.IdleAdjustedMS, adjDelta),
			}
		}
	}

	// Optional -kernels drill-down (kdur.py parity).
	if opts.kernelsRegex != "" {
		krx, err := regexp.Compile(opts.kernelsRegex)
		if err != nil {
			return nil, fmt.Errorf("invalid -kernels regex %q: %w", opts.kernelsRegex, err)
		}
		report.KernelDurations = make(map[string]*DeltaKDurArm)
		for _, arm := range report.Arms {
			if len(arm.RepeatRuns) > 0 {
				report.KernelDurations[arm.Name] = computeKDur(arm.RepeatRuns[0], krx)
			}
		}
	}

	// Optional -gaps drill-down (gapwhere.py parity).
	if opts.gaps {
		report.IntraStepGaps = make(map[string]*DeltaGapsArm)
		for _, arm := range report.Arms {
			if len(arm.RepeatRuns) > 0 {
				report.IntraStepGaps[arm.Name] = computeGapWhere(arm.RepeatRuns[0])
			}
		}
	}

	// Optional -ncu join (counters.py parity).
	if opts.ncuDir != "" {
		report.NCUJoined = make(map[string][]*DeltaNCURow)
		for _, arm := range report.Arms {
			if len(arm.RepeatRuns) > 0 {
				rows, err := joinNCUDir(opts.ncuDir, arm.RepeatRuns[0])
				if err != nil {
					return nil, fmt.Errorf("ncu join for %s: %w", arm.Name, err)
				}
				if len(rows) > 0 {
					report.NCUJoined[arm.Name] = rows
				}
			}
		}
	}

	// Optional -otlp / -otlp-file export (spans.py parity).
	if opts.otlpEndpoint != "" || opts.otlpFile != "" {
		nSpans, outPath, err := emitDeltaOTLP(report, opts)
		if err != nil {
			return nil, fmt.Errorf("otlp: %w", err)
		}
		report.OTLPSpans = nSpans
		report.OTLPFile = outPath
	}

	// Optional -gate ABBA regression & spill gate.
	if opts.gate {
		report.Gate = evaluateDeltaGate(report)
	}

	return report, nil
}

// alignDeltaRuns puts runs under one window rule. It selects every run's
// prefill step by the one index pairPrefillIndex chooses, and reports, as
// checkWindowComparable does, whether the runs treated warm-up alike.
func alignDeltaRuns(runs []*DeltaCaptureRun, prefillIndex int) (bool, string) {
	pidx := pairPrefillIndex(runs, prefillIndex)
	for _, r := range runs {
		summarizePrefill(r, pidx)
	}
	return checkWindowComparable(runs)
}

// checkWindowComparable reports whether runs treated server warm-up alike:
// all excluded it from the measured window, or none did. A window that kept
// warm-up steps is not compared with one that dropped them.
func checkWindowComparable(runs []*DeltaCaptureRun) (bool, string) {
	kept, dropped := false, false
	var parts []string
	for _, r := range runs {
		if r.WarmupRule == warmupTooFewPrefills {
			kept = true
		} else {
			dropped = true
		}
		parts = append(parts, fmt.Sprintf("%s=%s", r.Tag, r.WarmupRule))
	}
	if kept && dropped {
		return false, fmt.Sprintf("not comparable: warm-up rules differ (%s)", strings.Join(parts, ", "))
	}
	return true, ""
}

// checkPrefixCacheStratification checks whether compared arms have matching
// prefix-cache hit rates within advise.DefaultPrefixCacheMismatchPP (10 pp).
// Arms with mismatched prefix-hit rates (e.g., cached_tokens / total_seq_tokens
// differing by >10 percentage points) are flagged as incomparable and must be
// stratified by prefix-hit bucket before comparing latency.
func checkPrefixCacheStratification(arms []*DeltaArm) (bool, string) {
	type armRate struct {
		name   string
		rate   float64
		bucket string
	}
	var measured []armRate
	for _, arm := range arms {
		if arm == nil {
			continue
		}
		var rates []float64
		for _, run := range arm.RepeatRuns {
			if pc := run.Validity.PrefixCache; pc != nil && pc.Available {
				rates = append(rates, effectivePrefixHitRate(pc))
			}
		}
		if len(rates) == 0 && arm.DecodeStep.Servebench != nil && arm.DecodeStep.Servebench.PrefixCache != nil && arm.DecodeStep.Servebench.PrefixCache.Available {
			rates = append(rates, effectivePrefixHitRate(arm.DecodeStep.Servebench.PrefixCache))
		}
		if len(rates) == 0 && arm.DecodeStep.Uncaptured != nil && arm.DecodeStep.Uncaptured.PrefixCache != nil && arm.DecodeStep.Uncaptured.PrefixCache.Available {
			rates = append(rates, effectivePrefixHitRate(arm.DecodeStep.Uncaptured.PrefixCache))
		}
		if len(rates) == 0 {
			continue
		}
		sort.Float64s(rates)
		med := rates[len(rates)/2]
		if len(rates)%2 == 0 {
			med = (rates[len(rates)/2-1] + rates[len(rates)/2]) / 2.0
		}
		measured = append(measured, armRate{
			name:   arm.Name,
			rate:   med,
			bucket: advise.PrefixCacheBucket(med),
		})
	}
	if len(measured) < 2 {
		return true, ""
	}
	minR, maxR := measured[0].rate, measured[0].rate
	parts := make([]string, 0, len(measured))
	for _, m := range measured {
		if m.rate < minR {
			minR = m.rate
		}
		if m.rate > maxR {
			maxR = m.rate
		}
		parts = append(parts, fmt.Sprintf("%s=%.1f%% [%s]", m.name, m.rate*100.0, m.bucket))
	}
	diffPP := (maxR - minR) * 100.0
	if diffPP > advise.DefaultPrefixCacheMismatchPP {
		return false, fmt.Sprintf("not comparable: prefix-cache hit rate differs by %.1f pp (> %.0f pp tolerance): %s; stratify by prefix-hit bucket",
			diffPP, advise.DefaultPrefixCacheMismatchPP, strings.Join(parts, ", "))
	}
	return true, ""
}

func effectivePrefixHitRate(pc *DeltaPrefixCache) float64 {
	if pc == nil {
		return 0
	}
	if pc.HitRate > 0 {
		return pc.HitRate
	}
	if pc.TotalSeqTokens > 0 && pc.CachedTokens > 0 {
		return pc.CachedTokens / pc.TotalSeqTokens
	}
	if pc.Queries > 0 && pc.Hits > 0 {
		return pc.Hits / pc.Queries
	}
	return 0
}

func checkPrefillComparable(arms []*DeltaArm) (bool, string) {
	if len(arms) == 0 {
		return false, ""
	}
	firstGrid := -1
	firstSelection := ""
	same, sameSelection := true, true
	parts := make([]string, 0, len(arms))
	selections := make([]string, 0, len(arms))
	for _, a := range arms {
		if a.Prefill == nil {
			return false, ""
		}
		parts = append(parts, fmt.Sprintf("%s=%d", a.Name, a.Prefill.TokenGrid))
		selections = append(selections, fmt.Sprintf("%s=%s", a.Name, a.Prefill.Selection))
		if firstGrid < 0 {
			firstGrid, firstSelection = a.Prefill.TokenGrid, a.Prefill.Selection
		} else {
			same = same && a.Prefill.TokenGrid == firstGrid
			sameSelection = sameSelection && a.Prefill.Selection == firstSelection
		}
	}
	if !sameSelection {
		return false, fmt.Sprintf("not comparable: prefill selections differ (%s)", strings.Join(selections, ", "))
	}
	if !same {
		return false, fmt.Sprintf("not comparable: token grids differ (%s)", strings.Join(parts, ", "))
	}
	return true, ""
}

const gemmAllFiveMetric = "gemm (all five)"

func buildRepeatsSummary(arms []*DeltaArm) *DeltaRepeatsSummary {
	rep := &DeltaRepeatsSummary{
		ArmSpreads: make(map[string]map[string][2]float64),
		AASpread:   make(map[string]float64),
		DeltaBands: make(map[string][2]float64),
		SameSign:   make(map[string]bool),
	}
	allMetrics := make(map[string]bool)
	for _, arm := range arms {
		allMetrics["wall"] = true
		allMetrics["busy"] = true
		allMetrics["idle"] = true
		allMetrics[gemmAllFiveMetric] = true
		for op := range arm.DecodeStep.Ops {
			allMetrics[op] = true
		}
	}
	metricVal := func(r *DeltaCaptureRun, m string) float64 {
		switch m {
		case "wall":
			return r.DecodeStep.WallMS
		case "busy":
			return r.DecodeStep.BusyMS
		case "idle":
			return r.DecodeStep.IdleMS
		case gemmAllFiveMetric:
			return r.DecodeStep.GemmAllFiveMS
		default:
			return r.DecodeStep.Ops[m]
		}
	}

	for _, arm := range arms {
		rep.ArmSpreads[arm.Name] = make(map[string][2]float64)
		for m := range allMetrics {
			lo, hi := math.Inf(1), math.Inf(-1)
			for _, r := range arm.RepeatRuns {
				v := metricVal(r, m)
				if v < lo {
					lo = v
				}
				if v > hi {
					hi = v
				}
			}
			if lo <= hi {
				rep.ArmSpreads[arm.Name][m] = [2]float64{round4(lo), round4(hi)}
				sp := round4(hi - lo)
				if sp > rep.AASpread[m] {
					rep.AASpread[m] = sp
				}
			}
		}
	}

	if len(arms) >= 2 {
		a0 := arms[0]
		for _, ab := range arms[1:] {
			for m := range allMetrics {
				key := fmt.Sprintf("%s %s-%s", m, a0.Name, ab.Name)
				nPairs := min(len(a0.RepeatRuns), len(ab.RepeatRuns))
				if nPairs == 0 {
					continue
				}
				var deltas []float64
				if len(a0.RepeatRuns) == len(ab.RepeatRuns) {
					for i := 0; i < nPairs; i++ {
						deltas = append(deltas, round4(metricVal(a0.RepeatRuns[i], m)-metricVal(ab.RepeatRuns[i], m)))
					}
				} else {
					for _, r0 := range a0.RepeatRuns {
						for _, rb := range ab.RepeatRuns {
							deltas = append(deltas, round4(metricVal(r0, m)-metricVal(rb, m)))
						}
					}
				}
				// The sign holds unless some pair moved each way; a pair
				// that did not move breaks nothing.
				lo, hi := slices.Min(deltas), slices.Max(deltas)
				rep.DeltaBands[key] = [2]float64{lo, hi}
				rep.SameSign[key] = lo >= 0 || hi <= 0
			}
		}
	}
	return rep
}

func buildDecodeWaterfall(arms []*DeltaArm, repeats *DeltaRepeatsSummary) []DeltaWaterfallRow {
	if len(arms) == 0 {
		return nil
	}
	a0 := arms[0]
	headerMetrics := []struct {
		name string
		mean func(*DeltaArm) float64
		med  func(*DeltaArm) float64
	}{
		{"wall", func(a *DeltaArm) float64 { return a.DecodeStep.WallMS }, func(a *DeltaArm) float64 { return a.DecodeStep.Median.WallMS }},
		{"busy", func(a *DeltaArm) float64 { return a.DecodeStep.BusyMS }, func(a *DeltaArm) float64 { return a.DecodeStep.Median.BusyMS }},
		{"idle", func(a *DeltaArm) float64 { return a.DecodeStep.IdleMS }, func(a *DeltaArm) float64 { return a.DecodeStep.Median.IdleMS }},
		{"idle_adj", func(a *DeltaArm) float64 { return a.IdleAdjustedMS }, func(a *DeltaArm) float64 { return a.IdleAdjustedMS }},
		{"overlap", func(a *DeltaArm) float64 { return a.DecodeStep.OverlapMS }, func(a *DeltaArm) float64 { return a.DecodeStep.OverlapMS }},
		{gemmAllFiveMetric, func(a *DeltaArm) float64 { return a.DecodeStep.GemmAllFiveMS }, func(a *DeltaArm) float64 { return a.DecodeStep.Median.GemmAllFiveMS }},
	}

	var rows []DeltaWaterfallRow
	for _, hm := range headerMetrics {
		row := DeltaWaterfallRow{
			Metric:       hm.name,
			IsHeader:     true,
			MeanByArm:    make(map[string]float64, len(arms)),
			MedianByArm:  make(map[string]float64, len(arms)),
			DeltasVsArm0: make(map[string]float64, len(arms)-1),
		}
		v0 := hm.mean(a0)
		for _, a := range arms {
			row.MeanByArm[a.Name] = hm.mean(a)
			row.MedianByArm[a.Name] = hm.med(a)
		}
		for _, a := range arms[1:] {
			row.DeltasVsArm0[a.Name] = round4(v0 - hm.mean(a))
		}
		if hm.name == gemmAllFiveMetric && repeats != nil && len(arms) >= 2 {
			d1 := math.Abs(row.DeltasVsArm0[arms[1].Name])
			if sp, ok := repeats.AASpread[hm.name]; ok && sp > 0 && d1 <= sp {
				row.WithinAA = true
			}
			key := fmt.Sprintf("%s %s-%s", hm.name, a0.Name, arms[1].Name)
			if same, ok := repeats.SameSign[key]; ok && !same {
				row.SignFlips = true
			}
		}
		rows = append(rows, row)
	}

	opSet := make(map[string]bool)
	for _, a := range arms {
		for op := range a.DecodeStep.Ops {
			opSet[op] = true
		}
	}
	var opRows []DeltaWaterfallRow
	for op := range opSet {
		row := DeltaWaterfallRow{
			Metric:       op,
			MeanByArm:    make(map[string]float64, len(arms)),
			MedianByArm:  make(map[string]float64, len(arms)),
			DeltasVsArm0: make(map[string]float64, len(arms)-1),
		}
		v0 := a0.DecodeStep.Ops[op]
		for _, a := range arms {
			row.MeanByArm[a.Name] = a.DecodeStep.Ops[op]
			row.MedianByArm[a.Name] = a.DecodeStep.Median.Ops[op]
		}
		for _, a := range arms[1:] {
			d := round4(v0 - a.DecodeStep.Ops[op])
			row.DeltasVsArm0[a.Name] = d
		}
		if repeats != nil && len(arms) >= 2 {
			d1 := math.Abs(row.DeltasVsArm0[arms[1].Name])
			if sp, ok := repeats.AASpread[op]; ok && sp > 0 && d1 <= sp {
				row.WithinAA = true
			}
			key := fmt.Sprintf("%s %s-%s", op, a0.Name, arms[1].Name)
			if same, ok := repeats.SameSign[key]; ok && !same {
				row.SignFlips = true
			}
		}
		opRows = append(opRows, row)
	}
	sort.Slice(opRows, func(i, j int) bool {
		bName := arms[1].Name
		di := math.Abs(opRows[i].DeltasVsArm0[bName])
		dj := math.Abs(opRows[j].DeltasVsArm0[bName])
		if di != dj {
			return di > dj
		}
		return opRows[i].Metric < opRows[j].Metric
	})
	return append(rows, opRows...)
}

func usPerToken(ms float64, tokens int) float64 {
	if tokens <= 0 {
		return 0
	}
	return round2(ms * 1000.0 / float64(tokens))
}

func buildPrefillWaterfall(arms []*DeltaArm) []DeltaWaterfallRow {
	if len(arms) == 0 {
		return nil
	}
	for _, a := range arms {
		if a.Prefill == nil {
			return nil
		}
	}
	a0 := arms[0]
	var rows []DeltaWaterfallRow
	for _, hm := range []struct {
		name string
		val  func(*DeltaArm) float64
	}{
		{"wall", func(a *DeltaArm) float64 { return a.Prefill.MS }},
		{"busy", func(a *DeltaArm) float64 { return a.Prefill.BusyMS }},
		{"idle", func(a *DeltaArm) float64 { return a.Prefill.IdleMS }},
		{gemmAllFiveMetric, func(a *DeltaArm) float64 { return a.Prefill.GemmAllFiveMS }},
	} {
		row := DeltaWaterfallRow{
			Metric:              hm.name,
			IsHeader:            true,
			MeanByArm:           make(map[string]float64, len(arms)),
			DeltasVsArm0:        make(map[string]float64, len(arms)-1),
			USTokenByArm:        make(map[string]float64, len(arms)),
			DeltasUSTokenVsArm0: make(map[string]float64, len(arms)-1),
		}
		v0 := hm.val(a0)
		u0 := usPerToken(v0, a0.Prefill.TokenGrid)
		for _, a := range arms {
			va := hm.val(a)
			row.MeanByArm[a.Name] = va
			row.USTokenByArm[a.Name] = usPerToken(va, a.Prefill.TokenGrid)
		}
		for _, a := range arms[1:] {
			va := hm.val(a)
			ua := usPerToken(va, a.Prefill.TokenGrid)
			row.DeltasVsArm0[a.Name] = round4(v0 - va)
			row.DeltasUSTokenVsArm0[a.Name] = round2(u0 - ua)
		}
		rows = append(rows, row)
	}

	opSet := make(map[string]bool)
	for _, a := range arms {
		for op := range a.Prefill.Ops {
			opSet[op] = true
		}
	}
	var opRows []DeltaWaterfallRow
	for op := range opSet {
		row := DeltaWaterfallRow{
			Metric:              op,
			MeanByArm:           make(map[string]float64, len(arms)),
			DeltasVsArm0:        make(map[string]float64, len(arms)-1),
			USTokenByArm:        make(map[string]float64, len(arms)),
			DeltasUSTokenVsArm0: make(map[string]float64, len(arms)-1),
		}
		v0 := a0.Prefill.Ops[op]
		u0 := usPerToken(v0, a0.Prefill.TokenGrid)
		for _, a := range arms {
			va := a.Prefill.Ops[op]
			row.MeanByArm[a.Name] = va
			row.USTokenByArm[a.Name] = usPerToken(va, a.Prefill.TokenGrid)
		}
		for _, a := range arms[1:] {
			va := a.Prefill.Ops[op]
			ua := usPerToken(va, a.Prefill.TokenGrid)
			row.DeltasVsArm0[a.Name] = round4(v0 - va)
			row.DeltasUSTokenVsArm0[a.Name] = round2(u0 - ua)
		}
		opRows = append(opRows, row)
	}
	sort.Slice(opRows, func(i, j int) bool {
		bName := arms[1].Name
		di := math.Abs(opRows[i].DeltasVsArm0[bName])
		dj := math.Abs(opRows[j].DeltasVsArm0[bName])
		if di != dj {
			return di > dj
		}
		return opRows[i].Metric < opRows[j].Metric
	})
	return append(rows, opRows...)
}

// computeKDur implements why-slower's kdur.py: per-launch duration statistics
// in us for kernels matching rx inside steady_decode steps.
func computeKDur(run *DeltaCaptureRun, rx *regexp.Regexp) *DeltaKDurArm {
	out := &DeltaKDurArm{
		Steps:   len(run.steadyDecodeIndices),
		Kernels: make(map[string]DeltaKDurMetric),
	}
	if len(run.steadyDecodeIndices) == 0 {
		return out
	}
	dursByKern := make(map[string][]float64)
	for _, idx := range run.steadyDecodeIndices {
		s := run.steps[idx]
		for _, wr := range s.WinRecords {
			if wr.act.Subtype != "kernel" {
				continue
			}
			if rx.MatchString(wr.act.key) {
				durUS := float64(wr.act.End-wr.act.Start) / 1e3
				dursByKern[wr.act.key] = append(dursByKern[wr.act.key], durUS)
			}
		}
	}
	nSteps := float64(len(run.steadyDecodeIndices))
	for k, d := range dursByKern {
		slices.Sort(d)
		var sum float64
		for _, v := range d {
			sum += v
		}
		out.Kernels[k] = DeltaKDurMetric{
			Launches: len(d),
			PerStep:  round2(float64(len(d)) / nSteps),
			MeanUS:   round3(sum / float64(len(d))),
			MedianUS: round3(medianFloat64(d)),
			P10US:    round3(cudaprof.NearestRank(d, 10)),
			P90US:    round3(cudaprof.NearestRank(d, 90)),
		}
	}
	return out
}

// computeGapWhere implements why-slower's gapwhere.py: intra-step idle gaps by
// (prev_kernel -> next_kernel) across decode steps in the measured window.
func computeGapWhere(run *DeltaCaptureRun) *DeltaGapsArm {
	mode := run.Window.DecodeTokenGrid
	first := run.Window.FirstStep
	type pair struct{ p, q string }
	gapSum := make(map[pair]int64)
	nSteps := 0
	for k := first; k < len(run.steps); k++ {
		s := run.steps[k]
		if s.Tokens != mode {
			continue
		}
		nSteps++
		if len(s.WinRecords) == 0 {
			continue
		}
		end := s.WinRecords[0].act.End
		for i := 0; i < len(s.WinRecords); i++ {
			pRec := s.WinRecords[i].act
			var qRec deltaActivity
			if i+1 < len(s.WinRecords) {
				qRec = s.WinRecords[i+1].act
			} else if k+1 < len(run.steps) && len(run.steps[k+1].WinRecords) > 0 {
				qRec = run.steps[k+1].WinRecords[0].act
			} else {
				break
			}
			if qRec.Start > end {
				pName := pRec.key
				if pName == "" {
					pName = pRec.Subtype
				}
				if len(pName) > 40 {
					pName = pName[:40]
				}
				qName := qRec.key
				if qName == "" {
					qName = qRec.Subtype
				}
				if len(qName) > 40 {
					qName = qName[:40]
				}
				gapSum[pair{pName, qName}] += qRec.Start - end
			}
			if qRec.End > end {
				end = qRec.End
			}
		}
	}
	var totalGap int64
	for _, v := range gapSum {
		totalGap += v
	}
	res := &DeltaGapsArm{
		DecodeSteps: nSteps,
	}
	if nSteps > 0 {
		res.IdleUSStep = round2(float64(totalGap) / float64(nSteps) / 1e3)
	}
	type pv struct {
		p pair
		v int64
	}
	sortedPairs := make([]pv, 0, len(gapSum))
	for p, v := range gapSum {
		sortedPairs = append(sortedPairs, pv{p, v})
	}
	sort.Slice(sortedPairs, func(i, j int) bool {
		if sortedPairs[i].v != sortedPairs[j].v {
			return sortedPairs[i].v > sortedPairs[j].v
		}
		if sortedPairs[i].p.p != sortedPairs[j].p.p {
			return sortedPairs[i].p.p < sortedPairs[j].p.p
		}
		return sortedPairs[i].p.q < sortedPairs[j].p.q
	})
	for _, item := range sortedPairs[:min(6, len(sortedPairs))] {
		usStep := 0.0
		if nSteps > 0 {
			usStep = round2(float64(item.v) / float64(nSteps) / 1e3)
		}
		pct := 0.0
		if totalGap > 0 {
			pct = round2(100.0 * float64(item.v) / float64(totalGap))
		}
		res.Pairs = append(res.Pairs, DeltaGapPair{
			PrevKernel: item.p.p,
			NextKernel: item.p.q,
			USStep:     usStep,
			PctOfIdle:  pct,
		})
	}
	return res
}

var ncuStallMap = map[string]string{
	"barrier":          "barrier",
	"branch_resolving": "branch_resolving",
	"dispatch":         "dispatch_stall",
	"drain":            "drain",
	"imc":              "imc_miss",
	"lg":               "lg_throttle",
	"long_sb":          "long_scoreboard",
	"math":             "math_pipe_throttle",
	"membar":           "membar",
	"mio":              "mio_throttle",
	"misc":             "misc",
	"no_inst":          "no_instructions",
	"not_selected":     "not_selected",
	"selected":         "selected",
	"short_sb":         "short_scoreboard",
	"sleep":            "sleeping",
	"tex":              "tex_throttle",
	"wait":             "wait",
}

var ncuUnitScale = map[string]float64{
	"byte":        1,
	"Kbyte":       1e3,
	"Mbyte":       1e6,
	"Gbyte":       1e9,
	"ms":          1e-3,
	"us":          1e-6,
	"usecond":     1e-6,
	"msecond":     1e-3,
	"ns":          1e-9,
	"nsecond":     1e-9,
	"Kbyte/block": 1e3,
	"byte/block":  1,
}

var digitsRegex = regexp.MustCompile(`\d+`)

func ncuGrid3(s string) string {
	return strings.Join(digitsRegex.FindAllString(s, -1), ",")
}

func ncuNum(row, units map[string]string, col string, scale float64) *float64 {
	v := strings.ReplaceAll(strings.TrimSpace(row[col]), ",", "")
	if v == "" {
		return nil
	}
	x, err := strconv.ParseFloat(v, 64)
	if err != nil {
		return nil
	}
	if scale != 0 {
		u := 1.0
		if f, ok := ncuUnitScale[units[col]]; ok {
			u = f
		}
		x *= u / scale
	}
	return &x
}

func ncuInt(row, units map[string]string, col string, scale float64) *int64 {
	f := ncuNum(row, units, col, scale)
	if f == nil {
		return nil
	}
	v := int64(math.Round(*f))
	return &v
}

type ncuSourceBlock struct {
	name string
	rows []map[string]string
}

func readNCUSourceBlocks(path string) []ncuSourceBlock {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()
	var r io.Reader = f
	if strings.HasSuffix(path, ".gz") {
		gz, err := gzip.NewReader(f)
		if err != nil {
			return nil
		}
		defer gz.Close()
		r = gz
	}
	rd := csv.NewReader(r)
	rd.FieldsPerRecord = -1
	rd.LazyQuotes = true
	var blocks []ncuSourceBlock
	var curName string
	var hasName bool
	var header []string
	var rows []map[string]string
	flush := func() {
		if !hasName {
			return
		}
		b := ncuSourceBlock{name: curName, rows: rows}
		// Deduplicate adjacent identical blocks (cuBLAS kernels printed twice by ncu source page).
		if len(blocks) > 0 && ncuBlockFingerprint(blocks[len(blocks)-1]) == ncuBlockFingerprint(b) {
			return
		}
		blocks = append(blocks, b)
	}
	for {
		rec, err := rd.Read()
		if err != nil {
			break
		}
		if len(rec) >= 2 && rec[0] == "Kernel Name" {
			flush()
			curName = rec[1]
			hasName = true
			header = nil
			rows = nil
		} else if header == nil && len(rec) > 0 && rec[0] == "Address" {
			header = slices.Clone(rec)
		} else if header != nil && len(rec) > 0 {
			m := make(map[string]string, len(header))
			for i, h := range header {
				if i < len(rec) {
					m[h] = rec[i]
				}
			}
			rows = append(rows, m)
		}
	}
	flush()
	return blocks
}

func ncuBlockFingerprint(b ncuSourceBlock) string {
	addr := ""
	if len(b.rows) > 0 {
		addr = b.rows[0]["Address"]
	}
	var samples, insts float64
	for _, r := range b.rows {
		if v, err := strconv.ParseFloat(r["Warp Stall Sampling (All Samples)"], 64); err == nil {
			samples += v
		}
		if v, err := strconv.ParseFloat(r["Instructions Executed"], 64); err == nil {
			insts += v
		}
	}
	return fmt.Sprintf("%s|%d|%s|%.0f|%.0f", b.name, len(b.rows), addr, samples, insts)
}

// parseNCUAddress parses an address from an Nsight Compute source page,
// which prints them as hex with a 0x prefix.
func parseNCUAddress(s string) (int64, bool) {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(strings.TrimPrefix(s, "0x"), "0X")
	v, err := strconv.ParseInt(s, 16, 64)
	return v, err == nil
}

func joinNCUDir(dir string, run *DeltaCaptureRun) ([]*DeltaNCURow, error) {
	candidates := []string{
		filepath.Join(dir, run.Tag+"-counters.csv"),
		filepath.Join(dir, fmt.Sprintf("%s-c%d-counters.csv", run.Engine, max(1, run.Window.DecodeTokenGrid))),
	}
	if run.Engine == "sglang" && run.Window.DecodeTokenGrid >= 2 {
		candidates = append(candidates, filepath.Join(dir, fmt.Sprintf("sglang-c%d-counters.csv", run.Window.DecodeTokenGrid/2)))
	}
	var csvPath string
	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			csvPath = c
			break
		}
	}
	if csvPath == "" {
		return nil, nil
	}
	f, err := os.Open(csvPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	rd := csv.NewReader(f)
	rd.FieldsPerRecord = -1
	rd.LazyQuotes = true
	all, err := rd.ReadAll()
	if err != nil || len(all) < 2 {
		return nil, err
	}
	header := all[0]
	units := make(map[string]string, len(header))
	for i, h := range header {
		if i < len(all[1]) {
			units[h] = all[1][i]
		}
	}

	// Build timing lookup from steady_decode steps by (kernel_name, grid, block).
	type joinKey struct {
		name, grid, block string
	}
	type timingEntry struct {
		op   string
		durs []float64
	}
	timingMap := make(map[joinKey]*timingEntry)
	for _, idx := range run.steadyDecodeIndices {
		s := run.steps[idx]
		for _, wr := range s.WinRecords {
			if wr.act.Subtype != "kernel" {
				continue
			}
			role := wr.role
			if strings.HasPrefix(role, "attention_") {
				role = "attention_decode"
			}
			jk := joinKey{
				name:  wr.act.key,
				grid:  fmt.Sprintf("%d,%d,%d", wr.act.Grid[0], wr.act.Grid[1], wr.act.Grid[2]),
				block: fmt.Sprintf("%d,%d,%d", wr.act.Block[0], wr.act.Block[1], wr.act.Block[2]),
			}
			te := timingMap[jk]
			if te == nil {
				te = &timingEntry{op: role}
				timingMap[jk] = te
			}
			te.durs = append(te.durs, float64(wr.act.End-wr.act.Start)/1e3)
		}
	}

	srcPath := strings.TrimSuffix(csvPath, ".csv") + ".source.csv.gz"
	blocks := readNCUSourceBlocks(srcPath)
	if len(blocks) != len(all)-2 {
		blocks = nil
	}

	rules, _ := loadDeltaOpRules("")
	var out []*DeltaNCURow
	for i, raw := range all[2:] {
		row := make(map[string]string, len(header))
		for j, h := range header {
			if j < len(raw) {
				row[h] = raw[j]
			}
		}
		rawName := row["Kernel Name"]
		if blocks != nil {
			rawName = blocks[i].name
		}
		name := stepsKey(rawName)
		grid := ncuGrid3(row["Grid Size"])
		block := ncuGrid3(row["Block Size"])
		ncuID, _ := strconv.Atoi(row["ID"])
		durNs := ncuNum(row, units, "gpu__time_duration.sum", 1e-9)
		var durUS *float64
		if durNs != nil {
			v := round3(*durNs / 1e3)
			durUS = &v
		}
		op, _ := rules.kernelOp(name)
		if op == unmatchedOp {
			op = "other"
		}
		nr := &DeltaNCURow{
			KernelName:           name,
			Op:                   op,
			Grid:                 grid,
			Block:                block,
			NCUID:                ncuID,
			NCUDurationUS:        durUS,
			DRAMReadBytes:        ncuInt(row, units, "dram__bytes_read.sum", 1),
			DRAMWriteBytes:       ncuInt(row, units, "dram__bytes_write.sum", 1),
			L2HitRatePct:         ncuNum(row, units, "lts__t_sector_hit_rate.pct", 0),
			SMThroughputPct:      ncuNum(row, units, "sm__throughput.avg.pct_of_peak_sustained_elapsed", 0),
			DRAMThroughputPct:    ncuNum(row, units, "dram__throughput.avg.pct_of_peak_sustained_elapsed", 0),
			AchievedOccupancyPct: ncuNum(row, units, "sm__warps_active.avg.pct_of_peak_sustained_active", 0),
			WarpsActiveAvg:       ncuNum(row, units, "sm__warps_active.avg.per_cycle_active", 0),
			TensorPipePct:        ncuNum(row, units, "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active", 0),
			RegistersPerThread:   ncuInt(row, units, "launch__registers_per_thread", 0),
			StaticSharedBytes:    ncuInt(row, units, "launch__shared_mem_per_block_static", 1),
			DynamicSharedBytes:   ncuInt(row, units, "launch__shared_mem_per_block_dynamic", 1),
		}
		if te, ok := timingMap[joinKey{name, grid, block}]; ok && len(te.durs) > 0 {
			nr.TimingJoined = true
			nr.TimingLaunches = len(te.durs)
			nr.Op = te.op
			p50 := round3(medianFloat64(te.durs))
			nr.TimingDurationUSP50 = &p50
		}
		if blocks != nil && len(blocks[i].rows) > 0 {
			srcRows := blocks[i].rows
			stalls := make(map[string]float64)
			var totStall, totSamples float64
			for _, sr := range srcRows {
				for short, longName := range ncuStallMap {
					if v, err := strconv.ParseFloat(sr["stall_"+short], 64); err == nil {
						stalls[longName] += v
						totStall += v
					}
				}
				if v, err := strconv.ParseFloat(sr["# Samples"], 64); err == nil {
					totSamples += v
				}
			}
			nr.Samples = int(math.Round(totSamples))
			if totStall > 0 {
				nr.StallSharesPct = make(map[string]float64, len(stalls))
				for k, v := range stalls {
					nr.StallSharesPct[k] = round2(100.0 * v / totStall)
				}
			}
			// Shares are of the kernel's warp-stall samples, the column
			// each row's count comes from.
			var totWarpSamples float64
			for _, sr := range srcRows {
				if v, err := strconv.ParseFloat(sr["Warp Stall Sampling (All Samples)"], 64); err == nil && v > 0 {
					totWarpSamples += v
				}
			}
			baseAddr, baseOK := parseNCUAddress(srcRows[0]["Address"])
			stallNames := slices.Sorted(maps.Keys(ncuStallMap))
			sortedSrc := slices.Clone(srcRows)
			sort.SliceStable(sortedSrc, func(a, b int) bool {
				va, _ := strconv.ParseFloat(sortedSrc[a]["Warp Stall Sampling (All Samples)"], 64)
				vb, _ := strconv.ParseFloat(sortedSrc[b]["Warp Stall Sampling (All Samples)"], 64)
				return va > vb
			})
			for _, sr := range sortedSrc[:min(5, len(sortedSrc))] {
				nSamp, _ := strconv.ParseFloat(sr["Warp Stall Sampling (All Samples)"], 64)
				if nSamp <= 0 {
					break
				}
				// The reason with the most stall samples at this PC; none
				// if the row records no stall samples.
				bestReason := ""
				bestVal := 0.0
				for _, short := range stallNames {
					if v, err := strconv.ParseFloat(sr["stall_"+short], 64); err == nil && v > bestVal {
						bestVal = v
						bestReason = ncuStallMap[short]
					}
				}
				var pcOffset string
				if addr, ok := parseNCUAddress(sr["Address"]); ok && baseOK {
					pcOffset = fmt.Sprintf("0x%x", addr-baseAddr)
				}
				nr.SASSHot = append(nr.SASSHot, DeltaSASSHot{
					PCOffset:       pcOffset,
					SASS:           strings.TrimSpace(sr["Source"]),
					StallReason:    bestReason,
					Samples:        int(math.Round(nSamp)),
					SampleSharePct: round2(100.0 * nSamp / totWarpSamples),
				})
			}
		}
		populateNCURooflineMetrics(nr, run.Device)
		out = append(out, nr)
	}
	return out, nil
}

func deltaConcurrency(engine string, grid int) int {
	concurrency := max(1, grid)
	if engine == "sglang" && concurrency >= 2 {
		concurrency /= 2
	}
	return concurrency
}

func emitDeltaOTLP(report *DeltaReport, opts deltaOptions) (int, string, error) {
	if opts.otlpEndpoint == "" {
		return emitDeltaCaptureOTLP(report, opts)
	}
	path := opts.otlpEndpoint
	if strings.Contains(path, "://") {
		return 0, "", fmt.Errorf("otlp output must be a local file path")
	}
	comparison := cudaprof.DeltaComparison{Trusted: report.Trusted}
	for _, arm := range report.Arms {
		d := arm.DecodeStep
		a := cudaprof.DeltaArm{Name: arm.Name, Engine: arm.Engine, Concurrency: deltaConcurrency(arm.Engine, arm.Window.DecodeTokenGrid), SteadyDecodeSteps: arm.StepCounts.SteadyDecode, PrefillSteps: arm.StepCounts.Prefill, KernelsPerStep: d.Kernels, WallMS: d.WallMS, BusyMS: d.BusyMS, IdleMS: d.IdleMS, GemmMS: d.GemmAllFiveMS, Ops: map[string]float64{}, Valid: true}
		for _, capture := range report.Validity.Captures {
			if capture.Arm == arm.Name && !capture.Valid {
				a.Valid = false
			}
		}
		for op, ms := range d.Ops {
			category := "other"
			switch {
			case strings.HasPrefix(op, "gemm"), op == "lm_head", op == "matmul_q8", op == "matmul_f16", op == "mmq", op == "cublas", op == "moe":
				category = "gemm"
			case strings.HasPrefix(op, "attention"), op == "indexed_attention":
				category = "attention"
			case op == "rmsnorm":
				category = "rmsnorm"
			case op == "rope", op == "kv_write", op == "kv_cache":
				category = "rope_kv"
			case op == "swiglu_act":
				category = "swiglu"
			case op == "sampling":
				category = "logits"
			case op == "embedding":
				category = "embed"
			}
			a.Ops[category] += ms
		}
		if d.Servebench != nil {
			a.TPOTP50MS = d.Servebench.TPOTP50MS
		}
		if arm.Uncaptured != nil {
			a.UncapturedMS = arm.Uncaptured.CaptureCostWallMS
		}
		if arm.Prefill != nil {
			a.PrefillUSToken = arm.Prefill.USToken
		}
		comparison.Arms = append(comparison.Arms, a)
	}
	spans, err := cudaprof.DeltaSpans(comparison)
	if err != nil {
		return 0, path, err
	}
	f, err := os.Create(path)
	if err != nil {
		return 0, path, err
	}
	err = cudaprof.WriteSpansJSONL(f, spans)
	closeErr := f.Close()
	if err != nil {
		return 0, path, err
	}
	if closeErr != nil {
		return 0, path, closeErr
	}
	report.OTLPExports = append(report.OTLPExports, DeltaOTLPExport{Kind: "comparison", Path: path, Spans: len(spans)})
	if opts.otlpFile != "" {
		if _, _, err := emitDeltaCaptureOTLP(report, deltaOptions{otlpFile: opts.otlpFile}); err != nil {
			return 0, path, err
		}
	}
	return len(spans), path, nil
}

func otlpSpanID(n int, parts ...any) string {
	var s strings.Builder
	for i, p := range parts {
		if i > 0 {
			s.WriteByte('/')
		}
		fmt.Fprint(&s, p)
	}
	sum := sha256.Sum256([]byte(s.String()))
	return hex.EncodeToString(sum[:n])
}

type deltaOTLPSpan = cudaprof.Span

func emitDeltaCaptureOTLP(report *DeltaReport, opts deltaOptions) (int, string, error) {
	const (
		fullSteps = 50
		keepEvery = 10
	)
	var allSpans []cudaprof.Span
	for _, arm := range report.Arms {
		type ncuKey struct {
			name, grid, block string
		}
		ncuByExact := make(map[ncuKey]*DeltaNCURow)
		ncuByName := make(map[string]*DeltaNCURow)
		var dev captureDevice
		if len(arm.RepeatRuns) > 0 {
			dev = arm.RepeatRuns[0].Device
		}
		if report.NCUJoined != nil {
			for _, nr := range report.NCUJoined[arm.Name] {
				populateNCURooflineMetrics(nr, dev)
				ncuByExact[ncuKey{nr.KernelName, nr.Grid, nr.Block}] = nr
				if _, exists := ncuByName[nr.KernelName]; !exists || nr.TimingJoined {
					ncuByName[nr.KernelName] = nr
				}
			}
		}
		for _, run := range arm.RepeatRuns {
			capID := run.Tag + "-timing"
			traceID := otlpSpanID(16, capID)
			rootID := otlpSpanID(8, capID, "root")
			off := run.wallClockOffset
			concurrency := deltaConcurrency(run.Engine, run.Window.DecodeTokenGrid)
			var t0, t1 int64
			if len(run.activities) > 0 {
				t0 = run.activities[0].Start
				t1 = run.activities[0].End
				for _, a := range run.activities {
					if a.End > t1 {
						t1 = a.End
					}
				}
			}
			rootSpan := cudaprof.Span{
				TraceID:  traceID,
				SpanID:   rootID,
				ParentID: "",
				Name:     fmt.Sprintf("capture %s c%d timing", run.Engine, concurrency),
				Start:    uint64(max(0, t0+off)),
				End:      uint64(max(0, max(t1, t0)+off)),
				Attrs: map[string]any{
					"pass":              cudaprof.PassTiming,
					"span_kind":         cudaprof.SpanKindCapture,
					"engine":            run.Engine,
					"concurrency":       concurrency,
					"capture_id":        capID,
					"valid":             run.Validity.Valid,
					"steps_total":       run.StepCounts.Total,
					"decode_steps":      run.DecodeStep.Steps,
					"step_wall_ms_mean": run.DecodeStep.WallMS,
					"step_busy_ms_mean": run.DecodeStep.BusyMS,
					"step_idle_ms_mean": run.DecodeStep.IdleMS,
					"ops_sum_over_busy": run.DecodeStep.OpsSumOverBusy,
					"unmatched_pct":     run.Validity.UnmatchedPctOfKernelTime,
				},
				Events: []cudaprof.Event{},
			}
			allSpans = append(allSpans, rootSpan)

			for i, s := range run.steps {
				phase := "decode"
				spanKind := cudaprof.SpanKindStep
				spanName := "decode_step"
				if s.Tokens > run.Window.DecodeTokenGrid {
					phase = "prefill"
					spanKind = cudaprof.SpanKindPrefill
					spanName = "prefill"
				}
				keep := i < fullSteps || i%keepEvery == 0
				stepID := otlpSpanID(8, capID, "step", i)
				sAttrs := map[string]any{
					"pass":            cudaprof.PassTiming,
					"span_kind":       spanKind,
					"engine":          run.Engine,
					"concurrency":     concurrency,
					"capture_id":      capID,
					"step_index":      i,
					"phase":           phase,
					"in_window":       i >= run.Window.FirstStep,
					"wall_ms":         float64(s.Wall) / 1e6,
					"busy_ms":         float64(s.Busy) / 1e6,
					"idle_ms":         float64(s.Wall-s.Busy) / 1e6,
					"kernels":         s.Kernels,
					"tokens":          s.Tokens,
					"kernels_sampled": keep,
					"SampleRate":      1,
				}
				for k, v := range s.PhaseOps {
					sAttrs["op_"+k+"_ms"] = float64(v) / 1e6
				}
				allSpans = append(allSpans, cudaprof.Span{
					TraceID:  traceID,
					SpanID:   stepID,
					ParentID: rootID,
					Name:     spanName,
					Start:    uint64(max(0, s.Start+off)),
					End:      uint64(max(0, max(s.End, s.Start)+off)),
					Attrs:    sAttrs,
					Events:   []cudaprof.Event{},
				})
				if !keep {
					continue
				}
				sampleRate := 1
				if i >= fullSteps {
					sampleRate = keepEvery
				}
				for j, wr := range s.WinRecords {
					kID := otlpSpanID(8, capID, "k", i, j)
					role := wr.role
					if strings.HasPrefix(role, "attention_") {
						if phase == "prefill" {
							role = "attention_prefill"
						} else {
							role = "attention_decode"
						}
					}
					kName := wr.act.key
					if kName == "" {
						kName = wr.act.Subtype
					}
					kStart := uint64(max(0, wr.act.Start+off))
					kEnd := uint64(max(0, max(wr.act.End, wr.act.Start)+off))
					kAttrs := map[string]any{
						"pass":        cudaprof.PassTiming,
						"span_kind":   cudaprof.SpanKindKernel,
						"engine":      run.Engine,
						"concurrency": concurrency,
						"capture_id":  capID,
						"kernel_name": kName,
						"op":          role,
						"duration_us": float64(wr.act.End-wr.act.Start) / 1e3,
						"step_index":  i,
						"phase":       phase,
						"SampleRate":  sampleRate,
					}
					kEvents := []cudaprof.Event{}
					grid := fmt.Sprintf("%d,%d,%d", wr.act.Grid[0], wr.act.Grid[1], wr.act.Grid[2])
					block := fmt.Sprintf("%d,%d,%d", wr.act.Block[0], wr.act.Block[1], wr.act.Block[2])
					nr := ncuByExact[ncuKey{kName, grid, block}]
					if nr == nil {
						nr = ncuByName[kName]
					}
					if nr != nil {
						kAttrs["counters_joined"] = true
						if nr.AchievedGBps != nil {
							kAttrs["achieved_gbps"] = *nr.AchievedGBps
						}
						if nr.PctMemCeiling != nil {
							kAttrs["pct_mem_ceiling"] = *nr.PctMemCeiling
						}
						if nr.Bound != "" {
							kAttrs["bound"] = nr.Bound
						}
						if len(nr.SASSHot) > 0 {
							kAttrs["sass_hot"] = nr.SASSHot
							for hIdx, hs := range nr.SASSHot {
								kEvents = append(kEvents, cudaprof.Event{
									Time: kStart + uint64(hIdx),
									Name: "sass_hot",
									Attrs: map[string]any{
										"pass":             cudaprof.PassTiming,
										"engine":           run.Engine,
										"concurrency":      concurrency,
										"capture_id":       capID,
										"kernel_name":      kName,
										"op":               role,
										"pc_offset":        hs.PCOffset,
										"sass":             hs.SASS,
										"stall_reason":     hs.StallReason,
										"samples":          hs.Samples,
										"sample_share_pct": hs.SampleSharePct,
									},
								})
							}
						}
						if nr.DRAMThroughputPct != nil {
							kAttrs["dram_throughput_pct"] = *nr.DRAMThroughputPct
						}
						if nr.SMThroughputPct != nil {
							kAttrs["sm_throughput_pct"] = *nr.SMThroughputPct
						}
						if nr.L2HitRatePct != nil {
							kAttrs["l2_hit_rate_pct"] = *nr.L2HitRatePct
						}
						if nr.AchievedOccupancyPct != nil {
							kAttrs["achieved_occupancy_pct"] = *nr.AchievedOccupancyPct
						}
						if nr.RegistersPerThread != nil {
							kAttrs["registers_per_thread"] = *nr.RegistersPerThread
						}
						if len(nr.StallSharesPct) > 0 {
							kAttrs["stall_shares_pct"] = nr.StallSharesPct
						}
					}
					allSpans = append(allSpans, cudaprof.Span{
						TraceID:  traceID,
						SpanID:   kID,
						ParentID: stepID,
						Name:     kName,
						Start:    kStart,
						End:      kEnd,
						Attrs:    kAttrs,
						Events:   kEvents,
					})
				}
			}
		}
	}

	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	for _, sp := range allSpans {
		if err := enc.Encode(sp); err != nil {
			return 0, "", err
		}
	}

	outFile := opts.otlpFile
	if outFile != "" {
		if err := os.WriteFile(outFile, buf.Bytes(), 0644); err != nil {
			return 0, "", err
		}
	}
	report.OTLPExports = append(report.OTLPExports, DeltaOTLPExport{Kind: "capture", Path: outFile, Spans: len(allSpans)})
	return len(allSpans), outFile, nil
}

func writeDeltaText(w io.Writer, r *DeltaReport, opts deltaOptions) error {
	// 1. Step segmentation & classification summary.
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "arm\tengine\tsteps\twarmup\tsteady_decode\tprefill\tpre_prefill\ttoken_grid\tkernels/step")
	for _, a := range r.Arms {
		fmt.Fprintf(tw, "%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%.2f\n",
			a.Name, a.Engine, a.StepCounts.Total, a.StepCounts.Warmup,
			a.StepCounts.SteadyDecode, a.StepCounts.Prefill, a.StepCounts.PrePrefill,
			a.Window.DecodeTokenGrid, a.DecodeStep.Kernels)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	if !r.WindowComparable {
		fmt.Fprintf(w, "window: %s\n", r.WindowNote)
	}
	if !r.PrefixCacheComparable && r.PrefixCacheNote != "" {
		fmt.Fprintf(w, "prefix_cache: %s\n", r.PrefixCacheNote)
	}

	// 2. Built-in Validity Block.
	fmt.Fprintf(w, "\nvalidity: %s\n", r.Validity.Summary)
	for _, vc := range r.Validity.Captures {
		xc := vc.CrosscheckIterations
		sbNote := ""
		if vc.Servebench != nil {
			sbNote = fmt.Sprintf("  itl_p50=%.3fms(diff=%+.3fms)", vc.Servebench.ITLP50MS, vc.Servebench.WallMinusITLP50)
		}
		if vc.PrefixCache != nil {
			sbNote += fmt.Sprintf("  prefix_hit=%.2f%%", vc.PrefixCache.HitRate*100.0)
		}
		if vc.Contended {
			sbNote += "  contended=true"
		}
		status := "PASS"
		if !vc.Valid {
			status = "FAIL(" + strings.Join(vc.Failures, "; ") + ")"
		}
		fmt.Fprintf(w, "  %-8s %s  %s  dropped=%d  iter=%d/%d(diff=%dns)  ops/busy=%.4f  unmatched=%.3f%%%s\n",
			vc.Arm+":", status, vc.RunCompleteness, vc.DroppedRecords,
			xc.Matched, xc.Matched+xc.Unmatched, max(xc.MaxWallDiffNs, xc.MaxBusyDiffNs),
			vc.OpsSumOverBusy, vc.UnmatchedPctOfKernelTime, sbNote)
	}
	writeDeltaComputation(w, r)

	// 3. Steady Decode Waterfall & Delta Table.
	fmt.Fprintln(w)
	tw = tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprint(tw, "steady_decode (ms/step)\t")
	for _, a := range r.Arms {
		fmt.Fprintf(tw, "%s (mean/p50)\t", a.Name)
	}
	a0 := r.Arms[0]
	for _, a := range r.Arms[1:] {
		tag := ""
		if computationVerdict(r, a.Name) == computationDifferent {
			tag = " [different computation]"
		}
		fmt.Fprintf(tw, "Δ(%s-%s)%s\t", a0.Name, a.Name, tag)
	}
	fmt.Fprintln(tw)

	for _, row := range r.DecodeWaterfall {
		fmt.Fprintf(tw, "%s\t", row.Metric)
		for _, a := range r.Arms {
			mean := row.MeanByArm[a.Name]
			med := row.MedianByArm[a.Name]
			if row.Metric == "overlap" || row.Metric == "idle_adj" {
				fmt.Fprintf(tw, "%.4f\t", mean)
			} else {
				fmt.Fprintf(tw, "%.4f / %.4f\t", mean, med)
			}
		}
		for idx, a := range r.Arms[1:] {
			d := row.DeltasVsArm0[a.Name]
			tag := ""
			if idx == 0 {
				if row.SignFlips {
					tag = " [FLIPS]"
				} else if row.WithinAA {
					tag = " [within A/A]"
				}
			}
			if r.Repeats != nil {
				bKey := fmt.Sprintf("%s %s-%s", row.Metric, a0.Name, a.Name)
				if band, ok := r.Repeats.DeltaBands[bKey]; ok && band[0] != band[1] {
					fmt.Fprintf(tw, "%+.4f [%+.4f,%+.4f]%s\t", d, band[0], band[1], tag)
					continue
				}
			}
			fmt.Fprintf(tw, "%+.4f%s\t", d, tag)
		}
		fmt.Fprintln(tw)
	}
	if err := tw.Flush(); err != nil {
		return err
	}

	// 3b. Uncaptured Servebench vs Captured Cost Table (when -uncaptured is provided).
	hasUncaptured := false
	for _, a := range r.Arms {
		if a.Uncaptured != nil {
			hasUncaptured = true
			break
		}
	}
	if hasUncaptured {
		fmt.Fprintln(w, "\ncapture cost (captured vs uncaptured servebench, ms/step):")
		tw = tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
		fmt.Fprintln(tw, "arm\tstep_wall (mean/p50)\tcap_sb (tpot/itl p50)\tuncap_sb (tpot/itl p50)\tcapture_cost (wall/tpot/itl)\tuncap_idle\tidle_adj\t")
		for _, a := range r.Arms {
			capSB := "-"
			if a.DecodeStep.Servebench != nil {
				capSB = fmt.Sprintf("%.3f / %.3f", a.DecodeStep.Servebench.TPOTP50MS, a.DecodeStep.Servebench.ITLP50MS)
			}
			if a.Uncaptured == nil {
				fmt.Fprintf(tw, "%s\t%.4f / %.4f\t%s\t-\t-\t-\t%.4f\t\n",
					a.Name, a.DecodeStep.WallMS, a.DecodeStep.Median.WallMS, capSB, a.IdleAdjustedMS)
				continue
			}
			u := a.Uncaptured
			uncapSB := fmt.Sprintf("%.3f / %.3f", u.TPOTP50MS, u.ITLP50MS)
			costStr := fmt.Sprintf("%+.4f / %+.3f / %+.3f", u.CaptureCostWallMS, u.CaptureCostTPOTP50, u.CaptureCostITLP50)
			fmt.Fprintf(tw, "%s\t%.4f / %.4f\t%s\t%s\t%s\t%.4f\t%.4f\t\n",
				a.Name, a.DecodeStep.WallMS, a.DecodeStep.Median.WallMS, capSB, uncapSB, costStr, u.UncapturedIdleMS, a.IdleAdjustedMS)
		}
		if err := tw.Flush(); err != nil {
			return err
		}
	}

	// 4. Profiler-Asymmetry Warning.
	if r.ProfilerAsymmetry != nil {
		fmt.Fprintf(w, "\nwarning: profiler asymmetry: %s\n", r.ProfilerAsymmetry.Message)
	}

	// 5. Prefill Waterfall Summary (concise: header rows + top 6 ops by |delta|).
	if len(r.PrefillWaterfall) > 0 {
		fmt.Fprintln(w)
		tw = tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
		compBanner := ""
		if !r.PrefillComparable && r.PrefillNote != "" {
			compBanner = " [" + r.PrefillNote + "]"
		}
		fmt.Fprintf(tw, "prefill (ms/step [us/tok], idx=%d)%s\t", a0.Prefill.PrefillIndex, compBanner)
		for _, a := range r.Arms {
			fmt.Fprintf(tw, "%s (grid=%d)\t", a.Name, a.Prefill.TokenGrid)
		}
		for _, a := range r.Arms[1:] {
			fmt.Fprintf(tw, "Δ(%s-%s)\t", a0.Name, a.Name)
		}
		fmt.Fprintln(tw)

		opCount := 0
		for _, row := range r.PrefillWaterfall {
			if !row.IsHeader {
				opCount++
				if opCount > 6 {
					break
				}
			}
			fmt.Fprintf(tw, "%s\t", row.Metric)
			for _, a := range r.Arms {
				fmt.Fprintf(tw, "%.4f (%.2f us/tok)\t", row.MeanByArm[a.Name], row.USTokenByArm[a.Name])
			}
			for _, a := range r.Arms[1:] {
				fmt.Fprintf(tw, "%+.4f (%+.2f us/tok)\t", row.DeltasVsArm0[a.Name], row.DeltasUSTokenVsArm0[a.Name])
			}
			fmt.Fprintln(tw)
		}
		if err := tw.Flush(); err != nil {
			return err
		}
	}

	// 6. Optional sections (-kernels, -gaps, -ncu, -otlp).
	if len(r.KernelDurations) > 0 {
		fmt.Fprintf(w, "\nkernels matching %q (steady_decode, us/launch):\n", opts.kernelsRegex)
		tw = tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
		fmt.Fprintln(tw, "arm\tkernel\tlaunches\tper_step\tmean_us\tp50_us\tp10_us\tp90_us\t")
		for _, a := range r.Arms {
			kd := r.KernelDurations[a.Name]
			if kd == nil {
				continue
			}
			names := make([]string, 0, len(kd.Kernels))
			for k := range kd.Kernels {
				names = append(names, k)
			}
			sort.Strings(names)
			for _, k := range names {
				m := kd.Kernels[k]
				fmt.Fprintf(tw, "%s\t%s\t%d\t%.2f\t%.3f\t%.3f\t%.3f\t%.3f\t\n",
					a.Name, k, m.Launches, m.PerStep, m.MeanUS, m.MedianUS, m.P10US, m.P90US)
			}
		}
		if err := tw.Flush(); err != nil {
			return err
		}
	}

	if len(r.IntraStepGaps) > 0 {
		fmt.Fprintln(w, "\nintra-step idle gaps (steady_decode):")
		for _, a := range r.Arms {
			ga := r.IntraStepGaps[a.Name]
			if ga == nil {
				continue
			}
			fmt.Fprintf(w, "  %s: %d decode steps, idle %.1f us/step\n", a.Name, ga.DecodeSteps, ga.IdleUSStep)
			for _, p := range ga.Pairs {
				fmt.Fprintf(w, "    %7.1f us/step  %5.1f%%  %s -> %s\n", p.USStep, p.PctOfIdle, p.PrevKernel, p.NextKernel)
			}
		}
	}

	if len(r.NCUJoined) > 0 {
		fmt.Fprintln(w, "\nncu counters joined to steady_decode:")
		tw = tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
		fmt.Fprintln(tw, "arm\top\tkernel\tgrid\tp50_us\tsm_%\tdram_%\tl2_%\tocc_%\t")
		for _, a := range r.Arms {
			for _, row := range r.NCUJoined[a.Name] {
				if !row.TimingJoined {
					continue
				}
				valStr := func(p *float64) string {
					if p == nil {
						return "-"
					}
					return fmt.Sprintf("%.1f", *p)
				}
				fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t\n",
					a.Name, row.Op, row.KernelName, row.Grid,
					valStr(row.TimingDurationUSP50), valStr(row.SMThroughputPct),
					valStr(row.DRAMThroughputPct), valStr(row.L2HitRatePct),
					valStr(row.AchievedOccupancyPct))
			}
		}
		if err := tw.Flush(); err != nil {
			return err
		}
	}

	if err := writeDeltaCensus(w, r); err != nil {
		return err
	}
	if err := writeDeltaPositions(w, r); err != nil {
		return err
	}

	for _, export := range r.OTLPExports {
		fmt.Fprintf(w, "\notlp %s: exported %d spans to %s\n", export.Kind, export.Spans, export.Path)
	}

	if r.Gate != nil {
		fmt.Fprintf(w, "\ngate: %s\n", r.Gate.Summary)
		for _, reg := range r.Gate.Regressions {
			fmt.Fprintf(w, "  regression: %s %+.4f ms/step (target %.4f vs baseline %.4f ms/step, share %.1f%%, A/A floor %.4f ms, ABBA sign-test p=%.4f over %d pairs [%d+/%d-])\n",
				reg.Metric, reg.DeltaMS, reg.TargetMS, reg.BaselineMS, reg.StepSharePct, reg.AANoiseFloorMS, reg.ABBASignTestP, reg.Pairs, reg.PositiveDiffs, reg.NegativeDiffs)
		}
		for _, sp := range r.Gate.SpillViolations {
			fmt.Fprintf(w, "  spill: %s\n", sp)
		}
	}

	return nil
}

func isBaselineLabel(name string) bool {
	l := strings.ToLower(strings.TrimSpace(name))
	return l == "base" || l == "baseline" || strings.HasPrefix(l, "base-") || strings.HasPrefix(l, "baseline-") || strings.HasPrefix(l, "base_") || strings.HasPrefix(l, "baseline_")
}

func isTargetLabel(name string) bool {
	l := strings.ToLower(strings.TrimSpace(name))
	return l == "target" || l == "cand" || l == "candidate" || strings.HasPrefix(l, "target-") || strings.HasPrefix(l, "cand-") || strings.HasPrefix(l, "candidate-") || strings.HasPrefix(l, "target_") || strings.HasPrefix(l, "candidate_")
}

// gateRegressed reports whether a metric regressed: the target arm's step
// time exceeds the baseline's by more than the A/A floor, and so does the
// paired ABBA median, by [pairedtiming.Decide] at p < 0.05. All times are in
// milliseconds.
func gateRegressed(deltaMS, pairedMS, floorMS, p float64) bool {
	if deltaMS <= floorMS {
		return false
	}
	o, _ := timing.Decide(pairedMS, floorMS, p, 0.05)
	return o == timing.Slower
}

func evaluateDeltaGate(report *DeltaReport) *DeltaGateResult {
	if report == nil || len(report.Arms) < 2 {
		return &DeltaGateResult{
			Passed:  true,
			Summary: "PASS (fewer than 2 arms)",
		}
	}

	for _, computation := range report.Computation {
		if computation.Verdict == computationDifferent {
			return &DeltaGateResult{Passed: false, Summary: "HOLD (different computation)"}
		}
	}
	if !report.WindowComparable {
		return &DeltaGateResult{Passed: false, Summary: "HOLD (" + report.WindowNote + ")"}
	}
	if !report.PrefixCacheComparable && report.PrefixCacheNote != "" {
		return &DeltaGateResult{Passed: false, Summary: "HOLD (" + report.PrefixCacheNote + ")"}
	}
	a0, a1 := report.Arms[0], report.Arms[1]
	targetArm, baseArm := a0, a1
	if isBaselineLabel(a0.Name) && !isBaselineLabel(a1.Name) {
		baseArm, targetArm = a0, a1
	} else if isTargetLabel(a1.Name) && !isTargetLabel(a0.Name) {
		baseArm, targetArm = a0, a1
	} else if !isTargetLabel(a0.Name) && !isBaselineLabel(a1.Name) && a1.DecodeStep.WallMS > a0.DecodeStep.WallMS {
		// When neither arm is explicitly labeled base/target, treat the slower wall-time arm as candidate.
		baseArm, targetArm = a0, a1
	}

	res := &DeltaGateResult{
		Passed:      true,
		TargetArm:   targetArm.Name,
		BaselineArm: baseArm.Name,
	}

	// 1. Collect STL/LDL (RoleLocalMem) spill violations across targetArm (and any arm with spills).
	var spills []string
	collectArmSpills := func(arm *DeltaArm) {
		for _, run := range arm.RepeatRuns {
			for _, v := range run.spillViolations {
				spills = append(spills, fmt.Sprintf("%s/%s", arm.Name, v))
			}
			for _, list := range run.opKernelDetails {
				for _, kd := range list {
					if kd.LocalSpills > 0 {
						spills = append(spills, fmt.Sprintf("%s/%s: %d STL/LDL spills", arm.Name, kd.Name, kd.LocalSpills))
					}
					for _, hot := range kd.SASSHot {
						if sass.ClassifyRole(hot.SASS) == sass.RoleLocalMem {
							spills = append(spills, fmt.Sprintf("%s/%s@%s: %s (RoleLocalMem)", arm.Name, kd.Name, hot.PCOffset, hot.SASS))
						}
					}
				}
			}
		}
		if report.NCUJoined != nil {
			for _, nr := range report.NCUJoined[arm.Name] {
				for _, hot := range nr.SASSHot {
					if sass.ClassifyRole(hot.SASS) == sass.RoleLocalMem {
						spills = append(spills, fmt.Sprintf("%s/%s@%s: %s (RoleLocalMem)", arm.Name, nr.KernelName, hot.PCOffset, hot.SASS))
					}
				}
			}
		}
	}
	collectArmSpills(targetArm)
	if len(spills) == 0 {
		collectArmSpills(baseArm)
	}
	if len(spills) > 0 {
		slices.Sort(spills)
		res.SpillViolations = slices.Compact(spills)
	}

	// 2. Collect steady-decode step samples for baseArm and targetArm and run
	// cudagraph.CompareReplayJitterABBA.
	metricSet := map[string]bool{
		"wall":            true,
		"busy":            true,
		"idle":            true,
		gemmAllFiveMetric: true,
	}
	for op := range baseArm.DecodeStep.Ops {
		if op != "other" {
			metricSet[op] = true
		}
	}
	for op := range targetArm.DecodeStep.Ops {
		if op != "other" {
			metricSet[op] = true
		}
	}
	metrics := make([]string, 0, len(metricSet))
	for m := range metricSet {
		metrics = append(metrics, m)
	}
	sort.Strings(metrics)

	extractStepSamples := func(arm *DeltaArm) []map[string]uint64 {
		var samples []map[string]uint64
		for _, run := range arm.RepeatRuns {
			for _, sIdx := range run.steadyDecodeIndices {
				if sIdx < 0 || sIdx >= len(run.steps) {
					continue
				}
				s := run.steps[sIdx]
				samp := make(map[string]uint64, len(metrics))
				samp["wall"] = uint64(max(1, s.Wall))
				samp["busy"] = uint64(max(1, s.Busy))
				samp["idle"] = uint64(max(1, s.Wall-s.Busy))
				var gemmNs int64
				for _, role := range gemmAllFiveRoles {
					gemmNs += s.PhaseOps[role]
				}
				samp[gemmAllFiveMetric] = uint64(max(1, gemmNs))
				for _, m := range metrics {
					if _, fixed := samp[m]; fixed {
						continue
					}
					samp[m] = uint64(max(1, s.PhaseOps[m]))
				}
				samples = append(samples, samp)
			}
		}
		return samples
	}

	buildSampleTrace := func(samp map[string]uint64) *iket.Trace {
		ranges := make([]iket.Range, 0, len(metrics))
		var cursor uint64 = 1_000
		for idx, m := range metrics {
			dur := max(1, samp[m])
			ranges = append(ranges, iket.Range{
				RangeID:        idx,
				RangeNameIdx:   idx,
				RangeType:      iket.RangeStartEnd,
				StartTs:        cursor,
				EndTs:          cursor + dur,
				InternalEvents: []iket.InternalEvent{},
				WarpLocIdxs:    []int{0},
			})
			cursor += dur + 100
		}
		launch := iket.Launch{
			ContextID:     1,
			GridID:        1,
			KernelName:    "steady_decode",
			GridDimX:      1,
			GridDimY:      1,
			GridDimZ:      1,
			BlockDimX:     128,
			BlockDimY:     1,
			BlockDimZ:     1,
			Ranges:        ranges,
			Markers:       []iket.Marker{},
			WarpLifetimes: []iket.WarpLifetime{},
		}
		return &iket.Trace{
			StringTable:   metrics,
			LocationTable: []iket.Location{{CTAID: [3]int{0, 0, 0}, WarpID: 0}},
			Launches:      []iket.Launch{launch},
		}
	}

	baseSamples := extractStepSamples(baseArm)
	targetSamples := extractStepSamples(targetArm)
	nPairs := min(len(baseSamples), len(targetSamples))
	nQuartets := nPairs / 2
	if nQuartets >= 1 {
		abbaSteps := make([]iket.ABBAStep, 0, nQuartets*4)
		for q := 0; q < nQuartets; q++ {
			i0 := 2 * q
			i1 := 2*q + 1
			// Arm "A" is targetArm, Arm "B" is baseArm -> MedianDeltaNs = medA - medB = target - base.
			abbaSteps = append(abbaSteps,
				iket.ABBAStep{Trial: 4*q + 0, Arm: "A", Trace: buildSampleTrace(targetSamples[i0])},
				iket.ABBAStep{Trial: 4*q + 1, Arm: "B", Trace: buildSampleTrace(baseSamples[i0])},
				iket.ABBAStep{Trial: 4*q + 2, Arm: "B", Trace: buildSampleTrace(baseSamples[i1])},
				iket.ABBAStep{Trial: 4*q + 3, Arm: "A", Trace: buildSampleTrace(targetSamples[i1])},
			)
		}

		if abbaRep, err := iket.CompareReplayJitterABBA(abbaSteps); err == nil {
			armMetricMS := func(arm *DeltaArm, m string) float64 {
				switch m {
				case "wall":
					return arm.DecodeStep.WallMS
				case "busy":
					return arm.DecodeStep.BusyMS
				case "idle":
					return arm.DecodeStep.IdleMS
				case gemmAllFiveMetric:
					return arm.DecodeStep.GemmAllFiveMS
				default:
					return arm.DecodeStep.Ops[m]
				}
			}

			for _, reg := range abbaRep.Regions {
				m := reg.Region
				tMS := armMetricMS(targetArm, m)
				bMS := armMetricMS(baseArm, m)
				deltaMS := round4(tMS - bMS)
				if deltaMS <= 0 || reg.MedianDeltaNs <= 0 {
					continue
				}
				var tShare, bShare float64
				if targetArm.DecodeStep.WallMS > 0 {
					tShare = tMS / targetArm.DecodeStep.WallMS * 100.0
				}
				if baseArm.DecodeStep.WallMS > 0 {
					bShare = bMS / baseArm.DecodeStep.WallMS * 100.0
				}
				sharePct := round2(max(tShare, bShare))
				if sharePct < 5.0 {
					continue
				}

				aaFloorMS := max(reg.IQRANs, reg.IQRBNs) / 1e6
				if report.Repeats != nil {
					if sp, ok := report.Repeats.AASpread[m]; ok && sp > aaFloorMS {
						aaFloorMS = sp
					}
				}
				aaFloorMS = round4(aaFloorMS)
				if !gateRegressed(deltaMS, reg.MedianDeltaNs/1e6, aaFloorMS, reg.SignTestPValue) {
					continue
				}
				res.Regressions = append(res.Regressions, DeltaGateRegression{
					Metric:         m,
					TargetMS:       tMS,
					BaselineMS:     bMS,
					DeltaMS:        deltaMS,
					StepSharePct:   sharePct,
					AANoiseFloorMS: aaFloorMS,
					ABBASignTestP:  round4(reg.SignTestPValue),
					Pairs:          abbaRep.Pairs,
					PositiveDiffs:  reg.SignWinsB,
					NegativeDiffs:  reg.SignWinsA,
				})
			}
		}
	}

	sort.Slice(res.Regressions, func(i, j int) bool {
		if res.Regressions[i].DeltaMS != res.Regressions[j].DeltaMS {
			return res.Regressions[i].DeltaMS > res.Regressions[j].DeltaMS
		}
		return res.Regressions[i].Metric < res.Regressions[j].Metric
	})

	if len(res.Regressions) > 0 || len(res.SpillViolations) > 0 {
		res.Passed = false
		var reasons []string
		if len(res.Regressions) > 0 {
			top := res.Regressions[0]
			reasons = append(reasons, fmt.Sprintf("%d steady_decode regressions (top: %s %+.4f ms/step, %.1f%% share, A/A floor %.4f ms, ABBA p=%.4f)",
				len(res.Regressions), top.Metric, top.DeltaMS, top.StepSharePct, top.AANoiseFloorMS, top.ABBASignTestP))
		}
		if len(res.SpillViolations) > 0 {
			reasons = append(reasons, fmt.Sprintf("%d STL/LDL local-memory spill violations (%s)",
				len(res.SpillViolations), strings.Join(res.SpillViolations, "; ")))
		}
		res.Summary = "FAIL (" + strings.Join(reasons, "; ") + ")"
	} else {
		res.Summary = fmt.Sprintf("PASS (0 regressions with share >= 5%% and ABBA sign-test p < 0.05 beyond A/A noise floor; 0 STL/LDL spills across %s vs %s)",
			targetArm.Name, baseArm.Name)
	}
	return res
}

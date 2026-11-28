package servesettings

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"
)

type Scheduler struct {
	Version         string  `json:"version"`
	BatchWaitMS     float64 `json:"batch_wait_ms"`
	BurstCoalesceMS float64 `json:"burst_coalesce_ms"`
	StepBudgetMS    float64 `json:"step_budget_ms"`
	StepBudgetMult  float64 `json:"step_budget_mult"`
	DecodeBaseMS    float64 `json:"decode_base_ms"`
	DecodeRowMS     float64 `json:"decode_row_ms"`
	PromptRowMS     float64 `json:"prompt_row_ms"`
	AdmissionLog    bool    `json:"admission_log"`
	// GreenDecodeSMs splits the device's SMs between a decode and a
	// prefill green context; see ParseGreenSplit. Empty leaves the
	// device whole.
	GreenDecodeSMs string `json:"green_decode_sms"`
	// GreenIgnoreCoscheduling splits the SMs without regard to the
	// hardware hierarchy, so the partitions can cover more of the device.
	GreenIgnoreCoscheduling bool `json:"green_ignore_coscheduling"`
}

func finiteRange(key string, v, lo, hi float64) error {
	if math.IsNaN(v) || math.IsInf(v, 0) || v < lo || v > hi {
		return fmt.Errorf("%s outside finite range %g..%g", key, lo, hi)
	}
	return nil
}
func (s Scheduler) Validate() error {
	for _, v := range []struct {
		key        string
		value, max float64
	}{
		{"serve.batch_wait_ms", s.BatchWaitMS, 500}, {"serve.burst_coalesce_ms", s.BurstCoalesceMS, 500}, {"serve.step_budget_ms", s.StepBudgetMS, 500}, {"serve.step_budget_mult", s.StepBudgetMult, 10}, {"serve.cost_decode_base_ms", s.DecodeBaseMS, 500}, {"serve.cost_decode_row_ms", s.DecodeRowMS, 50}, {"serve.cost_prompt_row_ms", s.PromptRowMS, 50},
	} {
		if err := finiteRange(v.key, v.value, 0, v.max); err != nil {
			return err
		}
	}
	if s.StepBudgetMult > 0 && s.StepBudgetMult < 1.05 {
		return fmt.Errorf("serve.step_budget_mult must be zero or 1.05..10")
	}
	if (s.StepBudgetMS > 0 || s.StepBudgetMult > 0) && (s.DecodeBaseMS <= 0 || s.PromptRowMS <= 0) {
		return fmt.Errorf("serve.step_budget_ms requires positive serve.cost_decode_base_ms and serve.cost_prompt_row_ms")
	}
	split, err := ParseGreenSplit(s.GreenDecodeSMs)
	if err != nil {
		return err
	}
	if s.GreenIgnoreCoscheduling && split.Off() {
		return fmt.Errorf("serve.green_ignore_coscheduling requires serve.green_decode_sms")
	}
	return nil
}

// A GreenSplit is the decode share of a green-context SM split, as
// serve.green_decode_sms states it: SMs SMs, or Percent percent of the
// device's SMs. The zero GreenSplit is off.
type GreenSplit struct {
	SMs     int
	Percent float64
}

// Off reports whether s leaves the device whole.
func (s GreenSplit) Off() bool { return s.SMs == 0 && s.Percent == 0 }

// ParseGreenSplit parses a serve.green_decode_sms value: empty or "off" for
// no split, an SM count from 1 to 256 such as "8", or a percentage of the
// device's SMs above 0 and below 100 such as "25%".
func ParseGreenSplit(v string) (GreenSplit, error) {
	v = strings.TrimSpace(v)
	if v == "" || v == "off" {
		return GreenSplit{}, nil
	}
	if p, ok := strings.CutSuffix(v, "%"); ok {
		f, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
		if err != nil || math.IsNaN(f) || f <= 0 || f >= 100 {
			return GreenSplit{}, fmt.Errorf("serve.green_decode_sms %q: percentage outside (0, 100)", v)
		}
		return GreenSplit{Percent: f}, nil
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 1 || n > 256 {
		return GreenSplit{}, fmt.Errorf("serve.green_decode_sms %q: want off, 1..256 SMs, or a percentage", v)
	}
	return GreenSplit{SMs: n}, nil
}

type Prefill struct {
	Version   string `json:"version"`
	ChunkRows int    `json:"chunk_rows"`
	// PromptRowsPerStep caps prompt rows within the mixed step's row capacity.
	PromptRowsPerStep  int  `json:"prompt_rows_per_step"`
	PrefillChunk       int  `json:"prefill_chunk"`
	BurstPrefillTokens int  `json:"burst_prefill_tokens"`
	UntiledAttention   bool `json:"untiled_attention"`
	Eager              bool `json:"eager"`
	PreCaptureGraphs   bool `json:"pre_capture_graphs"`
	PrefixCache        bool `json:"prefix_cache"`
	PageableIO         bool `json:"pageable_io"`
	SyncDetokenize     bool `json:"sync_detokenize"`
}

func (p Prefill) Validate() error {
	if p.PromptRowsPerStep < 1 || p.PromptRowsPerStep > 512 {
		return fmt.Errorf("serve.prompt_rows_per_step outside 1..512")
	}
	if p.ChunkRows < 64 || p.ChunkRows > 4096 {
		return fmt.Errorf("serve.prefill_rows outside 64..4096")
	}
	if p.BurstPrefillTokens < 512 || p.BurstPrefillTokens > 4096 {
		return fmt.Errorf("serve.burst_prefill_tokens outside 512..4096")
	}
	return nil
}

type Admission struct {
	Version string `json:"version"`
	// MaxActive is a logical admission limit within the 64 preallocated slots.
	MaxActive        int `json:"max_active"`
	DefaultMaxTokens int `json:"default_max_tokens"`
}

func (a Admission) Validate() error {
	if a.MaxActive < 1 || a.MaxActive > 64 {
		return fmt.Errorf("serve.max_active outside 1..64")
	}
	if a.DefaultMaxTokens < 1 {
		return fmt.Errorf("serve.default_max_tokens must be positive")
	}
	return nil
}

type Tracing struct {
	Mode                      string  `json:"mode"`
	Sample                    string  `json:"sample"`
	Out                       string  `json:"out"`
	Telemetry                 bool    `json:"telemetry"`
	IKETAllWarps              bool    `json:"iket_all_warps"`
	IKETOptions               string  `json:"iket_options"`
	HostTiming                bool    `json:"host_timing"`
	StepLogPath               string  `json:"step_log_path"`
	Version                   string  `json:"version"`
	RequestsEnabled           bool    `json:"requests_enabled"`
	RequestsToken             string  `json:"requests_token"`
	RequestsDir               string  `json:"requests_dir"`
	RequestsMaxConcurrent     int     `json:"requests_max_concurrent"`
	RequestsMaxStepsPerSec    int     `json:"requests_max_steps_per_sec"`
	RequestPhasesOut          string  `json:"request_phases_out"`
	RequestPhasesQueue        int     `json:"request_phases_queue"`
	IKETEnabled               bool    `json:"iket_enabled"`
	IKETSubStages             bool    `json:"iket_substages"`
	IKETGEMMTimestamps        bool    `json:"iket_gemm_timestamps"`
	IKETOTLPOut               string  `json:"iket_otlp_out"`
	IKETPerfettoOut           string  `json:"iket_perfetto_out"`
	TailKeepOnError           bool    `json:"tail_keep_on_error"`
	TailTTFTThresholdMS       float64 `json:"tail_ttft_threshold_ms"`
	TailITLThresholdMS        float64 `json:"tail_itl_threshold_ms"`
	BaselineSampleOneInN      int     `json:"baseline_sample_one_in_n"`
	ContinuousEventsPerMinute int     `json:"continuous_events_per_minute"`
}

func (t Tracing) Validate() error {
	if _, err := t.Resolve(); err != nil {
		return err
	}
	for _, v := range []struct {
		key   string
		value float64
	}{{"trace.tail_ttft_threshold_ms", t.TailTTFTThresholdMS}, {"trace.tail_itl_threshold_ms", t.TailITLThresholdMS}} {
		if err := finiteRange(v.key, v.value, 0, 1e9); err != nil {
			return err
		}
	}
	for _, v := range []struct {
		key             string
		value, min, max int
	}{{"trace.requests_max_concurrent", t.RequestsMaxConcurrent, 1, 64}, {"trace.requests_max_steps_per_sec", t.RequestsMaxStepsPerSec, 1, 1000}, {"trace.baseline_sample_one_in_n", t.BaselineSampleOneInN, 1, 1e9}, {"trace.continuous_events_per_minute", t.ContinuousEventsPerMinute, 0, 1e9}, {"trace.request_phases_queue", t.RequestPhasesQueue, 1, 1 << 20}} {
		if v.value < v.min || v.value > v.max {
			return fmt.Errorf("%s outside %d..%d", v.key, v.min, v.max)
		}
	}
	return nil
}

type Sampling struct {
	Version            string  `json:"version"`
	DefaultTemperature float64 `json:"default_temperature"`
	DefaultTopK        int     `json:"default_top_k"`
	DefaultSeed        int64   `json:"default_seed"`
}

func (s Sampling) Validate() error {
	if err := finiteRange("sampling.default_temperature", s.DefaultTemperature, 0, 100); err != nil {
		return err
	}
	if s.DefaultTopK < 0 || s.DefaultTopK > 1e9 {
		return fmt.Errorf("sampling.default_top_k outside 0..1e9")
	}
	return nil
}

type Model struct {
	SpecNgram      int     `json:"spec_ngram"`
	SpecDraftPath  string  `json:"spec_draft_path"`
	SpecDraftK     int     `json:"spec_draft_k"`
	ServeSlots     int     `json:"serve_slots"`
	Version        string  `json:"version"`
	Preset         string  `json:"preset"`
	Path           string  `json:"path"`
	Precision      string  `json:"precision"`
	DType          string  `json:"dtype"`
	MaxSeqLen      int     `json:"max_seq_len"`
	MaxAllocRows   int     `json:"max_alloc_rows"`
	FP8KV          bool    `json:"fp8_kv"`
	FP8KVScale     float64 `json:"fp8_kv_scale"`
	NVFP4KV        bool    `json:"nvfp4_kv"`
	PagedKV        bool    `json:"paged_kv"`
	MemoryPlan     bool    `json:"memory_plan"`
	PagedMaxSeqs   int     `json:"paged_max_seqs"`
	PagedPrefix    bool    `json:"paged_prefix"`
	WeightDType    string  `json:"weight_dtype"`
	TensorParallel int     `json:"tensor_parallel"`
	PDRoles        string  `json:"pd_roles"`
	MXFP4          bool    `json:"mxfp4"`
	// MMapWeights reads checkpoint weights in place through a registered
	// read-only file mapping. It is off by default because it trades decode
	// speed for load time: on GB10 (sm_121a) the weight load took 205 ms
	// against 1.09 s uploaded, but decode steps ran 6.7% slower at 1 row and
	// 15% slower at 16 rows (20 of 20 ABBA pairs).
	MMapWeights bool `json:"mmap_weights"`
	// PrefixEviction is the serving prefix cache's eviction order: lru,
	// branch-lru or predicted-return. The branch-aware orders act only
	// on requests that carry a kv_session.
	PrefixEviction string `json:"prefix_eviction"`
}

func (m Model) Validate() error {
	if m.SpecNgram < 0 || m.SpecNgram > 3 {
		return fmt.Errorf("serve.spec_ngram outside 0..3")
	}
	if m.TensorParallel != 0 && m.TensorParallel != 1 && m.TensorParallel != 2 {
		return fmt.Errorf("serve.tensor_parallel must be 1 or 2")
	}
	if m.MMapWeights && m.TensorParallel == 2 {
		return fmt.Errorf("model.mmap_weights requires serve.tensor_parallel 1: tensor parallelism shards weights into device memory")
	}
	if m.ServeSlots < 0 || m.ServeSlots > 64 {
		return fmt.Errorf("serve.slots outside 0..64")
	}
	if m.MaxSeqLen < 32 || m.MaxSeqLen > 131072 {
		return fmt.Errorf("model.max_seq_len outside 32..131072")
	}
	if m.MaxAllocRows < 512 || m.MaxAllocRows > 4096 || m.MaxAllocRows%32 != 0 {
		return fmt.Errorf("serve.max_alloc_rows must be a multiple of 32 in 512..4096")
	}
	if math.IsNaN(m.FP8KVScale) || math.IsInf(m.FP8KVScale, 0) || m.FP8KVScale <= 0 {
		return fmt.Errorf("kv.fp8_scale must be finite and positive")
	}
	if m.PagedMaxSeqs < 1 || m.PagedMaxSeqs > 256 {
		return fmt.Errorf("kv.paged_max_seqs outside 1..256")
	}
	for _, v := range []struct{ key, value string }{{"model.precision", m.Precision}, {"model.dtype", m.DType}} {
		switch v.value {
		case "", "f32", "f16", "bf16", "fp8":
		default:
			return fmt.Errorf("%s invalid dtype", v.key)
		}
	}
	if m.WeightDType != "bf16" && m.WeightDType != "fp8" {
		return fmt.Errorf("serve.weight_dtype must be bf16 or fp8")
	}
	switch m.PrefixEviction {
	case "", "lru", "branch-lru", "predicted-return":
	default:
		return fmt.Errorf("kv.prefix_eviction must be lru, branch-lru or predicted-return")
	}
	switch m.PDRoles {
	case "", "off", "mixed2", "split", "dynamic":
	default:
		return fmt.Errorf("serve.pd_roles must be off, mixed2, split or dynamic")
	}
	return nil
}

type Server struct {
	Version        string `json:"version"`
	HTTPAddr       string `json:"http_addr"`
	AdminToken     string `json:"admin_token"`
	SettingsFile   string `json:"settings_file"`
	ServeMode      bool   `json:"serve_mode"`
	PeerAddr       string `json:"peer_addr"`
	NodeKeyPath    string `json:"node_key_path"`
	PeerStatePath  string `json:"peer_state_path"`
	Prompt         string `json:"prompt"`
	BenchMode      bool   `json:"bench_mode"`
	BenchCount     int    `json:"bench_count"`
	InferbenchSpec string `json:"inferbench_spec"`
	HomeDir        string `json:"home_dir"`

	GPUVisRetainedBundle                    string `json:"gpuvis_retained_bundle"`
	ServeBatchArgmaxManifest                string `json:"serve_batch_argmax_manifest"`
	ServeBatchArgmaxManifestSHA256          string `json:"serve_batch_argmax_manifest_sha256"`
	ServeBatchArgmaxOptimizerAllowedSigners string `json:"serve_batch_argmax_optimizer_allowed_signers"`
	ServeBatchArgmaxOptimizerAuthorization  string `json:"serve_batch_argmax_optimizer_authorization"`
	ServeBatchArgmaxOptimizerPrincipal      string `json:"serve_batch_argmax_optimizer_principal"`
	ServeBatchArgmaxOptimizerSignature      string `json:"serve_batch_argmax_optimizer_signature"`
	TPGPUVisProfileDir                      string `json:"tp_gpuvis_profile_dir"`
	TPGPUVisPublish                         bool   `json:"tp_gpuvis_publish"`
	TPGPUVisPublisherConfig                 string `json:"tp_gpuvis_publisher_config"`
	TPGPUVisWindow                          int64  `json:"tp_gpuvis_window"`
	CUDAProfFinalize                        string `json:"cudaprof_finalize"`
	CUDAProfGraphLifecycle                  string `json:"cudaprof_graph_lifecycle"`
	CUDAProfMetrics                         string `json:"cudaprof_metrics"`
	CUDAProfPcsampling                      string `json:"cudaprof_pcsampling"`
	CUDAProfPmSampling                      string `json:"cudaprof_pm_sampling"`
	CUDAProfSession                         string `json:"cudaprof_session"`
	CUDAVisibleDevices                      string `json:"cuda_visible_devices"`
	LlamaGPUVisToken                        string `json:"llama_gpuvis_token"`
	// MMapPack is llama-infer's -mmap-pack output directory.
	MMapPack string `json:"mmap_pack"`
	// ServeCert and ServeCertID are llama-infer's -serve-cert serving
	// certificate and its pinned ID; see package servecert.
	ServeCert   string `json:"serve_cert"`
	ServeCertID string `json:"serve_cert_id"`
	// ReplayDescriptors and the ServeDescriptor fields are the step
	// descriptor flags of llama-infer; see its serve_stepdesc.go.
	ReplayDescriptors          string `json:"replay_descriptors"`
	ServeDescriptors           bool   `json:"serve_descriptors"`
	ServeDescriptorLog         string `json:"serve_descriptor_log"`
	ServeDescriptorLogMaxBytes int    `json:"serve_descriptor_log_max_bytes"`
	ServeDescriptorLogKeep     int    `json:"serve_descriptor_log_keep"`
	// ServePrefillSplit is llama-infer's -serve-prefill-split; see its
	// serve_prefill_split.go.
	ServePrefillSplit string `json:"serve_prefill_split"`
	// ReplayReproducer and the Replay fields are the step reproducer
	// replay flags of llama-infer; see its serve_repro_linux.go.
	ReplayReproducer  string `json:"replay_reproducer"`
	ReplayRuns        int    `json:"replay_runs"`
	ReplayTestDelayNS int64  `json:"replay_test_delay_ns"`
	// ServeLogprobs and the Logprob fields are llama-infer's logprob
	// recording and rescoring flags; see its serve_logprob.go and
	// logprob_rescore.go. LogprobPlant is a test-mutant control.
	ServeLogprobs         string `json:"serve_logprobs"`
	ServeLogprobLog       string `json:"serve_logprob_log"`
	ServeLogprobRecord    string `json:"serve_logprob_record"`
	LogprobRescore        string `json:"logprob_rescore"`
	LogprobOut            string `json:"logprob_out"`
	LogprobRescoreWorkers int    `json:"logprob_rescore_workers"`
	LogprobPlant          string `json:"logprob_plant"`
}

func (s Server) Validate() error {
	if s.BenchCount < 1 || s.BenchCount > 10000 {
		return fmt.Errorf("cli.bench_count outside 1..10000")
	}
	if s.ServeDescriptorLogMaxBytes < 1 {
		return fmt.Errorf("serve.descriptor_log_max_bytes below 1")
	}
	if s.ServeDescriptorLogKeep < 0 {
		return fmt.Errorf("serve.descriptor_log_keep below 0")
	}
	if s.ReplayRuns < 1 || s.ReplayRuns > 100000 {
		return fmt.Errorf("cli.replay_runs outside 1..100000")
	}
	if s.ReplayTestDelayNS < 0 || s.ReplayTestDelayNS > int64(time.Second) {
		return fmt.Errorf("cli.replay_test_delay_ns outside 0..1000000000")
	}
	switch s.ServeLogprobs {
	case "", "raw", "processed":
	default:
		return fmt.Errorf("serve.logprobs not empty, raw or processed")
	}
	return nil
}

type Compiler struct {
	FlightDir           string `json:"flight_dir"`
	FlightRingSlots     int    `json:"flight_ring_slots"`
	FlightTestDelayStep int64  `json:"flight_test_delay_step"`
	FlightTestDelayNS   int64  `json:"flight_test_delay_ns"`
	// FlightReproducers keeps step reproducers under FlightDir;
	// FlightReproducerKV is "prefill" or "pages".
	FlightReproducers  bool   `json:"flight_reproducers"`
	FlightReproducerKV string `json:"flight_reproducer_kv"`
	Version            string `json:"version"`
	FuseEGraph         bool   `json:"fuse_egraph"`
	SearchGraphs       int    `json:"search_graphs"`
	SearchDepths       string `json:"search_depths"`
	CUDATracePath      string `json:"cuda_trace_path"`
	StartupLogPath     string `json:"startup_log_path"`
	KernelReportPath   string `json:"kernel_report_path"`
	CUDAGraph          bool   `json:"cuda_graph"`
	CUDALayer          bool   `json:"cuda_layer"`
	ModelIRCheck       bool   `json:"modelir_check"`
	ServePhysicalLines bool   `json:"serve_physical_lines"`
	ServeSourcePath    string `json:"serve_source_path"`
	IKETRingSlots      int    `json:"iket_ring_slots"`
	CUBLASLtAutotune   bool   `json:"cublaslt_autotune"`
	// CUBLASLtAutotuneTolerance, with CUBLASLtAutotune, accepts candidate
	// algorithms whose output agrees with the default algorithm's within a
	// tolerance. By default a candidate must reproduce the default's bits.
	CUBLASLtAutotuneTolerance bool `json:"cublaslt_autotune_tolerance"`
	// PDL launches the serve kernels with programmatic dependent launch
	// (sm_90 and later), in graphs and eager steps.
	PDL bool `json:"pdl"`
	// Megakernel executes BF16 TP=1 decode steps of up to 16 rows through
	// the persistent cooperative decode megakernel.
	Megakernel bool `json:"megakernel"`
	// MegakernelHead, with Megakernel, also runs the LM head and greedy
	// argmax of those steps inside the megakernel instead of a cuBLASLt
	// GEMM and a separate argmax launch.
	MegakernelHead bool `json:"megakernel_head"`
	// FP8Exact runs greedy FP8 rows through one fixed-width M8 kernel.
	FP8Exact     bool   `json:"fp8_exact"`
	TuneCacheDir string `json:"tune_cache_dir"`
	// ContinualAutotune runs one background round of gated autotuning of
	// the live serving step; ContinualAutotuneOut, if set, receives the
	// round's candidate lineage spans as JSONL.
	ContinualAutotune    bool   `json:"continual_autotune"`
	ContinualAutotuneOut string `json:"continual_autotune_out"`
	// StepPlan lowers the generated step plan (stepplan.LowerPlan) of the
	// shapes the scheduler can request and stamps its hash on step spans.
	// It changes no launch.
	StepPlan bool `json:"step_plan"`
	// RegimeReextract classifies the request load into regimes and, when
	// the load stays outside every calibrated regime, runs one gated
	// autotune round shaped like that load; see serve_regime.go.
	RegimeReextract bool `json:"regime_reextract"`
	// SpecDraftMegakernel enables the persistent megakernel for the draft model.
	SpecDraftMegakernel bool `json:"spec_draft_megakernel"`
	// FP8SpecExact selects cuBLASLt FP8 verification alignment mode (algo|off|serial).
	FP8SpecExact string `json:"fp8_spec_exact"`
}

func (c Compiler) Validate() error {
	if c.FlightRingSlots < 2 || c.FlightRingSlots > 64 {
		return fmt.Errorf("trace.flight_ring_slots outside 2..64")
	}
	if c.FlightTestDelayStep < 0 {
		return fmt.Errorf("trace.flight_test_delay_step must be nonnegative")
	}
	if c.FlightTestDelayNS < 0 || c.FlightTestDelayNS > int64(time.Second) {
		return fmt.Errorf("trace.flight_test_delay_ns outside 0..1000000000")
	}
	if (c.FlightTestDelayStep == 0) != (c.FlightTestDelayNS == 0) {
		return fmt.Errorf("trace.flight_test_delay_step and trace.flight_test_delay_ns must both be zero or positive")
	}
	if c.FlightTestDelayStep > 0 && c.FlightDir == "" {
		return fmt.Errorf("trace.flight_test_delay_step requires trace.flight_dir")
	}
	if c.FlightReproducerKV != "prefill" && c.FlightReproducerKV != "pages" {
		return fmt.Errorf("trace.flight_reproducer_kv %q is not prefill or pages", c.FlightReproducerKV)
	}
	if c.FlightReproducers && c.FlightDir == "" {
		return fmt.Errorf("trace.flight_reproducers requires trace.flight_dir")
	}
	if c.SearchGraphs < 0 || c.SearchGraphs > 10000 {
		return fmt.Errorf("compiler.search_graphs outside 0..10000")
	}
	if c.IKETRingSlots < 1 || c.IKETRingSlots > 16 {
		return fmt.Errorf("trace.iket_ring_slots outside 1..16")
	}
	return nil
}

type Snapshot struct {
	Generation           uint64            `json:"generation"`
	Scheduler            Scheduler         `json:"scheduler"`
	Prefill              Prefill           `json:"prefill"`
	Admission            Admission         `json:"admission"`
	Tracing              Tracing           `json:"tracing"`
	Sampling             Sampling          `json:"sampling"`
	Model                Model             `json:"model"`
	Server               Server            `json:"server"`
	Compiler             Compiler          `json:"compiler"`
	Sources              map[string]string `json:"sources"`
	UpdatedAt            time.Time         `json:"updated_at"`
	WarmDurationMS       float64           `json:"warm_duration_ms"`
	ActivationGeneration uint64            `json:"activation_generation"`
}

func (s Snapshot) Validate() error {
	if s.Compiler.FlightDir != "" {
		t, err := s.Tracing.Resolve()
		if err != nil {
			return err
		}
		if t.IKETEnabled || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "" {
			return fmt.Errorf("flight recording cannot share continuous IKET buffers")
		}
	}
	if s.Compiler.FlightDir != "" && s.Tracing.Mode != "" && !strings.HasPrefix(s.Tracing.Mode, "iket-") {
		return fmt.Errorf("trace.flight_dir requires an IKET trace.mode when a mode is selected")
	}

	if strings.HasPrefix(s.Tracing.Sample, "tail:") && s.Compiler.FlightDir == "" {
		return fmt.Errorf("trace.sample=tail requires trace.flight_dir")
	}
	if s.Model.SpecNgram > 0 && (s.Server.ServeDescriptors || s.Server.ServeDescriptorLog != "") {
		return fmt.Errorf("serve.spec_ngram (-spec-ngram) cannot be combined with -serve-descriptors or -serve-descriptor-log")
	}
	if s.Model.SpecNgram > 0 && s.Prefill.Eager {
		return fmt.Errorf("serve.spec_ngram requires graph execution")
	}
	if err := s.validateGreen(); err != nil {
		return err
	}
	if err := s.validateNVFP4KV(); err != nil {
		return err
	}
	for _, err := range []error{s.Scheduler.Validate(), s.Prefill.Validate(), s.Admission.Validate(), s.Tracing.Validate(), s.Sampling.Validate(), s.Model.Validate(), s.Server.Validate(), s.Compiler.Validate()} {
		if err != nil {
			return err
		}
	}
	if s.Prefill.ChunkRows > s.Prefill.BurstPrefillTokens || s.Prefill.BurstPrefillTokens > s.Model.MaxAllocRows {
		return fmt.Errorf("serve.burst_prefill_tokens must cover chunk rows within model.max_alloc_rows")
	}
	if s.Admission.DefaultMaxTokens > s.Model.MaxSeqLen {
		return fmt.Errorf("serve.default_max_tokens exceeds model.max_seq_len")
	}
	return nil
}

// validateGreen refuses the settings a green-context split cannot serve.
// The prefill lane shares the decode lane's bfloat16 weights and KV cache
// but none of its prefix pool, descriptors, speculation or second rank.
func (s Snapshot) validateGreen() error {
	split, err := ParseGreenSplit(s.Scheduler.GreenDecodeSMs)
	if err != nil || split.Off() {
		return err
	}
	for _, c := range []struct {
		bad  bool
		with string
	}{
		{s.Model.TensorParallel > 1, "serve.tensor_parallel 2"},
		{s.Model.WeightDType != "bf16", "serve.weight_dtype " + s.Model.WeightDType},
		{s.Model.SpecNgram > 0, "serve.spec_ngram"},
		{s.Server.ServeDescriptors, "serve.descriptors"},
		{s.Prefill.PrefixCache, "serve.prefix_cache"},
	} {
		if c.bad {
			return fmt.Errorf("serve.green_decode_sms cannot be combined with %s", c.with)
		}
	}
	return nil
}

// validateNVFP4KV refuses combinations that the NVFP4 KV cache does not support.
// Prefix caching is refused until a shared-page NVFP4 cache design is proved.
func (s Snapshot) validateNVFP4KV() error {
	if !s.Model.NVFP4KV {
		return nil
	}
	for _, c := range []struct {
		bad  bool
		with string
	}{
		{s.Prefill.PrefixCache, "serve.prefix_cache: shared-page NVFP4 prefix cache is unsupported"},
		{s.Model.TensorParallel > 1, "serve.tensor_parallel 2"},
		{s.Model.SpecNgram > 0, "serve.spec_ngram"},
		{s.Compiler.Megakernel, "serve.megakernel"},
		{s.Compiler.PDL, "serve.pdl"},
	} {
		if c.bad {
			return fmt.Errorf("kv.nvfp4_enabled cannot be combined with %s", c.with)
		}
	}
	split, err := ParseGreenSplit(s.Scheduler.GreenDecodeSMs)
	if err == nil && !split.Off() {
		return fmt.Errorf("kv.nvfp4_enabled cannot be combined with serve.green_decode_sms")
	}
	return nil
}

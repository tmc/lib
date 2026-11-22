package servebenchcmd

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

// schema identifies the record format.
const schema = "servebench/v1"

// SystemInfo is the canonical hardware, library, clock/power, and host
// contention record matching cudadiag.SystemInfo.
type SystemInfo struct {
	Host                   string            `json:"host"`
	OS                     string            `json:"os"`
	Arch                   string            `json:"arch"`
	GPUIndex               int               `json:"gpu_index"`
	GPUName                string            `json:"gpu_name"`
	UUID                   string            `json:"uuid"`
	SMArch                 string            `json:"sm_arch"`
	SMCount                int               `json:"sm_count"`
	L2CacheBytes           int64             `json:"l2_cache_bytes"`
	DriverVersion          string            `json:"driver_version"`
	CUDADriverVersion      string            `json:"cuda_driver_version"`
	CUDARuntimeVersion     string            `json:"cuda_runtime_version"`
	CUDAToolkitVersion     string            `json:"cuda_toolkit_version"`
	CuBLASLtVersion        string            `json:"cublaslt_version"`
	NVRTCVersion           string            `json:"nvrtc_version"`
	CUDALibs               map[string]string `json:"cuda_libs,omitempty"`
	NVCCVersion            string            `json:"nvcc_version"`
	StartSMClockMHz        uint32            `json:"start_sm_clock_mhz"`
	EndSMClockMHz          uint32            `json:"end_sm_clock_mhz"`
	MaxSMClockMHz          uint32            `json:"max_sm_clock_mhz"`
	StartPowerMW           uint32            `json:"start_power_mw"`
	EndPowerMW             uint32            `json:"end_power_mw"`
	PowerLimitMW           uint32            `json:"power_limit_mw"`
	ThrottleReasonsBitmask uint64            `json:"throttle_reasons_bitmask"`
	HostLoadAvgStart       [3]float64        `json:"host_load_avg_start"`
	HostLoadAvgEnd         [3]float64        `json:"host_load_avg_end"`
	HostLoadAvgError       string            `json:"host_load_avg_error,omitempty"`
	HostTopCPUProcs        []string          `json:"host_top_cpu_procs,omitempty"`
	HostCPUContended       bool              `json:"host_cpu_contended"`
	EngineName             string            `json:"engine_name"`
	GitCommit              string            `json:"git_commit"`
	GitDirty               bool              `json:"git_dirty"`
}

// A Record is the result of one run of one engine.
type Record struct {
	Schema     string      `json:"schema"`
	Engine     Engine      `json:"engine"`
	Model      Model       `json:"model"`
	GPU        *GPU        `json:"gpu"`
	SystemInfo *SystemInfo `json:"system_info,omitempty"`
	Host       string      `json:"host"`
	Tool       string      `json:"tool"`
	Workload   Workload    `json:"workload"`
	Start      time.Time   `json:"start"`
	End        time.Time   `json:"end"`

	// CUDAToolkit, CuBLASLtVersion and NVRTCVersion record the CUDA
	// user-space toolkit and loaded shared library versions observed on
	// the host; CUDALibs maps each library soname (libcublasLt.so,
	// libnvrtc.so, libcuda.so, libcudart.so) to its resolved file path
	// from /proc/<engine-pid>/maps or the dynamic linker.
	CUDAToolkit     string            `json:"cuda_toolkit,omitempty"`
	CuBLASLtVersion string            `json:"cublaslt_version,omitempty"`
	NVRTCVersion    string            `json:"nvrtc_version,omitempty"`
	CUDALibs        map[string]string `json:"cuda_libs,omitempty"`

	// GPUSamples are the compute processes seen on the host, sampled
	// before and after each load point (and periodically during the run
	// when -sample-every is set).
	GPUSamples []GPUSample `json:"gpu_samples"`
	// ContentionTimeline records zero-perturbation /proc GPU fd and
	// unified-memory host-CPU contention intervals across the run.
	ContentionTimeline *ContentionTimeline `json:"contention_timeline,omitempty"`
	// Contended reports whether any sample saw a process on the
	// measured GPU that is not the engine. ContendedBy lists them.
	Contended   bool     `json:"contended"`
	ContendedBy []GPUApp `json:"contended_by,omitempty"`
	// Unattributed reports whether a process on the measured GPU could
	// not be checked against -engine-pid (no -engine-pid given, or no
	// /proc). Such a process is counted as contention.
	Unattributed bool `json:"unattributed,omitempty"`
	// RunEnvironment is the verdict over what run's own NVML observer
	// saw on the measured GPU around each load point: foreign compute
	// processes and the SM clock. Each arm is one load point, in a group
	// of its own so that compare sets it against the same point of the
	// other side only. It is unchecked when the observer was not opened.
	RunEnvironment *telemetry.Environment `json:"run_environment,omitempty"`
	// AllowPrefixHits reports whether points were kept valid whatever
	// their prefix-cache hit rate (-allow-prefix-hits).
	AllowPrefixHits bool `json:"allow_prefix_hits,omitempty"`
	// AllowMissingPrefixMetrics reports whether vLLM and SGLang points
	// were kept valid without prefix-cache metrics
	// (-allow-missing-prefix-metrics).
	AllowMissingPrefixMetrics bool `json:"allow_missing_prefix_metrics,omitempty"`

	// Settings identify the acknowledged runtime configuration for this arm.
	// Resource values and the admin credential are deliberately not recorded.
	SettingsGeneration       uint64            `json:"settings_generation,omitempty"`
	SettingsResourceVersions map[string]string `json:"settings_resource_versions,omitempty"`
	SettingsSettleSeconds    float64           `json:"settings_settle_seconds,omitempty"`
	Points                   []Point           `json:"points"`
}

// An Engine identifies the server under test.
type Engine struct {
	Name    string `json:"name"`
	Version string `json:"version"`
	Commit  string `json:"commit"`
	URL     string `json:"url"`
	PIDs    []int  `json:"pids,omitempty"`
	// LoadedLibraries lists the CUDA shared libraries mapped in the
	// engine process (/proc/<pid>/maps).
	LoadedLibraries []string `json:"loaded_libraries,omitempty"`
	// Reported is what the server said about itself: the body of
	// GET /version, /v1/models and /api/runtime/scheduling, if available.
	Reported map[string]json.RawMessage `json:"reported,omitempty"`
}

// A Model identifies the weights served.
type Model struct {
	ID       string `json:"id"`
	Revision string `json:"revision"`
	DType    string `json:"dtype"`
	// Served is the name sent in the request's model field.
	Served string `json:"served"`
}

// A GPU describes the measured device, as reported by nvidia-smi.
type GPU struct {
	Index       int    `json:"index"`
	UUID        string `json:"uuid"`
	Name        string `json:"name"`
	Driver      string `json:"driver"`
	MemoryMiB   string `json:"memory_total_mib"`
	ClockSMMHz  string `json:"clock_sm_mhz"`
	MaxSMMHz    string `json:"clock_max_sm_mhz"`
	ClockMemMHz string `json:"clock_mem_mhz"`
	PowerLimitW string `json:"power_limit_w"`
	PState      string `json:"pstate"`
	Error       string `json:"error,omitempty"`
}

// unified reports whether g is a unified-memory SoC (such as NVIDIA GB10
// or GH200) whose host CPU and GPU share memory controllers.
func (g *GPU) unified() bool {
	if g == nil || g.Error != "" {
		return false
	}
	return strings.Contains(g.Name, "GB10") || strings.Contains(g.Name, "GH200") || g.MemoryMiB == "[N/A]"
}

// A GPUSample is one nvidia-smi compute-apps query (and, on unified-memory
// GPUs, a concurrent host-CPU sample).
type GPUSample struct {
	Time     time.Time `json:"time"`
	When     string    `json:"when"` // "before", "during", "after"
	Apps     []GPUApp  `json:"apps"`
	LoadAvg  string    `json:"loadavg,omitempty"`
	HostApps []GPUApp  `json:"host_apps,omitempty"`
	Error    string    `json:"error,omitempty"`
}

// A GPUApp is one compute process.
type GPUApp struct {
	PID     int    `json:"pid"`
	Name    string `json:"name"`
	GPUUUID string `json:"gpu_uuid"`
	MemMiB  string `json:"used_memory_mib"`
	// Engine reports whether the process is the engine under test or
	// one of its descendants.
	Engine bool `json:"engine"`
}

// A Point is the result at one load level.
type Point struct {
	SettingsGeneration uint64  `json:"settings_generation,omitempty"`
	Concurrency        int     `json:"concurrency"`
	Rate               float64 `json:"rate,omitempty"` // requests/s; 0 means closed loop
	// EffectiveConcurrency is the actual number of client worker goroutines
	// spawned for the point (equal to Concurrency in closed-loop or rate-capped
	// mode, and max(Concurrency, len(Requests)) in uncapped open-loop Poisson mode).
	EffectiveConcurrency int `json:"effective_concurrency,omitempty"`
	// ArrivalStreamID is the 64-bit PCG stream ID used to generate the
	// Poisson arrival schedule when Rate > 0.
	ArrivalStreamID uint64 `json:"arrival_stream_id,omitempty"`
	// OfferedLoadBound is true when the point ran in open-loop Poisson mode
	// (-arrival poisson with Rate > 0), where request throughput is bounded
	// by the offered arrival rate rather than server saturation.
	OfferedLoadBound bool      `json:"offered_load_bound,omitempty"`
	Start            time.Time `json:"start"`
	End              time.Time `json:"end"`
	// PromptSet is the SHA-256 of the measured request bodies, with an
	// empty model name; PromptWords and MaxTokens are their totals.
	PromptSet   string `json:"prompt_set_sha256"`
	PromptWords int    `json:"prompt_words_total"`
	MaxTokens   int    `json:"max_tokens_total"`
	// PrefixCache is the engine's prefix-cache activity during the
	// measured requests.
	PrefixCache *PrefixCache `json:"prefix_cache"`
	// Valid reports whether Summary may be quoted. When it is false,
	// Invalid says why and Summary is nil.
	Valid    bool      `json:"valid"`
	Invalid  string    `json:"invalid,omitempty"`
	Summary  *Summary  `json:"summary"`
	Requests []Request `json:"requests"`
}

// A Request is the measurement of one request.
type Request struct {
	Index              int       `json:"index"`
	ServerReqID        string    `json:"server_req_id,omitempty"` // id from SSE chunk (e.g. chatcmpl-12)
	PromptWords        int       `json:"prompt_words"`
	MaxTokens          int       `json:"max_tokens"`
	StartOffset        float64   `json:"start_s"`           // seconds since the point started
	ArrivalOffsetMs    float64   `json:"arrival_offset_ms"` // scheduled arrival offset in ms since point start (or StartOffset*1e3 in closed loop)
	AdmissionStepID    uint64    `json:"admission_step_id,omitempty"`
	FirstTokenStepID   uint64    `json:"first_token_step_id,omitempty"`
	TokenStepIDs       []uint64  `json:"token_step_ids,omitempty"`        // server step_id per emitted token
	TokenArrivalUnixNs []int64   `json:"token_arrival_unix_ns,omitempty"` // client arrival timestamp (unix ns) per emitted token
	TTFT               float64   `json:"ttft_s"`
	E2E                float64   `json:"e2e_s"`
	ITL                []float64 `json:"itl_s"`                                // gaps between text-bearing chunks
	Chunks             int       `json:"chunks"`                               // text-bearing chunks
	StreamTokens       int       `json:"stream_tokens"`                        // tokens counted from the stream (see do)
	OutputSHA256       string    `json:"output_sha256,omitempty"`              // SHA-256 of the generated text
	UsageOutput        int       `json:"usage_completion_tokens"`              // -1 if not reported
	UsagePrompt        int       `json:"usage_prompt_tokens"`                  // -1 if not reported
	UsageCached        *int      `json:"usage_cached_prompt_tokens,omitempty"` // usage.prompt_tokens_details.cached_tokens, if reported
	OutputTokens       int       `json:"output_tokens"`
	Outcome            string    `json:"outcome,omitempty"` // outcomeEmptyVisible, or empty for a normal completion
	Error              string    `json:"error,omitempty"`
}

// TPOT returns the time per output token after the first, or 0 if the
// request produced fewer than two tokens.
func (r *Request) TPOT() float64 {
	if r.OutputTokens < 2 {
		return 0
	}
	return (r.E2E - r.TTFT) / float64(r.OutputTokens-1)
}

func readRecord(name string) (*Record, error) {
	data, err := os.ReadFile(name)
	if err != nil {
		return nil, err
	}
	var r Record
	if err := json.Unmarshal(data, &r); err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	if r.Schema != schema {
		return nil, fmt.Errorf("%s: schema %q, want %q", name, r.Schema, schema)
	}
	// Records written before stream_tokens counted one token per chunk.
	for i := range r.Points {
		for j := range r.Points[i].Requests {
			if q := &r.Points[i].Requests[j]; q.StreamTokens == 0 {
				q.StreamTokens = q.Chunks
			}
		}
	}
	return &r, nil
}

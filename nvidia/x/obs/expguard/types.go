package expguard

import (
	"context"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

// Exit codes for guarded execution and fail-closed qualification gates.
const (
	ExitOK                = diff.ExitOK      // 0: all fail-closed gates passed
	ExitError             = diff.ExitError   // 1: runtime, I/O, or internal error
	ExitUsage             = diff.ExitUsage   // 2: invalid flags or configuration
	ExitBlocked           = diff.ExitBlocked // 4: fail-closed HOLD or statistical bound not met
	ExitBusy              = 42               // 42: pre-launch admission or quiet gate refused launch
	ExitForeignGPUAborted = 43               // 43: child process group aborted on mid-run foreign GPU compute process
	ExitTimeout           = 124              // 124: max duration or session deadline exceeded
	ExitMemFloorKilled    = 137              // 137: child process group killed on MemAvailable floor breach
)

// Default thresholds and sampling intervals.
const (
	DefaultTickInterval      = 250 * time.Millisecond
	DefaultGPUPollInterval   = 200 * time.Millisecond
	DefaultStalenessWindow   = 1200 * time.Millisecond
	DefaultABBAFloorGiB      = 8.0
	DefaultRepeatFloorGiB    = 12.0
	DefaultAdmissionAvailGiB = 90.0
	DefaultMaxClockDriftFrac = 0.03
	DefaultMaxCV             = 0.10
	DefaultMaxFailRate       = 0.10
	DefaultConfidence        = 0.95
)

const kibPerGiB = 1024.0 * 1024.0

// HoldReason identifies a fail-closed qualification gate violation.
type HoldReason string

const (
	HoldIncomplete   HoldReason = "HOLD_INCOMPLETE"
	HoldParityFail   HoldReason = "HOLD_PARITY_FAIL"
	HoldMemFloor     HoldReason = "HOLD_MEM_FLOOR"
	HoldTelemetryGap HoldReason = "HOLD_TELEMETRY_GAP"
	HoldForeignApp   HoldReason = "HOLD_FOREIGN_APP"
	HoldGPUUUID      HoldReason = "HOLD_GPU_UUID"
	HoldPowerCap     HoldReason = "HOLD_POWER_CAP"
	HoldClockDrift   HoldReason = "HOLD_CLOCK_DRIFT"
	HoldToolchain    HoldReason = "HOLD_TOOLCHAIN"
	HoldCV           HoldReason = "HOLD_CV"
	HoldPrerequisite HoldReason = "HOLD_PREREQUISITE"
	HoldRevisionPin  HoldReason = "HOLD_REVISION_PIN"
	HoldSyncWitness  HoldReason = "HOLD_SYNC_WITNESS"
)

// GPUProcessSample records one active compute process observed on a GPU.
type GPUProcessSample struct {
	PID     int    `json:"pid"`
	UsedMiB uint64 `json:"used_mib"`
}

// GPUSample holds one point-in-time GPU telemetry reading.
type GPUSample struct {
	GPUUUID          string             `json:"gpu_uuid"`
	SMClockMHz       uint32             `json:"sm_clock_mhz"`
	AppClockMHz      uint32             `json:"app_clock_mhz,omitempty"`
	DefaultClockMHz  uint32             `json:"default_clock_mhz,omitempty"`
	SwPowerCapNS     uint64             `json:"sw_power_cap_ns"`
	SwPowerCapStatus diff.Status        `json:"sw_power_cap_status,omitempty"`
	ThrottleBits     uint64             `json:"throttle_bits,omitempty"`
	ComputeProcesses []GPUProcessSample `json:"compute_processes,omitempty"`
	SampledAt        time.Time          `json:"sampled_at,omitempty"`
}

// GPUProvider acquires point-in-time GPU telemetry samples.
type GPUProvider interface {
	SampleGPU(ctx context.Context) (GPUSample, error)
	Close() error
}

// GPUProviderFunc adapts a function to [GPUProvider].
type GPUProviderFunc func(ctx context.Context) (GPUSample, error)

// SampleGPU invokes f(ctx).
func (f GPUProviderFunc) SampleGPU(ctx context.Context) (GPUSample, error) {
	return f(ctx)
}

// Close is a no-op for function providers.
func (f GPUProviderFunc) Close() error { return nil }

// HostSample holds one point-in-time host memory and target-process reading.
type HostSample struct {
	MemAvailStatus diff.Status `json:"mem_avail_status"`
	MemAvailKiB    uint64      `json:"mem_avail_kib,omitempty"`
	RSSStatus      diff.Status `json:"rss_status"`
	RSSKiB         uint64      `json:"rss_kib,omitempty"`
	RSSFileStatus  diff.Status `json:"rss_file_status"`
	RSSFileKiB     uint64      `json:"rss_file_kib,omitempty"`
	MajFltStatus   diff.Status `json:"maj_flt_status"`
	MajFlt         int64       `json:"maj_flt,omitempty"`
	NVRTCPath      string      `json:"nvrtc_path,omitempty"`
}

// HostProcess describes one running host process from /proc.
type HostProcess struct {
	PID     int    `json:"pid"`
	PPID    int    `json:"ppid"`
	Cmdline string `json:"cmdline"`
}

// HostProvider reads host memory, process table, and filesystem capacity.
type HostProvider interface {
	SampleHost(pid int) (HostSample, error)
	ScanProcesses() ([]HostProcess, error)
	FreeDiskBytes(dir string) (uint64, error)
}

// TickRecord stores one 250ms guard telemetry row written to guard.tsv.
type TickRecord struct {
	UnixNS          int64  `json:"unix_ns"`
	PID             int    `json:"pid"`
	MemAvailKiB     uint64 `json:"mem_avail_kib"`
	RSSKiB          uint64 `json:"rss_kib"`
	RSSFileKiB      uint64 `json:"rss_file_kib"`
	MajFlt          int64  `json:"maj_flt"`
	GPUUUID         string `json:"gpu_uuid"`
	SMClockMHz      uint32 `json:"sm_clock_mhz"`
	AppClockMHz     uint32 `json:"app_clock_mhz"`
	DefaultClockMHz uint32 `json:"default_clock_mhz"`
	SwPowerCapNS    uint64 `json:"sw_power_cap_ns"`
	ThrottleBits    uint64 `json:"throttle_bits"`
	AppsPIDMiB      string `json:"apps_pid_mib"`
	SampleAgeMS     int64  `json:"sample_age_ms"`
	NVRTCPath       string `json:"nvrtc_path,omitempty"`
}

func addHold(dst *[]HoldReason, r HoldReason) {
	if !slices.Contains(*dst, r) {
		*dst = append(*dst, r)
	}
}

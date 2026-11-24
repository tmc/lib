package straggler

import (
	"fmt"
	"strings"
	"time"
)

// Workload identifies one of the four straggler benchmark workloads.
type Workload string

const (
	// WorkloadStep runs repeated BF16 GEMM layers separated by an idle gap to
	// reproduce training-step power-cap and boost-clock recovery cycles.
	WorkloadStep Workload = "step"
	// WorkloadMatmul runs sustained BF16 matrix multiplication via cuBLASLt.
	WorkloadMatmul Workload = "matmul"
	// WorkloadCopy runs sustained device-to-device memory copies.
	WorkloadCopy Workload = "copy"
	// WorkloadStream runs a sustained SM streaming c = a + b kernel.
	WorkloadStream Workload = "stream"
)

// AllWorkloads returns the four workloads in canonical reporting order.
func AllWorkloads() []Workload {
	return []Workload{WorkloadStep, WorkloadMatmul, WorkloadCopy, WorkloadStream}
}

// Valid reports whether w is one of the four defined workloads.
func (w Workload) Valid() bool {
	switch w {
	case WorkloadStep, WorkloadMatmul, WorkloadCopy, WorkloadStream:
		return true
	default:
		return false
	}
}

// Reason classifies why a GPU or node was flagged as a straggler.
type Reason string

const (
	// ReasonSlow indicates a GPU's p90 window is persistently slower than the
	// node median GPU in the same window.
	ReasonSlow Reason = "slow"
	// ReasonUnsteady indicates a GPU's p90 window is significantly slower than
	// its own median window, catching intermittent stragglers.
	ReasonUnsteady Reason = "unsteady"
	// ReasonSlowNode indicates a node's median GPU p90 window is significantly
	// slower than the median node across the cluster or baselines.
	ReasonSlowNode Reason = "slow_node"
)

// DeviceIdentity uniquely identifies a GPU for reporting and RMA tracking.
type DeviceIdentity struct {
	Node     string `json:"node"`
	GPU      int    `json:"gpu"`
	Name     string `json:"name,omitempty"`
	UUID     string `json:"uuid,omitempty"`
	Serial   string `json:"serial,omitempty"`
	PCIBusID string `json:"pci_bus_id,omitempty"`
}

// Key returns a stable identifier combining node name and GPU index.
func (d DeviceIdentity) Key() string {
	return fmt.Sprintf("%s:%d", d.Node, d.GPU)
}

// WindowSample records performance and NVML telemetry for one measurement window.
type WindowSample struct {
	WindowIndex  int     `json:"window_index"`
	DurationMS   float64 `json:"duration_ms"`
	Rate         float64 `json:"rate"` // TFLOPS for step/matmul, GB/s for copy/stream
	ClockMHz     uint32  `json:"clock_mhz,omitempty"`
	PowerW       float64 `json:"power_w,omitempty"`
	TempC        uint32  `json:"temp_c,omitempty"`
	PowerCapped  bool    `json:"power_capped,omitempty"`
	ThrottleMask uint64  `json:"throttle_mask,omitempty"`
}

// GPURun holds all window samples collected for one GPU on one workload.
type GPURun struct {
	Device   DeviceIdentity    `json:"device"`
	Workload Workload          `json:"workload"`
	Windows  []WindowSample    `json:"windows"`
	Metadata map[string]string `json:"metadata,omitempty"`
}

// Thresholds configures the statistical straggler detector.
type Thresholds struct {
	// OutlierZ is the minimum modified z-score required to flag a GPU as slow
	// or unsteady (default 3.5).
	OutlierZ float64 `json:"outlier_z"`
	// SlowPct is the minimum percentage slower than the node median GPU at p90
	// required to flag a GPU as slow (default 1.0).
	SlowPct float64 `json:"slow_pct"`
	// UnsteadyPct is the minimum percentage slower than a GPU's own median
	// window at p90 required to flag it as unsteady (default 1.25).
	UnsteadyPct float64 `json:"unsteady_pct"`
	// SlowNodePct is the minimum percentage slower than the median node at p90
	// required to flag a node as slow_node (default 3.0).
	SlowNodePct float64 `json:"slow_node_pct"`
}

// DefaultThresholds returns the standard straggler detection thresholds.
func DefaultThresholds() Thresholds {
	return Thresholds{
		OutlierZ:    3.5,
		SlowPct:     1.0,
		UnsteadyPct: 1.25,
		SlowNodePct: 3.0,
	}
}

// WorkloadStats summarizes one GPU's performance and telemetry on one workload.
type WorkloadStats struct {
	Workload         Workload `json:"workload"`
	WindowCount      int      `json:"window_count"`
	MedianDurationMS float64  `json:"median_duration_ms"`
	P90DurationMS    float64  `json:"p90_duration_ms"`
	MedianRate       float64  `json:"median_rate"`
	P90Rate          float64  `json:"p90_rate"`
	SlowPct          float64  `json:"slow_pct"`
	SlowZ            float64  `json:"slow_z"`
	UnsteadyPct      float64  `json:"unsteady_pct"`
	UnsteadyZ        float64  `json:"unsteady_z"`
	MedianClockMHz   uint32   `json:"median_clock_mhz,omitempty"`
	MeanPowerW       float64  `json:"mean_power_w,omitempty"`
	MaxTempC         uint32   `json:"max_temp_c,omitempty"`
	PowerCappedPct   float64  `json:"power_capped_pct,omitempty"`
	ThrottleMask     uint64   `json:"throttle_mask,omitempty"`
	OtherLimits      []string `json:"other_limits,omitempty"`
}

// FlaggedGPU records one straggler detection for a GPU on a specific workload.
type FlaggedGPU struct {
	Device    DeviceIdentity `json:"device"`
	Workload  Workload       `json:"workload"`
	Reason    Reason         `json:"reason"`
	P90Pct    float64        `json:"p90_pct"`
	ModifiedZ float64        `json:"modified_z"`
	Detail    string         `json:"detail,omitempty"`
}

// GPUSummary aggregates per-workload stats and flags for one GPU.
type GPUSummary struct {
	Device    DeviceIdentity             `json:"device"`
	Workloads map[Workload]WorkloadStats `json:"workloads"`
	Flags     []FlaggedGPU               `json:"flags,omitempty"`
}

// NodeWorkloadStats summarizes one node's aggregate performance on one workload.
type NodeWorkloadStats struct {
	Workload             Workload `json:"workload"`
	MedianDurationMS     float64  `json:"median_duration_ms"`
	P90DurationMS        float64  `json:"p90_duration_ms"`
	DeltaVsMedianNodePct float64  `json:"delta_vs_median_node_pct"`
	ModifiedZ            float64  `json:"modified_z"`
}

// FlaggedNode records a slow_node detection for a node on a specific workload.
type FlaggedNode struct {
	Node      string   `json:"node"`
	Workload  Workload `json:"workload"`
	P90Pct    float64  `json:"p90_pct"`
	ModifiedZ float64  `json:"modified_z"`
	Detail    string   `json:"detail,omitempty"`
}

// NodeSummary aggregates per-workload node-level stats and flags.
type NodeSummary struct {
	Node      string                         `json:"node"`
	GPUCount  int                            `json:"gpu_count"`
	Workloads map[Workload]NodeWorkloadStats `json:"workloads"`
	Flags     []FlaggedNode                  `json:"flags,omitempty"`
}

// Report is the complete output of [Analyze].
type Report struct {
	Thresholds        Thresholds    `json:"thresholds"`
	NodeCount         int           `json:"node_count"`
	BaselineNodeCount int           `json:"baseline_node_count,omitempty"`
	Nodes             []NodeSummary `json:"nodes"`
	GPUs              []GPUSummary  `json:"gpus"`
	FlaggedGPUs       []FlaggedGPU  `json:"flagged_gpus,omitempty"`
	FlaggedNodes      []FlaggedNode `json:"flagged_nodes,omitempty"`
}

// ConfirmedGPU aggregates a GPU's flagging history across repeated runs.
type ConfirmedGPU struct {
	Device     DeviceIdentity `json:"device"`
	Workload   Workload       `json:"workload"`
	Reason     Reason         `json:"reason"`
	FlagCount  int            `json:"flag_count"`
	Repeats    int            `json:"repeats"`
	MeanP90Pct float64        `json:"mean_p90_pct"`
	MeanZ      float64        `json:"mean_z"`
}

// ConfirmedNode aggregates a node's slow_node flagging history across repeats.
type ConfirmedNode struct {
	Node       string   `json:"node"`
	Workload   Workload `json:"workload"`
	FlagCount  int      `json:"flag_count"`
	Repeats    int      `json:"repeats"`
	MeanP90Pct float64  `json:"mean_p90_pct"`
}

// ConsensusReport separates stragglers seen in every repeat from transient spikes.
type ConsensusReport struct {
	Repeats        int             `json:"repeats"`
	ConfirmedGPUs  []ConfirmedGPU  `json:"confirmed_gpus,omitempty"`
	TransientGPUs  []ConfirmedGPU  `json:"transient_gpus,omitempty"`
	ConfirmedNodes []ConfirmedNode `json:"confirmed_nodes,omitempty"`
	TransientNodes []ConfirmedNode `json:"transient_nodes,omitempty"`
}

// RunConfig configures workload execution for [RunAll].
type RunConfig struct {
	Node           string        `json:"node,omitempty"`
	Devices        []int         `json:"devices,omitempty"`
	StepDuration   time.Duration `json:"step_duration"`
	MatmulDuration time.Duration `json:"matmul_duration"`
	CopyDuration   time.Duration `json:"copy_duration"`
	StreamDuration time.Duration `json:"stream_duration"`
	Window         time.Duration `json:"window"`
	IdleGap        time.Duration `json:"idle_gap"`
	Layers         int           `json:"layers"`
	Hidden         int           `json:"hidden"`
	SeqLen         int           `json:"seqlen"`
	MatmulSize     int           `json:"matmul_size"`
	CopyBytes      int64         `json:"copy_bytes"`
	StreamBytes    int64         `json:"stream_bytes"`
}

// DefaultRunConfig returns the standard benchmark durations and sizes.
func DefaultRunConfig() RunConfig {
	return RunConfig{
		StepDuration:   60 * time.Second,
		MatmulDuration: 30 * time.Second,
		CopyDuration:   30 * time.Second,
		StreamDuration: 30 * time.Second,
		Window:         2 * time.Second,
		IdleGap:        100 * time.Millisecond,
		Layers:         12,
		Hidden:         4096,
		SeqLen:         2048,
		MatmulSize:     8192,
		CopyBytes:      1024 << 20,
		StreamBytes:    1024 << 20,
	}
}

// DurationFor returns the configured duration for workload w.
func (c RunConfig) DurationFor(w Workload) time.Duration {
	switch w {
	case WorkloadStep:
		return c.StepDuration
	case WorkloadMatmul:
		return c.MatmulDuration
	case WorkloadCopy:
		return c.CopyDuration
	case WorkloadStream:
		return c.StreamDuration
	default:
		return 0
	}
}

// JSONSnapshot is the serialized format for --json and --baseline files.
type JSONSnapshot struct {
	Version   int       `json:"version"`
	Timestamp time.Time `json:"timestamp"`
	Config    RunConfig `json:"config"`
	Runs      []GPURun  `json:"runs"`
	Report    *Report   `json:"report,omitempty"`
}

// NVML clock throttle / event bitmask constants mirrored from NVML so throttle
// decoding works on every platform (including macOS offline analysis).
const (
	ThrottleGpuIdle                   uint64 = 0x0000000000000001
	ThrottleApplicationsClocksSetting uint64 = 0x0000000000000002
	ThrottleSwPowerCap                uint64 = 0x0000000000000004
	ThrottleHwSlowdown                uint64 = 0x0000000000000008
	ThrottleSyncBoost                 uint64 = 0x0000000000000010
	ThrottleSwThermalSlowdown         uint64 = 0x0000000000000020
	ThrottleHwThermalSlowdown         uint64 = 0x0000000000000040
	ThrottleHwPowerBrakeSlowdown      uint64 = 0x0000000000000080
	ThrottleDisplayClockSetting       uint64 = 0x0000000000000100
)

var otherLimitBits = []struct {
	bit  uint64
	name string
}{
	{ThrottleHwSlowdown, "hw_slowdown"},
	{ThrottleSyncBoost, "sync_boost"},
	{ThrottleSwThermalSlowdown, "sw_thermal"},
	{ThrottleHwThermalSlowdown, "hw_thermal"},
	{ThrottleHwPowerBrakeSlowdown, "hw_power_brake"},
}

// DecodeOtherLimits returns human-readable names for non-power-cap throttling
// bits set in mask. Benign states (gpu_idle, applications_clocks_setting,
// display_clock_setting) and sw_power_cap (reported separately) are omitted.
func DecodeOtherLimits(mask uint64) []string {
	var out []string
	for _, b := range otherLimitBits {
		if mask&b.bit != 0 {
			out = append(out, b.name)
		}
	}
	return out
}

// formatLimits joins non-empty limit names or returns "-".
func formatLimits(limits []string) string {
	if len(limits) == 0 {
		return "-"
	}
	return strings.Join(limits, ",")
}

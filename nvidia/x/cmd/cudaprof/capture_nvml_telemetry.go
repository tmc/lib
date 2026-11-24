package main

import (
	"fmt"
	"sort"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
)

// gpuTelemetryPollInterval is the cadence of lightweight periodic NVML
// telemetry ticks while a capture runs.
const gpuTelemetryPollInterval = 250 * time.Millisecond

// maxPeriodicTelemetrySamples caps the timestamped snapshot buffer kept for
// per-phase receipt aggregation so long captures remain bounded in memory.
// The whole-capture accumulator still aggregates every sample.
const maxPeriodicTelemetrySamples = 4096

type nvmlThrottleReasonDef struct {
	bit      uint64
	name     string
	throttle bool // true for real throttling; false for benign/policy states
}

// nvmlThrottleReasons maps NVML clock event / throttle reason bits to stable,
// human-readable names and distinguishes benign states (such as gpu_idle) from
// real power, thermal, or hardware throttling.
var nvmlThrottleReasons = []nvmlThrottleReasonDef{
	{nvml.ClocksEventReasonGpuIdle, "gpu_idle", false},
	{nvml.ClocksEventReasonApplicationsClocksSetting, "applications_clocks_setting", false},
	{nvml.ClocksEventReasonSwPowerCap, "sw_power_cap", true},
	{nvml.ClocksThrottleReasonHwSlowdown, "hw_slowdown", true},
	{nvml.ClocksEventReasonSyncBoost, "sync_boost", true},
	{nvml.ClocksEventReasonSwThermalSlowdown, "sw_thermal_slowdown", true},
	{nvml.ClocksThrottleReasonHwThermalSlowdown, "hw_thermal_slowdown", true},
	{nvml.ClocksThrottleReasonHwPowerBrakeSlowdown, "hw_power_brake_slowdown", true},
	{nvml.ClocksEventReasonDisplayClockSetting, "display_clock_setting", false},
	{nvml.ClocksEventReasonBoardLimit, "board_limit", true},
	{nvml.ClocksEventReasonReliability, "reliability", true},
}

// decodeThrottleReasons decodes an NVML clock throttle / event bitmask into
// deterministic human-readable reason names and reports whether any real
// throttling bit is set. Benign states like gpu_idle are included in reasons
// for visibility but do not set throttled.
func decodeThrottleReasons(mask uint64) (reasons []string, throttled bool) {
	if mask == 0 {
		return nil, false
	}
	var known uint64
	for _, def := range nvmlThrottleReasons {
		known |= def.bit
		if mask&def.bit != 0 {
			reasons = append(reasons, def.name)
			if def.throttle {
				throttled = true
			}
		}
	}
	if rem := mask &^ known; rem != 0 {
		reasons = append(reasons, fmt.Sprintf("unknown_0x%x", rem))
	}
	return reasons, throttled
}

// readThrottleReasons queries the device's current clock event / throttle
// reason bitmask, preferring nvmlDeviceGetCurrentClocksEventReasons (CUDA 13+)
// and falling back to nvmlDeviceGetCurrentClocksThrottleReasons on older
// drivers.
func readThrottleReasons(dev nvml.Device) (uint64, error) {
	mask, err := dev.CurrentClocksEventReasons()
	if err == nil || !nvml.IsUnsupported(err) {
		return mask, err
	}
	var legacy uint64
	if err2 := dev.CurrentClocksThrottleReasons(&legacy); err2 == nil {
		return legacy, nil
	}
	return 0, err
}

// gpuTelemetrySample is one timestamped snapshot of all visible GPUs.
type gpuTelemetrySample struct {
	SampledAt uint64
	Devices   []gpuReading
}

// gpuTelemetrySummary summarizes unprivileged NVML clock, power, thermal, and
// throttle telemetry sampled across a capture or capture phase. It is nil and
// omitted from JSON when NVML is unavailable.
type gpuTelemetrySummary struct {
	SampleCount         int                  `json:"sample_count"`
	SampleIntervalNanos uint64               `json:"sample_interval_nanos,omitempty"`
	Throttled           bool                 `json:"throttled"`
	ThrottleReasons     []string             `json:"throttle_reasons,omitempty"`
	Devices             []gpuDeviceTelemetry `json:"devices,omitempty"`
}

// gpuDeviceTelemetry aggregates NVML readings for one GPU across a capture or
// capture phase.
type gpuDeviceTelemetry struct {
	Index                  uint32   `json:"index"`
	UUID                   string   `json:"uuid,omitempty"`
	Name                   string   `json:"name,omitempty"`
	SampleCount            int      `json:"sample_count"`
	StartSMClockMHz        *uint32  `json:"start_sm_clock_mhz,omitempty"`
	EndSMClockMHz          *uint32  `json:"end_sm_clock_mhz,omitempty"`
	MinSMClockMHz          *uint32  `json:"min_sm_clock_mhz,omitempty"`
	MaxSMClockMHz          *uint32  `json:"max_sm_clock_mhz,omitempty"`
	StartMemClockMHz       *uint32  `json:"start_mem_clock_mhz,omitempty"`
	EndMemClockMHz         *uint32  `json:"end_mem_clock_mhz,omitempty"`
	MinMemClockMHz         *uint32  `json:"min_mem_clock_mhz,omitempty"`
	MaxMemClockMHz         *uint32  `json:"max_mem_clock_mhz,omitempty"`
	PeakTemperatureC       *uint32  `json:"peak_temperature_c,omitempty"`
	PeakPowerMilliwatts    *uint32  `json:"peak_power_mw,omitempty"`
	ThrottleReasonsBitmask uint64   `json:"throttle_reasons_bitmask,omitempty"`
	ThrottleReasons        []string `json:"throttle_reasons,omitempty"`
	Throttled              bool     `json:"throttled"`
	ThrottleSamples        int      `json:"throttle_samples,omitempty"`
}

// gpuTelemetryAccumulator aggregates GPU readings in O(devices) memory.
type gpuTelemetryAccumulator struct {
	sampleCount int
	interval    uint64
	order       []uint32
	byIndex     map[uint32]*gpuDeviceTelemetry
}

func newGPUTelemetryAccumulator(interval time.Duration) *gpuTelemetryAccumulator {
	return &gpuTelemetryAccumulator{
		interval: uint64(interval),
		byIndex:  make(map[uint32]*gpuDeviceTelemetry),
	}
}

func (a *gpuTelemetryAccumulator) add(devices []gpuReading) {
	if len(devices) == 0 {
		return
	}
	a.sampleCount++
	for _, r := range devices {
		d, ok := a.byIndex[r.Index]
		if !ok {
			d = &gpuDeviceTelemetry{Index: r.Index, UUID: r.UUID, Name: r.Name}
			a.byIndex[r.Index] = d
			a.order = append(a.order, r.Index)
		}
		if d.UUID == "" && r.UUID != "" {
			d.UUID = r.UUID
		}
		if d.Name == "" && r.Name != "" {
			d.Name = r.Name
		}
		d.SampleCount++
		updateClockStats(r.SMClockMHz, &d.StartSMClockMHz, &d.EndSMClockMHz, &d.MinSMClockMHz, &d.MaxSMClockMHz)
		updateClockStats(r.MemClockMHz, &d.StartMemClockMHz, &d.EndMemClockMHz, &d.MinMemClockMHz, &d.MaxMemClockMHz)
		if r.TemperatureC != nil {
			v := *r.TemperatureC
			if d.PeakTemperatureC == nil || v > *d.PeakTemperatureC {
				d.PeakTemperatureC = uint32Ptr(v)
			}
		}
		if r.PowerMilliwatts != nil {
			v := *r.PowerMilliwatts
			if d.PeakPowerMilliwatts == nil || v > *d.PeakPowerMilliwatts {
				d.PeakPowerMilliwatts = uint32Ptr(v)
			}
		}
		if r.ThrottleReasonsBitmask != nil {
			mask := *r.ThrottleReasonsBitmask
			d.ThrottleReasonsBitmask |= mask
			if _, throttled := decodeThrottleReasons(mask); throttled {
				d.Throttled = true
				d.ThrottleSamples++
			}
		} else if r.Throttled {
			d.Throttled = true
			d.ThrottleSamples++
		}
	}
}

func updateClockStats(val *uint32, start, end, lo, hi **uint32) {
	if val == nil {
		return
	}
	v := *val
	if *start == nil {
		*start = uint32Ptr(v)
	}
	*end = uint32Ptr(v)
	if *lo == nil || v < **lo {
		*lo = uint32Ptr(v)
	}
	if *hi == nil || v > **hi {
		*hi = uint32Ptr(v)
	}
}

func uint32Ptr(v uint32) *uint32 { return &v }

func (a *gpuTelemetryAccumulator) summary() *gpuTelemetrySummary {
	if a == nil || a.sampleCount == 0 || len(a.order) == 0 {
		return nil
	}
	indices := append([]uint32(nil), a.order...)
	sort.Slice(indices, func(i, j int) bool { return indices[i] < indices[j] })

	var unionMask uint64
	var anyThrottled bool
	devices := make([]gpuDeviceTelemetry, 0, len(indices))
	for _, idx := range indices {
		d := *a.byIndex[idx]
		if d.ThrottleReasonsBitmask != 0 {
			reasons, throttled := decodeThrottleReasons(d.ThrottleReasonsBitmask)
			d.ThrottleReasons = reasons
			if throttled {
				d.Throttled = true
			}
		}
		unionMask |= d.ThrottleReasonsBitmask
		if d.Throttled {
			anyThrottled = true
		}
		devices = append(devices, d)
	}
	allReasons, maskThrottled := decodeThrottleReasons(unionMask)
	if maskThrottled {
		anyThrottled = true
	}
	return &gpuTelemetrySummary{
		SampleCount:         a.sampleCount,
		SampleIntervalNanos: a.interval,
		Throttled:           anyThrottled,
		ThrottleReasons:     allReasons,
		Devices:             devices,
	}
}

// attachPhaseGPUTelemetry attaches NVML telemetry summaries to r and any child
// phase receipts. It is a no-op when NVML was unavailable or produced no
// readings.
func attachPhaseGPUTelemetry(r *capturePhaseReceipt, c *edgeClocks) {
	attachPhaseGPUTelemetryWithEdges(r, c, nil)
}

func attachPhaseGPUTelemetryWithEdges(r *capturePhaseReceipt, c *edgeClocks, inheritedEdges []capturePhaseEdge) {
	if r == nil || c == nil {
		return
	}
	edges := r.Edges
	if len(edges) == 0 {
		edges = inheritedEdges
	}
	for i := range r.Phases {
		attachPhaseGPUTelemetryWithEdges(&r.Phases[i], c, edges)
	}
	if s := c.phaseSummary(r.StartTimestamp, r.StopTimestamp, edges); s != nil {
		r.GPUTelemetry = s
	}
}

package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
)

func u64(v uint64) *uint64 { return &v }

func TestDecodeThrottleReasons(t *testing.T) {
	tests := []struct {
		name          string
		mask          uint64
		wantReasons   []string
		wantThrottled bool
	}{
		{
			name:          "none",
			mask:          nvml.ClocksEventReasonNone,
			wantReasons:   nil,
			wantThrottled: false,
		},
		{
			name:          "gpu_idle_benign",
			mask:          nvml.ClocksEventReasonGpuIdle,
			wantReasons:   []string{"gpu_idle"},
			wantThrottled: false,
		},
		{
			name:          "applications_clocks_setting_benign",
			mask:          nvml.ClocksEventReasonApplicationsClocksSetting,
			wantReasons:   []string{"applications_clocks_setting"},
			wantThrottled: false,
		},
		{
			name:          "display_clock_setting_benign",
			mask:          nvml.ClocksEventReasonDisplayClockSetting,
			wantReasons:   []string{"display_clock_setting"},
			wantThrottled: false,
		},
		{
			name:          "sw_power_cap",
			mask:          nvml.ClocksEventReasonSwPowerCap,
			wantReasons:   []string{"sw_power_cap"},
			wantThrottled: true,
		},
		{
			name:          "hw_slowdown",
			mask:          nvml.ClocksThrottleReasonHwSlowdown,
			wantReasons:   []string{"hw_slowdown"},
			wantThrottled: true,
		},
		{
			name:          "sync_boost",
			mask:          nvml.ClocksEventReasonSyncBoost,
			wantReasons:   []string{"sync_boost"},
			wantThrottled: true,
		},
		{
			name:          "sw_thermal_slowdown",
			mask:          nvml.ClocksEventReasonSwThermalSlowdown,
			wantReasons:   []string{"sw_thermal_slowdown"},
			wantThrottled: true,
		},
		{
			name:          "hw_thermal_slowdown",
			mask:          nvml.ClocksThrottleReasonHwThermalSlowdown,
			wantReasons:   []string{"hw_thermal_slowdown"},
			wantThrottled: true,
		},
		{
			name:          "hw_power_brake_slowdown",
			mask:          nvml.ClocksThrottleReasonHwPowerBrakeSlowdown,
			wantReasons:   []string{"hw_power_brake_slowdown"},
			wantThrottled: true,
		},
		{
			name:          "board_limit_and_reliability",
			mask:          nvml.ClocksEventReasonBoardLimit | nvml.ClocksEventReasonReliability,
			wantReasons:   []string{"board_limit", "reliability"},
			wantThrottled: true,
		},
		{
			name:          "gpu_idle_with_sw_power_cap_is_throttled",
			mask:          nvml.ClocksEventReasonGpuIdle | nvml.ClocksEventReasonSwPowerCap,
			wantReasons:   []string{"gpu_idle", "sw_power_cap"},
			wantThrottled: true,
		},
		{
			name:          "unknown_high_bit",
			mask:          1 << 15,
			wantReasons:   []string{"unknown_0x8000"},
			wantThrottled: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotReasons, gotThrottled := decodeThrottleReasons(tt.mask)
			if !reflect.DeepEqual(gotReasons, tt.wantReasons) {
				t.Errorf("decodeThrottleReasons(0x%x) reasons = %v, want %v", tt.mask, gotReasons, tt.wantReasons)
			}
			if gotThrottled != tt.wantThrottled {
				t.Errorf("decodeThrottleReasons(0x%x) throttled = %v, want %v", tt.mask, gotThrottled, tt.wantThrottled)
			}
		})
	}
}

func TestGPUTelemetryAccumulator(t *testing.T) {
	acc := newGPUTelemetryAccumulator(gpuTelemetryPollInterval)
	if got := acc.summary(); got != nil {
		t.Fatalf("empty accumulator summary = %+v, want nil", got)
	}

	// Sample 1: GPU 1 and GPU 0 (out of order to verify deterministic index sort),
	// GPU 0 is gpu_idle (benign), GPU 1 is clean.
	acc.add([]gpuReading{
		{
			Index: 1, UUID: "GPU-1", Name: "GB10",
			SMClockMHz: u32(1800), MemClockMHz: u32(7000),
			TemperatureC: u32(55), PowerMilliwatts: u32(90000),
			ThrottleReasonsBitmask: u64(nvml.ClocksEventReasonNone),
		},
		{
			Index: 0, UUID: "GPU-0", Name: "GB10",
			SMClockMHz: u32(2100), MemClockMHz: u32(8000),
			TemperatureC: u32(60), PowerMilliwatts: u32(110000),
			ThrottleReasonsBitmask: u64(nvml.ClocksEventReasonGpuIdle),
		},
	})

	// Sample 2: GPU 0 hits sw_power_cap and peaks in temp/power; GPU 1 boosts.
	acc.add([]gpuReading{
		{
			Index: 0, UUID: "GPU-0", Name: "GB10",
			SMClockMHz: u32(2450), MemClockMHz: u32(8200),
			TemperatureC: u32(78), PowerMilliwatts: u32(140000),
			ThrottleReasonsBitmask: u64(nvml.ClocksEventReasonSwPowerCap),
		},
		{
			Index: 1, UUID: "GPU-1", Name: "GB10",
			SMClockMHz: u32(2300), MemClockMHz: u32(7500),
			TemperatureC: u32(64), PowerMilliwatts: u32(105000),
			ThrottleReasonsBitmask: u64(nvml.ClocksEventReasonGpuIdle),
		},
	})

	// Sample 3: GPU 0 drops clock under hw_thermal_slowdown; GPU 1 stays unthrottled.
	acc.add([]gpuReading{
		{
			Index: 0, UUID: "GPU-0", Name: "GB10",
			SMClockMHz: u32(1650), MemClockMHz: u32(7900),
			TemperatureC: u32(76), PowerMilliwatts: u32(120000),
			ThrottleReasonsBitmask: u64(nvml.ClocksThrottleReasonHwThermalSlowdown),
		},
		{
			Index: 1, UUID: "GPU-1", Name: "GB10",
			SMClockMHz: u32(2000), MemClockMHz: u32(7200),
			TemperatureC: u32(61), PowerMilliwatts: u32(95000),
			ThrottleReasonsBitmask: u64(nvml.ClocksEventReasonNone),
		},
	})

	s := acc.summary()
	if s == nil {
		t.Fatal("summary = nil, want populated")
	}
	if s.SampleCount != 3 {
		t.Errorf("SampleCount = %d, want 3", s.SampleCount)
	}
	if !s.Throttled {
		t.Error("summary.Throttled = false, want true")
	}
	wantReasons := []string{"gpu_idle", "sw_power_cap", "hw_thermal_slowdown"}
	if !reflect.DeepEqual(s.ThrottleReasons, wantReasons) {
		t.Errorf("summary.ThrottleReasons = %v, want %v", s.ThrottleReasons, wantReasons)
	}
	if len(s.Devices) != 2 || s.Devices[0].Index != 0 || s.Devices[1].Index != 1 {
		t.Fatalf("devices = %+v, want sorted indices [0, 1]", s.Devices)
	}

	d0 := s.Devices[0]
	if *d0.StartSMClockMHz != 2100 || *d0.EndSMClockMHz != 1650 || *d0.MinSMClockMHz != 1650 || *d0.MaxSMClockMHz != 2450 {
		t.Errorf("GPU 0 SM clocks = start:%d end:%d min:%d max:%d, want 2100/1650/1650/2450",
			*d0.StartSMClockMHz, *d0.EndSMClockMHz, *d0.MinSMClockMHz, *d0.MaxSMClockMHz)
	}
	if *d0.PeakTemperatureC != 78 || *d0.PeakPowerMilliwatts != 140000 {
		t.Errorf("GPU 0 peaks = temp:%d power:%d, want 78/140000", *d0.PeakTemperatureC, *d0.PeakPowerMilliwatts)
	}
	if !d0.Throttled || d0.ThrottleSamples != 2 {
		t.Errorf("GPU 0 throttled=%v samples=%d, want true/2", d0.Throttled, d0.ThrottleSamples)
	}

	d1 := s.Devices[1]
	if d1.Throttled {
		t.Errorf("GPU 1 throttled = true (reasons=%v), want false (gpu_idle is benign)", d1.ThrottleReasons)
	}
	if !reflect.DeepEqual(d1.ThrottleReasons, []string{"gpu_idle"}) {
		t.Errorf("GPU 1 reasons = %v, want [gpu_idle]", d1.ThrottleReasons)
	}
	if *d1.MinSMClockMHz != 1800 || *d1.MaxSMClockMHz != 2300 || *d1.StartSMClockMHz != 1800 || *d1.EndSMClockMHz != 2000 {
		t.Errorf("GPU 1 SM clocks = start:%d end:%d min:%d max:%d, want 1800/2000/1800/2300",
			*d1.StartSMClockMHz, *d1.EndSMClockMHz, *d1.MinSMClockMHz, *d1.MaxSMClockMHz)
	}
}

func TestEdgeClocksPeriodicSamplingAndFallback(t *testing.T) {
	t.Run("unavailable_nvml_omitted_in_json", func(t *testing.T) {
		c := openEdgeClocks(func() (func() []gpuReading, func(), error) {
			return nil, nil, errors.New("nvml init: libnvidia-ml.so.1 not found")
		})
		c.watchPeriodic()
		if c.watching {
			t.Fatal("watchPeriodic started goroutine when NVML is unavailable")
		}
		c.finish()
		if s := c.summary(); s != nil {
			t.Fatalf("summary = %+v, want nil when unavailable", s)
		}
		pr := &capturePhaseReceipt{Status: "MEASURED", StartTimestamp: 10, StopTimestamp: 20}
		attachPhaseGPUTelemetry(pr, c)
		if pr.GPUTelemetry != nil {
			t.Fatalf("phase_receipt.GPUTelemetry = %+v, want nil when unavailable", pr.GPUTelemetry)
		}
		rawStatus, err := json.Marshal(captureStatus{captureResult: captureResult{PhaseReceipt: pr}})
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(rawStatus), "gpu_telemetry") {
			t.Errorf("capture-status.json contains gpu_telemetry when unavailable: %s", rawStatus)
		}
	})

	t.Run("periodic_ticks_and_phase_slice", func(t *testing.T) {
		var calls atomic.Int32
		c := openEdgeClocks(func() (func() []gpuReading, func(), error) {
			return func() []gpuReading {
				n := calls.Add(1)
				sm := uint32(1500 + 100*n)
				mask := nvml.ClocksEventReasonGpuIdle
				if n >= 3 {
					mask = nvml.ClocksEventReasonSwPowerCap
				}
				reasons, throttled := decodeThrottleReasons(mask)
				return []gpuReading{{
					Index:                  0,
					UUID:                   "GPU-periodic",
					Name:                   "GB10",
					SMClockMHz:             u32(sm),
					MemClockMHz:            u32(8000),
					TemperatureC:           u32(50 + uint32(n)),
					PowerMilliwatts:        u32(80000 + 5000*uint32(n)),
					ThrottleReasonsBitmask: u64(mask),
					ThrottleReasons:        reasons,
					Throttled:              throttled,
				}}
			}, func() {}, nil
		})
		c.periodicInterval = 10 * time.Millisecond
		c.watchPeriodic()
		time.Sleep(45 * time.Millisecond)
		c.finish()

		s := c.summary()
		if s == nil {
			t.Fatal("summary = nil, want periodic samples")
		}
		if s.SampleCount < 3 {
			t.Fatalf("SampleCount = %d, want >= 3 (start + ticks + end)", s.SampleCount)
		}
		if !s.Throttled {
			t.Errorf("summary.Throttled = false, want true")
		}
		if len(s.Devices) != 1 || *s.Devices[0].MaxSMClockMHz <= *s.Devices[0].StartSMClockMHz {
			t.Errorf("devices = %+v, want rising SM clock", s.Devices)
		}
	})

	t.Run("bounded_timeline_memory", func(t *testing.T) {
		c := &edgeClocks{
			periodicInterval: gpuTelemetryPollInterval,
			telemetry:        newGPUTelemetryAccumulator(gpuTelemetryPollInterval),
		}
		reading := []gpuReading{{Index: 0, SMClockMHz: u32(2000)}}
		for i := range maxPeriodicTelemetrySamples + 50 {
			c.recordDevices(uint64(i+1), reading)
		}
		if len(c.timeline) != maxPeriodicTelemetrySamples {
			t.Errorf("timeline len = %d, want capped at %d", len(c.timeline), maxPeriodicTelemetrySamples)
		}
		if s := c.summary(); s == nil || s.SampleCount != maxPeriodicTelemetrySamples+50 {
			t.Errorf("summary SampleCount = %+v, want %d", s, maxPeriodicTelemetrySamples+50)
		}
	})
}

func TestCaptureNVMLTelemetryInStatusAndPhaseReceipt(t *testing.T) {
	target := stubAgentTarget(t)
	var reads atomic.Int32
	opener := gpuOpener(func() (func() []gpuReading, func(), error) {
		return func() []gpuReading {
			n := reads.Add(1)
			mask := nvml.ClocksEventReasonGpuIdle
			if n == 2 {
				mask = nvml.ClocksEventReasonSwPowerCap
			}
			reasons, throttled := decodeThrottleReasons(mask)
			return []gpuReading{{
				Index:                  0,
				UUID:                   "GPU-gb10",
				Name:                   "NVIDIA GB10",
				SMClockMHz:             u32(2000 + uint32(n)*100),
				MemClockMHz:            u32(8000),
				TemperatureC:           u32(60 + uint32(n)),
				PowerMilliwatts:        u32(100000 + uint32(n)*1000),
				ThrottleReasonsBitmask: u64(mask),
				ThrottleReasons:        reasons,
				Throttled:              throttled,
			}}
		}, func() {}, nil
	})
	result, err := runCapture(context.Background(), captureOptions{
		command:      []string{target, "capture-range", "1", "4", "0", "0", "2"},
		Env:          []string{"PATH=" + os.Getenv("PATH")},
		NoInject:     true,
		CaptureRange: captureRangeProfilerAPI,
		Stdout:       io.Discard,
		openGPU:      opener,
		DrainTimeout: time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.GPUTelemetry == nil {
		t.Fatal("result.GPUTelemetry = nil, want summary")
	}
	if !result.GPUTelemetry.Throttled {
		t.Errorf("result.GPUTelemetry.Throttled = false, want true (reasons=%v)", result.GPUTelemetry.ThrottleReasons)
	}
	if result.PhaseReceipt == nil || result.PhaseReceipt.GPUTelemetry == nil {
		t.Fatalf("result.PhaseReceipt.GPUTelemetry = %+v, want summary", result.PhaseReceipt)
	}

	// Verify capture-status.json round-trips cleanly.
	compact := compactCaptureStatus(result)
	data, err := json.Marshal(compact)
	if err != nil {
		t.Fatal(err)
	}
	var decoded struct {
		GPUTelemetry *gpuTelemetrySummary `json:"gpu_telemetry"`
		PhaseReceipt *capturePhaseReceipt `json:"phase_receipt"`
	}
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatal(err)
	}
	if decoded.GPUTelemetry == nil || len(decoded.GPUTelemetry.Devices) != 1 {
		t.Fatalf("decoded capture-status gpu_telemetry = %+v, want 1 device", decoded.GPUTelemetry)
	}
	if decoded.PhaseReceipt == nil || decoded.PhaseReceipt.GPUTelemetry == nil {
		t.Fatalf("decoded phase_receipt.gpu_telemetry = %+v, want summary", decoded.PhaseReceipt)
	}
}

package main

import (
	"bytes"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/nvtelemetry"
)

// steadyGPU is an NVML device at a fixed state.
type steadyGPU struct{}

func (steadyGPU) Temperature(nvml.TemperatureSensors) (uint32, error) { return 60, nil }
func (steadyGPU) ClockInfo(nvml.ClockType) (uint32, error)            { return 1890, nil }
func (steadyGPU) PowerUsage() (uint32, error)                         { return 70000, nil }
func (steadyGPU) UtilizationRates() (nvml.Utilization, error)         { return nvml.Utilization{Gpu: 99}, nil }
func (steadyGPU) MemoryInfo() (nvml.MemoryV2, error)                  { return nvml.MemoryV2{}, nvml.ErrNotSupported }
func (steadyGPU) CurrentClocksEventReasons() (uint64, error)          { return 0, nil }

// TestGPUMonitorGroups serves 2500 steps of 10 ms and checks that step
// spans get windows of 10 steps (100 ms), never of one, and that the log
// gets a GPU_TELEMETRY line for each 10 s of steps.
func TestGPUMonitorGroups(t *testing.T) {
	clock := nvtelemetry.NewFakeClock(0, 0)
	var log bytes.Buffer
	g := newGPUMonitor(nvtelemetry.NewMonitor(steadyGPU{}, nvtelemetry.MonitorConfig{Clock: clock, Period: 20 * time.Millisecond}), "", &log)
	defer g.close()
	var windows, steps int
	for range 2500 {
		clock.Advance(10 * time.Millisecond)
		g.step()
		if attrs, ok := g.spanWindow(); ok {
			windows++
			if n := attrs["gpu.telemetry.steps"]; n != 10 {
				t.Fatalf("window of %v steps, want 10", n)
			}
			steps += 10
		}
	}
	if windows != 250 || steps != 2500 {
		t.Errorf("%d windows over %d steps, want 250 over 2500", windows, steps)
	}
	lines := strings.Split(strings.TrimSpace(log.String()), "\n")
	if len(lines) != 2 || !strings.HasPrefix(lines[0], "GPU_TELEMETRY ") || !strings.Contains(lines[0], "gpu.telemetry.steps=1000") {
		t.Errorf("log:\n%s\nwant 2 GPU_TELEMETRY lines of 1000 steps", log.String())
	}
	if a := g.sessionAttrs(); a["gpu.telemetry.period_ms"] != 20.0 || a["gpu.telemetry.unavailable"] != nil {
		t.Errorf("sessionAttrs() = %v", a)
	}
}

// TestGPUMonitorUnavailable checks that with no Monitor the session says
// why, steps record nothing, and a nil monitor (telemetry off) is inert.
func TestGPUMonitorUnavailable(t *testing.T) {
	var log bytes.Buffer
	g := openGPUMonitor("", errors.New("test PCI bus unavailable"), &log)
	g.step()
	if _, ok := g.spanWindow(); ok {
		t.Error("window with no Monitor")
	}
	if r, _ := g.sessionAttrs()["gpu.telemetry.unavailable"].(string); r == "" {
		t.Errorf("sessionAttrs() = %v, want gpu.telemetry.unavailable", g.sessionAttrs())
	}
	if err := g.close(); err != nil || log.Len() != 0 {
		t.Errorf("close: %v; log %q", err, log.String())
	}
	var off *gpuMonitor
	off.step()
	if _, ok := off.spanWindow(); ok || off.sessionAttrs() != nil || off.close() != nil {
		t.Error("nil gpuMonitor did something")
	}
}

func TestGPUMonitorUnavailableDiagnostic(t *testing.T) {
	var out bytes.Buffer
	g := openGPUMonitor("", errors.New("test PCI unavailable"), &out)
	g.reportUnavailable()
	g.step()
	if err := g.close(); err != nil {
		t.Fatal(err)
	}
	if strings.Count(out.String(), "\n") != 1 || !strings.Contains(out.String(), "gpu telemetry unavailable: pci bus id: test PCI unavailable") {
		t.Fatalf("missing startup diagnostic: %q", out.String())
	}
	var off *gpuMonitor
	off.reportUnavailable()
}

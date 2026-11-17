package main

import (
	"bytes"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

// fakeGPU is an NVML device at a fixed state.
type fakeGPU struct{}

func (fakeGPU) Temperature(nvml.TemperatureSensors) (uint32, error) { return 60, nil }
func (fakeGPU) ClockInfo(nvml.ClockType) (uint32, error)            { return 1890, nil }
func (fakeGPU) PowerUsage() (uint32, error)                         { return 70000, nil }
func (fakeGPU) UtilizationRates() (nvml.Utilization, error)         { return nvml.Utilization{Gpu: 99}, nil }
func (fakeGPU) MemoryInfoV2() (nvml.MemoryV2, error)                { return nvml.MemoryV2{}, nvml.ErrNotSupported }
func (fakeGPU) CurrentClocksEventReasons() (uint64, error) {
	return nvml.ClocksEventReasonSwPowerCap, nil
}

// TestGPUTelemetryGroups runs 25 decode steps of 10 ms through
// telemetryTracer and checks that windows close every 10 steps (100 ms,
// five 20 ms periods), never on a single step, and that the session
// window covers the run.
func TestGPUTelemetryGroups(t *testing.T) {
	clock := telemetry.NewFakeClock(0, 0)
	g := &gpuTelemetry{m: telemetry.NewMonitor(fakeGPU{}, telemetry.MonitorConfig{Clock: clock, Period: 20 * time.Millisecond})}
	t.Cleanup(func() {
		if err := g.close(); err != nil {
			t.Error(err)
		}
	})
	tr := telemetryTracer{g}
	prefill, decode := traceSteps(tr, 1, func(tok int32, _ int) (int32, error) { return tok, nil },
		func(_ int, tok int32, _ int) (int32, error) { clock.Advance(10 * time.Millisecond); return tok, nil })
	if _, err := prefill(1, 0); err != nil {
		t.Fatal(err)
	}
	var closed []int
	for step := range 25 {
		if _, err := decode(step, 1, 1+step); err != nil {
			t.Fatal(err)
		}
		if attrs, ok := g.window(); ok {
			closed = append(closed, attrs["gpu.telemetry.steps"].(int))
		}
	}
	if len(closed) != 2 || closed[0] != 10 || closed[1] != 10 {
		t.Errorf("windows of %v steps, want [10 10]", closed)
	}
	s := g.session()
	if s["gpu.telemetry.unavailable"] != nil || s["gpu.telemetry.samples"] == nil {
		t.Errorf("session attrs %v, want samples and no unavailable", s)
	}
	line := telemetryLine(s)
	if !strings.HasPrefix(line, "GPU_TELEMETRY ") || !strings.Contains(line, " gpu.telemetry.samples=") {
		t.Errorf("telemetryLine = %q", line)
	}
}

// TestGPUTelemetryUnavailable checks that telemetry with no Monitor says
// why on the session and closes no window.
func TestGPUTelemetryUnavailable(t *testing.T) {
	g := &gpuTelemetry{reason: "nvml init: no library"}
	g.begin()
	g.step()
	if _, ok := g.window(); ok {
		t.Error("window from telemetry with no Monitor")
	}
	if got := g.session()["gpu.telemetry.unavailable"]; got != "nvml init: no library" {
		t.Errorf("gpu.telemetry.unavailable = %v", got)
	}
	if err := g.close(); err != nil {
		t.Error(err)
	}
}

// TestEgraphIKETTelemetryAttrs checks that a step group's window lands on
// the step span that closed it, and the run's on the session span, and
// that both pass the OTLP export.
func TestEgraphIKETTelemetryAttrs(t *testing.T) {
	cfg := llama32_1B
	eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, "L4"), Attn: true, AttnSplits: -1, IKET: true})
	ik := eg.ik
	ik.traceID = egraphSpanID("test", "trace", 0)
	for step := range 3 {
		ts, err := ik.timings(eg, fakeStepBuffers(t, eg, func(int) uint64 { return 3000 }))
		if err != nil {
			t.Fatal(err)
		}
		spans := ik.spans(eg, step, 9+step, ts)
		if err := ik.keep(step, spans[:1], spans[1:], egraphStepTimes{}); err != nil {
			t.Fatal(err)
		}
		if step == 2 {
			ik.annotateStep(step, map[string]any{"gpu.telemetry.steps": 3, "gpu.sm_clock_mhz.min": int64(1890)})
		}
	}
	ik.annotateStep(0, map[string]any{"gpu.telemetry.steps": 99}) // not the last step: ignored
	ik.sessionAttrs = map[string]any{"gpu.telemetry.samples": int64(4), "gpu.sm_clock_mhz.min": int64(1890)}
	var out bytes.Buffer
	if _, _, err := ik.write(&out, &cfg); err != nil {
		t.Fatal(err)
	}
	spans, _, err := ik.export(&cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range spans {
		switch {
		case s.ParentID == "":
			if s.Attrs["gpu.telemetry.samples"] != int64(4) {
				t.Errorf("session gpu.telemetry.samples = %v", s.Attrs["gpu.telemetry.samples"])
			}
		case s.Attrs["span_kind"] == cudaprof.SpanKindStep:
			want := any(nil)
			if s.Attrs["step.index"] == 2 {
				want = 3
			}
			if got := s.Attrs["gpu.telemetry.steps"]; got != want {
				t.Errorf("step %v: gpu.telemetry.steps = %v, want %v", s.Attrs["step.index"], got, want)
			}
		}
	}
}

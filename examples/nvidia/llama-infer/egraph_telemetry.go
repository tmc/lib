package main

import (
	"flag"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nvtelemetry"
)

var telemetryFlag = flag.Bool("telemetry", false, "sample the GPU's SM clock, temperature and clocks-event reasons through NVML during the measured run and report them on a GPU_TELEMETRY line and the IKET session span (every -trace-mode but off turns it on)")

// A gpuTelemetry samples the GPU through NVML while the measured run goes,
// for the run as a whole and for groups of decode steps: a decode step is
// shorter than the sampling period, so its own window is usually empty
// ([nvtelemetry.StepGroups]). With no Monitor, telemetry is unavailable
// for the reason recorded, and the run goes on without it.
type gpuTelemetry struct {
	m      *nvtelemetry.Monitor
	reason string
	start  int64
	groups *nvtelemetry.StepGroups
}

// openGPUTelemetry starts sampling dev, which it finds in NVML by its PCI
// bus ID. Without NVML, as on macOS, or without the device, it returns a
// gpuTelemetry that reports why.
func openGPUTelemetry(dev *cuda.Device) *gpuTelemetry {
	bus, err := dev.Raw().PCIBusId()
	if err != nil {
		return &gpuTelemetry{reason: fmt.Sprintf("pci bus id: %v", err)}
	}
	m, err := nvtelemetry.OpenMonitorPCI(bus, nvtelemetry.MonitorConfig{})
	if err != nil {
		return &gpuTelemetry{reason: err.Error()}
	}
	return &gpuTelemetry{m: m}
}

// begin starts the measured run's window and its first step group, once.
func (g *gpuTelemetry) begin() {
	if g.m == nil || g.groups != nil {
		return
	}
	g.start = g.m.Now()
	g.groups = g.m.StepGroups(0)
}

// step counts a decode step that ended now.
func (g *gpuTelemetry) step() {
	if g.groups != nil {
		g.groups.Step()
	}
}

// window returns the attributes of the window of the decode steps since
// the last window, ending now, once they span enough to hold samples,
// with gpu.telemetry.steps their number.
func (g *gpuTelemetry) window() (map[string]any, bool) {
	if g.groups == nil {
		return nil, false
	}
	w, n, ok := g.groups.Window()
	if !ok {
		return nil, false
	}
	attrs := w.Attrs()
	attrs["gpu.telemetry.steps"] = n
	return attrs, true
}

// session returns the attributes of the measured run's window so far, or
// gpu.telemetry.unavailable with the reason there is none.
func (g *gpuTelemetry) session() map[string]any {
	if g.m == nil {
		return map[string]any{"gpu.telemetry.unavailable": g.reason}
	}
	if g.groups == nil {
		return map[string]any{"gpu.telemetry.unavailable": nvtelemetry.ReasonNoSamples}
	}
	return g.m.Window(g.start, g.m.Now()).Attrs()
}

// close stops sampling.
func (g *gpuTelemetry) close() error {
	if g.m == nil {
		return nil
	}
	return g.m.Close()
}

// telemetryLine formats attrs as a GPU_TELEMETRY line, keys sorted.
func telemetryLine(attrs map[string]any) string {
	var b strings.Builder
	b.WriteString("GPU_TELEMETRY")
	for _, k := range slices.Sorted(maps.Keys(attrs)) {
		v := fmt.Sprint(attrs[k])
		if strings.ContainsAny(v, " \t") {
			v = fmt.Sprintf("%q", v)
		}
		fmt.Fprintf(&b, " %s=%s", k, v)
	}
	return b.String()
}

// telemetryTracer counts decode steps for telemetry when nothing else
// traces them.
type telemetryTracer struct{ g *gpuTelemetry }

func (t telemetryTracer) prefillBegin()          { t.g.begin() }
func (t telemetryTracer) prefillEnd(int)         {}
func (t telemetryTracer) beginStep(int) error    { t.g.begin(); return nil }
func (t telemetryTracer) endStep(int, int) error { t.g.step(); return nil }

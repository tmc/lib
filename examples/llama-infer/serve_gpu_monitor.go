package main

import (
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/nvtelemetry"
)

// gpuTelemetryLogEvery is the shortest window a GPU_TELEMETRY server log
// line covers.
const gpuTelemetryLogEvery = 10 * time.Second

// A gpuMonitor samples the serving GPU through NVML. A server's
// session never ends, and its session span is written with its first
// traced step, so its windows are of groups of steps: those of at least
// five sampling periods ([nvtelemetry.StepGroups]) go on the traced step
// span that closes them, and those of at least gpuTelemetryLogEvery on
// a GPU_TELEMETRY line in the server log, in every mode. With no Monitor,
// telemetry is unavailable for the reason recorded, and serving goes on.
type gpuMonitor struct {
	m      *nvtelemetry.Monitor
	reason string
	spans  *nvtelemetry.StepGroups
	log    *nvtelemetry.StepGroups
	out    io.Writer
}

// newGPUMonitor returns telemetry from m, or, if m is nil, telemetry
// unavailable for reason. Log lines go to out.
func newGPUMonitor(m *nvtelemetry.Monitor, reason string, out io.Writer) *gpuMonitor {
	t := &gpuMonitor{m: m, reason: reason, out: out}
	if m != nil {
		t.spans = m.StepGroups(0)
		t.log = m.StepGroups(gpuTelemetryLogEvery)
	}
	return t
}

// openGPUMonitor starts sampling the GPU at PCI bus ID busID, or
// returns telemetry unavailable for the reason it cannot.
func openGPUMonitor(busID string, busErr error, out io.Writer) *gpuMonitor {
	if busErr != nil {
		return newGPUMonitor(nil, fmt.Sprintf("pci bus id: %v", busErr), out)
	}
	m, err := nvtelemetry.OpenMonitorPCI(busID, nvtelemetry.MonitorConfig{})
	if err != nil {
		return newGPUMonitor(nil, err.Error(), out)
	}
	return newGPUMonitor(m, "", out)
}

// step counts a serve step that ended now, and logs the window of the
// steps since the last line once it spans gpuTelemetryLogEvery.
func (t *gpuMonitor) step() {
	if t == nil || t.m == nil {
		return
	}
	t.spans.Step()
	t.log.Step()
	if w, n, ok := t.log.Window(); ok && t.out != nil {
		attrs := w.Attrs()
		attrs["gpu.telemetry.steps"] = n
		fmt.Fprintln(t.out, gpuTelemetryLine(attrs))
	}
}

// spanWindow returns the attributes of the window of the steps since the
// last one, with gpu.telemetry.steps their number, once they span enough
// to hold samples.
func (t *gpuMonitor) spanWindow() (map[string]any, bool) {
	if t == nil || t.m == nil {
		return nil, false
	}
	w, n, ok := t.spans.Window()
	if !ok {
		return nil, false
	}
	attrs := w.Attrs()
	attrs["gpu.telemetry.steps"] = n
	return attrs, true
}

// sessionAttrs returns the attributes of the session span: the sampling
// period, or gpu.telemetry.unavailable with the reason there is none.
func (t *gpuMonitor) sessionAttrs() map[string]any {
	switch {
	case t == nil:
		return nil
	case t.m == nil:
		return map[string]any{"gpu.telemetry.unavailable": t.reason}
	}
	return map[string]any{"gpu.telemetry.period_ms": float64(t.m.Stats().Period) / float64(time.Millisecond)}
}

// close stops sampling.
func (t *gpuMonitor) close() error {
	if t == nil || t.m == nil {
		return nil
	}
	return t.m.Close()
}

// gpuTelemetryLine formats attrs as a GPU_TELEMETRY line, keys sorted.
func gpuTelemetryLine(attrs map[string]any) string {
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

// reportUnavailable records the startup diagnostic even when the mode emits no
// session span. The backend calls it once after opening the monitor.
func (t *gpuMonitor) reportUnavailable() {
	if t != nil && t.reason != "" && t.out != nil {
		fmt.Fprintf(t.out, "llama-infer: gpu telemetry unavailable: %s\n", t.reason)
	}
}

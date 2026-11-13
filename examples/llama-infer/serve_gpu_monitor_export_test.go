//go:build !tpu

package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/nvtelemetry"
)

// Count every completed step as the backend does, then exercise the production
// export path. A window must include skipped steps, not only selected exports.
func TestServeTelemetryExportIncludesUntracedSteps(t *testing.T) {
	out := filepath.Join(t.TempDir(), "trace.jsonl")
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"trace.mode": "iket-kernel", "trace.sample": "every:4", "trace.out": out}})
	if err != nil {
		t.Fatal(err)
	}
	clock := nvtelemetry.NewFakeClock(0, 0)
	monitor := newGPUMonitor(nvtelemetry.NewMonitor(steadyGPU{}, nvtelemetry.MonitorConfig{Clock: clock, Period: 20 * time.Millisecond}), "", nil)
	defer monitor.close()
	s := &serveStep{runtimeSnapshot: m.Snapshot(), telemetry: monitor, serveShared: serveShared{cfg: ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256}, layers: make([]serveLayer, 1)}}
	sh := serveShape{rows: 1, outputs: 1, singles: 1}
	tr := syntheticServeTrace(s, sh)
	s.iket = &serveIKET{traceID: cudaotlp.DeterministicTraceID("telemetry"), sessionSpanID: cudaotlp.DeterministicSpanID("telemetry"), otlpOut: out, probes: &serveProbeOps{set: func(driver.DevicePtr) error { return nil }, reset: func(*cuda.Stream) error { return nil }, drain: func(string) (*iket.Trace, error) { return tr, nil }}}
	for i := 0; i < 17; i++ {
		s.traceStepID = uint64(i)
		s.traceSelectionValid = false
		if _, err := s.iket.beginStep(m.Snapshot(), uint64(i), nil); err != nil {
			t.Fatal(err)
		}
		clock.Advance(10 * time.Millisecond)
		s.finishServeTraceStep(context.Background(), sh, 1, nil)
		if err := s.exportStepOTLP(context.Background(), sh, 1, false); err != nil {
			t.Fatal(err)
		}
	}
	f, err := os.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	spans, err := cudaotlp.ReadSpansJSONL(f)
	if err != nil {
		t.Fatal(err)
	}
	windows, session := 0, false
	for _, span := range spans {
		if span.Attrs["gpu.telemetry.period_ms"] != nil {
			session = true
		}
		if n := span.Attrs["gpu.telemetry.steps"]; n != nil {
			windows++
			if fmt.Sprint(n) != "13" {
				t.Fatalf("window contains%v steps, want13 including untraced", n)
			}
		}
	}
	if windows != 1 || !session {
		t.Fatalf("windows%d session%v", windows, session)
	}
}

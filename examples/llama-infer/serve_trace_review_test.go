//go:build !tpu

package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

func TestServeTraceLegacyPause(t *testing.T) {
	snapshot := *defaultServeSettingsSnapshot()
	snapshot.Tracing.IKETOTLPOut = "trace.jsonl"
	snapshot.Tracing.IKETEnabled = false
	if err := snapshot.Validate(); err != nil {
		t.Fatal(err)
	}
	s := &serveStep{runtimeSnapshot: &snapshot}
	if s.tracingSettings().IKETEnabled {
		t.Fatal("configured output defeated pause")
	}
	snapshot.Tracing.IKETEnabled = true
	if !s.tracingSettings().IKETEnabled {
		t.Fatal("resume did not enable tracing")
	}
}

func TestServeTraceLegacyBaselineTail(t *testing.T) {
	out := filepath.Join(t.TempDir(), "trace.jsonl")
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"trace.iket_enabled": true, "trace.iket_otlp_out": out, "trace.baseline_sample_one_in_n": 3, "trace.tail_ttft_threshold_ms": float64(1)}})
	if err != nil {
		t.Fatal(err)
	}
	s := &serveStep{runtimeSnapshot: m.Snapshot(), serveShared: serveShared{cfg: ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256}, layers: make([]serveLayer, 1)}}
	sh := serveShape{rows: 1, outputs: 1, singles: 1}
	tr := syntheticServeTrace(s, sh)
	resets, drains, parks := 0, 0, 0
	s.iket = &serveIKET{traceID: cudaprof.DeterministicTraceID("baseline-tail"), sessionSpanID: cudaprof.DeterministicSpanID("baseline-tail"), otlpOut: out, probes: &serveProbeOps{
		set: func(driver.DevicePtr) error { parks++; return nil }, reset: func(*cuda.Stream) error { resets++; return nil }, drain: func(string) (*iket.Trace, error) { drains++; return tr, nil },
	}}
	s.traceTTFTStart = time.Now().Add(-time.Hour)
	const steps = 6
	for i := 1; i <= steps; i++ {
		s.traceStepID = uint64(i)
		s.traceSelectionValid = false
		if selected, err := s.iket.beginStep(m.Snapshot(), uint64(i), nil); err != nil || !selected {
			t.Fatalf("tail step parked: %v %v", selected, err)
		}
		if err := s.exportStepOTLP(context.Background(), sh, 1, false); err != nil {
			t.Fatal(err)
		}
	}
	if resets != steps || drains != steps || parks != 0 {
		t.Fatalf("reset%d drain%d park%d", resets, drains, parks)
	}
	f, err := os.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	spans, err := cudaprof.ReadSpansJSONL(f)
	if err != nil {
		t.Fatal(err)
	}
	count := 0
	for _, span := range spans {
		if fmt.Sprint(span.Attrs["SampleRate"]) != "1" || span.Attrs["trace.selection_reason"] != "tail" {
			t.Fatalf("tail rate lost: %v", span.Attrs)
		}
		if span.Attrs["span_kind"] == "step" {
			count++
		}
	}
	if count != steps {
		t.Fatalf("exported%d of%d forced steps", count, steps)
	}
}

func TestServeTraceLegacySelectionPhase(t *testing.T) {
	for _, tc := range []struct {
		name                     string
		baseline, budget, events int
	}{
		{"baseline", 3, 0, 1}, {"continuous target", 1, 2, 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			snapshot := *defaultServeSettingsSnapshot()
			snapshot.Tracing.BaselineSampleOneInN = tc.baseline
			snapshot.Tracing.ContinuousEventsPerMinute = tc.budget
			for _, step := range []uint64{1, 3} {
				s := &serveStep{iket: &serveIKET{selectionSet: true, earlyRate: 1, sampleIndex: 0}}
				keep, _, _ := s.selectServeTraceStep(&snapshot, step, time.Unix(30, 0), 0, 0, tc.events)
				if keep != (step == 3) {
					t.Fatalf("main stepID phase changed: step%d keep%v", step, keep)
				}
			}
		})
	}
}

func TestServeTraceRequestSubstageBuild(t *testing.T) {
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"trace.mode": "iket-kernel", "trace.sample": "request", "trace.out": t.TempDir()}})
	if err != nil {
		t.Fatal(err)
	}
	compiled := serveIKETCompileSubStages(m.Snapshot())
	opts, ok := parseRequestTraceOptions("iket=sub")
	if !ok || !opts.SubStages {
		t.Fatal("header control invalid")
	}
	if !compiled {
		t.Fatal("request substages were compiled out")
	}
	flags, err := nvrtc.CompileFlags(serveKernelOptions(nvrtc.WithPhysicalArch(8, 9), false, !compiled)...)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(strings.Join(flags, " "), "SERVE_IKET_NO_SUBSTAGES") {
		t.Fatal(flags)
	}
	next := *m.Snapshot()
	next.Tracing.Mode = ""
	next.Tracing.Sample = ""
	next.Tracing.Out = ""
	next.Tracing.RequestsEnabled = true
	next.Tracing.IKETOptions = "level=kernel"
	s := &serveStep{iketNoSubStages: true}
	if err := s.validateTracingSettings(&next); err == nil {
		t.Fatal("live request activation accepted absent substages")
	}
}

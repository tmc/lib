//go:build !tpu

package main

import (
	"context"
	"errors"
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
)

func syntheticServeTrace(step *serveStep, sh serveShape) *iket.Trace {
	tr := &iket.Trace{LocationTable: []iket.Location{{CTAID: [3]int{0, 0, 0}, WarpID: 0}}}
	var ranges []iket.Range
	for i, op := range step.expectedStepOps(sh) {
		if op.isGEMM {
			continue
		}
		idx := len(tr.StringTable)
		tr.StringTable = append(tr.StringTable, op.coarseStage)
		ranges = append(ranges, iket.Range{RangeID: i, RangeNameIdx: idx, WarpLocIdxs: []int{0}, StartTs: uint64(1000 + i*1000), EndTs: uint64(1100 + i*1000), RangeType: iket.RangePushPop})
	}
	tr.Launches = []iket.Launch{{KernelName: "llama_serve_step", Ranges: ranges}}
	return tr
}

func TestServeTraceParkingAndRates(t *testing.T) {
	for _, tc := range []struct {
		mode, sample          string
		baseline, early, rate int
	}{
		{"iket-kernel", "every:4", 2, 4, 8}, {"iket-stage", "all", 3, 1, 3}, {"iket-warps", "every:2", 3, 2, 6},
	} {
		t.Run(tc.mode+tc.sample, func(t *testing.T) {
			out := filepath.Join(t.TempDir(), "trace.jsonl")
			m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"trace.mode": tc.mode, "trace.sample": tc.sample, "trace.out": out, "trace.baseline_sample_one_in_n": tc.baseline}})
			if err != nil {
				t.Fatal(err)
			}
			s := &serveStep{runtimeSnapshot: m.Snapshot(), serveShared: serveShared{cfg: ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256}, layers: make([]serveLayer, 1)}}
			sh := serveShape{rows: 1, outputs: 1, singles: 1}
			trace := syntheticServeTrace(s, sh)
			resets, parks, drains := 0, 0, 0
			s.iket = &serveIKET{traceID: cudaotlp.DeterministicTraceID("parking"), sessionSpanID: cudaotlp.DeterministicSpanID("parking"), otlpOut: out, probes: &serveProbeOps{
				set: func(ptr driver.DevicePtr) error {
					if ptr != 0 {
						t.Fatal("unselected step did not park")
					}
					parks++
					return nil
				},
				reset: func(*cuda.Stream) error { resets++; return nil },
				drain: func(string) (*iket.Trace, error) { drains++; return trace, nil },
			}}
			const steps = 17
			for i := 0; i < steps; i++ {
				s.traceStepID = uint64(i)
				s.traceSelectionValid = false
				selected, err := s.iket.beginStep(m.Snapshot(), uint64(i), nil)
				if err != nil {
					t.Fatal(err)
				}
				if selected != (i%tc.early == 0) {
					t.Fatalf("step%d selected=%v", i, selected)
				}
				if err := s.exportStepOTLP(context.Background(), sh, 1, false); err != nil {
					t.Fatal(err)
				}
			}
			want := (steps + tc.early - 1) / tc.early
			if resets != want || drains != want || parks != steps-want {
				t.Fatalf("reset=%d drain(sync)=%d park=%d want%d/%d/%d", resets, drains, parks, want, want, steps-want)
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
			if len(spans) == 0 {
				t.Fatal("no spans")
			}
			exported := 0
			for _, span := range spans {
				if span.Attrs["span_kind"] == "step" {
					exported++
				}
				if fmt.Sprint(span.Attrs["SampleRate"]) != fmt.Sprint(tc.rate) {
					t.Fatalf("rate clobbered: %v", span.Attrs)
				}
			}
			if exported != (steps+tc.rate-1)/tc.rate {
				t.Fatalf("exported%d want%d", exported, (steps+tc.rate-1)/tc.rate)
			}
			if _, err := cudaotlp.InspectExport(spans); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestServeTraceCompiledSubstagesTransition(t *testing.T) {
	snapshot := *defaultServeSettingsSnapshot()
	s := &serveStep{iketNoSubStages: true}
	snapshot.Tracing.IKETOptions = "level=exemplar"
	if err := s.validateTracingSettings(&snapshot); err == nil {
		t.Fatal("accepted substages absent from kernel build")
	}
	snapshot.Tracing.IKETOptions = "level=kernel"
	if err := s.validateTracingSettings(&snapshot); err != nil {
		t.Fatal(err)
	}
}

func TestServeTraceDownstreamRateProduct(t *testing.T) {
	snapshot := *defaultServeSettingsSnapshot()
	snapshot.Tracing.BaselineSampleOneInN = 2
	snapshot.Tracing.ContinuousEventsPerMinute = 1
	s := &serveStep{iket: &serveIKET{selectionSet: true, earlyRate: 8, sampleIndex: 0}}
	keep, rate, _ := s.selectServeTraceStep(&snapshot, 0, time.Unix(30, 0), 0, 0, 100)
	if !keep || rate != 1600 {
		t.Fatalf("selection=%v effective rate=%d want1600", keep, rate)
	}
}

func TestServeTraceRegistryTransitionRefusesMissingCode(t *testing.T) {
	s := &serveStep{iketNoSubStages: true}
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"trace.iket_options": "level=kernel"}, Transition: func(_ context.Context, _, next *servesettings.Snapshot, activate func()) error {
		if err := s.validateTracingSettings(next); err != nil {
			return err
		}
		activate()
		return nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	before := m.Snapshot()
	result := m.Apply(context.Background(), servesettings.Update{Layer: "admin", Version: "stage", Values: map[string]any{"trace.iket_options": "level=stage"}})
	if result.ACK || m.Snapshot() != before {
		t.Fatalf("missing-code update became active: %+v", result)
	}
	for _, sp := range servesettings.Specs() {
		if sp.Key == "trace.iket_options" && sp.GraphImpact != "requires_compiled_tracing" {
			t.Fatal("registry hides compile dependency", sp)
		}
	}
}

func TestServeTraceRequestModeBindsAdmission(t *testing.T) {
	out := t.TempDir()
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"trace.mode": "iket-kernel", "trace.sample": "request", "trace.out": out}})
	if err != nil {
		t.Fatal(err)
	}
	server := NewTelemetryServer(nil, Config{Settings: m})
	defer server.Close()
	if !server.tracer.opts.Enabled || server.tracer.opts.Dir != out {
		t.Fatalf("request mode did not bind actual admission: %+v", server.tracer.opts)
	}
}
func TestServeTraceSamplingProductBounds(t *testing.T) {
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"trace.mode": "iket-kernel", "trace.sample": "every:1000000000", "trace.baseline_sample_one_in_n": 1000000000, "trace.out": "trace"}})
	if err != nil {
		t.Fatal(err)
	}
	s := &serveStep{iket: &serveIKET{selectionSet: true, earlyRate: 1000000000}}
	keep, rate, _ := s.selectServeTraceStep(m.Snapshot(), 0, time.Unix(30, 0), 0, 0, 1)
	if !keep || rate != 1000000000000000000 {
		t.Fatalf("keep%v rate%d", keep, rate)
	}
}

func TestServeTraceCaptureOwnershipContradictions(t *testing.T) {
	for _, values := range []map[string]any{
		{"trace.requests_enabled": true, "trace.iket_otlp_out": "trace"},
		{"trace.flight_dir": "flight", "trace.mode": "iket-stage", "trace.out": "trace"},
	} {
		if _, err := servesettings.New(servesettings.Options{Bootstrap: values}); err == nil {
			t.Fatal("accepted shared continuous/request buffer ownership", values)
		}
	}
}

func TestServeTraceTPRestrictions(t *testing.T) {
	for _, values := range []map[string]any{
		{"trace.mode": "iket-kernel", "trace.out": "trace"},
		{"trace.mode": "iket-stage", "trace.sample": "request", "trace.out": "requests"},
		{"trace.mode": "iket-stage", "trace.sample": "tail:1ms", "trace.flight_dir": "flight"},
	} {
		m, err := servesettings.New(servesettings.Options{Bootstrap: values})
		if err != nil {
			t.Fatal(err)
		}
		if err := validateTPSettings(m.Snapshot()); err == nil {
			t.Fatalf("TP accepted unsupported resolved capture: %v", values)
		}
	}
}

func TestServeTraceModeFailureExport(t *testing.T) {
	out := filepath.Join(t.TempDir(), "failed.jsonl")
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"trace.mode": "iket-kernel", "trace.out": out}})
	if err != nil {
		t.Fatal(err)
	}
	s := &serveStep{runtimeSnapshot: m.Snapshot()}
	s.finishServeTraceStep(context.Background(), serveShape{rows: 1, outputs: 1, singles: 1}, 1, errors.New("launch failed"))
	f, err := os.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	spans, err := cudaotlp.ReadSpansJSONL(f)
	if err != nil || len(spans) != 1 || spans[0].Status != 2 {
		t.Fatalf("missing resolved error trace: %+v %v", spans, err)
	}
}

//go:build !tpu

package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// hostTicks stands in for a cudamem.Slice[uint64] in copyHead: like it,
// CopyToHost refuses a destination shorter than the source.
type hostTicks []uint64

func (h hostTicks) Slice(low, high int) hostTicks { return h[low:high] }

func (h hostTicks) CopyToHost(dst []uint64) error {
	if len(dst) < len(h) {
		return fmt.Errorf("cudamem: destination length %d is smaller than source length %d", len(dst), len(h))
	}
	copy(dst, h)
	return nil
}

// TestCopyHead reads the two stamps from a bracket buffer of
// serveTickSampleCount ticks into a two-element destination, as the clock
// calibration and readSpan do.
func TestCopyHead(t *testing.T) {
	src := make(hostTicks, serveTickSampleCount)
	src[0], src[1], src[2] = 100, 250, 999
	dst := make([]uint64, serveTickSampleCount)
	if err := copyHead(src, dst[:2]); err != nil {
		t.Fatal(err)
	}
	if dst[0] != 100 || dst[1] != 250 || dst[2] != 0 {
		t.Errorf("copied %v, want [100 250] and nothing past them", dst[:3])
	}
}

func TestTraceDefaultsIgnoreEnvironment(t *testing.T) {
	t.Setenv("LLAMA_SERVE_IKET_ALL_WARPS", "1")
	t.Setenv("LLAMA_SERVE_IKET_OPTIONS", "level=full")
	t.Setenv("LLAMA_SERVE_IKET_RING", "99")
	got, present, err := ParseIKETTraceOptionsFromHeaders(nil)
	if err != nil || present || got != DefaultIKETTraceOptions() {
		t.Fatalf("environment changed trace defaults: %+v, %v, %v", got, present, err)
	}
	if got := defaultServeIKETRingSize(); got != 1 {
		t.Fatalf("ring default=%d, want 1", got)
	}
}

func TestTraceSettingsStageAndRestore(t *testing.T) {
	cfg := iket.Config{Grid: [3]int{1, 1, 1}, Block: [3]int{32, 1, 1}, MaxEventsPerWarp: 2048}
	raw, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step := &serveStep{serveShared: serveShared{cfg: ModelConfig{NumHiddenLayers: 16}}, iket: &serveIKET{cfg: cfg, hostInit: raw}}
	previous := *defaultServeSettingsSnapshot()
	previous.Tracing.IKETGEMMTimestamps = false
	next := previous
	next.Tracing.IKETSubStages = true
	if err := step.applyTracingSettings(&next); err != nil {
		t.Fatal(err)
	}
	if !step.iket.subStages || step.iket.cfg.Flags&iket.FlagSubStages == 0 {
		t.Fatal("substage preparation did not change buffer flag")
	}
	if err := step.applyTracingSettings(&previous); err != nil {
		t.Fatal(err)
	}
	if step.iket.subStages || !bytes.Equal(step.iket.hostInit, raw) {
		t.Fatal("tracing rollback did not restore previous buffer metadata")
	}
	next.Tracing.IKETOptions = "unknown=1"
	if err := step.applyTracingSettings(&next); err == nil {
		t.Fatal("invalid trace options accepted")
	}
	if !bytes.Equal(step.iket.hostInit, raw) {
		t.Fatal("failed preparation changed buffer metadata")
	}
}

func TestTraceSettingsRejectUnavailableCapacity(t *testing.T) {
	cfg := iket.Config{Grid: [3]int{1, 1, 1}, Block: [3]int{32, 1, 1}, MaxEventsPerWarp: 512}
	raw, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step := &serveStep{serveShared: serveShared{cfg: ModelConfig{NumHiddenLayers: 16}}, iket: &serveIKET{cfg: cfg, hostInit: raw}}
	next := *defaultServeSettingsSnapshot()
	next.Tracing.IKETGEMMTimestamps = false
	next.Tracing.IKETSubStages = true
	if err := step.applyTracingSettings(&next); err == nil {
		t.Fatal("substage enable exceeds startup capacity")
	}
	if !bytes.Equal(step.iket.hostInit, raw) || step.iket.subStages {
		t.Fatal("rejected preparation changed active tracing")
	}
	next.Tracing.IKETSubStages = false
	next.Tracing.RequestsEnabled = true
	if err := step.applyTracingSettings(&next); err == nil {
		t.Fatal("missing request tracing backend accepted")
	}
}

func TestServeErrorTraceSurvivesDrainFailure(t *testing.T) {
	snapshot := *defaultServeSettingsSnapshot()
	snapshot.Generation = 7
	snapshot.Tracing.IKETOTLPOut = filepath.Join(t.TempDir(), "failed.jsonl")
	snapshot.Tracing.TailKeepOnError = true
	snapshot.Tracing.ContinuousEventsPerMinute = 1
	snapshot.Tracing.BaselineSampleOneInN = 1_000_000
	monoStart, clockErr := iket.MonotonicNanos()
	if clockErr != nil {
		t.Fatal(clockErr)
	}
	monoStart -= uint64(10 * time.Millisecond)
	step := &serveStep{runtimeSnapshot: &snapshot, lastHostStartNs: monoStart, traceStepID: 42, tracePhase: "mixed", traceDecodeRows: 3, tracePromptRows: 64, iket: &serveIKET{traceID: "4bf92f3577b34da6a3ce929d0e0e4736"}}
	// This deliberately has no device buffer. Exporting an error must not need
	// a successful GPU drain or apply the baseline sample budget.
	step.exportFailedStep(context.Background(), serveShape{rows: 96, outputs: 4, singles: 4, tiles: true}, 67, errors.New("device launch failed"))
	f, err := os.Open(snapshot.Tracing.IKETOTLPOut)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	spans, err := cudaotlp.ReadSpansJSONL(f)
	if err != nil || len(spans) != 1 {
		t.Fatalf("error export=%d spans, %v", len(spans), err)
	}
	span := spans[0]
	if span.Start != monoStart || span.End-span.Start > uint64(time.Second) || span.End >= uint64(time.Now().UnixNano()) {
		t.Fatalf("error trace mixed monotonic and wall clocks: start%d end%d", span.Start, span.End)
	}
	if span.Status != 2 || span.Message != "device launch failed" || fmt.Sprint(span.Attrs["SampleRate"]) != "1" || fmt.Sprint(span.Attrs["settings.generation"]) != "7" || fmt.Sprint(span.Attrs["step_id"]) != "42" {
		t.Fatalf("error span lost status, sample weight or generation: %+v", span)
	}
	if _, exists := span.Attrs["gpu_duration_ms"]; exists {
		t.Fatal("failed device timing reported as measured")
	}
}

func TestTraceOptionsConfigureInstrumentation(t *testing.T) {
	for _, tc := range []struct {
		name, options                             string
		allWarps, rawSubStages, explicitSubStages bool
		want, invalid                             bool
	}{
		{name: "default remains coarse"},
		{name: "full option", options: "level=full", want: true},
		{name: "coarse option overrides raw", options: "level=kernel", rawSubStages: true},
		{name: "all warps", allWarps: true, want: true},
		{name: "all warps explicit coarse", allWarps: true, explicitSubStages: true},
		{name: "malformed options", options: "level=bogus", invalid: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			snapshot := *defaultServeSettingsSnapshot()
			snapshot.Tracing.IKETOptions = tc.options
			snapshot.Tracing.IKETAllWarps = tc.allWarps
			snapshot.Tracing.IKETSubStages = tc.rawSubStages
			if tc.explicitSubStages {
				snapshot.Sources = map[string]string{"trace.iket_substages": "admin"}
			}
			cfg, err := serveIKETConfig(&snapshot)
			if (err != nil) != tc.invalid {
				t.Fatalf("configuration error=%v invalid=%v", err, tc.invalid)
			}
			if err != nil {
				return
			}
			actual := cfg.Flags&iket.FlagSubStages != 0
			if actual != tc.want {
				t.Fatalf("physical substage flag=%v want%v", actual, tc.want)
			}
			if tc.want && cfg.MaxEventsPerWarp < 2048 {
				t.Fatal("deep trace options lack deep buffer capacity")
			}
		})
	}
}

func TestTraceOptionsStagePhysicalBuffer(t *testing.T) {
	cfg := iket.Config{Grid: [3]int{1, 1, 1}, Block: [3]int{32, 1, 1}, MaxEventsPerWarp: 2048}
	raw, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step := &serveStep{serveShared: serveShared{cfg: ModelConfig{NumHiddenLayers: 16}}, iket: &serveIKET{cfg: cfg, hostInit: raw}}
	snapshot := *defaultServeSettingsSnapshot()
	snapshot.Tracing.IKETGEMMTimestamps = false
	snapshot.Tracing.IKETOptions = "level=full"
	if err := step.applyTracingSettings(&snapshot); err != nil {
		t.Fatal(err)
	}
	if !step.iket.subStages || step.iket.cfg.Flags&iket.FlagSubStages == 0 {
		t.Fatal("deep options did not enable physical buffer flag")
	}
	snapshot.Tracing.IKETSubStages = true
	snapshot.Tracing.IKETOptions = "level=kernel"
	if err := step.applyTracingSettings(&snapshot); err != nil {
		t.Fatal(err)
	}
	if step.iket.subStages || step.iket.cfg.Flags&iket.FlagSubStages != 0 {
		t.Fatal("coarse options did not disable physical buffer flag")
	}
}

func TestServeIKETEdgesNameServeStages(t *testing.T) {
	stages := make(map[string]bool)
	for _, name := range serveIKETStageNames() {
		stages[name] = true
	}
	for _, e := range serveIKETEdges {
		if !stages[e.FromStage] || !stages[e.ToStage] || e.Scope != "block" {
			t.Errorf("edge %+v: want two serve stage names at block scope", e)
		}
	}
}

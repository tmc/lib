//go:build linux && !tpu

package main

import (
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// testServeSettings translates the native tests' environment, the TestEnv
// names of the settings registry, into explicit settings. Production code
// never consults these environment values.
func testServeSettings(t *testing.T, slots int) *servesettings.Manager {
	t.Helper()
	values, err := testSettingsValues(os.LookupEnv)
	if err != nil {
		t.Fatal(err)
	}
	values["serve.max_active"] = slots
	m, err := servesettings.New(servesettings.Options{Bootstrap: values, Transition: servesettings.ImmediateTransition})
	if err != nil {
		t.Fatalf("native fixture settings: %v", err)
	}
	return m
}

func assertTestServeStepSettings(t *testing.T, s *serveStep, w *GPUModelWeights, snapshot *servesettings.Snapshot) {
	t.Helper()
	wantFP8 := w.fp8 || strings.EqualFold(snapshot.Model.WeightDType, "fp8")
	group := s.cfg.NumAttentionHeads / s.cfg.NumKeyValueHeads
	wantTiled := s.cfg.HeadDim() == 64 && group*servePrefillTile == 64 && !snapshot.Prefill.UntiledAttention
	if s.fp8 != wantFP8 || s.tiled != wantTiled || s.pageable != snapshot.Prefill.PageableIO || s.hostTiming != snapshot.Tracing.HostTiming {
		t.Fatalf("native fixture mode mismatch: fp8=%v/%v tiled=%v/%v pageable=%v/%v hostTiming=%v/%v", s.fp8, wantFP8, s.tiled, wantTiled, s.pageable, snapshot.Prefill.PageableIO, s.hostTiming, snapshot.Tracing.HostTiming)
	}
	if s.pdl != snapshot.Compiler.PDL {
		t.Fatalf("native fixture pdl=%v want %v", s.pdl, snapshot.Compiler.PDL)
	}
	wantMega := snapshot.Compiler.Megakernel && !wantFP8 && snapshot.Model.TensorParallel <= 1 && s.tp == nil
	if (s.mega != nil) != wantMega {
		t.Fatalf("native fixture megakernel=%v want %v", s.mega != nil, wantMega)
	}
	if snapshot.Tracing.IKETEnabled && s.iket == nil {
		t.Fatal("native fixture requested IKET without an instrumented step")
	}
	if snapshot.Tracing.IKETEnabled && s.iket != nil {
		trace, err := effectiveServeTracingSettings(snapshot)
		if err != nil {
			t.Fatal(err)
		}
		if s.iket.subStages != trace.IKETSubStages {
			t.Fatalf("native fixture substage=%v want%v", s.iket.subStages, trace.IKETSubStages)
		}
	}
	if s.prefillRows < max(snapshot.Prefill.ChunkRows, snapshot.Prefill.BurstPrefillTokens) || s.maxRows < s.prefillRows {
		t.Fatalf("native fixture row budget mismatch: prefill=%d capacity=%d", s.prefillRows, s.maxRows)
	}
}

func newTestServeStep(t *testing.T, dev *cuda.Device, tracker *cudamem.Tracker, w *GPUModelWeights, cfg ModelConfig, slots int) (*serveStep, error) {
	t.Helper()
	snapshot := testServeSettings(t, slots).Snapshot()
	step, err := newServeStepWithSettings(dev, tracker, w, cfg, slots, snapshot)
	if err == nil {
		assertTestServeStepSettings(t, step, w, snapshot)
	}
	return step, err
}

func newTestServeBackend(t *testing.T, engine *ModelEngine, cfg Config, slots int) (*serveBackend, error) {
	t.Helper()
	if cfg.Settings == nil {
		cfg.Settings = testServeSettings(t, slots)
	}
	backend, err := newServeBackend(engine, cfg, slots)
	if err == nil {
		snapshot := cfg.Settings.Snapshot()
		assertTestServeStepSettings(t, backend.step, engine.weights, snapshot)
		if backend.syncDetok != snapshot.Prefill.SyncDetokenize {
			t.Fatalf("native fixture sync detokenization=%v want%v", backend.syncDetok, snapshot.Prefill.SyncDetokenize)
		}
	}
	return backend, err
}

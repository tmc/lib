//go:build linux && !tpu

package main

import (
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// testServeSettings translates the historical native-test controls into
// explicit settings. Production code never consults these environment values.
func testServeSettings(t *testing.T, slots int) *servesettings.Manager {
	t.Helper()
	values := map[string]any{"serve.max_active": slots}
	boolSetting := func(key string, defaultValue bool, names ...string) {
		for _, name := range names {
			raw, present := os.LookupEnv(name)
			if !present {
				continue
			}
			if raw == "1" || strings.EqualFold(raw, "true") {
				values[key] = true
				return
			}
			if raw == "0" || strings.EqualFold(raw, "false") || !defaultValue {
				values[key] = false
			}
		}
	}
	boolSetting("serve.eager", false, "LLAMA_SERVE_EAGER")
	boolSetting("serve.untiled_prefill_attn", false, "LLAMA_SERVE_UNTILED")
	boolSetting("serve.pageable_io", false, "LLAMA_SERVE_PAGEABLE_IO", "LLAMA_SERVE_PAGEABLE")
	boolSetting("serve.sync_detokenize", false, "LLAMA_SERVE_SYNC_DETOKENIZE", "LLAMA_SERVE_SYNC_DETOK")
	boolSetting("serve.host_timing", false, "LLAMA_SERVE_HOST_TIMING")
	boolSetting("serve.pdl", false, "LLAMA_SERVE_PDL")
	boolSetting("serve.megakernel", false, "LLAMA_SERVE_MEGAKERNEL")
	boolSetting("serve.green_ignore_coscheduling", false, "LLAMA_SERVE_GREEN_IGNORE_COSCHEDULING")
	boolSetting("serve.megakernel_head", false, "LLAMA_SERVE_MEGAKERNEL_HEAD")
	boolSetting("trace.iket_enabled", false, "LLAMA_SERVE_IKET")
	boolSetting("trace.iket_substages", false, "LLAMA_SERVE_IKET_SUBSTAGES")
	boolSetting("trace.iket_all_warps", false, "LLAMA_SERVE_IKET_ALL_WARPS")
	boolSetting("trace.iket_gemm_timestamps", true, "LLAMA_SERVE_IKET_GEMM_TIMESTAMPS")
	for _, name := range []string{"LLAMA_SERVE_AUTOTUNE", "LLAMA_CUBLASLT_AUTOTUNE"} {
		if os.Getenv(name) == "0" {
			values["serve.cublaslt_autotune"] = false
		}
	}
	stringSetting := func(key string, names ...string) {
		for _, name := range names {
			if value := os.Getenv(name); value != "" {
				values[key] = value
				return
			}
		}
	}
	stringSetting("serve.weight_dtype", "LLAMA_SERVE_DTYPE", "LLAMA_SERVE_WEIGHTS")
	stringSetting("serve.tune_cache_dir", "LLAMA_SERVE_TUNE_CACHE_DIR")
	stringSetting("serve.green_decode_sms", "LLAMA_SERVE_GREEN_DECODE_SMS")
	stringSetting("trace.iket_otlp_out", "LLAMA_SERVE_IKET_OTLP_OUT", "LLAMA_SERVE_OTLP_OUT")
	stringSetting("trace.iket_perfetto_out", "LLAMA_SERVE_PERFETTO_OUT", "LLAMA_SERVE_IKET_PERFETTO_OUT")
	stringSetting("serve.step_log_path", "LLAMA_SERVE_STEP_LOG")
	stringSetting("trace.iket_options", "LLAMA_SERVE_IKET_OPTIONS")
	for _, setting := range []struct{ env, key string }{{"LLAMA_SERVE_PREFILL_ROWS", "serve.prefill_rows"}, {"LLAMA_SERVE_BURST_PREFILL_TOKENS", "serve.burst_prefill_tokens"}, {"LLAMA_SERVE_IKET_RING", "trace.iket_ring_slots"}} {
		if raw := os.Getenv(setting.env); raw != "" {
			value, err := strconv.Atoi(raw)
			if err != nil {
				t.Fatalf("test setting %s: %v", setting.env, err)
			}
			values[setting.key] = value
		}
	}
	if rows, ok := values["serve.prefill_rows"].(int); ok {
		if burst, ok := values["serve.burst_prefill_tokens"].(int); !ok || burst < rows {
			values["serve.burst_prefill_tokens"] = rows
		}
	}
	if burst, ok := values["serve.burst_prefill_tokens"].(int); ok && burst > 512 {
		values["serve.max_alloc_rows"] = min(4096, max(512, (burst+31)&^31))
	}
	if values["trace.iket_otlp_out"] != "" && values["trace.iket_otlp_out"] != nil || values["trace.iket_perfetto_out"] != "" && values["trace.iket_perfetto_out"] != nil {
		values["trace.iket_enabled"] = true
		values["trace.iket_substages"] = true
	}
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

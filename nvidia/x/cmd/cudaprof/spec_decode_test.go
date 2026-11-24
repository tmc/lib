package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func TestSGLangMetricsScrapeDeltaAndFleetPropagation(t *testing.T) {
	var scrapeCount atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/start_profile", "/stop_profile":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true}`))
		case "/generate":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"text":"ok","meta_info":{"prompt_tokens":32,"completion_tokens":16,"ttft":0.005}}`))
		case "/metrics":
			n := scrapeCount.Add(1)
			w.Header().Set("Content-Type", "text/plain; version=0.0.4")
			if n == 1 {
				_, _ = fmt.Fprint(w, `# HELP sglang:spec_accept_length Mean speculative accept length
# TYPE sglang:spec_accept_length gauge
sglang:spec_accept_length{model_name="qwen"} 2.1
sglang:cached_tokens_total{model_name="qwen"} 100
sglang:prompt_tokens_total{model_name="qwen"} 200
sglang:seq_tokens_total{model_name="qwen"} 300
sglang:generation_tokens_total{model_name="qwen"} 100
`)
			} else {
				_, _ = fmt.Fprint(w, `# HELP sglang:spec_accept_length Mean speculative accept length
# TYPE sglang:spec_accept_length gauge
sglang:spec_accept_length{model_name="qwen"} 3.25
sglang:cached_tokens_total{model_name="qwen"} 140
sglang:prompt_tokens_total{model_name="qwen"} 264
sglang:seq_tokens_total{model_name="qwen"} 396
sglang:generation_tokens_total{model_name="qwen"} 132
`)
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	outDir := t.TempDir()
	cfg := sglangConfig{
		URL:              srv.URL,
		Endpoint:         "/generate",
		Concurrency:      2,
		Requests:         2,
		Warmup:           1,
		MaxTokens:        16,
		Seed:             42,
		Prompt:           "hello",
		ProfileEndpoints: true,
		AnnotateGraphs:   annotateGraphsAuto,
		OutDir:           outDir,
		Timeout:          defaultSGLangTimeout,
	}

	summary, err := executeSGLangDriver(context.Background(), cfg, srv.Client(), sglangHooks{})
	if err != nil {
		t.Fatalf("executeSGLangDriver: %v", err)
	}
	if summary.SGLangMetrics == nil {
		t.Fatal("summary.SGLangMetrics is nil, want populated delta")
	}
	m := summary.SGLangMetrics
	if m.SpecAcceptLength == nil || math.Abs(*m.SpecAcceptLength-3.25) > 1e-6 {
		t.Errorf("SpecAcceptLength = %v, want 3.25", m.SpecAcceptLength)
	}
	if m.CachedTokensDelta == nil || math.Abs(*m.CachedTokensDelta-40) > 1e-6 {
		t.Errorf("CachedTokensDelta = %v, want 40", m.CachedTokensDelta)
	}
	if m.PromptTokensDelta == nil || math.Abs(*m.PromptTokensDelta-64) > 1e-6 {
		t.Errorf("PromptTokensDelta = %v, want 64", m.PromptTokensDelta)
	}
	if m.SeqTokensDelta == nil || math.Abs(*m.SeqTokensDelta-96) > 1e-6 {
		t.Errorf("SeqTokensDelta = %v, want 96", m.SeqTokensDelta)
	}
	if m.GenTokensDelta == nil || math.Abs(*m.GenTokensDelta-32) > 1e-6 {
		t.Errorf("GenTokensDelta = %v, want 32", m.GenTokensDelta)
	}

	// Verify sibling sglang-run.json propagation helper used by buildFleetSampleSummary.
	gotSibling := readSiblingSGLangMetrics(outDir)
	if gotSibling == nil || gotSibling.SpecAcceptLength == nil || math.Abs(*gotSibling.SpecAcceptLength-3.25) > 1e-6 {
		t.Fatalf("readSiblingSGLangMetrics = %+v, want SpecAcceptLength=3.25", gotSibling)
	}

	// Verify fleet-sample.json roundtrip preserves SGLangMetrics.
	doc := fleetSampleFile{
		Schema:  fleetSampleSchema,
		Version: fleetSampleVersion,
		Sample: advise.FleetSample{
			Name:          "tray0",
			Ranks:         1,
			SGLangMetrics: gotSibling,
		},
	}
	fleetPath := filepath.Join(outDir, fleetSampleFileName)
	raw, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		t.Fatalf("MarshalIndent: %v", err)
	}
	if err := os.WriteFile(fleetPath, raw, 0644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	loaded, err := readFleetSampleFile(fleetPath, fleetPath, "")
	if err != nil {
		t.Fatalf("readFleetSampleFile: %v", err)
	}
	if loaded.SGLangMetrics == nil || loaded.SGLangMetrics.SpecAcceptLength == nil || math.Abs(*loaded.SGLangMetrics.SpecAcceptLength-3.25) > 1e-6 {
		t.Errorf("loaded fleet-sample SGLangMetrics = %+v, want SpecAcceptLength=3.25", loaded.SGLangMetrics)
	}
}

func TestSGLangPrometheusHistogramDelta(t *testing.T) {
	before, ok := parseSGLangPrometheusMetrics(`
sglang:spec_accept_length_sum 10.0
sglang:spec_accept_length_count 4
sglang_cached_tokens_total 50
`)
	if !ok {
		t.Fatal("parse before failed")
	}
	after, ok := parseSGLangPrometheusMetrics(`
sglang:spec_accept_length_sum 25.0
sglang:spec_accept_length_count 9
sglang_cached_tokens_total 85
`)
	if !ok {
		t.Fatal("parse after failed")
	}
	delta := diffSGLangPrometheusMetrics(before, true, after)
	// (25 - 10) / (9 - 4) = 15 / 5 = 3.0
	if delta.SpecAcceptLength == nil || math.Abs(*delta.SpecAcceptLength-3.0) > 1e-6 {
		t.Errorf("SpecAcceptLength = %v, want 3.0", delta.SpecAcceptLength)
	}
	if delta.CachedTokensDelta == nil || math.Abs(*delta.CachedTokensDelta-35) > 1e-6 {
		t.Errorf("CachedTokensDelta = %v, want 35", delta.CachedTokensDelta)
	}
}

func TestPerStepNSPerAcceptedTokenAndExactMatchWhenAbsent(t *testing.T) {
	st := cudaprof.Stat{Kernel: "verify_tree_greedy", Launches: 4, SumNanos: 400_000}
	ps, err := st.PerStep(4)
	if err != nil {
		t.Fatalf("PerStep: %v", err)
	}
	// When absent, JSON must omit ns_per_accepted_token.
	rawAbsent, err := json.Marshal(ps)
	if err != nil {
		t.Fatalf("Marshal absent: %v", err)
	}
	if strings.Contains(string(rawAbsent), "ns_per_accepted_token") {
		t.Errorf("PerStep JSON contains ns_per_accepted_token when absent: %s", rawAbsent)
	}

	// With 10 accepted tokens across 4 steps: 400_000 / 10 = 40_000 ns/accepted_token.
	psSpec := ps.WithAcceptedTokens(st.SumNanos, 10)
	if psSpec.NSPerAcceptedToken == nil || math.Abs(*psSpec.NSPerAcceptedToken-40_000) > 1e-6 {
		t.Fatalf("NSPerAcceptedToken = %v, want 40000", psSpec.NSPerAcceptedToken)
	}

	// Verify KernelReport table + ledger emit ns/acc_tok and ns_per_accepted_token when present,
	// and omit them when absent.
	acc := 10
	krAbsent := &KernelReport{
		Capture: "c.pprof",
		Side:    &CompareSide{Window: "capture_span", WindowNanos: 400_000, BusyNanos: 400_000},
		Sort:    "time",
		Steps:   &StepCount{Steps: 4, Source: "supplied"},
		Kernels: []KernelStat{{Kernel: "k1", Launches: 4, SummedNanos: 400_000, ExclusiveNanos: 400_000, MeanNanos: 100_000, MedianNanos: 100_000, P90Nanos: 100_000, MinNanos: 100_000, MaxNanos: 100_000, PerStep: &ps}},
	}
	var bufAbsent bytes.Buffer
	if err := krAbsent.writeLedger(&bufAbsent); err != nil {
		t.Fatalf("writeLedger absent: %v", err)
	}
	if strings.Contains(bufAbsent.String(), "ns_per_accepted_token") {
		t.Errorf("ledger unexpectedly contains ns_per_accepted_token when absent:\n%s", bufAbsent.String())
	}

	krSpec := &KernelReport{
		Capture: "c.pprof",
		Side:    &CompareSide{Window: "capture_span", WindowNanos: 400_000, BusyNanos: 400_000},
		Sort:    "time",
		Steps:   &StepCount{Steps: 4, Source: "supplied", AcceptedTokens: &acc},
		Kernels: []KernelStat{{Kernel: "k1", Launches: 4, SummedNanos: 400_000, ExclusiveNanos: 400_000, MeanNanos: 100_000, MedianNanos: 100_000, P90Nanos: 100_000, MinNanos: 100_000, MaxNanos: 100_000, PerStep: &psSpec}},
	}
	var bufSpec, tblSpec bytes.Buffer
	if err := krSpec.writeLedger(&bufSpec); err != nil {
		t.Fatalf("writeLedger spec: %v", err)
	}
	if !strings.Contains(bufSpec.String(), "ns_per_step=100000.0 ns_per_accepted_token=40000.0") {
		t.Errorf("ledger missing ns_per_accepted_token next to ns_per_step:\n%s", bufSpec.String())
	}
	if err := krSpec.write(&tblSpec); err != nil {
		t.Fatalf("write table spec: %v", err)
	}
	if !strings.Contains(tblSpec.String(), "ns/acc_tok") || !strings.Contains(tblSpec.String(), "40000.0") {
		t.Errorf("table missing ns/acc_tok column:\n%s", tblSpec.String())
	}

	// Verify DeltaDecodeStep and qualifyEntry omit spec/ns_per_accepted_token fields when absent.
	ddsJSON, err := json.Marshal(DeltaDecodeStep{WallMS: 1.0, Steps: 4})
	if err != nil {
		t.Fatalf("Marshal DeltaDecodeStep: %v", err)
	}
	for _, key := range []string{"draft_tokens", "accepted_tokens", "spec_algo", "spec_stage", "ns_per_step", "ns_per_accepted_token"} {
		if strings.Contains(string(ddsJSON), key) {
			t.Errorf("DeltaDecodeStep JSON contains %q when absent: %s", key, ddsJSON)
		}
	}
	qeJSON, err := json.Marshal(qualifyEntry{Block: "b0", Arm: "C", SteadyNanos: 400_000, WholeNanos: 400_000})
	if err != nil {
		t.Fatalf("Marshal qualifyEntry: %v", err)
	}
	for _, key := range []string{"draft_tokens", "accepted_tokens", "spec_algo", "spec_stage", "ns_per_step", "ns_per_accepted_token"} {
		if strings.Contains(string(qeJSON), key) {
			t.Errorf("qualifyEntry JSON contains %q when absent: %s", key, qeJSON)
		}
	}
}

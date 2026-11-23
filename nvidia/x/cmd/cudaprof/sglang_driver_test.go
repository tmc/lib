package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestSGLangDriverLifecycleC1AndC16(t *testing.T) {
	tests := []struct {
		name        string
		concurrency int
		requests    int
		warmup      int
		endpoint    string
	}{
		{
			name:        "c1_generate",
			concurrency: 1,
			requests:    3,
			warmup:      1,
			endpoint:    "/generate",
		},
		{
			name:        "c16_generate",
			concurrency: 16,
			requests:    16,
			warmup:      2,
			endpoint:    "/generate",
		},
		{
			name:        "c16_v1_completions",
			concurrency: 16,
			requests:    16,
			warmup:      1,
			endpoint:    "/v1/completions",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				mu             sync.Mutex
				events         []string
				inFlight       atomic.Int32
				maxInFlight    atomic.Int32
				startCount     atomic.Int32
				stopCount      atomic.Int32
				profileActive  atomic.Bool
				finalizeExists bool
			)

			// For c16, use a barrier so we verify genuine concurrent execution
			// inside the profiling window.
			barrierCh := make(chan struct{})
			var arrived atomic.Int32

			outDir := t.TempDir()
			finalizePath := filepath.Join(outDir, "capture.finalize")

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodPost {
					http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
					return
				}
				switch r.URL.Path {
				case "/start_profile":
					startCount.Add(1)
					profileActive.Store(true)
					mu.Lock()
					events = append(events, "start_profile")
					mu.Unlock()
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(`{"status":"started"}`))
				case "/stop_profile":
					stopCount.Add(1)
					profileActive.Store(false)
					mu.Lock()
					events = append(events, "stop_profile")
					if _, err := os.Stat(finalizePath); err == nil {
						finalizeExists = true
					}
					mu.Unlock()
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(`{"status":"stopped"}`))
				case "/generate", "/v1/completions":
					body, err := io.ReadAll(r.Body)
					if err != nil {
						http.Error(w, "read body", http.StatusBadRequest)
						return
					}
					var reqMap map[string]any
					if err := json.Unmarshal(body, &reqMap); err != nil {
						http.Error(w, "invalid json", http.StatusBadRequest)
						return
					}
					if r.URL.Path == "/generate" {
						sp, _ := reqMap["sampling_params"].(map[string]any)
						if sp == nil || sp["sampling_seed"] != float64(42) || sp["max_new_tokens"] != float64(64) {
							http.Error(w, "unexpected sampling_params", http.StatusBadRequest)
							return
						}
					} else {
						if reqMap["seed"] != float64(42) || reqMap["max_tokens"] != float64(64) {
							http.Error(w, "unexpected completions payload", http.StatusBadRequest)
							return
						}
					}

					if profileActive.Load() {
						cur := inFlight.Add(1)
						for {
							prev := maxInFlight.Load()
							if cur <= prev || maxInFlight.CompareAndSwap(prev, cur) {
								break
							}
						}
						if tt.concurrency > 1 {
							if arrived.Add(1) == int32(tt.concurrency) {
								close(barrierCh)
							}
							select {
							case <-barrierCh:
							case <-time.After(2 * time.Second):
							}
						}
						inFlight.Add(-1)
						mu.Lock()
						events = append(events, "measured")
						mu.Unlock()
					} else {
						mu.Lock()
						events = append(events, "warmup")
						mu.Unlock()
					}

					w.Header().Set("Content-Type", "application/json")
					if r.URL.Path == "/generate" {
						_, _ = w.Write([]byte(`{"text":"ok","meta_info":{"prompt_tokens":10,"completion_tokens":64,"ttft":0.012,"e2e_latency":0.05}}`))
					} else {
						_, _ = w.Write([]byte(`{"choices":[{"text":"ok"}],"usage":{"prompt_tokens":10,"completion_tokens":64,"total_tokens":74}}`))
					}
				default:
					http.NotFound(w, r)
				}
			}))
			defer srv.Close()

			var stdout bytes.Buffer
			args := []string{
				"-url", srv.URL,
				"-endpoint", tt.endpoint,
				"-concurrency", fmt.Sprintf("%d", tt.concurrency),
				"-requests", fmt.Sprintf("%d", tt.requests),
				"-warmup", fmt.Sprintf("%d", tt.warmup),
				"-max-tokens", "64",
				"-seed", "42",
				"-prompt", "test prompt",
				"-finalize-path", finalizePath,
				"-out-dir", outDir,
				"-profile-endpoints=true",
				"-json",
			}
			if err := runSGLangCommandWithHooks(context.Background(), args, &stdout, srv.Client(), sglangHooks{}); err != nil {
				t.Fatalf("runSGLangCommandWithHooks: %v", err)
			}

			// Verify finalize file was created AFTER /stop_profile.
			if finalizeExists {
				t.Fatal("finalize file existed before /stop_profile completed")
			}
			if _, err := os.Stat(finalizePath); err != nil {
				t.Fatalf("finalize file not created at %s: %v", finalizePath, err)
			}

			// Verify exact lifecycle ordering:
			// warmup * N -> start_profile -> measured * M -> stop_profile.
			wantEvents := make([]string, 0, tt.warmup+tt.requests+2)
			for range tt.warmup {
				wantEvents = append(wantEvents, "warmup")
			}
			wantEvents = append(wantEvents, "start_profile")
			for range tt.requests {
				wantEvents = append(wantEvents, "measured")
			}
			wantEvents = append(wantEvents, "stop_profile")
			if !reflect.DeepEqual(events, wantEvents) {
				t.Fatalf("lifecycle events = %v, want %v", events, wantEvents)
			}
			if startCount.Load() != 1 || stopCount.Load() != 1 {
				t.Fatalf("profile endpoints called start=%d stop=%d, want 1/1", startCount.Load(), stopCount.Load())
			}
			if tt.concurrency > 1 && maxInFlight.Load() < int32(tt.concurrency) {
				t.Fatalf("maxInFlight = %d, want %d concurrent requests", maxInFlight.Load(), tt.concurrency)
			}

			// Verify sglang-run.json matches stdout JSON and has deterministic fields.
			runJSONBytes, err := os.ReadFile(filepath.Join(outDir, "sglang-run.json"))
			if err != nil {
				t.Fatalf("read sglang-run.json: %v", err)
			}
			var summary sglangRunSummary
			if err := json.Unmarshal(runJSONBytes, &summary); err != nil {
				t.Fatalf("unmarshal sglang-run.json: %v", err)
			}
			if summary.Schema != sglangSummarySchema {
				t.Errorf("schema = %d, want %d", summary.Schema, sglangSummarySchema)
			}
			if !summary.ProfileStarted || !summary.ProfileStopped || !summary.FinalizeTriggered {
				t.Errorf("flags started=%v stopped=%v finalized=%v, want all true",
					summary.ProfileStarted, summary.ProfileStopped, summary.FinalizeTriggered)
			}
			if summary.Requests != tt.requests || len(summary.PerRequest) != tt.requests {
				t.Errorf("requests = %d (detail=%d), want %d", summary.Requests, len(summary.PerRequest), tt.requests)
			}
			for i, m := range summary.PerRequest {
				if m.Index != i {
					t.Errorf("PerRequest[%d].Index = %d, want %d", i, m.Index, i)
				}
				if m.StatusCode != http.StatusOK {
					t.Errorf("PerRequest[%d].StatusCode = %d, want 200", i, m.StatusCode)
				}
				if m.CompletionTokens != 64 || m.PromptTokens != 10 {
					t.Errorf("PerRequest[%d] tokens = (%d, %d), want (10, 64)", i, m.PromptTokens, m.CompletionTokens)
				}
				if tt.endpoint == "/generate" && m.TTFTNanos != 12_000_000 {
					t.Errorf("PerRequest[%d].TTFTNanos = %d, want 12000000", i, m.TTFTNanos)
				}
			}
			if summary.CompletionTokens != tt.requests*64 {
				t.Errorf("CompletionTokens = %d, want %d", summary.CompletionTokens, tt.requests*64)
			}
			if summary.PromptTokens != tt.requests*10 {
				t.Errorf("PromptTokens = %d, want %d", summary.PromptTokens, tt.requests*10)
			}
			if summary.Latency.Count != tt.requests || summary.Latency.Min <= 0 || summary.Latency.Max < summary.Latency.Min {
				t.Errorf("unexpected latency summary: %+v", summary.Latency)
			}
			if summary.ThroughputTPS <= 0 || summary.RequestsPerSec <= 0 {
				t.Errorf("throughput=%v req/s=%v, want > 0", summary.ThroughputTPS, summary.RequestsPerSec)
			}
		})
	}
}

func TestSGLangDriverErrorHandling(t *testing.T) {
	tests := []struct {
		name           string
		failPath       string
		failOnMeasured bool
		wantErrSubstr  string
		wantStopCalled bool
	}{
		{
			name:           "warmup_500",
			failPath:       "/generate",
			failOnMeasured: false,
			wantErrSubstr:  "warmup request 0",
			wantStopCalled: false,
		},
		{
			name:           "start_profile_503",
			failPath:       "/start_profile",
			wantErrSubstr:  "start_profile",
			wantStopCalled: false,
		},
		{
			name:           "measured_500_still_stops_profile",
			failPath:       "/generate",
			failOnMeasured: true,
			wantErrSubstr:  "HTTP 500",
			wantStopCalled: true,
		},
		{
			name:           "stop_profile_500",
			failPath:       "/stop_profile",
			wantErrSubstr:  "stop_profile",
			wantStopCalled: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				profileActive atomic.Bool
				stopCalled    atomic.Bool
			)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/start_profile":
					if tt.failPath == "/start_profile" {
						http.Error(w, "profiler busy", http.StatusServiceUnavailable)
						return
					}
					profileActive.Store(true)
					w.WriteHeader(http.StatusOK)
				case "/stop_profile":
					stopCalled.Store(true)
					profileActive.Store(false)
					if tt.failPath == "/stop_profile" {
						http.Error(w, "flush failed", http.StatusInternalServerError)
						return
					}
					w.WriteHeader(http.StatusOK)
				case "/generate":
					if tt.failPath == "/generate" && profileActive.Load() == tt.failOnMeasured {
						http.Error(w, "oom", http.StatusInternalServerError)
						return
					}
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(`{"text":"ok","meta_info":{"prompt_tokens":4,"completion_tokens":8}}`))
				default:
					http.NotFound(w, r)
				}
			}))
			defer srv.Close()

			finalizePath := filepath.Join(t.TempDir(), "should-not-exist.finalize")
			var stdout bytes.Buffer
			err := runSGLangCommandWithHooks(context.Background(), []string{
				"-url", srv.URL,
				"-concurrency", "1",
				"-requests", "1",
				"-warmup", "1",
				"-finalize-path", finalizePath,
			}, &stdout, srv.Client(), sglangHooks{})
			if err == nil {
				t.Fatal("expected error, got nil")
			}
			if !strings.Contains(err.Error(), tt.wantErrSubstr) {
				t.Errorf("error = %q, want substring %q", err.Error(), tt.wantErrSubstr)
			}
			if stopCalled.Load() != tt.wantStopCalled {
				t.Errorf("stopCalled = %v, want %v", stopCalled.Load(), tt.wantStopCalled)
			}
			if _, statErr := os.Stat(finalizePath); !errors.Is(statErr, os.ErrNotExist) {
				t.Errorf("finalize file should not be created on error (stat err = %v)", statErr)
			}
		})
	}
}

func TestSGLangDriverAnalysisHooksAndFinalizeReceipt(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"text":"ok","meta_info":{"prompt_tokens":5,"completion_tokens":16,"ttft":0.005}}`))
	}))
	defer srv.Close()

	outDir := t.TempDir()
	finalizePath := filepath.Join(outDir, "run.finalize")
	// Simulate cudaprof capture controller writing the .done receipt once finalizePath appears.
	go func() {
		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) {
			if _, err := os.Stat(finalizePath); err == nil {
				receipt := finalizeReceipt{
					Schema:    finalizeReceiptSchema,
					Complete:  true,
					Finalized: []uint64{1234},
					WaitNanos: int64(5 * time.Millisecond),
				}
				data, _ := json.Marshal(receipt)
				tmpPath := finalizePath + ".done.tmp"
				if os.WriteFile(tmpPath, data, 0644) == nil {
					_ = os.Rename(tmpPath, finalizePath+".done")
				}
				return
			}
			time.Sleep(5 * time.Millisecond)
		}
	}()

	var overviewArgs, compareArgs []string
	hooks := sglangHooks{
		overview: func(args []string, out io.Writer) error {
			overviewArgs = append([]string(nil), args...)
			_, err := io.WriteString(out, `{"overview":"ok"}`+"\n")
			return err
		},
		compare: func(args []string, out io.Writer) error {
			compareArgs = append([]string(nil), args...)
			_, err := io.WriteString(out, `{"compare":"ok"}`+"\n")
			return err
		},
	}

	var stdout bytes.Buffer
	err := runSGLangCommandWithHooks(context.Background(), []string{
		"-url", srv.URL,
		"-concurrency", "1",
		"-requests", "2",
		"-warmup", "0",
		"-profile-endpoints=false",
		"-finalize-path", finalizePath,
		"-finalize-timeout", "2s",
		"-out-dir", outDir,
		"-pprof", "/tmp/target.pprof",
		"-base-pprof", "/tmp/base.pprof",
	}, &stdout, srv.Client(), hooks)
	if err != nil {
		t.Fatalf("runSGLangCommandWithHooks: %v", err)
	}

	if !reflect.DeepEqual(overviewArgs, []string{"/tmp/target.pprof"}) {
		t.Errorf("overviewArgs = %v, want [/tmp/target.pprof]", overviewArgs)
	}
	if !reflect.DeepEqual(compareArgs, []string{"-json", "/tmp/base.pprof", "/tmp/target.pprof"}) {
		t.Errorf("compareArgs = %v, want [-json /tmp/base.pprof /tmp/target.pprof]", compareArgs)
	}

	data, err := os.ReadFile(filepath.Join(outDir, "sglang-run.json"))
	if err != nil {
		t.Fatalf("read sglang-run.json: %v", err)
	}
	var summary sglangRunSummary
	if err := json.Unmarshal(data, &summary); err != nil {
		t.Fatalf("unmarshal sglang-run.json: %v", err)
	}
	if summary.FinalizeReceipt == nil || !summary.FinalizeReceipt.Complete {
		t.Fatalf("FinalizeReceipt = %+v, want complete receipt", summary.FinalizeReceipt)
	}
	if summary.OverviewPath != filepath.Join(outDir, "overview.json") {
		t.Errorf("OverviewPath = %q, want %q", summary.OverviewPath, filepath.Join(outDir, "overview.json"))
	}
	if summary.ComparePath != filepath.Join(outDir, "compare.json") {
		t.Errorf("ComparePath = %q, want %q", summary.ComparePath, filepath.Join(outDir, "compare.json"))
	}
}

func TestSGLangDriverSummarizeNanosDeterministic(t *testing.T) {
	got := summarizeSGLangNanos([]int64{50, 10, 40, 20, 30, 100, 60, 70, 80, 90})
	want := sglangLatencySummary{
		Count: 10,
		Min:   10,
		P50:   50,
		P90:   90,
		P99:   100,
		Max:   100,
		Mean:  55,
	}
	if got != want {
		t.Errorf("summarizeNanos = %+v, want %+v", got, want)
	}
}

func TestSGLangDriverCommandRegistration(t *testing.T) {
	c, ok := lookupCommand("sglang")
	if !ok || c.name != "sglang" {
		t.Fatalf("lookupCommand(sglang) = %q, %v, want sglang, true", c.name, ok)
	}
	var out bytes.Buffer
	if err := runSGLangCommandWithHooks(context.Background(), []string{"-h"}, &out, nil, sglangHooks{}); err != nil {
		t.Fatalf("sglang -h: %v", err)
	}
	if !strings.Contains(out.String(), "cudaprof sglang") {
		t.Errorf("sglang -h output = %q, want cudaprof sglang", out.String())
	}
}

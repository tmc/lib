package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/nvtelemetry"
)

func agentSelfMetric(t *testing.T, a *Agent, name string) uint64 {
	t.Helper()
	rec := httptest.NewRecorder()
	a.handleMetrics(rec, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	for _, line := range strings.Split(rec.Body.String(), "\n") {
		if v, ok := strings.CutPrefix(line, name+" "); ok {
			n, err := strconv.ParseUint(v, 10, 64)
			if err != nil {
				t.Fatal(err)
			}
			return n
		}
	}
	t.Fatalf("%s missing from /metrics", name)
	return 0
}

// One rejected batch is one delivery failure, both while its target is live
// and after a reload retires it.
func TestAgentDeliveryFailureCountsBatches(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "bad request", http.StatusBadRequest)
	}))
	defer srv.Close()
	d, err := nvtelemetry.NewDelivery(nvtelemetry.DeliveryConfig{Endpoint: srv.URL + "/v1/metrics", Client: srv.Client(), MaxQueuedBatches: 1, MaxQueuedBytes: 4096, MaxBatchBytes: 2048, MaxBatchDataPoints: 10, MaxResponseBytes: 1024, MaxAttempts: 1, BatchTimeout: time.Second, RequestTimeout: time.Second, ShutdownTimeout: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	if err := d.Enqueue(t.Context(), []byte(reloadPayload)); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(3 * time.Second)
	for d.Stats().FailedBatches == 0 {
		if time.Now().After(deadline) {
			t.Fatal("batch did not fail")
		}
		time.Sleep(time.Millisecond)
	}
	if st := d.Stats(); st.RejectedBatches != 1 {
		t.Fatalf("rejected batches = %d, want 1", st.RejectedBatches)
	}

	cfg := &ParsedConfig{ShutdownTimeout: time.Second, MaxAge: time.Second, Interval: time.Hour, Budget: 10, Mock: true}
	a, err := NewAgent(cfg, "", io.Discard, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	a.ctx, a.cancel = context.WithCancel(context.Background())
	defer a.Shutdown(context.Background())
	done := make(chan struct{})
	close(done)
	collector := nvtelemetry.NewCollector("count-test", nvtelemetry.NewFakeSampler(), nvtelemetry.RealClock{}, nvtelemetry.CollectorConfig{}, nil)
	a.target = &runningTarget{ctx: context.Background(), cancel: func() {}, collector: collector, collectorDone: done, metricsDelivery: d}

	const failures = "nvtelemetry_agent_delivery_failures_total"
	if got := agentSelfMetric(t, a, failures); got != 1 {
		t.Errorf("live %s = %d, want 1", failures, got)
	}
	if err := a.ReloadConfig(cfg); err == nil {
		t.Fatal("reload hid the failed delivery")
	}
	if got := agentSelfMetric(t, a, failures); got != 1 {
		t.Errorf("retired %s = %d, want 1", failures, got)
	}
}

// A batch refused by a full queue is dropped, not also failed.
func TestAgentFullQueueCountsDropOnly(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-release:
		case <-r.Context().Done():
		}
	}))
	defer srv.Close()
	defer close(release)
	b, err := json.Marshal(endpointConfig{URL: srv.URL + "/v1/metrics", AllowHTTP: true, Timeout: 10 * time.Second, MaxBytes: 1 << 20})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "metrics.json")
	if err := os.WriteFile(path, b, 0600); err != nil {
		t.Fatal(err)
	}
	cfg := &ParsedConfig{Listen: "127.0.0.1:0", Interval: time.Millisecond, MaxAge: time.Second, Budget: 1000, ShutdownTimeout: 100 * time.Millisecond, Mock: true, IsLoopback: true, OTLPMetricsConfig: path}
	a, err := NewAgent(cfg, "", io.Discard, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	a.ctx, a.cancel = context.WithCancel(t.Context())
	defer a.Shutdown(context.Background())
	if err := a.ReloadConfig(cfg); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(3 * time.Second)
	for agentSelfMetric(t, a, "nvtelemetry_agent_delivery_dropped_total") == 0 {
		if time.Now().After(deadline) {
			t.Fatal("queue did not fill")
		}
		time.Sleep(time.Millisecond)
	}
	if got := agentSelfMetric(t, a, "nvtelemetry_agent_delivery_failures_total"); got != 0 {
		t.Errorf("delivery failures = %d with only full-queue drops, want 0", got)
	}
}

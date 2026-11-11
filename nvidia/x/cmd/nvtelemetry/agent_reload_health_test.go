package main

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/nvtelemetry"
)

// A reload waiting for the old collector to drain holds mu and targetMu.
// Health and metrics requests must still answer.
func TestReloadDrainDoesNotBlockRequests(t *testing.T) {
	cfg := &ParsedConfig{ShutdownTimeout: 5 * time.Second, MaxAge: time.Second, Interval: time.Hour, Budget: 10, Mock: true, BearerToken: "secret"}
	a, err := NewAgent(cfg, "", io.Discard, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	a.ctx, a.cancel = context.WithCancel(context.Background())
	collectorDone := make(chan struct{})
	collector := nvtelemetry.NewCollector("reload-test", nvtelemetry.NewFakeSampler(), nvtelemetry.RealClock{}, nvtelemetry.CollectorConfig{}, nil)
	old := &runningTarget{ctx: context.Background(), cancel: func() {}, collector: collector, collectorDone: collectorDone}
	a.target = old
	t.Cleanup(func() { _ = a.Shutdown(context.Background()) })

	reloaded := make(chan error, 1)
	go func() { reloaded <- a.ReloadConfig(cfg) }()
	deadline := time.Now().Add(3 * time.Second)
	for !old.stopping.Load() {
		if time.Now().After(deadline) {
			t.Fatal("reload did not start draining")
		}
		time.Sleep(time.Millisecond)
	}

	mux := http.NewServeMux()
	a.setupRoutes(mux)
	handler := a.bearerAuth(mux)
	for _, path := range []string{"/healthz", "/readyz", "/metrics"} {
		answered := make(chan int, 1)
		go func() {
			req := httptest.NewRequest(http.MethodGet, path, nil)
			req.Header.Set("Authorization", "Bearer secret")
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, req)
			answered <- rec.Code
		}()
		select {
		case code := <-answered:
			if path != "/readyz" && code != http.StatusOK {
				t.Errorf("%s during reload: status %d", path, code)
			}
		case <-time.After(time.Second):
			t.Errorf("%s did not answer during reload", path)
		}
	}

	close(collectorDone)
	waitCtx := testdeadline.Context(t)
	select {
	case err := <-reloaded:
		if err != nil {
			t.Fatal(err)
		}
	case <-waitCtx.Done():
		t.Fatalf("reload did not finish: %v", context.Cause(waitCtx))
	}
}

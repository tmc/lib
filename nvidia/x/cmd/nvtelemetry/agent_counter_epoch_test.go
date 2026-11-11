package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// The mock sampler emits a gauge and a cumulative counter, as real samplers
// do. Without a counter start the counter is left out and the gauge is still
// delivered; with one, both are.
func TestAgentOTLPMetricsCounterEpoch(t *testing.T) {
	tests := []struct {
		name         string
		counterStart int64
		wantCounter  bool
	}{
		{"no counter start", 0, false},
		{"counter start", 1, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			bodies := make(chan string, 64)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				b, _ := io.ReadAll(r.Body)
				select {
				case bodies <- string(b):
				default:
				}
				w.Header().Set("Content-Type", "application/json")
				io.WriteString(w, "{}")
			}))
			defer srv.Close()
			b, err := json.Marshal(endpointConfig{URL: srv.URL + "/v1/metrics", AllowHTTP: true, Timeout: time.Second, MaxBytes: 1 << 20})
			if err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(t.TempDir(), "metrics.json")
			if err := os.WriteFile(path, b, 0600); err != nil {
				t.Fatal(err)
			}
			cfg := &ParsedConfig{Listen: "127.0.0.1:0", Interval: 5 * time.Millisecond, MaxAge: time.Second, Budget: 100, ShutdownTimeout: 2 * time.Second, Mock: true, IsLoopback: true, OTLPMetricsConfig: path, CounterStartUnixNanos: tt.counterStart}
			a, err := NewAgent(cfg, "", io.Discard, io.Discard)
			if err != nil {
				t.Fatal(err)
			}
			a.ctx, a.cancel = context.WithCancel(t.Context())
			defer a.Shutdown(context.Background())
			waitCtx := testdeadline.Context(t)
			if err := a.ReloadConfig(cfg); err != nil {
				t.Fatal(err)
			}
			select {
			case body := <-bodies:
				if !strings.Contains(body, `"gpu.power_milliwatts"`) {
					t.Errorf("delivered batch lacks the power gauge: %s", body)
				}
				if got := strings.Contains(body, `"gpu.total_energy_millijoules"`); got != tt.wantCounter {
					t.Errorf("energy counter delivered = %v, want %v: %s", got, tt.wantCounter, body)
				}
			case <-waitCtx.Done():
				t.Fatalf("no metrics batch delivered: %v; delivery failures = %d", context.Cause(waitCtx), a.metrics.deliveryFailures.Load())
			}
		})
	}
}

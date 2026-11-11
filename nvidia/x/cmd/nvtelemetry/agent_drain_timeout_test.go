package main

import (
	"context"
	"io"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/nvtelemetry"
)

// A collector that never drains must make reload and shutdown give up
// after ShutdownTimeout and say so, not wait for it.
func TestAgentDrainTimeout(t *testing.T) {
	tests := []struct {
		name string
		run  func(*Agent, *ParsedConfig) error
		want string
	}{
		{"reload", func(a *Agent, cfg *ParsedConfig) error { return a.ReloadConfig(cfg) }, "failed to drain within"},
		{"shutdown", func(a *Agent, _ *ParsedConfig) error { return a.Shutdown(context.Background()) }, "collector drain timed out"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := &ParsedConfig{ShutdownTimeout: 20 * time.Millisecond, MaxAge: time.Second, Interval: time.Hour, Budget: 10, Mock: true}
			a, err := NewAgent(cfg, "", io.Discard, io.Discard)
			if err != nil {
				t.Fatal(err)
			}
			a.ctx, a.cancel = context.WithCancel(context.Background())
			never := make(chan struct{})
			collector := nvtelemetry.NewCollector("drain-test", nvtelemetry.NewFakeSampler(), nvtelemetry.RealClock{}, nvtelemetry.CollectorConfig{}, nil)
			a.target = &runningTarget{ctx: context.Background(), cancel: func() {}, collector: collector, collectorDone: never}
			t.Cleanup(func() {
				close(never)
				_ = a.Shutdown(context.Background())
			})

			waitCtx := testdeadline.Context(t)
			done := make(chan error, 1)
			go func() { done <- tt.run(a, cfg) }()
			select {
			case err := <-done:
				if err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Errorf("%s = %v, want %q", tt.name, err, tt.want)
				}
			case <-waitCtx.Done():
				t.Fatalf("%s waited for a collector that never drains: %v", tt.name, context.Cause(waitCtx))
			}
		})
	}
}

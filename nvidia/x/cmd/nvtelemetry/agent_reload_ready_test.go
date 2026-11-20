package main

import (
	"context"
	"io"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// A stopped target invalidates the metrics handler before it reports done.
// Invalidating after collectorDone closed raced the reload that waits on it:
// the replacement's first sample could be published and then cleared, so
// /readyz and /metrics answered 503 for up to an interval after a reload.
func TestStartTargetInvalidatesBeforeDone(t *testing.T) {
	cfg := &ParsedConfig{ShutdownTimeout: time.Second, MaxAge: time.Hour, Interval: time.Hour, Budget: 10, Mock: true}
	a, err := NewAgent(cfg, "", io.Discard, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	a.ctx, a.cancel = context.WithCancel(context.Background())
	defer a.cancel()
	tgt, err := a.buildTarget(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer tgt.cleanup()
	a.setTarget(tgt)
	a.startTarget(tgt)

	waitCtx := testdeadline.Context(t)
	for !a.getMetricsHandler().Ready() {
		select {
		case <-waitCtx.Done():
			t.Fatalf("first sample not published: %v", context.Cause(waitCtx))
		case <-time.After(time.Millisecond):
		}
	}

	// Hold the handler lock so the exiting target cannot invalidate it,
	// then stop the collector and wait for Run to return.
	a.handlerMu.Lock()
	tgt.stopping.Store(true)
	tgt.cancel()
	_, _ = tgt.collector.Stop()
	select {
	case <-tgt.collectorDone:
		a.handlerMu.Unlock()
		t.Fatal("collectorDone closed before the stopped target invalidated the metrics handler")
	case <-time.After(time.Second):
	}
	a.handlerMu.Unlock()
	select {
	case <-tgt.collectorDone:
	case <-waitCtx.Done():
		t.Fatalf("collectorDone not closed: %v", context.Cause(waitCtx))
	}
	if a.getMetricsHandler().Ready() {
		t.Error("metrics handler still ready after its target stopped")
	}
}

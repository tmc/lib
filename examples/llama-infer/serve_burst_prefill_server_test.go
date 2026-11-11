//go:build !tpu

package main

import (
	"context"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

func TestDefaultAllocCapacityMatchBaseline(t *testing.T) {
	s := defaultServeSettingsSnapshot()
	if s.Model.MaxAllocRows != 512 {
		t.Fatalf("default MaxAllocRows = %d, want 512", s.Model.MaxAllocRows)
	}
	if got := burstPrefillCapacity(s.Model.MaxAllocRows); got != 512 {
		t.Fatalf("burstPrefillCapacity(%d) = %d, want 512", s.Model.MaxAllocRows, got)
	}
	if got := len(stepdesc.PadWidths(burstPrefillCapacity(s.Model.MaxAllocRows))); got != 26 {
		t.Fatalf("len(stepdesc.PadWidths(512)) = %d, want 26", got)
	}
}

func TestBurstPrefillMetadata(t *testing.T) {
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
		"serve.max_alloc_rows":       4096,
		"serve.burst_prefill_tokens": 2048,
	}, Transition: servesettings.ImmediateTransition})
	if err != nil {
		t.Fatal(err)
	}
	s := &TelemetryServer{settings: m}
	if got := s.runtimeSchedulingTelemetry(); got.BurstPrefillTokens != 2048 || got.BurstPrefillError != "" {
		t.Fatalf("bootstrap metadata %+v", got)
	}
	r := m.Apply(context.Background(), servesettings.Update{Layer: "admin", Version: "wide", Values: map[string]any{"serve.burst_prefill_tokens": 4096}})
	if !r.ACK {
		t.Fatal(r.Error)
	}
	if got := s.runtimeSchedulingTelemetry(); got.BurstPrefillTokens != 4096 || got.SettingsGeneration != r.Generation {
		t.Fatalf("live metadata %+v", got)
	}
	before := m.Snapshot()
	r = m.Apply(context.Background(), servesettings.Update{Layer: "admin", Version: "invalid", Values: map[string]any{"serve.burst_prefill_tokens": 4097}})
	if r.ACK || m.Snapshot() != before {
		t.Fatal("invalid budget changed live metadata")
	}
}

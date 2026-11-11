package main

import (
	"context"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

func TestBurstPrefillTokens(t *testing.T) {
	for _, tt := range []struct {
		name    string
		tokens  int
		invalid bool
	}{{"default", 512, false}, {"wide", 2048, false}, {"maximum", 4096, false}, {"unaligned", 513, false}, {"zero", 0, true}, {"negative", -1, true}, {"small", 511, true}, {"too large", 4097, true}} {
		t.Run(tt.name, func(t *testing.T) {
			m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
				"serve.max_alloc_rows":       4096,
				"serve.burst_prefill_tokens": tt.tokens,
			}})
			if (err != nil) != tt.invalid {
				t.Fatalf("budget %d error %v", tt.tokens, err)
			}
			if err == nil {
				capacity := burstPrefillCapacity(m.Snapshot().Prefill.BurstPrefillTokens)
				if capacity < tt.tokens || capacity%32 != 0 || capacity > 4096 {
					t.Fatalf("capacity %d budget %d", capacity, tt.tokens)
				}
			}
		})
	}
	t.Run("exceeds default max alloc rows", func(t *testing.T) {
		if _, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
			"serve.burst_prefill_tokens": 2048,
		}}); err == nil {
			t.Fatal("burst prefill tokens above default serve.max_alloc_rows (512) accepted without raising serve.max_alloc_rows")
		}
	})
}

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

// This is a host admission gate, not a GPU burst-time measurement. Holding the
// row limit at 512 with the knob enabled must fail its exact first-step counts.
func TestBurstPrefillAdmission(t *testing.T) {
	for _, n := range []int{16, 32, 64} {
		for _, tokens := range []int{200, 300, 400} {
			for _, budget := range []int{0, 512, 1024, 2048, 4096} {
				total := n * tokens
				got := min(total, runtimeServeRowBudget(512, budget, 0))
				want := min(total, max(512, budget))
				if got != want {
					t.Fatalf("N=%d tokens=%d budget=%d: first step %d, want %d", n, tokens, budget, got, want)
				}
				for _, decode := range []int{1, 16, 64} {
					got := runtimeServeRowBudget(512, budget, decode) - decode
					if got != 512-decode {
						t.Fatalf("budget=%d decode=%d: mixed prompt rows %d", budget, decode, got)
					}
				}
			}
		}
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

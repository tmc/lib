package main

import (
	"github.com/tmc/lib/examples/internal/servesettings"
	"testing"
	"time"
)

func TestServeTraceSelection(t *testing.T) {
	for _, tt := range []struct {
		name      string
		step      uint64
		ttft, itl time.Duration
		failed    bool
		keep      bool
		rate      int
		reason    string
	}{
		{"baseline", 0, 0, 0, false, true, 4, "baseline"},
		{"sample skip", 1, 0, 0, false, false, 0, "baseline_sample"},
		{"error", 1, 0, 0, true, true, 1, "tail"},
		{"ttft", 1, 21 * time.Millisecond, 0, false, true, 1, "tail"},
		{"itl", 1, 0, 11 * time.Millisecond, false, true, 1, "tail"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var budget serveTraceBudget
			cfg := servesettings.Tracing{BaselineSampleOneInN: 4, TailKeepOnError: true, TailTTFTThresholdMS: 20, TailITLThresholdMS: 10}
			keep, rate, why := budget.selectStep(cfg, tt.step, time.Unix(100, 0), tt.ttft, tt.itl, tt.failed, 3)
			if keep != tt.keep || rate != tt.rate || why != tt.reason {
				t.Fatalf("selection=(%v,%d,%s), want=(%v,%d,%s)", keep, rate, why, tt.keep, tt.rate, tt.reason)
			}
		})
	}
}
func TestServeTraceTargetRate(t *testing.T) {
	var budget serveTraceBudget
	cfg := servesettings.Tracing{BaselineSampleOneInN: 1, TailKeepOnError: true, ContinuousEventsPerMinute: 60}
	start := time.Unix(120, 0)
	weighted := 0
	selected := 0
	// Sixty candidate steps, each containing sixty events: the controller
	// chooses one in sixty, and the retained sample represents 3600 events.
	for i := 1; i <= 60; i++ {
		keep, rate, _ := budget.selectStep(cfg, uint64(i), start.Add(time.Duration(i)*time.Second-time.Nanosecond), 0, 0, false, 60)
		if keep {
			selected += 60
			weighted += rate * 60
		}
	}
	if selected != 60 || weighted != 3600 {
		t.Fatalf("selected=%d weighted=%d, want 60 and 3600", selected, weighted)
	}
	if keep, rate, why := budget.selectStep(cfg, 61, start.Add(59*time.Second), 0, 0, true, 600); !keep || rate != 1 || why != "tail" {
		t.Fatal("forced error tail was sampled")
	}
}

func TestRuntimeServeRowBudget(t *testing.T) {
	if got := runtimeServeRowBudget(512, 2048, 0); got != 2048 {
		t.Fatalf("idle row budget = %d, want 2048", got)
	}
	if got := runtimeServeRowBudget(512, 2048, 1); got != 512 {
		t.Fatalf("mixed row budget = %d, want 512", got)
	}
}

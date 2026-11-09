package main

import (
	"math"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
)

func TestServeAdmissionBudgetFrontier(t *testing.T) {
	// Synthetic fit: decode = 8 + M/2 ms, prompt = 1/4 ms per row.
	// This checks admission behavior, not the GPU latency frontier.
	for _, tt := range []struct {
		name         string
		mult         float64
		decode, want int
	}{
		{"off", 0, 4, 508}, {"tight", 1.1, 4, 4}, {"medium", 1.5, 4, 20}, {"wide", 2, 4, 40}, {"larger_decode", 1.5, 16, 32},
	} {
		t.Run(tt.name, func(t *testing.T) {
			p := serveAdmissionPolicy{StepBudgetMult: tt.mult, DecodeBaseMS: 8, DecodeRowMS: .5, PromptRowMS: .25}
			got, _ := p.promptRows(tt.decode, 512-tt.decode)
			if got != tt.want {
				t.Fatalf("prompt rows = %d, want %d", got, tt.want)
			}
			if got, _ := p.promptRows(0, 512); got != 512 {
				t.Fatalf("idle rows = %d", got)
			}
		})
	}
	p := serveAdmissionPolicy{StepBudgetMS: 11, StepBudgetMult: 2, DecodeBaseMS: 8, DecodeRowMS: .5, PromptRowMS: .25}
	if got, _ := p.promptRows(4, 508); got != 4 {
		t.Fatalf("absolute budget = %d, want 4", got)
	}
	p.StepBudgetMS = 1
	if got, why := p.promptRows(4, 508); got != 1 || why != "step_budget_progress" {
		t.Fatalf("progress = %d, %s", got, why)
	}
}

func TestServeAdmissionValidation(t *testing.T) {
	for _, p := range []servesettings.Scheduler{
		{StepBudgetMS: 10},
		{StepBudgetMult: 1},
		{BurstCoalesceMS: -1},
		{PromptRowMS: math.NaN()},
		{DecodeBaseMS: math.Inf(1)},
		{BurstCoalesceMS: 1e20},
	} {
		if p.Validate() == nil {
			t.Errorf("accepted invalid scheduler policy %+v", p)
		}
	}
	for _, p := range []servesettings.Scheduler{
		{},
		{BurstCoalesceMS: 2},
		{StepBudgetMult: 1.5, DecodeBaseMS: 8, PromptRowMS: .02},
	} {
		if err := p.Validate(); err != nil {
			t.Errorf("valid scheduler policy %+v: %v", p, err)
		}
	}
}

func TestServePromptRowLimit(t *testing.T) {
	for _, tt := range []struct {
		name                     string
		cap, burst, decode, want int
	}{
		{"default", 512, 512, 16, 496}, {"cap128", 128, 512, 16, 128}, {"cap256", 256, 2048, 16, 256}, {"physical", 512, 4096, 64, 448}, {"one", 1, 2048, 64, 1}, {"opening", 1, 2048, 0, 2048},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := *defaultServeSettingsSnapshot()
			s.Prefill.PromptRowsPerStep = tt.cap
			s.Prefill.BurstPrefillTokens = tt.burst
			got, _ := servePromptRowLimit(&s, tt.decode)
			if got != tt.want {
				t.Fatalf("prompt limit %d, want %d", got, tt.want)
			}
		})
	}
	s := *defaultServeSettingsSnapshot()
	s.Scheduler.StepBudgetMS = 14
	s.Scheduler.DecodeBaseMS = 10.75
	s.Scheduler.DecodeRowMS = .035
	s.Scheduler.PromptRowMS = .029
	for _, tt := range []struct{ decode, want int }{{4, 107}, {16, 92}, {64, 34}} {
		got, _ := servePromptRowLimit(&s, tt.decode)
		if got != tt.want {
			t.Fatalf("decode %d: limit %d want %d", tt.decode, got, tt.want)
		}
	}
}

func TestServePromptRowLimitsMatchBaseline(t *testing.T) {
	s := defaultServeSettingsSnapshot()
	for decode := 0; decode <= 64; decode++ {
		got, reason := servePromptRowLimit(s, decode)
		want := serveStepRowBudget(decode, 512) - decode
		if got != want || reason != "capacity" {
			t.Fatalf("decode=%d: limit=(%d, %q), want (%d, %q)", decode, got, reason, want, "capacity")
		}
	}
}

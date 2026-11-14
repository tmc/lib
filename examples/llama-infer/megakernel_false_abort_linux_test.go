//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// TestServeMegakernelFalseAbortRate runs megakernel decode steps with no
// failure injected and counts the steps that stop with AbortDeadline: a
// false abort, since every CTA arrives at every barrier. It runs
// LLAMA_MEGAKERNEL_FALSE_ABORT_STEPS steps (default 1000) at each sync
// budget from the default down to one microsecond, and logs each rate.
//
// The default budget must give no false abort, and a one-nanosecond
// budget, which every barrier wait passes, must abort every step: the
// positive control that a deadline abort is counted when it happens.
// The budgets between are measured, not judged.
func TestServeMegakernelFalseAbortRate(t *testing.T) {
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" {
		t.Skip("native qualification pending: LLAMA_MEGAKERNEL_NATIVE=1 required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	steps := 1000
	if s := os.Getenv("LLAMA_MEGAKERNEL_FALSE_ABORT_STEPS"); s != "" {
		n, err := strconv.Atoi(s)
		if err != nil || n <= 0 {
			t.Fatalf("LLAMA_MEGAKERNEL_FALSE_ABORT_STEPS=%q: want a positive count", s)
		}
		steps = n
	}
	dev, tracker, w, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	t.Setenv("LLAMA_SERVE_MEGAKERNEL", "1")
	step, err := newTestServeStep(t, dev, tracker, w, cfg, 8)
	if err != nil {
		t.Fatalf("newTestServeStep(megakernel): %v", err)
	}
	defer step.close()
	m := step.mega
	if m == nil {
		t.Fatal("step.mega is nil with LLAMA_SERVE_MEGAKERNEL=1")
	}
	t.Logf("grid: %d CTAs of %d threads", m.grid.CTAs, m.grid.ThreadsPerCTA)
	// The budget is a launch argument, so a graph captured before the
	// change replays the old value: drop the step's graphs with it.
	setBudget := func(ns uint64) {
		m.syncBudgetNs = ns
		step.resetCapturedGraphs()
	}
	defer setBudget(serveMegaSyncBudget)

	ctx := context.Background()
	outputs := []int{0, 1}
	budgets := []time.Duration{
		time.Duration(serveMegaSyncBudget), time.Millisecond, 100 * time.Microsecond,
		10 * time.Microsecond, time.Microsecond, time.Nanosecond,
	}
	for _, budget := range budgets {
		setBudget(uint64(budget))
		aborts := 0
		t0 := time.Now()
		for i := range steps {
			// Positions cycle well inside the cache; the step's work does
			// not depend on what the rewritten entries held.
			pos := i % 64
			rows := []serveRow{{token: 3, slot: 0, pos: pos}, {token: 8, slot: 1, pos: pos}}
			_, err := step.run(ctx, rows, outputs)
			var abort *serveMegaAbortError
			switch {
			case err == nil:
			case errors.As(err, &abort) && abort.Cause == stepdesc.AbortDeadline:
				aborts++
			default:
				t.Fatalf("budget %v, step %d: %v", budget, i, err)
			}
		}
		elapsed := time.Since(t0)
		t.Logf("FALSE_ABORT budget=%v steps=%d aborts=%d rate=%.4f wall=%v per_step=%v",
			budget, steps, aborts, float64(aborts)/float64(steps), elapsed, elapsed/time.Duration(steps))
		switch budget {
		case time.Duration(serveMegaSyncBudget):
			if aborts != 0 {
				t.Errorf("default budget %v: %d of %d steps aborted with AbortDeadline, want 0", budget, aborts, steps)
			}
		case time.Nanosecond:
			if aborts != steps {
				t.Errorf("budget 1ns (positive control): %d of %d steps aborted, want all", aborts, steps)
			}
		}
	}
}

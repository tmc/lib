package main

import (
	"errors"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaflightrecorder"
)

// serveFlightOptions is the typed seam for lane63's live Tracing resource.
// Defaults remain off; Dir opts in at startup. Live changes require draining the
// old recorder before replacing its immutable retention and sampling policy.
type serveFlightOptions struct {
	ignoreErrors              bool
	eventBudget               int
	TestDelayStep             uint64
	TestDelay                 time.Duration
	Dir                       string
	Ring, MaxBytes, PerMinute int
	// SampleEvery captures one healthy request in SampleEvery as a
	// baseline bundle. Zero, the default, captures none, so -flight-dir
	// holds only tail bundles unless a caller opts in.
	SampleEvery                          uint64
	StepThreshold, TTFTTarget, ITLTarget time.Duration
	// Reproducers keeps a standalone reproducer of each step at or over
	// StepThreshold, at most PerMinute a minute, under Dir/reproducers.
	// ReproducerKV is how it keeps the KV state the step read:
	// "prefill" (the default) records prefix tokens to rebuild it, and
	// "pages" copies it.
	Reproducers  bool
	ReproducerKV string
}

func (o serveFlightOptions) withDefaults() serveFlightOptions {
	if o.Ring == 0 {
		o.Ring = 4
	}
	if o.MaxBytes == 0 {
		o.MaxBytes = 128 << 20
	}
	if o.PerMinute == 0 {
		o.PerMinute = 2
	}
	if o.StepThreshold == 0 {
		o.StepThreshold = 50 * time.Millisecond
	}
	if o.TTFTTarget == 0 {
		o.TTFTTarget = 500 * time.Millisecond
	}
	if o.ITLTarget == 0 {
		o.ITLTarget = 50 * time.Millisecond
	}
	if o.ReproducerKV == "" {
		o.ReproducerKV = cudaflightrecorder.KVPrefill
	}
	return o
}
func (o serveFlightOptions) validate() error {
	if (o.TestDelayStep == 0) != (o.TestDelay == 0) || o.TestDelay < 0 || o.TestDelay > time.Second || o.Dir == "" || o.Ring < 2 || o.Ring > 64 || o.MaxBytes < 4096 || o.MaxBytes > 1<<30 || o.PerMinute < 1 || o.PerMinute > 60 || o.StepThreshold < 0 || o.TTFTTarget < 0 || o.ITLTarget < 0 || o.Reproducers && (o.StepThreshold == 0 || o.ReproducerKV != cudaflightrecorder.KVPrefill && o.ReproducerKV != cudaflightrecorder.KVPages) {
		return errors.New("serve flight recorder: invalid configuration")
	}
	return nil
}

// budgets returns the escalation budgets of the recorder's coordinator.
func (o serveFlightOptions) budgets() cudaflightrecorder.Budgets {
	b := cudaflightrecorder.DefaultBudgets()
	b.HysteresisCount = 1
	b.MaxRetainedBytes = int64(o.MaxBytes) + 2<<20
	b.MaxTenantCapturesPerHour = o.PerMinute * 60
	return b
}

// tailConfig returns the tail recorder policy for a ring of n device
// buffers. The caller supplies EncodeSnapshot.
func (o serveFlightOptions) tailConfig(n int) cudaflightrecorder.TailConfig {
	return cudaflightrecorder.TailConfig{MaxSteps: n + 1, MaxBytes: o.MaxBytes, Predecessors: n, SnapshotsPerMinute: o.PerMinute, StepThreshold: o.StepThreshold, TTFTTarget: o.TTFTTarget, ITLTarget: o.ITLTarget, SampleEvery: o.SampleEvery, TenantID: "llama-serve"}
}

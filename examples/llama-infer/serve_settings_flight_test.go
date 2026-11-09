//go:build !tpu

package main

import (
	"flag"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
)

func TestFlightSettingsProgrammaticBootstrap(t *testing.T) {
	cfg := Config{FlightRecorder: serveFlightOptions{Dir: "capture", Ring: 8, TestDelayStep: 12, TestDelay: 125 * time.Millisecond}}
	manager, err := newRuntimeSettings(cfg)
	if err != nil {
		t.Fatal(err)
	}
	c := manager.Snapshot().Compiler
	if c.FlightDir != "capture" || c.FlightRingSlots != 8 || c.FlightTestDelayStep != 12 || c.FlightTestDelayNS != int64(125*time.Millisecond) {
		t.Fatalf("programmatic settings ignored: %+v", c)
	}
	cfg.Settings = manager
	if same, err := newRuntimeSettings(cfg); err != nil || same != manager {
		t.Fatalf("matching manager rejected: %v", err)
	}
	cfg.FlightRecorder.Dir = "conflict"
	if _, err := newRuntimeSettings(cfg); err == nil || !strings.Contains(err.Error(), "trace.flight_dir") {
		t.Fatalf("contradictory manager silently ignored: %v", err)
	}
	if _, err := newRuntimeSettings(Config{FlightRecorder: serveFlightOptions{TestDelayStep: uint64(math.MaxInt64) + 1}}); err == nil {
		t.Fatal("uint64 control step wrapped into int64")
	}
}

func TestFlightSettingsDurationFlag(t *testing.T) {
	fs := flag.NewFlagSet("flight", flag.ContinueOnError)
	registerServingSettingsFlags(fs)
	if err := fs.Parse([]string{"-flight-dir=capture", "-flight-test-delay-step=9", "-flight-test-delay=125ms"}); err != nil {
		t.Fatal(err)
	}
	values := make(map[string]string)
	fs.Visit(func(f *flag.Flag) { values[f.Name] = f.Value.String() })
	bootstrap, _, err := servesettings.BootstrapValues(values, nil)
	if err != nil {
		t.Fatal(err)
	}
	manager, err := servesettings.New(servesettings.Options{Bootstrap: bootstrap})
	if err != nil {
		t.Fatal(err)
	}
	if manager.Snapshot().Compiler.FlightTestDelayNS != int64(125*time.Millisecond) {
		t.Fatal("duration flag did not retain nanoseconds")
	}
}

func TestFlightSettingsSnapshotActivation(t *testing.T) {
	manager, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"trace.flight_dir": "snapshot", "trace.flight_ring_slots": 8, "trace.flight_test_delay_step": int64(9), "trace.flight_test_delay_ns": int64(125 * time.Millisecond)}})
	if err != nil {
		t.Fatal(err)
	}
	snapshot := manager.Snapshot()
	before := snapshot.Compiler
	base := serveFlightOptions{Dir: "stale", Ring: 32, TestDelayStep: 1, TestDelay: time.Second, SampleEvery: 7, MaxBytes: 1 << 20}
	got, err := flightOptionsFromSettings(snapshot, base)
	if err != nil {
		t.Fatal(err)
	}
	if got.Dir != "snapshot" || got.Ring != 8 || got.TestDelayStep != 9 || got.TestDelay != 125*time.Millisecond || got.SampleEvery != 1 || got.MaxBytes != 1<<20 || snapshot.Compiler != before {
		t.Fatalf("snapshot activation: %+v", got)
	}
	off, err := servesettings.New(servesettings.Options{})
	if err != nil {
		t.Fatal(err)
	}
	got, err = flightOptionsFromSettings(off.Snapshot(), base)
	if err != nil || got.Dir != "" || got.Ring != 4 || got.TestDelayStep != 0 || got.TestDelay != 0 {
		t.Fatalf("disabled snapshot left stale config active: %+v %v", got, err)
	}
}

func TestFlightSettingsTailUpdates(t *testing.T) {
	manager, err := servesettings.New(servesettings.Options{})
	if err != nil {
		t.Fatal(err)
	}
	current := manager.Snapshot()
	for _, tc := range []struct {
		key    string
		change func(*servesettings.Snapshot)
	}{
		{"trace.tail_keep_on_error", func(s *servesettings.Snapshot) { s.Tracing.TailKeepOnError = !s.Tracing.TailKeepOnError }},
		{"trace.tail_ttft_threshold_ms", func(s *servesettings.Snapshot) { s.Tracing.TailTTFTThresholdMS = 25 }},
		{"trace.tail_itl_threshold_ms", func(s *servesettings.Snapshot) { s.Tracing.TailITLThresholdMS = 5 }},
		{"trace.baseline_sample_one_in_n", func(s *servesettings.Snapshot) { s.Tracing.BaselineSampleOneInN = 7 }},
		{"trace.continuous_events_per_minute", func(s *servesettings.Snapshot) { s.Tracing.ContinuousEventsPerMinute = 1000 }},
	} {
		t.Run(tc.key, func(t *testing.T) {
			next := *current
			tc.change(&next)
			if err := validateFlightTracingUpdate(current, &next, true); err == nil || !strings.Contains(err.Error(), tc.key) {
				t.Fatalf("active flight accepted policy change: %v", err)
			}
			if err := validateFlightTracingUpdate(current, &next, false); err != nil {
				t.Fatalf("inactive recorder blocked live policy: %v", err)
			}
		})
	}
	unrelated := *current
	unrelated.Tracing.Version = "new"
	unrelated.Tracing.HostTiming = true
	unrelated.Tracing.RequestsEnabled = true
	unrelated.Tracing.RequestsToken = "new"
	unrelated.Tracing.RequestsDir = "other"
	unrelated.Tracing.RequestsMaxConcurrent = 2
	unrelated.Tracing.RequestsMaxStepsPerSec = 30
	unrelated.Tracing.IKETOptions = "level=kernel"
	if err := validateFlightTracingUpdate(current, &unrelated, true); err != nil {
		t.Fatalf("unrelated tracing controls refused: %v", err)
	}
}

func TestFlightSettingsInitialTailPolicy(t *testing.T) {
	for _, tc := range []struct {
		name         string
		bootstrap    map[string]any
		sample       uint64
		ttft, itl    time.Duration
		ignoreErrors bool
		budget       int
	}{
		{name: "defaults and zero targets", sample: 1, budget: 30000},
		{name: "configured policy", bootstrap: map[string]any{"trace.tail_keep_on_error": false, "trace.tail_ttft_threshold_ms": 12.5, "trace.tail_itl_threshold_ms": 7.25, "trace.baseline_sample_one_in_n": 7, "trace.continuous_events_per_minute": 1000}, sample: 7, ttft: 12500 * time.Microsecond, itl: 7250 * time.Microsecond, ignoreErrors: true, budget: 1000},
		{name: "upstream target above hard cap", bootstrap: map[string]any{"trace.continuous_events_per_minute": 60000}, sample: 1, budget: 30000},
	} {
		t.Run(tc.name, func(t *testing.T) {
			manager, err := servesettings.New(servesettings.Options{Bootstrap: tc.bootstrap})
			if err != nil {
				t.Fatal(err)
			}
			before := manager.Snapshot().Tracing
			// Nonzero legacy defaults must not override explicit zero snapshot targets.
			base := serveFlightOptions{SampleEvery: 100, TTFTTarget: 500 * time.Millisecond, ITLTarget: 50 * time.Millisecond}
			got, err := flightOptionsFromSettings(manager.Snapshot(), base)
			if err != nil {
				t.Fatal(err)
			}
			if got.SampleEvery != tc.sample || got.TTFTTarget != tc.ttft || got.ITLTarget != tc.itl || got.ignoreErrors != tc.ignoreErrors || got.eventBudget != tc.budget {
				t.Fatalf("initial policy: %+v", got)
			}
			if manager.Snapshot().Tracing != before {
				t.Fatal("activation mutated immutable snapshot")
			}
		})
	}
}

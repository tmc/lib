//go:build !tpu

package main

import (
	"flag"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

func TestFlightReproducerOptions(t *testing.T) {
	tests := []struct {
		name   string
		opts   serveFlightOptions
		wantKV string
		valid  bool
	}{
		{"off", serveFlightOptions{Dir: "d"}, iket.KVPrefill, true},
		{"off ignores kv", serveFlightOptions{Dir: "d", ReproducerKV: "remote"}, "remote", true},
		{"default kv", serveFlightOptions{Dir: "d", Reproducers: true}, iket.KVPrefill, true},
		{"pages", serveFlightOptions{Dir: "d", Reproducers: true, ReproducerKV: iket.KVPages}, iket.KVPages, true},
		{"unknown kv", serveFlightOptions{Dir: "d", Reproducers: true, ReproducerKV: "remote"}, "remote", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			o := tt.opts.withDefaults()
			if o.ReproducerKV != tt.wantKV {
				t.Errorf("ReproducerKV = %q, want %q", o.ReproducerKV, tt.wantKV)
			}
			if err := o.validate(); (err == nil) != tt.valid {
				t.Errorf("validate() = %v, want valid %v", err, tt.valid)
			}
		})
	}
	o := serveFlightOptions{Dir: "d", Reproducers: true}.withDefaults()
	o.StepThreshold = 0
	if o.validate() == nil {
		t.Error("reproducers with no step threshold validated")
	}
}

// TestFlightReproducerOptionsFromSettings checks that programmatic
// reproducer options reach the settings snapshot and come back from it,
// and that a manager contradicting them is refused.
func TestFlightReproducerOptionsFromSettings(t *testing.T) {
	for _, kv := range []string{"", iket.KVPages} {
		cfg := Config{FlightRecorder: serveFlightOptions{Dir: "snapshot", Reproducers: true, ReproducerKV: kv}}
		manager, err := newRuntimeSettings(cfg)
		if err != nil {
			t.Fatal(err)
		}
		got, err := flightOptionsFromSettings(manager.Snapshot(), serveFlightOptions{})
		if err != nil {
			t.Fatal(err)
		}
		want := kv
		if want == "" {
			want = iket.KVPrefill
		}
		if !got.Reproducers || got.ReproducerKV != want || got.Dir != "snapshot" {
			t.Errorf("kv %q: got Reproducers %v, ReproducerKV %q, Dir %q", kv, got.Reproducers, got.ReproducerKV, got.Dir)
		}
		if err := got.validate(); err != nil {
			t.Errorf("kv %q: validate: %v", kv, err)
		}
	}
	off, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"trace.flight_dir": "snapshot"}})
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{Settings: off, FlightRecorder: serveFlightOptions{Reproducers: true}}
	if _, err := newRuntimeSettings(cfg); err == nil {
		t.Error("manager without reproducers accepted reproducer options")
	}
	on, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"trace.flight_dir": "snapshot", "trace.flight_reproducers": true, "trace.flight_reproducer_kv": iket.KVPages}})
	if err != nil {
		t.Fatal(err)
	}
	cfg = Config{Settings: on, FlightRecorder: serveFlightOptions{Dir: "snapshot", Reproducers: true, ReproducerKV: iket.KVPages}}
	if got, err := newRuntimeSettings(cfg); err != nil || got != on {
		t.Errorf("matching manager refused: %v", err)
	}
}

// TestReplayDelayFlag checks that the registry's flag parser reads
// -replay-test-delay as a duration, as main's flag does.
func TestReplayDelayFlag(t *testing.T) {
	fs := flag.NewFlagSet("replay", flag.ContinueOnError)
	registerServingSettingsFlags(fs)
	if err := fs.Parse([]string{"-replay-test-delay=2ms"}); err != nil {
		t.Fatal(err)
	}
	if got := fs.Lookup("replay-test-delay").Value.(flag.Getter).Get(); got != int64(2*time.Millisecond) {
		t.Fatalf("-replay-test-delay=2ms parsed as %v (%T)", got, got)
	}
}

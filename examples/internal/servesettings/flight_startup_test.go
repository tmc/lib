package servesettings

import (
	"context"
	"strings"
	"testing"
	"time"
)

func TestFlightStartupBootstrap(t *testing.T) {
	flags := map[string]string{"flight-dir": "capture", "flight-ring": "8", "flight-test-delay-step": "42", "flight-test-delay": "125ms"}
	values, sources, err := BootstrapValues(flags, nil)
	if err != nil {
		t.Fatal(err)
	}
	m, err := New(Options{Bootstrap: values, BootstrapSources: sources})
	if err != nil {
		t.Fatal(err)
	}
	c := m.Snapshot().Compiler
	if c.FlightDir != "capture" || c.FlightRingSlots != 8 || c.FlightTestDelayStep != 42 || c.FlightTestDelayNS != int64(125*time.Millisecond) {
		t.Fatalf("bootstrap: %+v", c)
	}
	for _, key := range []string{"trace.flight_dir", "trace.flight_ring_slots", "trace.flight_test_delay_step", "trace.flight_test_delay_ns"} {
		if m.Snapshot().Sources[key] != "bootstrap_flag" {
			t.Fatalf("%s provenance: %q", key, m.Snapshot().Sources[key])
		}
		sp, ok := findSpec(key)
		if !ok || sp.Resource != "compiler" || sp.Mutability != "restart_only" || sp.RestartReason == "" {
			t.Fatalf("%s metadata: %+v", key, sp)
		}
	}
}

func TestFlightStartupBounds(t *testing.T) {
	for _, tc := range []struct {
		name, step, delay, ring, dir string
		wantError                    bool
	}{
		{"disabled", "0", "0s", "4", "", false},
		{"numeric nanoseconds", "1", "125000000", "2", "capture", false},
		{"largest step", "9223372036854775807", "1ns", "64", "capture", false},
		{"step overflow", "18446744073709551615", "1ms", "4", "capture", true},
		{"negative step", "-1", "1ms", "4", "capture", true},
		{"bad duration", "1", "forever", "4", "capture", true},
		{"duration overflow", "1", "9223372036854775808", "4", "capture", true},
		{"negative delay", "1", "-1ms", "4", "capture", true},
		{"long delay", "1", "2s", "4", "capture", true},
		{"step without delay", "1", "0s", "4", "capture", true},
		{"delay without step", "0", "1ms", "4", "capture", true},
		{"control without recorder", "1", "1ms", "4", "", true},
		{"small ring", "0", "0s", "1", "", true},
		{"large ring", "0", "0s", "65", "", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			values, _, err := BootstrapValues(map[string]string{"flight-test-delay-step": tc.step, "flight-test-delay": tc.delay, "flight-ring": tc.ring, "flight-dir": tc.dir}, nil)
			if err == nil {
				_, err = New(Options{Bootstrap: values})
			}
			if (err != nil) != tc.wantError {
				t.Fatalf("error=%v wantError=%v", err, tc.wantError)
			}
		})
	}
}

func TestFlightStartupUpdatesRequireRestart(t *testing.T) {
	for _, tc := range []struct {
		key   string
		value any
	}{
		{"trace.flight_dir", "other"}, {"trace.flight_ring_slots", 8}, {"trace.flight_test_delay_step", int64(1)}, {"trace.flight_test_delay_ns", int64(1)},
	} {
		t.Run(tc.key, func(t *testing.T) {
			activated := false
			m, err := New(Options{Transition: func(context.Context, *Snapshot, *Snapshot, func()) error { activated = true; return nil }})
			if err != nil {
				t.Fatal(err)
			}
			before := m.Snapshot()
			result := m.Apply(context.Background(), Update{Layer: "admin", Version: "flight-update", Values: map[string]any{tc.key: tc.value}})
			if result.ACK || !strings.Contains(result.Error, "requires restart") || activated || m.Snapshot() != before {
				t.Fatalf("restart mutation became active: %+v", result)
			}
		})
	}
}

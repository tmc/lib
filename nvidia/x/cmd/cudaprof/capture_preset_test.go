package main

import (
	"strings"
	"testing"
)

func TestParseCaptureArgsPresetParity(t *testing.T) {
	o, err := parseCaptureArgs([]string{"--no-inject", "--preset=parity", "--", "/bin/true"})
	if err != nil {
		t.Fatalf("parseCaptureArgs(--preset=parity): %v", err)
	}
	if o.Preset != "parity" {
		t.Fatalf("Preset = %q, want parity", o.Preset)
	}
	if !o.Trace || !o.APIActivity || !o.GEMMs || o.Markers != "on" || !o.UnifiedMemory ||
		!o.MemoryTimeline || !o.GraphLifecycle || !o.CaptureActiveModules || !o.StampDevice || !o.ObserveIsolation {
		t.Fatalf("preset=parity did not enable expected flags: %+v", o)
	}
	if o.HostSampleHz != parityPresetHostSampleHz || !o.hostSampleSet {
		t.Fatalf("HostSampleHz = (%d, set=%v), want (%d, true)", o.HostSampleHz, o.hostSampleSet, parityPresetHostSampleHz)
	}
}

func TestParseCaptureArgsPresetParityOverrides(t *testing.T) {
	o, err := parseCaptureArgs([]string{
		"--no-inject",
		"--preset", "parity",
		"--gemms=false",
		"--host-sample-hz=0",
		"--unified-memory=false",
		"--isolation-receipt=/tmp/receipt.json",
		"--", "/bin/true",
	})
	if err != nil {
		t.Fatalf("parseCaptureArgs with overrides: %v", err)
	}
	if o.GEMMs {
		t.Fatal("expected explicit --gemms=false to override preset=parity")
	}
	if o.HostSampleHz != 0 {
		t.Fatalf("HostSampleHz = %d, want 0", o.HostSampleHz)
	}
	if o.UnifiedMemory {
		t.Fatal("expected explicit --unified-memory=false to override preset=parity")
	}
	if o.ObserveIsolation || o.IsolationReceipt != "/tmp/receipt.json" {
		t.Fatalf("expected --isolation-receipt to clear preset ObserveIsolation, got observe=%v receipt=%q", o.ObserveIsolation, o.IsolationReceipt)
	}
}

func TestParseCaptureArgsPresetUnknown(t *testing.T) {
	_, err := parseCaptureArgs([]string{"--no-inject", "--preset=bogus", "--", "/bin/true"})
	if err == nil || !strings.Contains(err.Error(), "unknown capture preset") {
		t.Fatalf("expected unknown capture preset error, got %v", err)
	}
}

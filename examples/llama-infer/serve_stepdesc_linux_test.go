//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// TestDescriptorTracingRefused checks that descriptor-driven serving refuses
// a step built with in-kernel or request tracing, at startup and per step,
// with an error that names the setting and what to change. Both refusals
// come before any CUDA call, so the test needs no GPU.
func TestDescriptorTracingRefused(t *testing.T) {
	d := &stepdesc.Descriptor{Rows: []stepdesc.Row{{Token: 1}}, Outputs: []uint32{0}}
	d.SetActive(0, 1)
	tests := []struct {
		name  string
		step  *serveStep
		want  error
		names []string
	}{
		{"iket", &serveStep{iket: &serveIKET{}}, errDescIKET, []string{"-serve-iket", "-serve-iket-otlp-out", "-serve-iket-perfetto-out", "-serve-descriptors"}},
		{"request trace", &serveStep{reqTrace: &serveRequestTrace{}}, errDescRequestTrace, []string{"-trace-requests", "-serve-descriptors"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := &serveBackend{step: tt.step}
			err := b.initDescriptors(serveDescriptorOptions{enabled: true}, "")
			if !errors.Is(err, tt.want) {
				t.Fatalf("initDescriptors = %v, want %v", err, tt.want)
			}
			if b.desc != nil {
				t.Error("initDescriptors installed a planner although it refused")
			}
			for _, n := range tt.names {
				if !strings.Contains(err.Error(), n) {
					t.Errorf("startup error %q does not name %s", err, n)
				}
			}
			if _, err := tt.step.runDescriptor(context.Background(), d); !errors.Is(err, tt.want) {
				t.Errorf("runDescriptor = %v, want %v", err, tt.want)
			}
			// With descriptors off the same step starts as it did before.
			off := &serveBackend{step: tt.step}
			if err := off.initDescriptors(serveDescriptorOptions{}, ""); err != nil || off.desc != nil {
				t.Errorf("initDescriptors with descriptors off = %v, planner %v", err, off.desc)
			}
		})
	}
}

// TestServeDescRows checks that descriptor rows carry each row's packed
// sequence, not one looked up by slot: rows 0 and 2 share slot 3 across a
// slot reuse and keep their own sequences.
func TestServeDescRows(t *testing.T) {
	rows := []serveRow{{token: 5, slot: 3, pos: 9, seq: 11}, {token: 6, slot: 1, pos: 0, seq: 12}, {token: 7, slot: 3, pos: 0, seq: 13}}
	want := []stepdesc.Row{{Token: 5, Pos: 9, Slot: 3, Seq: 11}, {Token: 6, Pos: 0, Slot: 1, Seq: 12}, {Token: 7, Pos: 0, Slot: 3, Seq: 13}}
	if got := serveDescRows(rows); !slices.Equal(got, want) {
		t.Errorf("serveDescRows = %+v, want %+v", got, want)
	}
}

// TestDescriptorSettingsChange checks that a live settings change that
// alters how steps launch is refused while descriptors are on, and
// accepted when they are off or when it leaves the launch alone.
func TestDescriptorSettingsChange(t *testing.T) {
	p := &serveDescPlanner{eager: false, tiled: true}
	tests := []struct {
		name string
		p    *serveDescPlanner
		step *serveStep
		ok   bool
	}{
		{"unchanged", p, &serveStep{eager: false, tiled: true}, true},
		{"eager", p, &serveStep{eager: true, tiled: true}, false},
		{"untiled", p, &serveStep{eager: false, tiled: false}, false},
		{"descriptors off", nil, &serveStep{eager: true, tiled: false}, true},
	}
	for _, tt := range tests {
		err := tt.p.checkStep(tt.step)
		if (err == nil) != tt.ok {
			t.Errorf("%s: checkStep = %v, want ok %v", tt.name, err, tt.ok)
		}
		if err != nil && !strings.Contains(err.Error(), "-serve-descriptors") {
			t.Errorf("%s: error %q does not name -serve-descriptors", tt.name, err)
		}
	}
}

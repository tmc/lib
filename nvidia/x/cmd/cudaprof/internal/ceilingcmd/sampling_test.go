// Copyright 2026 The Authors. All rights reserved.

package ceilingcmd

import (
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

func TestMedianElapsed(t *testing.T) {
	for _, tt := range []struct {
		samples []float64
		want    float64
	}{
		{[]float64{5, 1, 2}, 2},
		{[]float64{5, 9, 1, 2}, 3.5},
		{[]float64{1, 9, 6, 5, 2, 10, 3, 4, 8, 7}, 5.5},
	} {
		if got := medianElapsed(tt.samples); got != tt.want {
			t.Errorf("medianElapsed(%v) = %v, want %v", tt.samples, got, tt.want)
		}
	}
}

func TestSMISample(t *testing.T) {
	id := driver.Uuid{Bytes: [16]byte{0xab, 0xcd, 0xef, 0x12, 0x34, 0x56, 0x78, 0x90, 9, 8, 7, 6, 5, 4, 3, 2}}
	const gpu = "GPU-abcdef12-3456-7890-0908-070605040302"
	if got := smiDeviceID(id); got != gpu {
		t.Fatalf("smiDeviceID = %q, want %q", got, gpu)
	}
	if got := smiDeviceID(driver.Uuid{}); got != "" {
		t.Fatalf("smiDeviceID with no identity = %q, want empty", got)
	}
	for _, tt := range []struct {
		name, row    string
		current, max uint32
		power        float64
	}{
		{"match", gpu + ", 1280, 2190, 74.15\n", 1280, 2190, 74.15},
		{"unsupported", gpu + ", N/A, 2190, [Not Supported]", 0, 2190, 0},
		{"wrong device", "GPU-abcdef12-3456-7890-0908-070605040303, 1280, 2190, 77", 0, 0, 0},
		{"short", gpu + ", 1280", 0, 0, 0},
		{"multiple", gpu + ", 1280, 2190, 77\n" + gpu + ", 900, 2190, 70", 0, 0, 0},
		{"invalid", gpu + ", -1, bogus, NaN", 0, 0, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			current, max, power := parseSMISample(gpu, tt.row)
			if current != tt.current || max != tt.max || power != tt.power {
				t.Errorf("got %d, %d, %g; want %d, %d, %g", current, max, power, tt.current, tt.max, tt.power)
			}
		})
	}
}

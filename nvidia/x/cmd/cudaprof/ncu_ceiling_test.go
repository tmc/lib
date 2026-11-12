package main

import (
	"strings"
	"testing"
)

// TestPopulateNCURooflineMetricsRefusesOtherDevice checks that a row from a
// device whose architecture is unknown, or not in the ceiling table, is not
// scored against GB10's 239.6 GB/s.
func TestPopulateNCURooflineMetricsRefusesOtherDevice(t *testing.T) {
	f := func(v float64) *float64 { return &v }
	i := func(v int64) *int64 { return &v }
	// 2740.48 GB/s for 1 us: an H200 copy rate. Against GB10's 239.6 GB/s
	// ceiling it reads as 1143.77%.
	const gb10Pct = 1143.77
	tests := []struct {
		name       string
		dev        captureDevice
		row        DeltaNCURow
		wantPct    *float64
		wantSource string
	}{
		{
			name:       "no arch, no ncu percentage",
			row:        DeltaNCURow{DRAMReadBytes: i(2740480), NCUDurationUS: f(1)},
			wantSource: "unknown ceiling: no device recorded",
		},
		{
			name:       "no arch, ncu percentage",
			row:        DeltaNCURow{DRAMReadBytes: i(2740480), NCUDurationUS: f(1), DRAMThroughputPct: f(57.1)},
			wantPct:    f(57.1),
			wantSource: "ncu dram throughput; unknown ceiling: no device recorded",
		},
		{
			name:       "arch without a ceiling",
			dev:        captureDevice{Arch: "sm_100a"},
			row:        DeltaNCURow{DRAMReadBytes: i(2740480), NCUDurationUS: f(1)},
			wantSource: "unknown ceiling: cudaroofline: unknown architecture",
		},
		{
			name:       "hopper arch only",
			dev:        captureDevice{Arch: "sm_90a"},
			row:        DeltaNCURow{DRAMReadBytes: i(2740480), NCUDurationUS: f(1)},
			wantPct:    f(81.81),
			wantSource: "arch table sm_90 3350.0 GB/s (unverified)",
		},
		{
			// The device entry wins over the sm_90 row, which is the H100's.
			name:       "H200",
			dev:        captureDevice{Name: "NVIDIA H200", Arch: "sm_90"},
			row:        DeltaNCURow{DRAMReadBytes: i(2740480), NCUDurationUS: f(1)},
			wantPct:    f(100),
			wantSource: "device table NVIDIA H200 2740.5 GB/s (measured)",
		},
		{
			name:       "device without an entry falls to its arch",
			dev:        captureDevice{Name: "NVIDIA H100 80GB HBM3", Arch: "sm_90"},
			row:        DeltaNCURow{DRAMReadBytes: i(2740480), NCUDurationUS: f(1)},
			wantPct:    f(81.81),
			wantSource: "arch table sm_90 3350.0 GB/s (unverified)",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			nr := tt.row
			populateNCURooflineMetrics(&nr, tt.dev)
			if nr.AchievedGBps == nil || *nr.AchievedGBps != 2740.48 {
				t.Fatalf("AchievedGBps = %v, want 2740.48", nr.AchievedGBps)
			}
			switch {
			case nr.PctMemCeiling != nil && *nr.PctMemCeiling == gb10Pct:
				t.Fatalf("PctMemCeiling = %v: scored against GB10's ceiling", *nr.PctMemCeiling)
			case tt.wantPct == nil && nr.PctMemCeiling != nil:
				t.Errorf("PctMemCeiling = %v, want unset", *nr.PctMemCeiling)
			case tt.wantPct != nil && (nr.PctMemCeiling == nil || *nr.PctMemCeiling != *tt.wantPct):
				t.Errorf("PctMemCeiling = %v, want %v", nr.PctMemCeiling, *tt.wantPct)
			}
			if !strings.HasPrefix(nr.MemCeilingSource, tt.wantSource) {
				t.Errorf("MemCeilingSource = %q, want prefix %q", nr.MemCeilingSource, tt.wantSource)
			}
		})
	}
}

package main

import (
	"bytes"
	"strings"
	"testing"
)

// Identical launch durations can acquire different exclusive charges solely
// through overlap and launch order. The charge distribution is not evidence
// that a kernel became slower.
func TestCompareExclusiveSpreadIsNotDuration(t *testing.T) {
	base := []rec{
		{subtype: "kernel", name: "a", start: 100, end: 200, stream: 1},
		{subtype: "kernel", name: "b", start: 150, end: 250, stream: 2},
	}
	tests := []struct {
		name      string
		target    []rec
		wantBase  int64
		wantOther int64
	}{
		{
			name: "overlap removed",
			target: []rec{
				{subtype: "kernel", name: "a", start: 100, end: 200, stream: 1},
				{subtype: "kernel", name: "b", start: 200, end: 300, stream: 2},
			},
			wantBase: 50, wantOther: 100,
		},
		{
			name: "earliest launch reversed",
			target: []rec{
				{subtype: "kernel", name: "b", start: 100, end: 200, stream: 2},
				{subtype: "kernel", name: "a", start: 150, end: 250, stream: 1},
			},
			wantBase: 50, wantOther: 100,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := compareCaptures(compareCapture(base, phaseStatus(50, 350)), compareCapture(tt.target, phaseStatus(50, 350)), nil, nil, compareOptions{phase: -1})
			if err != nil {
				t.Fatal(err)
			}
			found := false
			for _, op := range c.Ops {
				if op.BaseLaunches != 1 || op.TargetLaunches != 1 || op.BaseSummedNanos != 100 || op.TargetSummedNanos != 100 || op.BaseMedianNanos != 100 || op.TargetMedianNanos != 100 {
					t.Fatalf("raw durations/counts changed: %+v", op)
				}
				if op.Op == "b" {
					found = true
					if op.BaseSpread.P50 != tt.wantBase || op.TargetSpread.P50 != tt.wantOther {
						t.Errorf("exclusive medians = %d, %d; want %d, %d", op.BaseSpread.P50, op.TargetSpread.P50, tt.wantBase, tt.wantOther)
					}
				}
			}
			if !found {
				t.Fatal("missing op b")
			}
			if err := checkIdentity(c); err != nil {
				t.Fatal(err)
			}
			var out bytes.Buffer
			if err := c.write(&out); err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(out.String(), "Overlap and launch order affect exclusive charges; these are not launch durations or a critical path.") {
				t.Fatalf("missing accounting caveat:\n%s", out.String())
			}
		})
	}
}

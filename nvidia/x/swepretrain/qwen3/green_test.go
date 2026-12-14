package qwen3

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

func TestPlanSMLimit(t *testing.T) {
	gb10 := graph.Granularity{Min: 8, Alignment: 8, Groups: 6, IgnoreCoscheduling: true}
	gb10Cosched := graph.Granularity{Min: 8, Alignment: 8, Groups: 4, IgnoreCoscheduling: false}

	tests := []struct {
		name     string
		arch     string
		totalSMs int
		g        graph.Granularity
		smLimit  int
		wantErr  bool
	}{
		{name: "gb10_8sm", arch: "sm_121", totalSMs: 48, g: gb10, smLimit: 8},
		{name: "gb10_16sm", arch: "sm_121", totalSMs: 48, g: gb10, smLimit: 16},
		{name: "gb10_24sm", arch: "sm_121", totalSMs: 48, g: gb10, smLimit: 24},
		{name: "gb10_32sm", arch: "sm_121", totalSMs: 48, g: gb10, smLimit: 32},
		{name: "gb10_40sm", arch: "sm_121", totalSMs: 48, g: gb10, smLimit: 40},
		{name: "gb10_48sm", arch: "sm_121", totalSMs: 48, g: gb10, smLimit: 48},
		{name: "gb10_non_multiple", arch: "sm_121", totalSMs: 48, g: gb10, smLimit: 12, wantErr: true},
		{name: "gb10_exceeds_total", arch: "sm_121", totalSMs: 48, g: gb10, smLimit: 56, wantErr: true},
		{name: "gb10_cosched_cap", arch: "sm_121", totalSMs: 48, g: gb10Cosched, smLimit: 40, wantErr: true},
		{name: "zero_limit", arch: "sm_121", totalSMs: 48, g: gb10, smLimit: 0, wantErr: true},
		{name: "negative_limit", arch: "sm_121", totalSMs: 48, g: gb10, smLimit: -8, wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			plan, err := planSMLimit(tc.arch, tc.totalSMs, tc.g, tc.smLimit)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("planSMLimit(%d) succeeded, want error", tc.smLimit)
				}
				return
			}
			if err != nil {
				t.Fatalf("planSMLimit(%d): %v", tc.smLimit, err)
			}
			if err := graph.VerifyPlan(plan); err != nil {
				t.Fatalf("VerifyPlan: %v", err)
			}
			if len(plan.Partitions) != 1 || plan.Partitions[0].SMs != tc.smLimit {
				t.Fatalf("got partitions=%+v, want single partition with %d SMs", plan.Partitions, tc.smLimit)
			}
		})
	}
}

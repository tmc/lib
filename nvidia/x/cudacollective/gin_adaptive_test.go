package cudacollective_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacollective"
	"github.com/tmc/lib/nvidia/x/cudair"
)

func TestPlanAdaptiveGINCollective(t *testing.T) {
	m := makeGINMembership(t, 5, true)
	op := cudacollective.OperationDescriptor{
		Kind:     cudacollective.KindAllGather,
		DataType: cudair.Float32,
		Count:    256,
		Topology: cudacollective.TopologyRDMA,
	}

	tests := []struct {
		name              string
		rails             []cudacollective.GINRailHealth
		fallback          cudacollective.TransportType
		wantTransport     cudacollective.TransportType
		wantNilPlan       bool
		wantStepRails     []int
		wantActiveRails   []int
		wantDegradedRails []int
		wantBwGBps        float64
		wantReason        string
	}{
		{
			name: "all_healthy_4_rails",
			rails: []cudacollective.GINRailHealth{
				{RailIndex: 0, ObservedBwGBps: 50.0},
				{RailIndex: 1, ObservedBwGBps: 50.0},
				{RailIndex: 2, ObservedBwGBps: 0}, // defaults to 50.0
				{RailIndex: 3, ObservedBwGBps: 50.0},
			},
			fallback:        cudacollective.TransportTypeNVLSHM,
			wantTransport:   cudacollective.TransportTypeGIN,
			wantStepRails:   []int{0, 1, 2, 3},
			wantActiveRails: []int{0, 1, 2, 3},
			wantBwGBps:      200.0,
		},
		{
			name: "partial_rail_failure_1_stalled_1_degraded_2_healthy",
			rails: []cudacollective.GINRailHealth{
				{RailIndex: 0, Stalled: true, ErrorCount: 14},
				{RailIndex: 1, ObservedBwGBps: 90.0},
				{RailIndex: 2, Degraded: true, ObservedBwGBps: 15.0, ErrorCount: 3},
				{RailIndex: 3, ObservedBwGBps: 95.0},
			},
			fallback:          cudacollective.TransportTypeNVLSHM,
			wantTransport:     cudacollective.TransportTypeGIN,
			wantStepRails:     []int{1, 3, 1, 3},
			wantActiveRails:   []int{1, 3},
			wantDegradedRails: []int{2},
			wantBwGBps:        185.0,
		},
		{
			name: "degraded_only_2_stalled_2_degraded",
			rails: []cudacollective.GINRailHealth{
				{RailIndex: 0, Stalled: true, ErrorCount: 20},
				{RailIndex: 1, Degraded: true, ObservedBwGBps: 0, ErrorCount: 2}, // defaults to 12.5
				{RailIndex: 2, Stalled: true, ErrorCount: 19},
				{RailIndex: 3, Degraded: true, ObservedBwGBps: 17.5, ErrorCount: 4},
			},
			fallback:          cudacollective.TransportTypeNVLSHM,
			wantTransport:     cudacollective.TransportTypeGIN,
			wantStepRails:     []int{1, 3, 1, 3},
			wantActiveRails:   []int{1, 3},
			wantDegradedRails: []int{1, 3},
			wantBwGBps:        30.0,
			wantReason:        "gin_degraded_rails_only",
		},
		{
			name: "all_stalled_explicit_fallback",
			rails: []cudacollective.GINRailHealth{
				{RailIndex: 0, Stalled: true, ErrorCount: 32},
				{RailIndex: 1, Stalled: true, ErrorCount: 28},
			},
			fallback:      cudacollective.TransportTypeNVLSHM,
			wantTransport: cudacollective.TransportTypeNVLSHM,
			wantNilPlan:   true,
			wantBwGBps:    0,
			wantReason:    "all_gin_rails_stalled",
		},
		{
			name: "all_stalled_default_fallback",
			rails: []cudacollective.GINRailHealth{
				{RailIndex: 0, Stalled: true, ErrorCount: 11},
				{RailIndex: 1, Stalled: true, ErrorCount: 9},
			},
			fallback:      cudacollective.TransportTypeGIN,
			wantTransport: cudacollective.TransportTypeNCCLTest,
			wantNilPlan:   true,
			wantBwGBps:    0,
			wantReason:    "all_gin_rails_stalled",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := cudacollective.PlanAdaptiveGINCollective(m, op, 4, tc.rails, tc.fallback)
			if err != nil {
				t.Fatalf("PlanAdaptiveGINCollective: %v", err)
			}
			if got.SelectedTransport != tc.wantTransport {
				t.Fatalf("SelectedTransport = %v, want %v", got.SelectedTransport, tc.wantTransport)
			}
			if tc.wantNilPlan && got.Plan != nil {
				t.Fatalf("Plan = %+v, want nil", got.Plan)
			}
			if !tc.wantNilPlan && got.Plan == nil {
				t.Fatal("Plan = nil, want non-nil")
			}
			if !slices.Equal(got.StepRails, tc.wantStepRails) {
				t.Fatalf("StepRails = %v, want %v", got.StepRails, tc.wantStepRails)
			}
			if !slices.Equal(got.ActiveRails, tc.wantActiveRails) {
				t.Fatalf("ActiveRails = %v, want %v", got.ActiveRails, tc.wantActiveRails)
			}
			if !slices.Equal(got.DegradedRails, tc.wantDegradedRails) {
				t.Fatalf("DegradedRails = %v, want %v", got.DegradedRails, tc.wantDegradedRails)
			}
			if got.EffectiveBwGBps != tc.wantBwGBps {
				t.Fatalf("EffectiveBwGBps = %v, want %v", got.EffectiveBwGBps, tc.wantBwGBps)
			}
			if got.FallbackReason != tc.wantReason {
				t.Fatalf("FallbackReason = %q, want %q", got.FallbackReason, tc.wantReason)
			}
		})
	}

	errCases := []struct {
		name     string
		m        cudacollective.Membership
		op       cudacollective.OperationDescriptor
		contexts int
		rails    []cudacollective.GINRailHealth
		fallback cudacollective.TransportType
	}{
		{
			name:     "empty_rails",
			m:        m,
			op:       op,
			contexts: 2,
			rails:    nil,
			fallback: cudacollective.TransportTypeNVLSHM,
		},
		{
			name:     "negative_rail_index",
			m:        m,
			op:       op,
			contexts: 2,
			rails:    []cudacollective.GINRailHealth{{RailIndex: -1, ObservedBwGBps: 50}},
			fallback: cudacollective.TransportTypeNVLSHM,
		},
		{
			name:     "duplicate_rail_index",
			m:        m,
			op:       op,
			contexts: 2,
			rails: []cudacollective.GINRailHealth{
				{RailIndex: 1, ObservedBwGBps: 50},
				{RailIndex: 1, ObservedBwGBps: 50},
			},
			fallback: cudacollective.TransportTypeNVLSHM,
		},
		{
			name:     "negative_bandwidth",
			m:        m,
			op:       op,
			contexts: 2,
			rails:    []cudacollective.GINRailHealth{{RailIndex: 0, ObservedBwGBps: -5.0}},
			fallback: cudacollective.TransportTypeNVLSHM,
		},
		{
			name:     "nan_bandwidth",
			m:        m,
			op:       op,
			contexts: 2,
			rails:    []cudacollective.GINRailHealth{{RailIndex: 0, ObservedBwGBps: math.NaN()}},
			fallback: cudacollective.TransportTypeNVLSHM,
		},
		{
			name:     "invalid_fallback_transport",
			m:        m,
			op:       op,
			contexts: 2,
			rails:    []cudacollective.GINRailHealth{{RailIndex: 0, Stalled: true}},
			fallback: cudacollective.TransportType(99),
		},
	}

	for _, tc := range errCases {
		t.Run("error/"+tc.name, func(t *testing.T) {
			if _, err := cudacollective.PlanAdaptiveGINCollective(tc.m, tc.op, tc.contexts, tc.rails, tc.fallback); err == nil {
				t.Fatalf("expected validation error for %s, got nil", tc.name)
			}
		})
	}
}

func ExamplePlanAdaptiveGINCollective() {
	m, err := cudacollective.NewMembership([]cudacollective.Rank{
		{ID: 0, HostID: "node-0", DeviceID: 0},
		{ID: 1, HostID: "node-1", DeviceID: 0},
		{ID: 2, HostID: "node-2", DeviceID: 0},
		{ID: 3, HostID: "node-3", DeviceID: 0},
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	op := cudacollective.OperationDescriptor{
		Kind:     cudacollective.KindAllGather,
		DataType: cudair.Float32,
		Count:    1024,
		Topology: cudacollective.TopologyRDMA,
	}
	rails := []cudacollective.GINRailHealth{
		{RailIndex: 0, ObservedBwGBps: 100.0},
		{RailIndex: 1, Degraded: true, ObservedBwGBps: 20.0, ErrorCount: 2},
		{RailIndex: 2, ObservedBwGBps: 100.0},
		{RailIndex: 3, Stalled: true, ErrorCount: 15},
	}
	adaptive, err := cudacollective.PlanAdaptiveGINCollective(m, op, 2, rails, cudacollective.TransportTypeNVLSHM)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("transport=%s active=%v degraded=%v steps=%v bw=%.0f\n",
		adaptive.SelectedTransport, adaptive.ActiveRails, adaptive.DegradedRails, adaptive.StepRails, adaptive.EffectiveBwGBps)
	// Output:
	// transport=ncclgin active=[0 2] degraded=[1] steps=[0 2 0] bw=200
}

package campaign

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
)

const discoveryBudget = 2_000_000

func discoveryArm(budget int) (Receipt, experiment.Result) {
	return Receipt{
		Status: ValidatedSuccess, Requested: uint64(budget), Completed: uint64(budget),
		LeaseID: "held-lease", LeaseClosed: true, LeaseEvidence: strings.Repeat("a", 64),
	}, experiment.Result{Attempted: budget, Completed: budget, Complete: true}
}

func discoveryFinding(variant uint8, launch int) experiment.Finding {
	in := experiment.Input{Variant: variant, Value: 31}
	return experiment.Finding{Launch: launch, Input: in, Got: in.Reference() + 1, Want: in.Reference()}
}

func TestFirstDiscovery(t *testing.T) {
	for _, tt := range []struct {
		name     string
		findings []experiment.Finding
		want     DiscoveryScore
	}{
		{
			"all_early",
			[]experiment.Finding{discoveryFinding(1, 2), discoveryFinding(2, 4), discoveryFinding(3, 6)},
			DiscoveryScore{Value: 3*discoveryBudget - 9, First: [3]uint64{2, 4, 6}, Detected: 3},
		},
		{
			"all_late_same_detection_count",
			[]experiment.Finding{discoveryFinding(3, discoveryBudget), discoveryFinding(1, discoveryBudget-2), discoveryFinding(2, discoveryBudget-1)},
			DiscoveryScore{Value: 6, First: [3]uint64{discoveryBudget - 2, discoveryBudget - 1, discoveryBudget}, Detected: 3},
		},
		{
			"one_late_two_missing",
			[]experiment.Finding{discoveryFinding(2, discoveryBudget)},
			DiscoveryScore{Value: 1, First: [3]uint64{0, discoveryBudget, 0}, Detected: 1},
		},
		{"valid_zero", nil, DiscoveryScore{}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			arm, result := discoveryArm(discoveryBudget)
			result.Findings = tt.findings
			if got, err := FirstDiscovery(arm, result); err != nil || got != tt.want {
				t.Fatalf("unscored arm derived %+v, %v; want %+v", got, err, tt.want)
			}
			declared := tt.want.Value
			arm.Value = &declared
			if got, err := FirstDiscovery(arm, result); err != nil || got != tt.want {
				t.Fatalf("FirstDiscovery = %+v, %v; want %+v", got, err, tt.want)
			}
		})
	}
	if FirstDiscoveryDirection != Higher {
		t.Fatal("early discoveries must score higher")
	}
}

func TestFirstDiscoveryRejectsInvalidArm(t *testing.T) {
	for _, tt := range []struct {
		name   string
		mutate func(*Receipt, *experiment.Result)
	}{
		{"unvalidated_zero", func(a *Receipt, r *experiment.Result) { a.Status = ""; r.Findings = nil }},
		{"missing_closure", func(a *Receipt, _ *experiment.Result) { a.LeaseClosed = false }},
		{"missing_lease_digest", func(a *Receipt, _ *experiment.Result) { a.LeaseEvidence = "" }},
		{"incomplete_zero", func(_ *Receipt, r *experiment.Result) { r.Findings = nil; r.Complete = false }},
		{"short_result", func(_ *Receipt, r *experiment.Result) { r.Completed-- }},
		{"wrong_attempt_count", func(_ *Receipt, r *experiment.Result) { r.Attempted++ }},
		{"wrong_receipt_budget", func(a *Receipt, _ *experiment.Result) { a.Requested++ }},
		{"duplicate_variant", func(_ *Receipt, r *experiment.Result) {
			r.Findings = append(r.Findings, discoveryFinding(1, 3))
		}},
		{"duplicate_ordinal", func(_ *Receipt, r *experiment.Result) {
			r.Findings = append(r.Findings, discoveryFinding(2, 2))
		}},
		{"fixed_control", func(_ *Receipt, r *experiment.Result) { r.Findings[0].Input.Variant = 0 }},
		{"unknown_variant", func(_ *Receipt, r *experiment.Result) { r.Findings[0].Input.Variant = 4 }},
		{"out_of_range_operand", func(_ *Receipt, r *experiment.Result) { r.Findings[0].Input.Value = 32 }},
		{"ordinal_zero", func(_ *Receipt, r *experiment.Result) { r.Findings[0].Launch = 0 }},
		{"late_ordinal", func(_ *Receipt, r *experiment.Result) { r.Findings[0].Launch = discoveryBudget + 1 }},
		{"wrong_reference", func(_ *Receipt, r *experiment.Result) { r.Findings[0].Want-- }},
		{"no_discrepancy", func(_ *Receipt, r *experiment.Result) { r.Findings[0].Got = r.Findings[0].Want }},
		{"wrong_reported_score", func(a *Receipt, _ *experiment.Result) { wrong := int64(7); a.Value = &wrong }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			arm, result := discoveryArm(discoveryBudget)
			result.Findings = []experiment.Finding{discoveryFinding(1, 2)}
			tt.mutate(&arm, &result)
			if got, err := FirstDiscovery(arm, result); err == nil || got != (DiscoveryScore{}) {
				t.Fatalf("invalid arm scored %+v, %v", got, err)
			}
		})
	}
}

func TestFirstDiscoveryOverflow(t *testing.T) {
	if math.MaxInt < math.MaxInt64 {
		t.Skip("fixture result counts cannot overflow int64 on this architecture")
	}
	arm, result := discoveryArm(math.MaxInt)
	result.Findings = []experiment.Finding{discoveryFinding(1, 1), discoveryFinding(2, 2)}
	if got, err := FirstDiscovery(arm, result); err == nil || got != (DiscoveryScore{}) {
		t.Fatalf("overflowing arm scored %+v, %v", got, err)
	}
}

func ExampleFirstDiscovery() {
	arm, result := discoveryArm(discoveryBudget)
	result.Findings = []experiment.Finding{discoveryFinding(2, discoveryBudget)}
	score, err := FirstDiscovery(arm, result)
	if err != nil {
		panic(err)
	}
	fmt.Println(score.Value, score.First, score.Detected)
	// Output: 1 [0 2000000 0] 1
}

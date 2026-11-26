package contract

import (
	"strings"
	"testing"
)

func TestCanonicalObligationDigest(t *testing.T) {
	c := LaunchContract{KernelName: "kernel", TargetArch: "sm_100a"}
	c.Assumptions = []Assumption{
		{ID: "b", Target: c.TargetArch, Kind: "extension_fairness", Rationale: "test premise"},
		{ID: "a", Target: c.TargetArch, Kind: "required_coresidency", Rationale: "test premise",
			Params: AssumptionParams{ResidentCTAs: 2}},
	}
	c.Obligations = []Obligation{
		{ID: "residency", Kind: "cta_residency", AssumptionIDs: []string{"b", "a"}, CTAResidency: &CTAResidency{
			CTAs: 2, Waits: []CTAWait{{Waiter: 0, Producer: 1}},
		}},
	}
	got, err := c.CanonicalDigest()
	if err != nil {
		t.Fatal(err)
	}
	launch := HostLaunch{Grid: Dim3{2, 1, 1}, Block: Dim3{1, 1, 1}}
	if err := CheckHostLaunch(c, launch); err != nil {
		t.Fatal(err)
	}
	launch.Grid.X = 3
	if err := CheckHostLaunch(c, launch); err == nil {
		t.Fatal("accepted grid outside the residency obligation")
	}

	c.Assumptions[0], c.Assumptions[1] = c.Assumptions[1], c.Assumptions[0]
	c.Obligations[0].AssumptionIDs = []string{"a", "b"}
	if digest, err := c.CanonicalDigest(); err != nil || digest != got {
		t.Fatalf("canonical digest changed: %s, %v", digest, err)
	}
	c.Assumptions[0].Rationale += " changed"
	if digest, err := c.CanonicalDigest(); err != nil || digest == got {
		t.Fatalf("premise change did not change digest: %s, %v", digest, err)
	}
	c.Obligations[0].CTAResidency.Waits = append(c.Obligations[0].CTAResidency.Waits, CTAWait{Waiter: 1, Producer: 0})
	if err := c.Validate(); err == nil || !strings.Contains(err.Error(), "circular") {
		t.Fatalf("cycle was not rejected: %v", err)
	}
	c.Obligations[0].AssumptionIDs = []string{"missing"}
	if err := c.Validate(); err == nil || !strings.Contains(err.Error(), "unknown") {
		t.Fatalf("dangling premise was not rejected: %v", err)
	}
}

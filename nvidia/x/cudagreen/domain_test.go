package cudagreen

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

func TestDomainGroupParams(t *testing.T) {
	const (
		domain = uint32(driver.DevSmResourceGroupLocalityDomainId)
		supp   = uint32(driver.DevSmResourceGroupLocalityDomainSupplementalSms)
		back   = uint32(driver.DevSmResourceGroupBackfill)
	)
	tests := []struct {
		name    string
		specs   []DomainSpec
		want    []driver.CuDevSmResourceGroupParams
		wantErr string
	}{
		{
			name:  "whole domain",
			specs: []DomainSpec{{Domain: 1}},
			want:  []driver.CuDevSmResourceGroupParams{{Flags: domain, LocalityDomainId: 1}},
		},
		{
			name:  "two domains",
			specs: []DomainSpec{{Domain: 0, SMs: 64, Coscheduled: 8}, {Domain: 1, SMs: 16, Supplemental: true}},
			want: []driver.CuDevSmResourceGroupParams{
				{SmCount: 64, CoscheduledSmCount: 8, Flags: domain},
				{SmCount: 16, Flags: domain | supp, LocalityDomainId: 1},
			},
		},
		{
			name:  "backfill off the coscheduling grain",
			specs: []DomainSpec{{Domain: 0, SMs: 10, Coscheduled: 8, Backfill: true}},
			want:  []driver.CuDevSmResourceGroupParams{{SmCount: 10, CoscheduledSmCount: 8, Flags: domain | back}},
		},
		{name: "none", wantErr: "no domain specs"},
		{name: "negative domain", specs: []DomainSpec{{Domain: -1}}, wantErr: "domain -1"},
		{name: "one SM", specs: []DomainSpec{{SMs: 1}}, wantErr: "1 SMs"},
		{name: "odd", specs: []DomainSpec{{SMs: 7}}, wantErr: "7 SMs"},
		{name: "negative SMs", specs: []DomainSpec{{SMs: -2}}, wantErr: "-2 SMs"},
		{name: "negative coscheduled", specs: []DomainSpec{{SMs: 8, Coscheduled: -8}}, wantErr: "-8 coscheduled"},
		{name: "off grain", specs: []DomainSpec{{SMs: 10, Coscheduled: 8}}, wantErr: "not a multiple of 8"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := DomainGroupParams(tt.specs)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("DomainGroupParams() error = %v, want one containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(tt.want) {
				t.Fatalf("DomainGroupParams() = %+v, want %+v", got, tt.want)
			}
			for i := range got {
				if got[i] != tt.want[i] {
					t.Errorf("params[%d] = %+v, want %+v", i, got[i], tt.want[i])
				}
			}
		})
	}
}

// smGroup returns an SM resource of n SMs, as a split writes one.
func smGroup(n uint32) driver.DevResource {
	var r driver.DevResource
	r.Type = driver.DevResourceTypeSm
	r.Sm().SmCount = n
	return r
}

func TestDomainPlan(t *testing.T) {
	params := []driver.CuDevSmResourceGroupParams{{SmCount: 64, LocalityDomainId: 0}, {SmCount: 70, LocalityDomainId: 1}}
	plan, sets, err := domainPlan(148, params, []driver.DevResource{smGroup(64), smGroup(70)})
	if err != nil {
		t.Fatal(err)
	}
	if plan.Unassigned != 14 || len(plan.Partitions) != 2 || plan.Partitions[0].SMs != 64 || plan.Partitions[1].SMs != 70 {
		t.Errorf("plan = %+v, want partitions of 64 and 70 SMs and 14 unassigned", plan)
	}
	if len(sets) != 2 || len(sets[0]) != 1 || sets[0][0] != 0 || sets[1][0] != 1 {
		t.Errorf("sets = %v, want [[0] [1]]", sets)
	}

	for _, tt := range []struct {
		name    string
		total   int
		groups  []driver.DevResource
		wantErr string
	}{
		{"count disagrees", 148, []driver.DevResource{smGroup(64), smGroup(68)}, "holds 68 SMs, parameters say 70"},
		{"empty group", 148, []driver.DevResource{smGroup(64), smGroup(0)}, "holds 0 SMs"},
		{"more than the device", 100, []driver.DevResource{smGroup(64), smGroup(70)}, "134 SMs of 100"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			p := params
			if tt.name == "empty group" {
				p = []driver.CuDevSmResourceGroupParams{params[0], {}}
			}
			_, _, err := domainPlan(tt.total, p, tt.groups)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("domainPlan() error = %v, want one containing %q", err, tt.wantErr)
			}
		})
	}
}

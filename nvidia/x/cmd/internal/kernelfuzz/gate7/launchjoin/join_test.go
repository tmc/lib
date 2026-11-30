package launchjoin

import (
	"slices"
	"strings"
	"testing"
)

func TestJoin(t *testing.T) {
	for _, tt := range []struct {
		name   string
		mutate func(*Plan, *Receipt, *Receipt)
		want   string
	}{
		{"valid", func(*Plan, *Receipt, *Receipt) {}, ""},
		{"reordered", func(_ *Plan, _, b *Receipt) {
			slices.Reverse(b.Launches)
		}, ""},
		{"mutated key", func(_ *Plan, _, b *Receipt) {
			b.Launches[0].Key.Grid[0]++
		}, "nvbit launch 1 identity differs from plan"},
		{"wrong input", func(_ *Plan, a, _ *Receipt) {
			a.Launches[1].Key.InputSHA256 = a.Launches[0].Key.InputSHA256
		}, "route-a launch 2 identity differs from plan"},
		{"duplicate", func(_ *Plan, _, b *Receipt) {
			b.Launches[1] = b.Launches[0]
		}, "nvbit receipt repeats ordinal 1"},
		{"missing", func(_ *Plan, _, b *Receipt) {
			b.Launches = b.Launches[:1]
		}, "nvbit receipt declares 2 launches and records 1, want 2"},
		{"joint truncation", func(_ *Plan, a, b *Receipt) {
			for _, receipt := range []*Receipt{a, b} {
				receipt.Launches = receipt.Launches[:1]
				receipt.ExpectedLaunches = 1
			}
		}, "route-a receipt declares 1 launches and records 1, want 2"},
		{"incomplete pass", func(_ *Plan, a, _ *Receipt) {
			a.Complete = false
		}, "route-a pass is incomplete"},
		{"missing witness", func(_ *Plan, _, b *Receipt) {
			b.Launches[1].Validated = false
		}, "nvbit launch 2 lacks validated evidence"},
		{"wrong role", func(_ *Plan, _, b *Receipt) {
			b.Role = RouteA
		}, "expected nvbit receipt"},
		{"wrong fixture", func(_ *Plan, a, _ *Receipt) {
			a.FixtureSHA256 = strings.Repeat("d", 64)
		}, "route-a fixture digest differs from plan"},
		{"zero ordinal", func(_ *Plan, _, b *Receipt) {
			b.Launches[1].Key.Ordinal = 0
		}, "nvbit receipt has out-of-range ordinal 0"},
		{"malformed plan hash", func(p *Plan, _, _ *Receipt) {
			p.Keys[0].InputSHA256 = strings.Repeat("A", 64)
		}, "plan launch 1 has invalid input digest"},
		{"malformed plan geometry", func(p *Plan, _, _ *Receipt) {
			p.Keys[0].Block[0] = 0
		}, "plan launch 1 has zero dimension"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			plan := Plan{
				FixtureSHA256: strings.Repeat("a", 64),
				Keys: []Key{
					{Kernel: "fixture", Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{32, 1, 1}, Ordinal: 1, InputSHA256: strings.Repeat("b", 64)},
					{Kernel: "fixture", Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{32, 1, 1}, Ordinal: 2, InputSHA256: strings.Repeat("c", 64)},
				},
			}
			receipt := func(role Role) Receipt {
				r := Receipt{Role: role, FixtureSHA256: plan.FixtureSHA256, ExpectedLaunches: uint64(len(plan.Keys)), Complete: true}
				for _, key := range plan.Keys {
					r.Launches = append(r.Launches, Launch{Key: key, Validated: true})
				}
				return r
			}
			a, b := receipt(RouteA), receipt(NVBit)
			tt.mutate(&plan, &a, &b)
			got, err := Join(plan, a, b)
			if tt.want == "" {
				if err != nil || !slices.Equal(plan.Keys, got) {
					t.Fatalf("Join = %v, %v, want pinned keys", got, err)
				}
			} else if got != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Join = %v, %v, want no result and error containing %q", got, err, tt.want)
			}
		})
	}
}

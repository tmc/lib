package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
)

// IDs and visit support come from the earlier native branching fixture receipts.
// Those counters were aggregated over 4097 launches, with two visits per
// launch for each hit block. The calibration runner uses fresh native IDs.
func TestModelResetWitnessDiscoveryFixture(t *testing.T) {
	const kernel = "nvbitcov_branch_probe"
	ids := []int32{193817468, 210595087, 227372706, 244150325, 126706992, 143484611}
	a := make([]nvbitcov.BasicBlock, len(ids))
	b := make([]nvbitcov.BasicBlock, len(ids))
	for i, id := range ids {
		a[i] = nvbitcov.BasicBlock{Index: i, BlockID: id}
		b[i] = a[i]
	}
	a[0].Hits, a[1].Hits, a[2].Hits = 2, 2, 2
	b[0].Hits, b[1].Hits, b[4].Hits = 2, 2, 2
	edgesA := map[int]uint32{55333: 2, 55473: 2, 60284: 2}
	edgesB := map[int]uint32{54199: 2, 55473: 2, 60284: 2}
	for _, tt := range []struct {
		prev, next []nvbitcov.BasicBlock
		edges      map[int]uint32
		carryover  []int
	}{{a, b, edgesB, []int{56365, 56827, 57026}}, {b, a, edgesA, []int{55780, 56827, 57026}}} {
		got, err := modelResetWitness(kernel, tt.prev, tt.next, tt.edges)
		if err != nil {
			t.Fatal(err)
		}
		if got.ResetEntrySlot != 60284 || !slices.Equal(got.CarryoverEntrySlots, tt.carryover) {
			t.Fatalf("reset witness = %+v, want reset slot 60284 and carryover slots %v", got, tt.carryover)
		}
	}
	if _, err := modelResetWitness(kernel, a, b, nil); err == nil || !strings.Contains(err.Error(), "entry hits") {
		t.Fatalf("missing entry feedback error = %v", err)
	}
}

func TestModelResetWitnessRejectsAlias(t *testing.T) {
	// The hashed ID of this entry is 417660928, whose shifted location
	// is zero modulo half the edge map. Carryover would look like reset.
	blocks := []nvbitcov.BasicBlock{{BlockID: nvbitcov.BlockID("fixture6871", 0), Hits: 2}}
	if _, err := modelResetWitness("fixture6871", blocks, blocks, map[int]uint32{32768: 2}); err == nil || !strings.Contains(err.Error(), "could alias") {
		t.Fatalf("alias model error = %v, want reset alias rejected", err)
	}
}

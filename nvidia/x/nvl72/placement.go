package nvl72

import (
	"cmp"
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/racktopology"
)

// A Placement factors a group of GPUs into tensor-parallel (TP),
// expert-parallel (EP) and data-parallel (DP) degrees, TP*EP*DP GPUs in
// all.
//
// Ranks are laid out with TP innermost: rank ((d*EP)+e)*TP + t is TP rank
// t of EP rank e in DP replica d. A TP group is TP consecutive ranks and a
// DP replica, which holds one copy of the model, is TP*EP consecutive
// ranks.
type Placement struct {
	TP, EP, DP int
}

// GPUs returns the number of GPUs p places.
func (p Placement) GPUs() int { return p.TP * p.EP * p.DP }

func (p Placement) String() string { return fmt.Sprintf("tp%d-ep%d-dp%d", p.TP, p.EP, p.DP) }

// TrayAligned reports whether p respects the tray boundaries of rack:
// every TP group and every DP replica lies within one
// tray or covers whole trays. Losing a tray then takes out whole replicas,
// never part of one replica and part of another, and no TP all-reduce
// waits on a GPU outside its tray unless it spans whole trays.
//
// A group no larger than a tray is treated as one tray of that many GPUs.
func (p Placement) TrayAligned(rack racktopology.Topology) bool {
	g := min(rack.GPUsPerTray, p.GPUs())
	aligned := func(b int) bool { return g%b == 0 || b%g == 0 }
	return aligned(p.TP) && aligned(p.TP*p.EP)
}

// Placements returns every tray-aligned placement of gpus GPUs on rack,
// ordered by TP, then EP. gpus must be a whole number of trays, or fewer
// GPUs than one tray holds, and must fit in the rack's active trays.
func Placements(gpus int, rack racktopology.Topology) ([]Placement, error) {
	if err := rack.Validate(); err != nil {
		return nil, fmt.Errorf("placements: %w", err)
	}
	per := rack.GPUsPerTray
	if gpus < 1 || gpus > len(rack.Active()) {
		return nil, fmt.Errorf("placements: %d gpus on a rack of %d active", gpus, len(rack.Active()))
	}
	if gpus > per && gpus%per != 0 {
		return nil, fmt.Errorf("placements: %d gpus is not a whole number of trays of %d", gpus, per)
	}
	var ps []Placement
	for tp := 1; tp <= gpus; tp++ {
		if gpus%tp != 0 {
			continue
		}
		for ep := 1; ep <= gpus/tp; ep++ {
			if gpus/tp%ep != 0 {
				continue
			}
			if p := (Placement{tp, ep, gpus / tp / ep}); p.TrayAligned(rack) {
				ps = append(ps, p)
			}
		}
	}
	return ps, nil
}

// ChooseTrays returns, in increasing order, the trays of rack to place p
// on: the fewest that hold p, choosing the cheapest by trayCost, a
// measured cost for each active tray such as fan-out latency, with ties
// going to the lower tray. A slow tray is avoided whenever the rack has a
// tray to spare. Spare trays are never chosen.
func ChooseTrays[C cmp.Ordered](p Placement, rack racktopology.Topology, trayCost []C) ([]int, error) {
	if err := rack.Validate(); err != nil {
		return nil, fmt.Errorf("choose trays for %v: %w", p, err)
	}
	active := rack.Trays - rack.SpareTrays
	if len(trayCost) != active {
		return nil, fmt.Errorf("choose trays for %v: %d tray costs for %d active trays", p, len(trayCost), active)
	}
	need := (p.GPUs() + rack.GPUsPerTray - 1) / rack.GPUsPerTray
	if need > active {
		return nil, fmt.Errorf("choose trays for %v: needs %d trays of %d, rack has %d active", p, need, rack.GPUsPerTray, active)
	}
	trays := make([]int, len(trayCost))
	for i := range trays {
		trays[i] = i
	}
	slices.SortStableFunc(trays, func(a, b int) int { return cmp.Compare(trayCost[a], trayCost[b]) })
	trays = trays[:need]
	slices.Sort(trays)
	return trays, nil
}

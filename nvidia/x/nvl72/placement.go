package nvl72

import (
	"cmp"
	"fmt"
	"slices"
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

// TrayAligned reports whether p respects the boundaries of trays of
// gpusPerTray GPUs: every TP group and every DP replica lies within one
// tray or covers whole trays. Losing a tray then takes out whole replicas,
// never part of one replica and part of another, and no TP all-reduce
// waits on a GPU outside its tray unless it spans whole trays.
//
// A group smaller than a tray, gpusPerTray GPUs or fewer, is treated as
// one tray of that many GPUs.
func (p Placement) TrayAligned(gpusPerTray int) bool {
	g := min(gpusPerTray, p.GPUs())
	aligned := func(b int) bool { return g%b == 0 || b%g == 0 }
	return aligned(p.TP) && aligned(p.TP*p.EP)
}

// Placements returns every tray-aligned placement of gpus GPUs in trays
// of gpusPerTray, ordered by TP, then EP. gpus must be a whole number of
// trays, or fewer GPUs than one tray holds.
func Placements(gpus, gpusPerTray int) ([]Placement, error) {
	if gpus < 1 || gpusPerTray < 1 {
		return nil, fmt.Errorf("placements: %d gpus in trays of %d", gpus, gpusPerTray)
	}
	if gpus > gpusPerTray && gpus%gpusPerTray != 0 {
		return nil, fmt.Errorf("placements: %d gpus is not a whole number of trays of %d", gpus, gpusPerTray)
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
			if p := (Placement{tp, ep, gpus / tp / ep}); p.TrayAligned(gpusPerTray) {
				ps = append(ps, p)
			}
		}
	}
	return ps, nil
}

// ChooseTrays returns, in increasing order, the trays to place p on when
// the rack has len(trayCost) trays of gpusPerTray GPUs: the fewest that
// hold p, choosing the cheapest by trayCost, a measured per-tray cost
// such as fan-out latency, with ties going to the lower tray. A slow tray
// is avoided whenever the rack has a tray to spare.
func ChooseTrays[C cmp.Ordered](p Placement, gpusPerTray int, trayCost []C) ([]int, error) {
	if gpusPerTray < 1 {
		return nil, fmt.Errorf("choose trays for %v: %d gpus per tray", p, gpusPerTray)
	}
	need := (p.GPUs() + gpusPerTray - 1) / gpusPerTray
	if need > len(trayCost) {
		return nil, fmt.Errorf("choose trays for %v: needs %d trays of %d, rack has %d", p, need, gpusPerTray, len(trayCost))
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

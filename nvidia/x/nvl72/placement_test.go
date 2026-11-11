package nvl72

import (
	"fmt"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/racktopology"
)

// rackOf returns a 72-GPU rack in trays of perTray GPUs.
func rackOf(perTray int) racktopology.Topology {
	return racktopology.Topology{Trays: 72 / max(perTray, 1), GPUsPerTray: perTray}
}

func seq(n int) []int {
	s := make([]int, n)
	for i := range s {
		s[i] = i
	}
	return s
}

// alignedByGroups is the test's own statement of the tray rule: it builds
// every TP group and DP replica from the rank layout and checks that each
// one touches a single tray or holds every GPU of each tray it touches.
func alignedByGroups(p Placement, gpusPerTray int) bool {
	n := p.GPUs()
	g := min(gpusPerTray, n)
	ok := func(group []int) bool {
		trays := map[int]int{}
		for _, r := range group {
			trays[r/g]++
		}
		if len(trays) == 1 {
			return true
		}
		for _, k := range trays {
			if k != g {
				return false
			}
		}
		return true
	}
	for d := range p.DP {
		var replica []int
		for e := range p.EP {
			var tpGroup []int
			for t := range p.TP {
				r := (d*p.EP+e)*p.TP + t
				tpGroup = append(tpGroup, r)
				replica = append(replica, r)
			}
			if !ok(tpGroup) {
				return false
			}
		}
		if !ok(replica) {
			return false
		}
	}
	return true
}

// factorizations returns every (tp, ep, dp) with product n.
func factorizations(n int) []Placement {
	var ps []Placement
	for tp := 1; tp <= n; tp++ {
		for ep := 1; ep <= n; ep++ {
			for dp := 1; dp <= n; dp++ {
				if tp*ep*dp == n {
					ps = append(ps, Placement{tp, ep, dp})
				}
			}
		}
	}
	return ps
}

func TestPlacements(t *testing.T) {
	tests := []struct {
		gpus, perTray int
		all, aligned  int // counts of factorizations and aligned ones
		in, out       []Placement
	}{
		{gpus: 2, perTray: 4, all: 3, aligned: 3, in: []Placement{{2, 1, 1}, {1, 1, 2}}},
		{gpus: 3, perTray: 4, all: 3, aligned: 3, in: []Placement{{3, 1, 1}}},
		{gpus: 4, perTray: 4, all: 6, aligned: 6, in: []Placement{{4, 1, 1}, {1, 4, 1}, {2, 1, 2}}},
		{gpus: 8, perTray: 4, all: 10, aligned: 10, in: []Placement{{8, 1, 1}, {4, 1, 2}, {2, 4, 1}}},
		{gpus: 12, perTray: 4, all: 18, aligned: 10, in: []Placement{{4, 3, 1}, {2, 2, 3}}, out: []Placement{{3, 1, 4}, {1, 6, 2}, {2, 3, 2}}},
		{gpus: 72, perTray: 4, all: 60, aligned: 33, in: []Placement{{4, 18, 1}, {2, 6, 6}, {1, 72, 1}, {8, 9, 1}}, out: []Placement{{3, 1, 24}, {2, 3, 12}, {6, 12, 1}, {1, 18, 4}}},
		{gpus: 72, perTray: 1, all: 60, aligned: 60},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%d/%d", tt.gpus, tt.perTray), func(t *testing.T) {
			ps, err := Placements(tt.gpus, rackOf(tt.perTray))
			if err != nil {
				t.Fatal(err)
			}
			all := factorizations(tt.gpus)
			var want []Placement
			for _, p := range all {
				if alignedByGroups(p, tt.perTray) {
					want = append(want, p)
				}
			}
			if len(all) != tt.all || len(want) != tt.aligned {
				t.Fatalf("oracle: %d factorizations, %d aligned; want %d, %d", len(all), len(want), tt.all, tt.aligned)
			}
			if !slices.Equal(ps, want) {
				t.Errorf("Placements(%d, %d) =\n%v\nwant\n%v", tt.gpus, tt.perTray, ps, want)
			}
			for _, p := range ps {
				if p.GPUs() != tt.gpus || !p.TrayAligned(rackOf(tt.perTray)) {
					t.Errorf("%v: %d gpus, aligned %v", p, p.GPUs(), p.TrayAligned(rackOf(tt.perTray)))
				}
			}
			for _, p := range tt.in {
				if !slices.Contains(ps, p) {
					t.Errorf("%v missing", p)
				}
			}
			for _, p := range tt.out {
				if slices.Contains(ps, p) || p.TrayAligned(rackOf(tt.perTray)) {
					t.Errorf("%v accepted, splits a tray", p)
				}
			}
		})
	}
}

func TestPlacementsRejects(t *testing.T) {
	for _, tt := range []struct{ gpus, perTray int }{{0, 4}, {8, 0}, {6, 4}, {10, 4}, {76, 4}} {
		if _, err := Placements(tt.gpus, rackOf(tt.perTray)); err == nil {
			t.Errorf("Placements(%d, %d) succeeded", tt.gpus, tt.perTray)
		}
	}
}

func ExamplePlacements() {
	// One GB300 NVL72 tray holds 4 GPUs; place 8, two trays.
	ps, err := Placements(8, racktopology.GB300NVL72)
	if err != nil {
		panic(err)
	}
	fmt.Println(len(ps), ps[0], ps[len(ps)-1])
	fmt.Println(Placement{TP: 2, EP: 3, DP: 2}.TrayAligned(racktopology.GB300NVL72))
	// Output:
	// 10 tp1-ep1-dp8 tp8-ep1-dp1
	// false
}

func TestChooseTrays(t *testing.T) {
	even := make([]float64, 18)
	slow := slices.Clone(even)
	slow[0] = 100e-6 // a planted 100 us on tray 0
	slow5 := slices.Clone(even)
	slow5[5] = 100e-6
	tests := []struct {
		name string
		p    Placement
		cost []float64
		want []int
	}{
		{"8 gpus, even", Placement{2, 4, 1}, even, []int{0, 1}},
		{"8 gpus, tray 0 slow", Placement{2, 4, 1}, slow, []int{1, 2}},
		{"4 gpus, tray 0 slow", Placement{4, 1, 1}, slow, []int{1}},
		{"2 gpus, tray 0 slow", Placement{2, 1, 1}, slow, []int{1}},
		{"64 gpus, tray 5 slow", Placement{4, 16, 1}, slow5, []int{0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}},
		// With every tray in use, no placement can avoid the slow one.
		{"72 gpus, tray 0 slow", Placement{4, 18, 1}, slow, []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}},
	}
	for _, tt := range tests {
		got, err := ChooseTrays(tt.p, racktopology.GB300NVL72, tt.cost)
		if err != nil {
			t.Errorf("%s: %v", tt.name, err)
			continue
		}
		if !slices.Equal(got, tt.want) {
			t.Errorf("%s: ChooseTrays(%v) = %v, want %v", tt.name, tt.p, got, tt.want)
		}
	}
	if _, err := ChooseTrays(Placement{4, 1, 20}, racktopology.GB300NVL72, even); err == nil {
		t.Error("80 gpus on 18 trays of 4 succeeded")
	}
	if _, err := ChooseTrays(Placement{4, 1, 1}, racktopology.GB300NVL72, even[:17]); err == nil {
		t.Error("17 tray costs for 18 trays succeeded")
	}
	if _, err := ChooseTrays(Placement{4, 1, 1}, racktopology.GB300NVL72, append(even, 0)); err == nil {
		t.Error("19 tray costs for 18 trays succeeded")
	}
	spare := racktopology.GB300NVL72
	spare.SpareTrays = 1
	if got, err := ChooseTrays(Placement{4, 17, 1}, spare, slow[:17]); err != nil || !slices.Equal(got, seq(17)) {
		t.Errorf("68 gpus with tray 17 spare: ChooseTrays = %v, %v; want trays 0 to 16", got, err)
	}
	if _, err := ChooseTrays(Placement{4, 18, 1}, spare, slow[:17]); err == nil {
		t.Error("72 gpus with one spare tray of 18 succeeded")
	}
}

func ExampleChooseTrays() {
	// Measured fan-out p99 per tray of a 4-tray rack, in microseconds;
	// tray 1 is slow.
	cost := []int{12, 140, 11, 13}
	trays, err := ChooseTrays(Placement{TP: 4, EP: 1, DP: 2}, racktopology.Topology{Trays: 4, GPUsPerTray: 4}, cost)
	if err != nil {
		panic(err)
	}
	fmt.Println(trays)
	// Output: [0 2]
}

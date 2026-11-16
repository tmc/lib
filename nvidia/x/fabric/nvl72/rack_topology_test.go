package nvl72

import (
	"fmt"
	"slices"
	"testing"
)

func TestValidate(t *testing.T) {
	for _, tt := range []struct {
		t  Topology
		ok bool
	}{
		{GB200NVL72, true},
		{GB300NVL72, true},
		{Topology{Trays: 1, GPUsPerTray: 1}, true},
		{Topology{Trays: 18, GPUsPerTray: 4, SpareTrays: 2}, true},
		{Topology{Trays: 0, GPUsPerTray: 4}, false},
		{Topology{Trays: 18, GPUsPerTray: 0}, false},
		{Topology{Trays: 18, GPUsPerTray: 4, SpareTrays: -1}, false},
		{Topology{Trays: 2, GPUsPerTray: 4, SpareTrays: 2}, false},
	} {
		if err := tt.t.Validate(); (err == nil) != tt.ok {
			t.Errorf("%+v.Validate() = %v, want ok %v", tt.t, err, tt.ok)
		}
	}
}

func TestNVL72(t *testing.T) {
	for _, r := range []Topology{GB200NVL72, GB300NVL72, VeraRubinNVL72} {
		if r.GPUs() != 72 || r.Trays != 18 || r.GPUsPerTray != 4 || r.SpareTrays != 0 {
			t.Errorf("%+v: %d GPUs, want 18 trays of 4 and 72 GPUs", r, r.GPUs())
		}
	}
}

// TestTrays checks that Tray, Ranks, Domains, Active and Spares describe
// one partition of the ranks.
func TestTrays(t *testing.T) {
	for _, top := range []Topology{
		GB300NVL72,
		{Trays: 18, GPUsPerTray: 4, SpareTrays: 2},
		{Trays: 3, GPUsPerTray: 1, SpareTrays: 1},
		{Trays: 1, GPUsPerTray: 8},
	} {
		name := fmt.Sprintf("%+v", top)
		seen := make([]int, top.GPUs())
		for i, d := range top.Domains() {
			if !slices.Equal(d, top.Ranks(i)) {
				t.Errorf("%s: domain %d = %v, Ranks(%d) = %v", name, i, d, i, top.Ranks(i))
			}
			if len(d) != top.GPUsPerTray {
				t.Errorf("%s: tray %d holds %d ranks, want %d", name, i, len(d), top.GPUsPerTray)
			}
			for _, r := range d {
				seen[r]++
				if got := top.Tray(r); got != i {
					t.Errorf("%s: Tray(%d) = %d, want %d", name, r, got, i)
				}
			}
		}
		for r, n := range seen {
			if n != 1 {
				t.Errorf("%s: rank %d in %d domains, want 1", name, r, n)
			}
		}
		if len(top.Domains()) != top.Trays {
			t.Errorf("%s: %d domains, want %d", name, len(top.Domains()), top.Trays)
		}
		active, spares := top.Active(), top.Spares()
		if !slices.Equal(append(slices.Clone(active), spares...), topoSeq(top.GPUs())) {
			t.Errorf("%s: Active %v + Spares %v is not every rank in order", name, active, spares)
		}
		if want := top.SpareTrays * top.GPUsPerTray; len(spares) != want {
			t.Errorf("%s: %d spare ranks, want %d", name, len(spares), want)
		}
		for _, r := range spares {
			if top.Tray(r) < top.Trays-top.SpareTrays {
				t.Errorf("%s: spare rank %d in tray %d, not a spare tray", name, r, top.Tray(r))
			}
		}
	}
}

func TestOutOfRange(t *testing.T) {
	for _, f := range []func(){
		func() { GB300NVL72.Tray(72) },
		func() { GB300NVL72.Tray(-1) },
		func() { GB300NVL72.Ranks(18) },
		func() { GB300NVL72.Ranks(-1) },
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Error("out-of-range index did not panic")
				}
			}()
			f()
		}()
	}
}

func topoSeq(n int) []int {
	s := make([]int, n)
	for i := range s {
		s[i] = i
	}
	return s
}

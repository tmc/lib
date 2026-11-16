package nvl72

import "fmt"

// A Topology is the shape of one rack.
type Topology struct {
	Trays       int // compute trays
	GPUsPerTray int // GPUs in each tray
	SpareTrays  int // trays held back as warm spares, at the end of the rack
}

// GB200NVL72 and GB300NVL72 are the NVL72 racks: 18 compute trays of 4
// GPUs, with no trays held back.
var (
	GB200NVL72 = Topology{Trays: 18, GPUsPerTray: 4}
	GB300NVL72 = Topology{Trays: 18, GPUsPerTray: 4}
)

// VeraRubinNVL72 is the Vera Rubin NVL72 rack. Derived: NVIDIA's product
// page (www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) gives "72
// NVIDIA Rubin GPUs" per rack and "2 NVIDIA Rubin GPUs | 1 NVIDIA Vera CPU"
// per superchip, and "NVIDIA Vera Rubin POD", NVIDIA Technical Blog, says
// "Each compute tray features two NVIDIA Vera Rubin superchips": 4 GPUs a
// tray, 72 / 4 = 18 trays.
var VeraRubinNVL72 = Topology{Trays: 18, GPUsPerTray: 4}

// Validate reports whether t describes a rack: at least one tray of at
// least one GPU, fewer spare trays than trays, and a rank-to-tray mapping
// that places every rank in exactly one tray, the one [Topology.Tray]
// names. Code that waits for every rank of a tray relies on that: a rank
// in no tray is a wait nothing ends.
func (t Topology) Validate() error {
	switch {
	case t.Trays < 1:
		return fmt.Errorf("racktopology: %d trays", t.Trays)
	case t.GPUsPerTray < 1:
		return fmt.Errorf("racktopology: %d gpus per tray", t.GPUsPerTray)
	case t.SpareTrays < 0 || t.SpareTrays >= t.Trays:
		return fmt.Errorf("racktopology: %d spare trays of %d", t.SpareTrays, t.Trays)
	}
	tray := make([]int, t.GPUs())
	for i := range tray {
		tray[i] = -1
	}
	for i := range t.Trays {
		for _, r := range t.Ranks(i) {
			switch {
			case r < 0 || r >= len(tray):
				return fmt.Errorf("racktopology: tray %d holds rank %d of %d", i, r, len(tray))
			case tray[r] >= 0:
				return fmt.Errorf("racktopology: rank %d in trays %d and %d", r, tray[r], i)
			}
			tray[r] = i
		}
	}
	for r, i := range tray {
		switch {
		case i < 0:
			return fmt.Errorf("racktopology: rank %d in no tray", r)
		case t.Tray(r) != i:
			return fmt.Errorf("racktopology: rank %d in tray %d, Tray says %d", r, i, t.Tray(r))
		}
	}
	return nil
}

// GPUs returns the number of GPUs in the rack, spares included.
func (t Topology) GPUs() int { return t.Trays * t.GPUsPerTray }

// Tray returns the tray holding rank r. It panics if r is not a rank of t.
func (t Topology) Tray(r int) int {
	if r < 0 || r >= t.GPUs() {
		panic(fmt.Sprintf("racktopology: rank %d of %d", r, t.GPUs()))
	}
	return r / t.GPUsPerTray
}

// Ranks returns the ranks in tray i, in order. It panics if i is not a
// tray of t.
func (t Topology) Ranks(i int) []int {
	if i < 0 || i >= t.Trays {
		panic(fmt.Sprintf("racktopology: tray %d of %d", i, t.Trays))
	}
	rs := make([]int, t.GPUsPerTray)
	for j := range rs {
		rs[j] = i*t.GPUsPerTray + j
	}
	return rs
}

// Domains returns the failure domains of t, one per tray: losing a tray
// loses exactly its ranks. Domain i is Ranks(i).
func (t Topology) Domains() [][]int {
	ds := make([][]int, t.Trays)
	for i := range ds {
		ds[i] = t.Ranks(i)
	}
	return ds
}

// Active returns the ranks outside the spare trays, in order.
func (t Topology) Active() []int { return t.span(0, t.Trays-t.SpareTrays) }

// Spares returns the ranks in the spare trays, in order.
func (t Topology) Spares() []int { return t.span(t.Trays-t.SpareTrays, t.Trays) }

func (t Topology) span(from, to int) []int {
	var rs []int
	for r := from * t.GPUsPerTray; r < to*t.GPUsPerTray; r++ {
		rs = append(rs, r)
	}
	return rs
}

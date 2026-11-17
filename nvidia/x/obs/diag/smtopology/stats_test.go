package smtopology

import (
	"fmt"
	"reflect"
	"strings"
	"testing"
)

// synthetic returns the samples of a full sweep of sms SMs in the given
// number of processes, in which the victim takes 1000 ns in the null arm,
// up to noise more or less in the second, and ratio(victim, interferer)
// times as long interfered.
func synthetic(sms, processes int, noise float64, ratio func(v, i int) float64) []Sample {
	var out []Sample
	for p := range processes {
		for v := range sms {
			for i := range sms {
				// A deterministic wobble within the noise.
				wob := noise * float64((v*7+i*13+p*5)%11-5) / 5
				for _, a := range []struct {
					kind string
					ns   float64
				}{{ArmNull, 1000}, {ArmInterfered, 1000 * ratio(v, i) * (1 + wob/2)}, {ArmNull2, 1000 * (1 + wob)}} {
					out = append(out, Sample{Level: "x", Stage: "rows", Units: sms, Process: p, Victim: v, Interferer: i, Kind: a.kind, NS: a.ns})
				}
			}
		}
	}
	return out
}

func TestSets(t *testing.T) {
	const sms = 48
	control := func(f func(v, i int) float64) func(v, i int) float64 {
		return func(v, i int) float64 {
			if v == i {
				return 2
			}
			return f(v, i)
		}
	}
	tests := []struct {
		name   string
		ratio  func(v, i int) float64
		sets   string
		nested string
	}{
		{"no coupling", func(v, i int) float64 { return 1 }, "[]", "[]"},
		{"planted pair", func(v, i int) float64 {
			if v+i == 17+30 && (v == 17 || v == 30) {
				return 1.4
			}
			return 1
		}, "[[17 30]]", "[]"},
		{"planted pair, one way", func(v, i int) float64 {
			if v == 17 && i == 30 {
				return 1.4
			}
			return 1
		}, "[[17 30]]", "[]"},
		{"neighbours", func(v, i int) float64 {
			if v/2 == i/2 {
				return 2
			}
			return 1
		}, "24 sets of 2", "[]"},
		{"groups with stronger neighbours", func(v, i int) float64 {
			switch {
			case v/2 == i/2:
				return 3
			case v/2%4 == i/2%4:
				return 2.4
			}
			return 1
		}, "4 sets of 12", "24 sets of 2"},
		{"everything", func(v, i int) float64 { return 3 }, "1 sets of 48", "[]"},
	}
	for _, tt := range tests {
		m := Reduce(synthetic(sms, 4, 0.01, control(tt.ratio)), "x")
		if len(m.Cells) != sms*sms || m.Launches != 4*3*sms*sms {
			t.Fatalf("%s: %d cells from %d launches", tt.name, len(m.Cells), m.Launches)
		}
		spread, thr := m.Threshold()
		if spread <= 0 || spread > 0.0101 || thr != 1+3*spread {
			t.Errorf("%s: null spread %v, threshold %v", tt.name, spread, thr)
		}
		if got := brief(Sets(sms, m.Coupled(thr))); got != tt.sets {
			t.Errorf("%s: sets %s, want %s", tt.name, got, tt.sets)
		}
		if got := brief(Nested(m, thr)); got != tt.nested {
			t.Errorf("%s: nested %s, want %s", tt.name, got, tt.nested)
		}
		l := Summarize(m)
		if l.Controls != sms || l.ControlsHit != sms {
			t.Errorf("%s: %d of %d controls above the threshold", tt.name, l.ControlsHit, l.Controls)
		}
		// The one-way pair is coupled one way and, the other way,
		// uncoupled inside the set it makes.
		oneWay := 0
		if tt.name == "planted pair, one way" {
			oneWay = 1
		}
		if l.SetsNotClique != 0 || l.InSetsUnmeasured != 0 {
			t.Errorf("%s: %d sets not cliques, %d pairs in sets unmeasured", tt.name, l.SetsNotClique, l.InSetsUnmeasured)
		}
		if l.Pairs != sms*(sms-1) || l.InSetsNot != oneWay || l.OneWay != oneWay {
			t.Errorf("%s: %d pairs, %d uncoupled inside sets, %d one-way", tt.name, l.Pairs, l.InSetsNot, l.OneWay)
		}
	}
}

// TestChain checks that a chain, 1 coupled to 2 and 2 to 3 but not 1 to
// 3, is one set and is reported as not a clique.
func TestChainIsOneSet(t *testing.T) {
	m := Reduce(synthetic(6, 3, 0.01, func(v, i int) float64 {
		if v != i && v >= 1 && v <= 3 && i >= 1 && i <= 3 && v+i != 4 {
			return 2
		}
		return 1
	}), "x")
	l := Summarize(m)
	if fmt.Sprint(l.Sets) != "[[1 2 3]]" || l.SetsNotClique != 1 || l.InSetsNot != 2 || l.InSetsUnmeasured != 0 {
		t.Errorf("sets %v, %d not cliques, %d uncoupled inside, %d unmeasured", l.Sets, l.SetsNotClique, l.InSetsNot, l.InSetsUnmeasured)
	}
}

// brief prints sets in full if they are few and as a count if they are
// all of one size.
func brief(sets [][]int) string {
	if len(sets) == 0 || len(sets) < 3 && len(sets[0]) < 4 {
		return fmt.Sprint(sets)
	}
	for _, s := range sets {
		if len(s) != len(sets[0]) {
			return fmt.Sprint(sets)
		}
	}
	return fmt.Sprintf("%d sets of %d", len(sets), len(sets[0]))
}

// TestNoiseIsNotCoupling checks that a matrix whose only structure is
// noise as large in the interfered arm as between the null arms yields
// no sets.
func TestNoiseIsNotCoupling(t *testing.T) {
	samples := synthetic(16, 5, 0.04, func(v, i int) float64 { return 1 })
	m := Reduce(samples, "x")
	_, thr := m.Threshold()
	if c := m.Coupled(thr); len(c) != 0 {
		t.Errorf("noise alone coupled %v at threshold %v", c, thr)
	}
}

func TestReduce(t *testing.T) {
	s := func(process int, kind string, ns float64, discard string) Sample {
		return Sample{Level: "x", Stage: "rows", Units: 4, Process: process, Victim: 1, Interferer: 2, Kind: kind, NS: ns, Discard: discard}
	}
	samples := []Sample{
		s(0, ArmNull, 100, ""), s(0, ArmInterfered, 0, DiscardMoved), s(0, ArmInterfered, 150, ""), s(0, ArmNull2, 101, ""),
		s(1, ArmNull2, 99, ""), s(1, ArmInterfered, 170, ""), s(1, ArmNull, 100, ""),
		s(2, ArmNull, 100, ""), s(2, ArmInterfered, 190, ""), s(2, ArmNull2, 103, ""),
		// A process with an arm that never counted contributes nothing.
		s(3, ArmNull, 100, ""), s(3, ArmInterfered, 0, DiscardOverlap), s(3, ArmNull2, 100, ""),
		{Level: "y", Units: 4, Victim: 1, Interferer: 2, Kind: ArmNull, NS: 5},
	}
	m := Reduce(samples, "x")
	want := Cell{N: 3, Ratio: Spread{1.7, 1.5, 1.9}, Null: Spread{1.01, 0.99, 1.03}, NullNS: 100, InterferedNS: 170}
	if got := m.Cells[Pair{1, 2}]; !reflect.DeepEqual(got, want) {
		t.Errorf("cell = %+v, want %+v", got, want)
	}
	hit := PerUnit(samples, "x", ArmNull)
	if want := []UnitValue{{Unit: 1, N: 4, Spread: Spread{100, 100, 100}}}; !reflect.DeepEqual(hit, want) {
		t.Errorf("PerUnit null = %+v, want %+v", hit, want)
	}
	if x := PerUnit(samples, "x", ArmInterfered); len(x) != 1 || x[0].N != 3 || x[0].Median != 170 {
		t.Errorf("PerUnit interfered = %+v: discarded launches must not count", x)
	}
	if m.Launches != 13 || m.Discards[DiscardMoved] != 1 || m.Discards[DiscardOverlap] != 1 || m.Units != 4 {
		t.Errorf("launches %d, discards %v, SMs %d", m.Launches, m.Discards, m.Units)
	}
}

func TestDecode(t *testing.T) {
	// Blocks of a 4 SM device: victim on SM 1, interferer on SM 2.
	base := func() []uint64 {
		return []uint64{
			1, 1, 0, 0, 0, 0, 0, 0,
			2, 2, 1, 6400, 64, 1000, 9000, 0,
			3, 3, 2, 9500, 70, 500, 9500, 0,
			4, 4, 0, 0, 0, 0, 0, 0,
		}
	}
	p := Pair{1, 2}
	tests := []struct {
		name     string
		resource string
		edit     func(w []uint64)
		want     string
	}{
		{"counts", ICache, func(w []uint64) {}, ""},
		{"unwritten", ICache, func(w []uint64) { w[24] = 0 }, DiscardUnwritten},
		{"moved", ICache, func(w []uint64) { w[9] = 4 }, DiscardMoved},
		{"moved elsewhere", ICache, func(w []uint64) { w[25] = 1 }, DiscardMoved},
		{"two blocks on the victim SM", ICache, func(w []uint64) { w[0], w[1], w[2] = 2, 2, 1 }, DiscardPlacement},
		{"no block on the interferer SM", ICache, func(w []uint64) { w[16], w[17], w[18] = 4, 4, 0 }, DiscardPlacement},
		{"role from another SM", ICache, func(w []uint64) { w[26] = 2 }, DiscardPlacement},
		{"timeout", ICache, func(w []uint64) { w[23] = 1 }, DiscardTimeout},
		{"interferer started late", ICache, func(w []uint64) { w[21] = 1001 }, DiscardOverlap},
		{"interferer ended early", ICache, func(w []uint64) { w[22] = 8999 }, DiscardOverlap},
		{"interferer idle", ICache, func(w []uint64) { w[20] = 0 }, DiscardWork},
		{"victim idle", ICache, func(w []uint64) { w[12] = 0 }, DiscardWork},
		{"l2 interferer still running", L2, func(w []uint64) {}, DiscardOverlap},
		{"l2 counts", L2, func(w []uint64) { w[22] = 900 }, ""},
		{"l2 chain not closed", L2, func(w []uint64) { w[22], w[15] = 900, 5<<8 }, DiscardWork},
	}
	for _, tt := range tests {
		w := base()
		tt.edit(w)
		l, why := Decode(w, p, tt.resource)
		if why != tt.want {
			t.Errorf("%s: discard %q, want %q", tt.name, why, tt.want)
		}
		if why == "" && (l.VictimNS != 100 || l.InterfererNS != 9500 || l.InterfererUnits != 70) {
			t.Errorf("%s: %+v", tt.name, l)
		}
	}
	control := []uint64{1, 1, 0, 0, 0, 0, 0, 0, 2, 2, 3, 640, 64, 10, 20, 0}
	if l, why := Decode(control, Pair{1, 1}, ICache); why != "" || l.VictimNS != 10 {
		t.Errorf("control: %+v, discard %q", l, why)
	}
	if _, why := Decode(control, Pair{1, 0}, ICache); why != DiscardPlacement {
		t.Errorf("a control's output read as pair 1, 0: discard %q", why)
	}
}

func TestChain(t *testing.T) {
	const n = 257
	w := Chain(n, 3)
	if len(w) != n*NodeBytes/4 {
		t.Fatalf("%d words for %d nodes", len(w), n)
	}
	seen := make([]bool, n)
	x := uint32(0)
	for range n {
		if seen[x] {
			t.Fatalf("node %d visited twice", x)
		}
		seen[x] = true
		x = w[int(x)*NodeBytes/4]
	}
	if x != 0 {
		t.Errorf("the chain ends at node %d, want 0", x)
	}
}

func TestSource(t *testing.T) {
	src := Source(3, 2)
	for _, want := range []string{"smt_block_a(unsigned&", "smt_block_b(unsigned&", `extern "C" __global__ void smt_icache(`, `extern "C" __global__ void smt_l2(`} {
		if !strings.Contains(src, want) {
			t.Errorf("source lacks %q", want)
		}
	}
	if n := strings.Count(src, " >> "); n != 5 {
		t.Errorf("%d block statements, want 5", n)
	}
	// One copy of each block in the kernel, or its code would double.
	for _, call := range []string{"smt_block_a(v0", "smt_block_b(v0"} {
		if n := strings.Count(src, call); n != 1 {
			t.Errorf("%d calls of %s, want 1", n, call)
		}
	}
}

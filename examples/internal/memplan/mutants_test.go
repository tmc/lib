package memplan

import (
	"errors"
	"fmt"
	"math"
	"testing"
)

// l4 is an L4 as cuMemGetInfo reports it, with a derived context size; the
// mutant tests need a capacity, not a calibrated one.
var l4 = Device{
	Name: "NVIDIA L4", TotalBytes: 23034134528, MarginBytes: 1 << 30, Granularity: 2 << 20,
	Context: Component{Name: "context", Source: Derived, Allocs: []Alloc{{"context", 300 << 20, 1}}},
}

// A field is one setting a mutant pushes.
type field struct {
	name string
	set  func(*Settings, int)
}

var fields = []field{
	{"slots", func(s *Settings, v int) { s.Slots = v }},
	{"max seq len", func(s *Settings, v int) { s.MaxSeqLen = v }},
	{"rows", func(s *Settings, v int) { s.Rows = v }},
	{"output rows", func(s *Settings, v int) { s.OutputRows = v }},
	{"warm graphs", func(s *Settings, v int) { s.WarmGraphs = v }},
	{"workspace", func(s *Settings, v int) { s.WorkspaceBytes = uint64(v) }},
	{"prefix pool blocks", func(s *Settings, v int) { s.PrefixPoolBlocks = v }},
	{"split blocks", func(s *Settings, v int) { s.SplitBlocks = v }},
}

func mutantSettings() Settings {
	s := defaultSettings()
	s.WarmGraphs, s.GraphBytes = 40, 4<<20
	return s
}

func plan(t *testing.T, s Settings) *Plan {
	t.Helper()
	cs, err := Llama(llama1B, s)
	if err != nil {
		t.Fatal(err)
	}
	return New(l4, cs...)
}

func fits(t *testing.T, s Settings) bool {
	t.Helper()
	return plan(t, s).Check() == nil
}

// threshold returns the smallest value of f that does not fit, with every
// other setting at mutantSettings.
func threshold(t *testing.T, f field) int {
	t.Helper()
	at := func(v int) bool {
		s := mutantSettings()
		f.set(&s, v)
		return fits(t, s)
	}
	lo, hi := 1, 2
	for at(hi) {
		lo, hi = hi, 2*hi
		if hi > 1<<50 {
			t.Fatalf("%s: no value up to %d overflows the device", f.name, hi)
		}
	}
	for lo+1 < hi {
		if mid := (lo + hi) / 2; at(mid) {
			lo = mid
		} else {
			hi = mid
		}
	}
	return hi
}

type mutant struct {
	name string
	s    Settings
}

// mutants returns plans that must be refused: each field pushed past
// capacity alone, in pairs that each fit alone, and with the weights
// quantized beside a field that fits alone. control holds, for each
// field, the largest value that fits.
func mutants(t *testing.T) (refused, control []mutant) {
	thr := make([]int, len(fields))
	for i, f := range fields {
		thr[i] = threshold(t, f)
		s := mutantSettings()
		f.set(&s, thr[i]-1)
		control = append(control, mutant{fmt.Sprintf("%s=%d", f.name, thr[i]-1), s})
		for _, v := range []int{thr[i], thr[i] + 1, 2 * thr[i], 4 * thr[i], 10 * thr[i], 1000 * thr[i], math.MaxInt} {
			s := mutantSettings()
			f.set(&s, v)
			refused = append(refused, mutant{fmt.Sprintf("%s=%d", f.name, v), s})
		}
	}
	for i := range fields {
		for j := i + 1; j < len(fields); j++ {
			for _, k := range []int{-1, 0} {
				s := mutantSettings()
				fields[i].set(&s, thr[i]+k)
				fields[j].set(&s, thr[j]+k)
				refused = append(refused, mutant{fmt.Sprintf("%s=%d,%s=%d", fields[i].name, thr[i]+k, fields[j].name, thr[j]+k), s})
			}
		}
		s := mutantSettings()
		fields[i].set(&s, thr[i]-1)
		s.QuantizeFP8 = true
		refused = append(refused, mutant{fmt.Sprintf("%s=%d,fp8 quantized", fields[i].name, thr[i]-1), s})
	}
	return refused, control
}

// TestMutantsRefusedBeforeAllocation pushes the settings past an L4's
// capacity, one field at a time and in pairs, and checks every plan is
// refused before its allocator is called. The controls, each field at
// the largest value that fits, must allocate.
func TestMutantsRefusedBeforeAllocation(t *testing.T) {
	refused, control := mutants(t)
	if len(refused) < 100 {
		t.Fatalf("%d mutants, want at least 100", len(refused))
	}
	for _, m := range control {
		var a countingAllocator
		if err := plan(t, m.s).Allocate(&a); err != nil || a.calls == 0 {
			t.Errorf("control %s: Allocate = %v after %d calls, want success", m.name, err, a.calls)
		}
	}
	for _, m := range refused {
		var a countingAllocator
		err := plan(t, m.s).Allocate(&a)
		var oe *OverflowError
		if !errors.As(err, &oe) {
			t.Errorf("mutant %s: Allocate = %v, want an OverflowError", m.name, err)
		}
		if a.calls != 0 {
			t.Errorf("mutant %s: %d allocations before the refusal, want 0", m.name, a.calls)
		}
	}
	t.Logf("%d mutants refused before allocation, %d controls admitted", len(refused), len(control))
}

// TestEachComponentCounts checks the bound is sensitive to every
// component: dropping any one of them lowers it.
func TestEachComponentCounts(t *testing.T) {
	s := mutantSettings()
	s.LibraryBytes = 8 << 20
	p := plan(t, s)
	full := p.Bound()
	for i, c := range p.Components {
		q := New(p.Device, append(p.Components[:i:i], p.Components[i+1:]...)...)
		if q.Bound() >= full {
			t.Errorf("dropping %s: bound %d, want below %d", c.Name, q.Bound(), full)
		}
	}
}

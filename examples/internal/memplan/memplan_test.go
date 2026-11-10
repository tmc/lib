package memplan

import (
	"errors"
	"math"
	"strings"
	"testing"
)

func TestComponentBytes(t *testing.T) {
	for _, tt := range []struct {
		name        string
		allocs      []Alloc
		granularity uint64
		want        uint64
	}{
		{"empty", nil, 0, 0},
		{"one", []Alloc{{"a", 100, 1}}, 0, 100},
		{"count", []Alloc{{"a", 100, 3}}, 1, 300},
		{"rounded", []Alloc{{"a", 100, 3}}, 512, 3 * 512},
		{"multiple not rounded", []Alloc{{"a", 1024, 2}}, 512, 2048},
		{"zero bytes not rounded", []Alloc{{"a", 0, 4}}, 512, 0},
		{"negative count", []Alloc{{"a", 100, -1}}, 0, 0},
		{"sum saturates", []Alloc{{"a", math.MaxUint64, 1}, {"b", 1, 1}}, 0, math.MaxUint64},
		{"count saturates", []Alloc{{"a", 1 << 62, 8}}, 0, math.MaxUint64},
		{"rounding saturates", []Alloc{{"a", math.MaxUint64 - 1, 1}}, 1 << 20, math.MaxUint64},
	} {
		if got := (Component{Allocs: tt.allocs}).Bytes(tt.granularity); got != tt.want {
			t.Errorf("%s: Bytes(%d) = %d, want %d", tt.name, tt.granularity, got, tt.want)
		}
	}
}

func TestCheckBoundary(t *testing.T) {
	d := Device{Name: "dev", TotalBytes: 1000, MarginBytes: 100,
		Context: Component{Name: "context", Source: Measured, Allocs: []Alloc{{"context", 300, 1}}}}
	for _, tt := range []struct {
		bytes uint64
		fits  bool
	}{
		{0, true},
		{600, true}, // context 300 + 600 = capacity 900
		{601, false},
		{math.MaxUint64, false},
	} {
		p := New(d, Component{Name: "c", Allocs: []Alloc{{"c", tt.bytes, 1}}})
		err := p.Check()
		if (err == nil) != tt.fits {
			t.Errorf("bound %d: Check = %v, want fits=%v", p.Bound(), err, tt.fits)
		}
		var oe *OverflowError
		if err != nil && (!errors.As(err, &oe) || oe.Capacity != 900) {
			t.Errorf("bound %d: Check = %#v, want an OverflowError with capacity 900", p.Bound(), err)
		}
	}
	if got := (Device{TotalBytes: 10, MarginBytes: 20}).Capacity(); got != 0 {
		t.Errorf("Capacity with margin above total = %d, want 0", got)
	}
}

func TestOverflowErrorBreakdown(t *testing.T) {
	d := Device{Name: "NVIDIA L4", TotalBytes: 2 << 30, MarginBytes: 1 << 30,
		Context: Component{Name: "context", Source: Measured, Allocs: []Alloc{{"context", 300 << 20, 1}}}}
	p := New(d,
		Component{Name: "weights", Source: Exact, Allocs: []Alloc{{"w", 1 << 30, 1}}},
		Component{Name: "graphs", Source: Derived, Allocs: []Alloc{{"g", 16 << 20, 1}}})
	err := p.Check()
	if err == nil {
		t.Fatal("Check succeeded")
	}
	want := "memplan: plan needs 1.31 GiB but NVIDIA L4 has 1.00 GiB (2.00 GiB total less 1.00 GiB margin); " +
		"context 300.0 MiB (measured); weights 1.00 GiB (exact); graphs 16.0 MiB (derived)"
	if got := err.Error(); got != want {
		t.Errorf("error:\n got %s\nwant %s", got, want)
	}
	p.Components[0].Allocs[0].Bytes = math.MaxUint64
	if got := p.Check().Error(); !strings.Contains(got, "needs overflow") {
		t.Errorf("saturated bound: %s, want \"needs overflow\"", got)
	}
}

// countingAllocator counts the allocations a plan asks for.
type countingAllocator struct {
	calls int
	bytes uint64
	fail  int // fail the call with this index, if positive
}

func (a *countingAllocator) Alloc(name string, bytes uint64) error {
	a.calls++
	if a.calls == a.fail {
		return errors.New("out of memory")
	}
	a.bytes += bytes
	return nil
}

func TestAllocate(t *testing.T) {
	d := Device{Name: "dev", TotalBytes: 1 << 40}
	cs, err := Llama(llama1B, defaultSettings())
	if err != nil {
		t.Fatal(err)
	}
	p := New(d, cs...)
	var a countingAllocator
	if err := p.Allocate(&a); err != nil {
		t.Fatal(err)
	}
	want := 0
	for _, c := range cs {
		for _, al := range c.Allocs {
			want += al.Count
		}
	}
	// The 1B plan allocates 16 layers of 9 tensors and more, so a count
	// of zero cannot pass for an admitted plan.
	if a.calls != want || a.calls < 16*9 || a.bytes != p.Bound() {
		t.Errorf("Allocate made %d calls of %d bytes, want %d calls of %d", a.calls, a.bytes, want, p.Bound())
	}

	a = countingAllocator{fail: 3}
	if err := p.Allocate(&a); err == nil || !strings.Contains(err.Error(), "weights: allocate") {
		t.Errorf("Allocate with a failing allocator = %v, want the weights' allocation error", err)
	}
}

func TestSourceString(t *testing.T) {
	for s, want := range map[Source]string{Exact: "exact", Derived: "derived", Measured: "measured", 7: "Source(7)"} {
		if got := s.String(); got != want {
			t.Errorf("%d: %s, want %s", int(s), got, want)
		}
	}
}

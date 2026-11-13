package bwprobe

import (
	"strings"
	"testing"
)

// block returns the words one block writes.
func block(sm, start, chunks, first, last, deadline uint64) []uint64 {
	return []uint64{sm + 1, sm + 1, start, deadline + 10, chunks, first, last, deadline}
}

func TestDecode(t *testing.T) {
	const window, d = 1000, 5000
	good := func(sm uint64) []uint64 { return block(sm, 3000, 10, 4000, 4990, d) }
	join := func(bs ...[]uint64) []uint64 {
		var out []uint64
		for _, b := range bs {
			out = append(out, b...)
		}
		return out
	}
	moved := good(1)
	moved[1] = 3
	tests := []struct {
		name  string
		words []uint64
		want  string
		units uint64
		sms   int
	}{
		{"two blocks", join(good(0), good(1)), "", 20, 2},
		{"one SM twice", join(good(4), good(4)), "", 20, 1},
		{"empty", nil, DiscardUnwritten, 0, 0},
		{"short", good(0)[:7], DiscardUnwritten, 0, 0},
		{"unwritten block", join(good(0), make([]uint64, OutWords)), DiscardUnwritten, 0, 0},
		{"moved", join(good(0), moved), DiscardMoved, 0, 0},
		{"late", join(good(0), block(1, 4001, 10, 4001, 4990, d)), DiscardLate, 0, 0},
		{"started as the window opened", join(good(0), block(1, 4000, 10, 4000, 4990, d)), "", 20, 2},
		{"no work", join(good(0), block(1, 3000, 0, 0, 0, d)), DiscardWork, 0, 0},
		{"two deadlines", join(good(0), block(1, 3000, 10, 4000, 4990, d+1)), DiscardDeadline, 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			l, why := Decode(tt.words, window)
			if why != tt.want {
				t.Fatalf("Decode = %q, want %q", why, tt.want)
			}
			if l.Units != tt.units || len(l.SMs) != tt.sms {
				t.Errorf("units %d SMs %v, want %d units on %d SMs", l.Units, l.SMs, tt.units, tt.sms)
			}
		})
	}
}

func TestRate(t *testing.T) {
	l := Launch{Units: 1000, Start: 1_000_000, End: 2_000_000}
	if got := l.Rate(2 * ChunkBytes); got != 1000*2*ChunkBytes*1e3 {
		t.Errorf("Rate = %g", got)
	}
	if got := (Launch{Units: 1, Start: 5, End: 5}).Rate(1); got != 0 {
		t.Errorf("Rate of an empty span = %g, want 0", got)
	}
}

func TestOverlapDisjoint(t *testing.T) {
	a := Launch{SMs: []int{0, 1}, Start: 100, End: 1100}
	b := Launch{SMs: []int{2, 3}, Start: 150, End: 1100}
	if got := Overlap(1000, a, b); got != 0.95 {
		t.Errorf("Overlap = %g, want 0.95", got)
	}
	if got := Overlap(1000, a, b, Launch{Start: 120, End: 1000}); got != 0.85 {
		t.Errorf("Overlap of three = %g, want 0.85", got)
	}
	if got := Overlap(1000, a, Launch{Start: 2000, End: 3000}); got != 0 {
		t.Errorf("Overlap of disjoint spans = %g, want 0", got)
	}
	if !Disjoint(a, b) {
		t.Error("Disjoint = false for SMs 0,1 and 2,3")
	}
	if Disjoint(a, Launch{SMs: []int{1, 5}}) {
		t.Error("Disjoint = true for SMs 0,1 and 1,5")
	}
}

func TestSource(t *testing.T) {
	for _, k := range []string{CopyKernel, FMAKernel} {
		if !strings.Contains(Source(), `extern "C" __global__ void __launch_bounds__(1024) `+k+"(") {
			t.Errorf("Source has no kernel %s of %d threads", k, Threads)
		}
	}
	if len(SourceSHA256()) != 64 {
		t.Errorf("SourceSHA256 = %q", SourceSHA256())
	}
}

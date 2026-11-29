package graph_test

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
)

// dlSummary is the distribution of one arm's samples in one pass.
type dlSummary struct {
	N                          int
	Median, P10, P90, Min, Max float64
}

func (s dlSummary) String() string {
	return fmt.Sprintf("n=%d median=%.0f p10=%.0f p90=%.0f min=%.0f max=%.0f", s.N, s.Median, s.P10, s.P90, s.Min, s.Max)
}

// dlSummarize returns the order statistics of xs, nearest rank.
func dlSummarize(xs []float64) dlSummary {
	if len(xs) == 0 {
		return dlSummary{}
	}
	s := slices.Clone(xs)
	slices.Sort(s)
	at := func(q float64) float64 { return s[int(math.Round(q*float64(len(s)-1)))] }
	return dlSummary{N: len(s), Median: at(0.5), P10: at(0.1), P90: at(0.9), Min: s[0], Max: s[len(s)-1]}
}

// dlCheckRecord checks a child record: rec[0] counts the children that
// ran and rec[1+i] is the %globaltimer stamp of the i-th to arrive. It
// requires exactly want arrivals, each stamped no earlier than notBefore.
// It is the positive control that every child launch ran.
func dlCheckRecord(rec []uint64, want int, notBefore uint64) error {
	if len(rec) < 1+want {
		return fmt.Errorf("record holds %d slots, want %d", len(rec)-1, want)
	}
	if rec[0] != uint64(want) {
		return fmt.Errorf("%d children ran, want %d", rec[0], want)
	}
	for i, t := range rec[1 : 1+want] {
		if t == 0 {
			return fmt.Errorf("child %d left no stamp", i)
		}
		if t < notBefore {
			return fmt.Errorf("child %d stamped %d, before its first launch at %d", i, t, notBefore)
		}
	}
	return nil
}

// dlCheckCalls checks a launcher record of n calls, three words each
// (stamp before, stamp after, device return code), and requires every
// device launch to have returned 0. A failed launch would otherwise read
// as a fast one.
func dlCheckCalls(calls []uint64, n int) error {
	if len(calls) < 3*n+1 {
		return fmt.Errorf("call record holds %d words, want %d", len(calls), 3*n+1)
	}
	for i := range n {
		if code := calls[3*i+2]; code != 0 {
			return fmt.Errorf("launch %d returned device error %d", i, code)
		}
		if calls[3*i] == 0 || calls[3*i+1] < calls[3*i] {
			return fmt.Errorf("launch %d has stamps %d, %d", i, calls[3*i], calls[3*i+1])
		}
	}
	return nil
}

// dlNullBand is the null-arm band: an arm's forward-pass median and its
// reverse-pass median, the same arm against itself, may differ by this
// fraction of their mean. It is uncalibrated: chosen before any run, not
// fit to data.
const dlNullBand = 0.25

// dlNullDrift reports whether an arm's two passes in one process differ
// by more than band. A median below floor nanoseconds is compared
// against floor, so arms near the timer tick do not trip on one tick.
func dlNullDrift(fwd, rev, band, floor float64) error {
	mean := math.Max((fwd+rev)/2, floor)
	if d := math.Abs(fwd-rev) / mean; d > band {
		return fmt.Errorf("null arm drifted %.0f%% (forward %.0f, reverse %.0f), band %.0f%%", 100*d, fwd, rev, 100*band)
	}
	return nil
}

// dlABBA returns arms in forward then reverse order, so each arm's two
// passes straddle the others equally.
func dlABBA(arms []string) []string {
	out := slices.Clone(arms)
	for _, a := range slices.Backward(arms) {
		out = append(out, a)
	}
	return out
}

func TestDLSummarize(t *testing.T) {
	for _, tt := range []struct {
		name string
		in   []float64
		want dlSummary
	}{
		{"empty", nil, dlSummary{}},
		{"one", []float64{7}, dlSummary{1, 7, 7, 7, 7, 7}},
		{"eleven", []float64{10, 0, 9, 1, 8, 2, 7, 3, 6, 4, 5}, dlSummary{11, 5, 1, 9, 0, 10}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := dlSummarize(tt.in); got != tt.want {
				t.Fatalf("got %v, want %v", got, tt.want)
			}
		})
	}
}

// TestDLCheckRecordRejects shows the positive control fails when a child
// did not run, ran twice, or ran before it was launched.
func TestDLCheckRecordRejects(t *testing.T) {
	for _, tt := range []struct {
		name string
		rec  []uint64
		want string // "" accepts
	}{
		{"ok", []uint64{2, 105, 110}, ""},
		{"none ran", []uint64{0, 0, 0}, "0 children ran"},
		{"one missing", []uint64{1, 105, 0}, "1 children ran"},
		{"extra", []uint64{3, 105, 110}, "3 children ran"},
		{"no stamp", []uint64{2, 105, 0}, "left no stamp"},
		{"early", []uint64{2, 99, 110}, "before its first launch"},
		{"short", []uint64{2, 105}, "holds 1 slots"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := dlCheckRecord(tt.rec, 2, 100)
			if tt.want == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestDLCheckCallsRejects(t *testing.T) {
	ok := []uint64{1, 2, 0, 3, 4, 0, 5}
	if err := dlCheckCalls(ok, 2); err != nil {
		t.Fatal(err)
	}
	for name, calls := range map[string][]uint64{
		"device error":  {1, 2, 0, 3, 4, 201, 5},
		"no stamp":      {0, 2, 0, 3, 4, 0, 5},
		"stamps invert": {1, 2, 0, 4, 3, 0, 5},
		"short":         {1, 2, 0},
	} {
		if err := dlCheckCalls(calls, 2); err == nil {
			t.Errorf("%s: accepted %v", name, calls)
		}
	}
}

// TestDLNullDriftRejects shows the null arm fails past its band.
func TestDLNullDriftRejects(t *testing.T) {
	for _, tt := range []struct {
		fwd, rev float64
		ok       bool
	}{
		{1000, 1000, true},
		{1000, 1200, true},
		{1000, 1400, false},
		{1400, 1000, false},
		{40, 70, true}, // under the floor
		{40, 400, false},
	} {
		err := dlNullDrift(tt.fwd, tt.rev, dlNullBand, 128)
		if (err == nil) != tt.ok {
			t.Errorf("dlNullDrift(%v, %v) = %v, want ok=%v", tt.fwd, tt.rev, err, tt.ok)
		}
	}
}

func TestDLABBA(t *testing.T) {
	got := strings.Join(dlABBA([]string{"a", "b", "c"}), "")
	if got != "abccba" {
		t.Fatalf("got %s", got)
	}
}

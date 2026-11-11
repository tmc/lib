package parity

import (
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

func TestCompare(t *testing.T) {
	for _, tt := range []struct {
		name string
		a, b [][]int32
		want Comparison
	}{
		{"equal", [][]int32{{1, 2, 3}, {4}}, [][]int32{{1, 2, 3}, {4}}, Comparison{Requests: 2, Positions: 4}},
		{"differ", [][]int32{{1, 2, 3}, {4, 5}}, [][]int32{{1, 9, 3}, {4, 5}}, Comparison{Requests: 2, Differing: 1, Positions: 4, Divergences: 1}},
		{"first", [][]int32{{1, 2}}, [][]int32{{7, 2}}, Comparison{Requests: 1, Differing: 1, Positions: 1, Divergences: 1}},
		{"shorter", [][]int32{{1, 2, 3}}, [][]int32{{1, 2}}, Comparison{Requests: 1, Differing: 1, Positions: 3, Divergences: 1}},
	} {
		got, err := Compare(tt.a, tt.b)
		if err != nil || got != tt.want {
			t.Errorf("%s: Compare = %+v, %v; want %+v", tt.name, got, err, tt.want)
		}
	}
	if _, err := Compare([][]int32{{1}}, nil); err == nil {
		t.Error("Compare of 1 request with 0: no error")
	}
}

func TestInterval(t *testing.T) {
	for _, tt := range []struct {
		k, n   int
		lo, hi float64
	}{
		{0, 10, 0, 1 - math.Pow(0.025, 0.1)},
		{10, 10, math.Pow(0.025, 0.1), 1},
		{5, 10, 0.187086, 0.812914},
		{2, 48, 0.005086, 0.142539},
	} {
		_, lo, hi := interval(tt.k, tt.n)
		if math.Abs(lo-tt.lo) > 1e-5 || math.Abs(hi-tt.hi) > 1e-5 {
			t.Errorf("interval(%d, %d) = [%.6f, %.6f], want [%.6f, %.6f]", tt.k, tt.n, lo, hi, tt.lo, tt.hi)
		}
	}
	if r, lo, hi := interval(0, 0); !math.IsNaN(r) || lo != 0 || hi != 1 {
		t.Errorf("interval(0, 0) = %g [%g, %g], want NaN [0, 1]", r, lo, hi)
	}
}

// arm simulates an engine serving 48 requests of 32 tokens. Each run
// flips the token at a random position of flips random requests, as live
// batching on main does to 2 of 48 requests; defect requests always
// differ from the reference at position 3.
type arm struct {
	rng     *rand.Rand
	flips   int
	defects int
}

func reference() [][]int32 {
	out := make([][]int32, 48)
	for i := range out {
		out[i] = make([]int32, 32)
		for j := range out[i] {
			out[i][j] = int32(100*i + j)
		}
	}
	return out
}

func (a *arm) run() ([][]int32, error) {
	out := reference()
	for _, i := range a.rng.Perm(len(out))[:a.flips] {
		out[i][a.rng.IntN(32)] = -1
	}
	for i := range a.defects {
		out[i][3] = -2
	}
	return out, nil
}

func TestFloorAdmit(t *testing.T) {
	noisy := &arm{rng: rand.New(rand.NewPCG(1, 2)), flips: 2}
	floor, err := MeasureFloor(noisy.run, 20)
	if err != nil {
		t.Fatal(err)
	}
	if floor.Pairs != 10 || floor.AA.Requests != 480 || floor.AA.Differing == 0 {
		t.Fatalf("floor = %v, want 10 pairs of 48 requests, some differing", floor)
	}
	quiet := &arm{rng: rand.New(rand.NewPCG(3, 4))}
	exact, err := MeasureFloor(quiet.run, 20)
	if err != nil {
		t.Fatal(err)
	}
	if exact.AA.Differing != 0 {
		t.Fatalf("deterministic arm floor = %v, want no differences", exact)
	}

	compare := func(candidate *arm) Comparison {
		t.Helper()
		got, _ := candidate.run()
		c, err := Compare(reference(), got)
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	for _, tt := range []struct {
		name      string
		floor     Floor
		candidate *arm
		want      Verdict
	}{
		{"equal", floor, &arm{rng: rand.New(rand.NewPCG(5, 6))}, Pass},
		{"noise_within_floor", floor, &arm{rng: rand.New(rand.NewPCG(5, 6)), flips: 2}, BelowFloor},
		{"defect", floor, &arm{rng: rand.New(rand.NewPCG(5, 6)), flips: 2, defects: 18}, Fail},
		// The positive control: the same 2 of 48 that the noisy floor
		// admits fails against an arm that never disagrees with itself.
		{"noise_over_exact_floor", exact, &arm{rng: rand.New(rand.NewPCG(5, 6)), flips: 4}, Fail},
	} {
		c := compare(tt.candidate)
		v, err := tt.floor.Admit(c)
		if err != nil || v != tt.want {
			t.Errorf("%s: Admit(%v) = %v, %v; want %v against %v", tt.name, c, v, err, tt.want, tt.floor)
		}
	}
	if v, err := (Floor{}).Admit(Comparison{Requests: 1}); err == nil {
		t.Errorf("unmeasured floor admitted: %v", v)
	}
	if v, err := floor.Admit(Comparison{}); err == nil {
		t.Errorf("empty comparison admitted: %v", v)
	}
}

func TestFloorOf(t *testing.T) {
	r := reference()
	f, err := FloorOf([][][]int32{r, r, r})
	if err != nil || f.Runs != 3 || f.Pairs != 1 || f.AA.Requests != 48 {
		t.Fatalf("FloorOf 3 runs = %v, %v; want 1 pair of 48 requests", f, err)
	}
	for _, tt := range []struct {
		name string
		runs [][][]int32
	}{
		{"one_run", [][][]int32{r}},
		{"no_requests", [][][]int32{{}, {}}},
		{"mismatched", [][][]int32{r, r[:1]}},
	} {
		if f, err := FloorOf(tt.runs); err == nil {
			t.Errorf("%s: FloorOf = %v, want error", tt.name, f)
		}
	}
	if _, err := FloorOf([][][]int32{r}); err == nil || !strings.Contains(err.Error(), "need at least 2") {
		t.Errorf("FloorOf one run: %v, want a need-at-least-2 error", err)
	}
	calls := 0
	run := func() ([][]int32, error) {
		calls++
		return slices.Clone(r), nil
	}
	if _, err := MeasureFloor(run, 4); err != nil || calls != 4 {
		t.Errorf("MeasureFloor(4) made %d runs, %v", calls, err)
	}
}

func TestExact(t *testing.T) {
	r := reference()
	floor, err := FloorOf([][][]int32{r, r})
	if err != nil {
		t.Fatal(err)
	}
	// One pair of runs cannot tell 1 differing request in 48 from none.
	got := reference()
	got[0][0] = 5
	res, err := Exact(r, got, floor)
	if err != nil || res.Verdict != BelowFloor || res.Comparison.Differing != 1 {
		t.Fatalf("Exact = %v, %v; want one differing request below the floor", res, err)
	}
	// 5 of 48 is above the floor's 7.4% upper bound as a rate, but its
	// own interval reaches below it.
	for i := range 5 {
		got[i][0] = 5
	}
	if res, err = Exact(r, got, floor); err != nil || res.Verdict != BelowFloor {
		t.Fatalf("Exact = %v, %v; want 5 differing requests below the floor", res, err)
	}
	for i := range 12 {
		got[i][0] = 5
	}
	if res, err = Exact(r, got, floor); err != nil || res.Verdict != Fail {
		t.Fatalf("Exact = %v, %v; want 12 differing requests to fail", res, err)
	}
	if res, err := Exact(r, reference(), floor); err != nil || res.Verdict != Pass {
		t.Fatalf("Exact equal = %v, %v", res, err)
	}
	if _, err := Exact(r, r, Floor{}); err == nil {
		t.Fatal("Exact with an unmeasured floor: no error")
	}
}

func TestSpreadOf(t *testing.T) {
	s, err := SpreadOf([]float64{0.01, -0.03, 0.02})
	if err != nil || s.N != 3 || s.Max != 0.03 {
		t.Fatalf("SpreadOf = %v, %v; want max 0.03 over 3", s, err)
	}
	for _, aa := range [][]float64{nil, {math.NaN()}, {math.Inf(1)}} {
		if s, err := SpreadOf(aa); err == nil {
			t.Errorf("SpreadOf(%v) = %v, want error", aa, s)
		}
	}
}

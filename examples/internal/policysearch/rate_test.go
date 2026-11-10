package policysearch

import (
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/pdsim"
)

func TestRateLadderBisection(t *testing.T) {
	l := RateLadder{Lo: 1, Hi: 20, Tol: 0.05, Runs: 2}
	tests := []struct {
		name      string
		threshold float64 // rates at or below pass
		saturated bool
	}{
		{"none pass", 0.5, false},
		{"low", 3.7, false},
		{"mid", 7.3, false},
		{"just below hi", 19.5, false},
		{"all pass", 50, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			res, err := l.Search(func(rate float64, run int) (bool, error) { return rate <= tt.threshold, nil })
			if err != nil {
				t.Fatal(err)
			}
			if res.Saturated != tt.saturated {
				t.Errorf("saturated = %v, want %v", res.Saturated, tt.saturated)
			}
			want := min(tt.threshold, l.Hi)
			if tt.threshold < l.Lo {
				want = 0
			}
			if res.Goodput > want || res.Goodput < want*(1-l.Tol) {
				t.Errorf("goodput %.3f, want within %.0f%% below %.3f", res.Goodput, 100*l.Tol, want)
			}
			for _, tr := range res.Trials {
				if tr.Passed() && len(tr.Met) != l.Runs {
					t.Errorf("rate %.3f passed after %d runs, want %d", tr.Rate, len(tr.Met), l.Runs)
				}
			}
		})
	}
}

// TestRateLadderNeedsEveryRun fails only the second run above 5 req/s:
// those rates must not count.
func TestRateLadderNeedsEveryRun(t *testing.T) {
	l := RateLadder{Lo: 1, Hi: 20, Tol: 0.05, Runs: 2}
	res, err := l.Search(func(rate float64, run int) (bool, error) { return run == 0 || rate <= 5, nil })
	if err != nil {
		t.Fatal(err)
	}
	if res.Goodput > 5 || res.Goodput < 5*(1-l.Tol) {
		t.Errorf("goodput %.3f, want just below 5", res.Goodput)
	}
}

func TestRateLadderErrors(t *testing.T) {
	ok := func(float64, int) (bool, error) { return true, nil }
	for _, l := range []RateLadder{
		{Lo: 0, Hi: 10, Tol: 0.05, Runs: 2},
		{Lo: 10, Hi: 10, Tol: 0.05, Runs: 2},
		{Lo: 1, Hi: 10, Tol: 0, Runs: 2},
		{Lo: 1, Hi: 10, Tol: 0.05, Runs: 1},
		{Lo: 1, Hi: 10, Tol: 0.05, Runs: 2, Step: 1},
	} {
		if _, err := l.Search(ok); err == nil {
			t.Errorf("%+v: want error", l)
		}
	}
	boom := errors.New("boom")
	l := RateLadder{Lo: 1, Hi: 10, Tol: 0.05, Runs: 2}
	if _, err := l.Search(func(float64, int) (bool, error) { return false, boom }); !errors.Is(err, boom) {
		t.Errorf("err = %v, want boom", err)
	}
}

// TestPoissonGoodputAgainstPDSim checks the ladder's answer against pdsim
// directly: every run at the goodput meets the SLO, and some run at the
// lowest failing rate on the ladder, within the tolerance above, misses.
func TestPoissonGoodputAgainstPDSim(t *testing.T) {
	m := pdsim.DefaultL4Llama1BCostModel()
	slo := SLO{TTFTP99: time.Second, ITLP99: 15 * time.Millisecond}
	sim := &Simulator{Config: pdsim.DefaultSimConfig(m, pdsim.LevelGPU, 1), SLO: slo}
	c, err := GPUTheta{Chunk: 64}.Candidate(m)
	if err != nil {
		t.Fatal(err)
	}
	l := RateLadder{Lo: 0.5, Hi: 64, Tol: 0.05, Runs: 2}
	prompt, output := pdsim.UniformDist(200, 400), pdsim.FixedDist(128)
	res, err := sim.PoissonGoodput(c, l, 128, 0, prompt, output)
	if err != nil {
		t.Fatal(err)
	}
	if res.Goodput <= l.Lo || res.Saturated {
		t.Fatalf("goodput %.2f saturated=%v: want an interior answer", res.Goodput, res.Saturated)
	}
	fail := l.Hi
	for _, tr := range res.Trials {
		if !tr.Passed() && tr.Rate < fail {
			fail = tr.Rate
		}
	}
	if res.Goodput < fail*(1-l.Tol) {
		t.Errorf("goodput %.2f, lowest failing rate %.2f: bracket wider than %.0f%%", res.Goodput, fail, 100*l.Tol)
	}
	met := func(rate float64, run int) bool {
		sc, err := sim.Evaluate(c, Cell{Name: "check", Requests: pdsim.GeneratePoisson(uint64(run+1), rate, 128, prompt, output)})
		if err != nil {
			t.Fatal(err)
		}
		return sc.MetSLO
	}
	if !met(res.Goodput, 0) || !met(res.Goodput, 1) {
		t.Errorf("a run at goodput %.2f req/s misses the slo", res.Goodput)
	}
	if met(fail, 0) && met(fail, 1) {
		t.Errorf("both runs at failing rate %.2f req/s meet the slo", fail)
	}
}

// TestPoissonRunsDrawNewArrivals checks that each run at a rate is a new
// draw: two runs on one arrival trace would be one run counted twice.
func TestPoissonRunsDrawNewArrivals(t *testing.T) {
	prompt, output := pdsim.UniformDist(200, 400), pdsim.FixedDist(128)
	a := poissonCell(4, 0, 32, 0, prompt, output).Requests
	b := poissonCell(4, 1, 32, 0, prompt, output).Requests
	same := 0
	for i := range a {
		if a[i].ArrivalTime == b[i].ArrivalTime {
			same++
		}
	}
	if same == len(a) {
		t.Error("runs 0 and 1 share one arrival trace")
	}
	if got, want := poissonCell(4, 1, 32, 0, prompt, output).Requests[5], pdsim.GeneratePoisson(2, 4, 32, prompt, output)[5]; got != want {
		t.Errorf("run 1 request 5 = %+v, want seed 2's %+v", got, want)
	}
}

// TestRateLadderReportsNonMonotone passes at 1 and 2 req/s, fails at 4
// and 8, and passes again at 16: the ladder must stop and say so, not
// bisect between 2 and 4 as if the failure at 4 bounded the answer.
func TestRateLadderReportsNonMonotone(t *testing.T) {
	l := RateLadder{Lo: 1, Hi: 20, Tol: 0.05, Runs: 2}
	res, err := l.Search(func(rate float64, run int) (bool, error) { return rate <= 3 || rate == 16, nil })
	if !errors.Is(err, ErrNonMonotone) {
		t.Fatalf("err = %v, want ErrNonMonotone", err)
	}
	if !res.NonMonotone || res.Goodput != 2 {
		t.Errorf("non-monotone=%v goodput=%g, want true and the lower bound 2", res.NonMonotone, res.Goodput)
	}
	for _, tr := range res.Trials {
		if tr.Rate > 2 && tr.Rate < 4 {
			t.Errorf("bisected at %g req/s through a non-monotone scan", tr.Rate)
		}
	}
}

func TestRateLadderScan(t *testing.T) {
	tests := []struct {
		l    RateLadder
		want []float64
	}{
		{RateLadder{Lo: 1, Hi: 20}, []float64{1, 2, 4, 8, 16, 20}},
		{RateLadder{Lo: 1, Hi: 16}, []float64{1, 2, 4, 8, 16}},
		{RateLadder{Lo: 0.5, Hi: 4, Step: 4}, []float64{0.5, 2, 4}},
	}
	for _, tt := range tests {
		got := tt.l.Scan()
		if !slices.Equal(got, tt.want) {
			t.Errorf("%+v.Scan() = %v, want %v", tt.l, got, tt.want)
		}
	}
}

// TestPoissonCapAddsAdmissionWait checks that the cap reaches the
// simulator: under a cap of 1 the same arrivals must lose goodput.
func TestPoissonCapAddsAdmissionWait(t *testing.T) {
	m := pdsim.DefaultL4Llama1BCostModel()
	sim := &Simulator{Config: pdsim.DefaultSimConfig(m, pdsim.LevelGPU, 1), SLO: SLO{TTFTP99: time.Second, ITLP99: 15 * time.Millisecond}}
	c, err := GPUTheta{Chunk: 64}.Candidate(m)
	if err != nil {
		t.Fatal(err)
	}
	l := RateLadder{Lo: 0.25, Hi: 64, Tol: 0.05, Runs: 2}
	prompt, output := pdsim.UniformDist(200, 400), pdsim.FixedDist(128)
	open, err := sim.PoissonGoodput(c, l, 128, 0, prompt, output)
	if err != nil {
		t.Fatal(err)
	}
	one, err := sim.PoissonGoodput(c, l, 128, 1, prompt, output)
	if err != nil {
		t.Fatal(err)
	}
	if !(one.Goodput < 0.5*open.Goodput) {
		t.Errorf("goodput with cap 1 %.2f, no cap %.2f: want the cap to halve it at least", one.Goodput, open.Goodput)
	}
}

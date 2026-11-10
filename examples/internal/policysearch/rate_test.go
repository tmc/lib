package policysearch

import (
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/pdsim"
	"github.com/tmc/lib/nvidia/x/goodput"
)

// TestPoissonGoodputAgainstPDSim checks the ladder's answer against pdsim
// directly: every run at the goodput meets the SLO, and some run at the
// lowest failing rate on the ladder, within the tolerance above, misses.
func TestPoissonGoodputAgainstPDSim(t *testing.T) {
	m := pdsim.DefaultL4Llama1BCostModel()
	slo := goodput.SLO{TTFTP99: time.Second, ITLP99: 15 * time.Millisecond}
	sim := &Simulator{Config: pdsim.DefaultSimConfig(m, pdsim.LevelGPU, 1), SLO: slo}
	c, err := GPUTheta{Chunk: 64}.Candidate(m)
	if err != nil {
		t.Fatal(err)
	}
	l := goodput.Ladder{Lo: 0.5, Hi: 64, Tol: 0.05, Runs: 2, Requests: 128, SLO: slo}
	prompt, output := pdsim.UniformDist(200, 400), pdsim.FixedDist(128)
	res, err := sim.PoissonGoodput(c, l, 0, prompt, output)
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

// TestPoissonCapAddsAdmissionWait checks that the cap reaches the
// simulator: under a cap of 1 the same arrivals must lose goodput.
func TestPoissonCapAddsAdmissionWait(t *testing.T) {
	m := pdsim.DefaultL4Llama1BCostModel()
	sim := &Simulator{Config: pdsim.DefaultSimConfig(m, pdsim.LevelGPU, 1), SLO: goodput.SLO{TTFTP99: time.Second, ITLP99: 15 * time.Millisecond}}
	c, err := GPUTheta{Chunk: 64}.Candidate(m)
	if err != nil {
		t.Fatal(err)
	}
	l := goodput.Ladder{Lo: 0.25, Hi: 64, Tol: 0.05, Runs: 2, Requests: 128, SLO: sim.SLO}
	prompt, output := pdsim.UniformDist(200, 400), pdsim.FixedDist(128)
	open, err := sim.PoissonGoodput(c, l, 0, prompt, output)
	if err != nil {
		t.Fatal(err)
	}
	one, err := sim.PoissonGoodput(c, l, 1, prompt, output)
	if err != nil {
		t.Fatal(err)
	}
	if !(one.Goodput < 0.5*open.Goodput) {
		t.Errorf("goodput with cap 1 %.2f, no cap %.2f: want the cap to halve it at least", one.Goodput, open.Goodput)
	}
}

// TestPoissonGoodputRefusesOtherSLO gives the ladder a looser SLO than the
// simulator's: the search must refuse it rather than score against either.
func TestPoissonGoodputRefusesOtherSLO(t *testing.T) {
	m := pdsim.DefaultL4Llama1BCostModel()
	sim := &Simulator{Config: pdsim.DefaultSimConfig(m, pdsim.LevelGPU, 1), SLO: goodput.SLO{TTFTP99: time.Second, ITLP99: 15 * time.Millisecond}}
	c, err := GPUTheta{Chunk: 64}.Candidate(m)
	if err != nil {
		t.Fatal(err)
	}
	l := goodput.Ladder{Lo: 0.25, Hi: 64, Tol: 0.05, Runs: 2, Requests: 128, SLO: goodput.SLO{TTFTP99: time.Second, ITLP99: time.Second}}
	if _, err := sim.PoissonGoodput(c, l, 0, pdsim.UniformDist(200, 400), pdsim.FixedDist(128)); err == nil {
		t.Fatal("PoissonGoodput accepted a ladder SLO that differs from the simulator's")
	}
}

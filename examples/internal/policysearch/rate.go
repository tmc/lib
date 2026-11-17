package policysearch

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/examples/internal/pdsim"
	"github.com/tmc/lib/nvidia/x/host/timing"
)

// PoissonGoodput runs ladder l for c with l.Requests Poisson-arrival
// requests of the given lengths per run and at most limit in flight (0 for
// no cap). Run k at each rate draws its arrivals with seed k+1. The
// ladder's SLO must be the simulator's.
func (s *Simulator) PoissonGoodput(c Candidate, l timing.Ladder, limit int, prompt, output pdsim.LengthDist) (timing.GoodputResult, error) {
	if l.SLO != s.SLO {
		return timing.GoodputResult{}, fmt.Errorf("poisson goodput: ladder slo %v differs from simulator slo %v", l.SLO, s.SLO)
	}
	return l.Search(func(rate float64, run int) (timing.GoodputOutcome, error) {
		sc, err := s.Evaluate(c, poissonCell(rate, run, l.Requests, limit, prompt, output))
		return outcome(sc.Metrics), err
	})
}

// poissonCell is run number run at rate: n requests drawn with seed run+1,
// at most limit in flight.
func poissonCell(rate float64, run, n, limit int, prompt, output pdsim.LengthDist) Cell {
	return Cell{
		Name:     fmt.Sprintf("poisson/%greqs/cap%d/run%d", rate, limit, run),
		Requests: pdsim.GeneratePoisson(uint64(run+1), rate, n, prompt, output),
		Cap:      limit,
	}
}

// A Load is an open-loop request mix: the prompt and output length
// distributions a rate cell draws Poisson arrivals from.
type Load struct {
	Prompt, Output pdsim.LengthDist
}

// RateEvaluator is an Evaluator whose goodput is a rate: the highest
// Poisson arrival rate at which Ladder's runs of a cell's Load, with at
// most Cell.Cap requests in flight, meet the SLO. Run k at each rate draws
// its arrivals with seed Seed+k+1, so two evaluators with different seeds
// score the same candidates on independent draws.
//
// A run that prices a step outside the cost model's envelope counts as a
// miss, and Score.ExtrapolatedRuns counts it. A ladder that passes above a failure scores its lower bound.
type RateEvaluator struct {
	Sim    *Simulator
	Ladder timing.Ladder
	Seed   uint64
}

// Evaluate runs the ladder for c in cell, whose Load must be set.
func (e *RateEvaluator) Evaluate(c Candidate, cell Cell) (Score, error) {
	if cell.Load == nil {
		return Score{}, fmt.Errorf("rate cell %q: no load", cell.Name)
	}
	if e.Ladder.SLO != e.Sim.SLO {
		return Score{}, fmt.Errorf("rate cell %q: ladder slo %v differs from simulator slo %v", cell.Name, e.Ladder.SLO, e.Sim.SLO)
	}
	var sc Score
	res, err := e.Ladder.Search(func(rate float64, run int) (timing.GoodputOutcome, error) {
		reqs := pdsim.GeneratePoisson(e.Seed+uint64(run)+1, rate, e.Ladder.Requests, cell.Load.Prompt, cell.Load.Output)
		s, err := e.Sim.Evaluate(c, Cell{Name: cell.Name, Requests: reqs, Cap: cell.Cap})
		if err != nil {
			return timing.GoodputOutcome{}, err
		}
		o := outcome(s.Metrics)
		if s.Extrapolated {
			sc.ExtrapolatedRuns++
			o.Failed = o.Requests
		}
		return o, nil
	})
	if err != nil && !errors.Is(err, timing.ErrNonMonotone) {
		return Score{}, fmt.Errorf("candidate %q in %q: %w", c.Name, cell.Name, err)
	}
	sc.Goodput = res.Goodput
	sc.MetSLO = res.Goodput > 0
	sc.Ladder = &res
	return sc, nil
}

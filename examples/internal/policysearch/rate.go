package policysearch

import (
	"fmt"

	"github.com/tmc/lib/examples/internal/pdsim"
)

// A RateLadder finds goodput under open-loop arrivals: the highest offered
// rate, in requests per second, whose every run meets the SLO. It brackets
// the rate in [Lo, Hi] and bisects until the bracket is within Tol of its
// upper end. A rate passes only if all Runs runs meet the SLO; the search
// assumes passing is monotone in the rate.
type RateLadder struct {
	Lo, Hi float64
	Tol    float64
	Runs   int
}

// A RateTrial is one offered rate and the outcome of each run made at it.
// Runs stop at the first miss.
type RateTrial struct {
	Rate float64
	Met  []bool
}

// Passed reports whether every run at the rate met the SLO.
func (t RateTrial) Passed() bool {
	for _, m := range t.Met {
		if !m {
			return false
		}
	}
	return len(t.Met) > 0
}

// A RateResult is a ladder's goodput and the trials that found it.
type RateResult struct {
	// Goodput is the highest passing rate, or 0 if Lo failed.
	Goodput float64
	// Saturated reports that Hi passed, so goodput may be higher.
	Saturated bool
	Trials    []RateTrial
}

func (l RateLadder) validate() error {
	switch {
	case !(l.Lo > 0 && l.Hi > l.Lo):
		return fmt.Errorf("rate ladder: need 0 < lo < hi, have [%g, %g]", l.Lo, l.Hi)
	case !(l.Tol > 0 && l.Tol < 1):
		return fmt.Errorf("rate ladder: tolerance %g not in (0, 1)", l.Tol)
	case l.Runs < 2:
		return fmt.Errorf("rate ladder: %d runs per rate, need at least 2", l.Runs)
	}
	return nil
}

// Search runs the ladder. meets reports whether run number run (from 0)
// at rate met the SLO.
func (l RateLadder) Search(meets func(rate float64, run int) (bool, error)) (RateResult, error) {
	var res RateResult
	if err := l.validate(); err != nil {
		return res, err
	}
	try := func(rate float64) (bool, error) {
		t := RateTrial{Rate: rate}
		for run := range l.Runs {
			ok, err := meets(rate, run)
			if err != nil {
				return false, fmt.Errorf("rate ladder: %g req/s run %d: %w", rate, run, err)
			}
			t.Met = append(t.Met, ok)
			if !ok {
				break
			}
		}
		res.Trials = append(res.Trials, t)
		return t.Passed(), nil
	}
	ok, err := try(l.Hi)
	if err != nil || ok {
		res.Goodput, res.Saturated = l.Hi, ok
		return res, err
	}
	if ok, err := try(l.Lo); err != nil || !ok {
		return res, err
	}
	lo, hi := l.Lo, l.Hi
	for hi-lo > l.Tol*hi {
		mid := (lo + hi) / 2
		ok, err := try(mid)
		if err != nil {
			return res, err
		}
		if ok {
			lo = mid
		} else {
			hi = mid
		}
	}
	res.Goodput = lo
	return res, nil
}

// PoissonGoodput runs ladder l for c with n Poisson-arrival requests of the
// given lengths. Run k at each rate draws its arrivals with seed k+1.
func (s *Simulator) PoissonGoodput(c Candidate, l RateLadder, n int, prompt, output pdsim.LengthDist) (RateResult, error) {
	return l.Search(func(rate float64, run int) (bool, error) {
		sc, err := s.Evaluate(c, poissonCell(rate, run, n, prompt, output))
		return sc.MetSLO, err
	})
}

// poissonCell is run number run at rate: n requests drawn with seed run+1.
func poissonCell(rate float64, run, n int, prompt, output pdsim.LengthDist) Cell {
	return Cell{
		Name:     fmt.Sprintf("poisson/%greqs/run%d", rate, run),
		Requests: pdsim.GeneratePoisson(uint64(run+1), rate, n, prompt, output),
	}
}

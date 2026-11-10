package policysearch

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/examples/internal/pdsim"
)

// A RateLadder finds goodput under open-loop arrivals: the highest offered
// rate, in requests per second, whose every run meets the SLO. A rate
// passes only if all Runs runs meet the SLO.
//
// The ladder first scans Lo, Lo*Step, Lo*Step², ... and Hi, every rate of
// it. If a scanned rate passes above one that failed, pass/fail is not
// monotone in rate, and the ladder stops with ErrNonMonotone rather than
// bisect through it. Otherwise it bisects between the last passing and the
// first failing scanned rate until the bracket is within Tol of its upper
// end.
type RateLadder struct {
	Lo, Hi float64
	Tol    float64
	Runs   int
	// Step is the ratio between scanned rates; 0 means 2.
	Step float64
}

// ErrNonMonotone reports a ladder whose scan passed at a rate above one
// that failed.
var ErrNonMonotone = errors.New("pass/fail is not monotone in rate")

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
	// Goodput is the highest passing rate, or 0 if Lo failed. When
	// NonMonotone is set it is the last scanned rate passing below the
	// first failure, a lower bound only.
	Goodput float64
	// Saturated reports that Hi passed, so goodput may be higher.
	Saturated bool
	// NonMonotone reports that the scan passed above a failure.
	NonMonotone bool
	Trials      []RateTrial
}

func (l RateLadder) validate() error {
	switch {
	case !(l.Lo > 0 && l.Hi > l.Lo):
		return fmt.Errorf("rate ladder: need 0 < lo < hi, have [%g, %g]", l.Lo, l.Hi)
	case !(l.Tol > 0 && l.Tol < 1):
		return fmt.Errorf("rate ladder: tolerance %g not in (0, 1)", l.Tol)
	case l.Runs < 2:
		return fmt.Errorf("rate ladder: %d runs per rate, need at least 2", l.Runs)
	case l.Step != 0 && l.Step <= 1:
		return fmt.Errorf("rate ladder: step %g must exceed 1", l.Step)
	}
	return nil
}

// Scan returns the rates the ladder scans before it bisects.
func (l RateLadder) Scan() []float64 {
	step := l.Step
	if step == 0 {
		step = 2
	}
	var rates []float64
	for r := l.Lo; r < l.Hi*(1-1e-9); r *= step {
		rates = append(rates, r)
	}
	return append(rates, l.Hi)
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
	lo, hi := 0.0, 0.0 // last pass and first failure on the scan
	for _, rate := range l.Scan() {
		ok, err := try(rate)
		switch {
		case err != nil:
			return res, err
		case ok && hi > 0:
			res.Goodput, res.NonMonotone = lo, true
			return res, fmt.Errorf("rate ladder: %g req/s fails but %g passes: %w", hi, rate, ErrNonMonotone)
		case ok:
			lo = rate
		case hi == 0:
			hi = rate
		}
	}
	if hi == 0 {
		res.Goodput, res.Saturated = l.Hi, true
		return res, nil
	}
	if lo == 0 {
		return res, nil
	}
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
// given lengths and at most limit in flight (0 for no cap). Run k at each
// rate draws its arrivals with seed k+1.
func (s *Simulator) PoissonGoodput(c Candidate, l RateLadder, n, limit int, prompt, output pdsim.LengthDist) (RateResult, error) {
	return l.Search(func(rate float64, run int) (bool, error) {
		sc, err := s.Evaluate(c, poissonCell(rate, run, n, limit, prompt, output))
		return sc.MetSLO, err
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

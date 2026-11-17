package timing

import (
	"errors"
	"fmt"
	"math"
	"time"
)

// An SLO is a pair of p99 latency targets.
type SLO struct {
	TTFTP99 time.Duration `json:"ttft_p99_ns"`
	ITLP99  time.Duration `json:"itl_p99_ns"`
}

func (s SLO) String() string {
	return fmt.Sprintf("ttft_p99<=%gms itl_p99<=%gms", ms(s.TTFTP99), ms(s.ITLP99))
}

func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

// Validate reports an error unless both targets are positive.
func (s SLO) Validate() error {
	if s.TTFTP99 <= 0 || s.ITLP99 <= 0 {
		return fmt.Errorf("slo %v: both targets must be positive", s)
	}
	return nil
}

// Met reports whether o meets s: it measured at least one request, none
// failed, and both p99s are at or under their targets.
func (s SLO) Met(o GoodputOutcome) bool {
	return o.Requests > 0 && o.Failed == 0 && o.TTFTP99 <= s.TTFTP99 && o.ITLP99 <= s.ITLP99
}

// An Outcome is the measurement of one run: how many requests it measured,
// how many of those failed, and the p99 time to first token and
// inter-token latency over the rest.
type GoodputOutcome struct {
	Requests int           `json:"requests"`
	Failed   int           `json:"failed"`
	TTFTP99  time.Duration `json:"ttft_p99_ns"`
	ITLP99   time.Duration `json:"itl_p99_ns"`
}

// Millis returns the duration of ms milliseconds, rounded up to the
// nanosecond, so that a latency above a target stays above it.
func Millis(ms float64) time.Duration {
	return time.Duration(math.Ceil(ms * float64(time.Millisecond)))
}

// A Ladder is a goodput search. See the package documentation.
type Ladder struct {
	Lo, Hi float64 // requests per second
	Tol    float64 // relative width of the final bracket, in (0, 1)
	Runs   int     // runs per rate, at least 2
	// Step is the ratio between scanned rates; 0 means 2.
	Step float64
	// Requests is the number of requests every run must measure.
	Requests int
	SLO      SLO
}

// ErrNonMonotone reports a ladder whose scan passed at a rate above one
// that failed.
var ErrNonMonotone = errors.New("pass/fail is not monotone in rate")

// A Run is one run's outcome and whether it met the SLO.
type GoodputRun struct {
	GoodputOutcome
	Met bool `json:"met"`
}

// A Trial is one offered rate and its runs. Runs stop at the first miss.
type Trial struct {
	Rate float64      `json:"rate"`
	Runs []GoodputRun `json:"runs"`
}

// Passed reports whether the trial ran and every run met the SLO.
func (t Trial) Passed() bool {
	for _, r := range t.Runs {
		if !r.Met {
			return false
		}
	}
	return len(t.Runs) > 0
}

// A Result is a search's answer, its definition and the trials that found it.
type GoodputResult struct {
	SLO      SLO `json:"slo"`
	Requests int `json:"requests"`
	Runs     int `json:"runs_per_rate"`
	// Goodput is the highest passing rate, or 0 if Lo failed. When
	// NonMonotone is set it is the last scanned rate passing below the
	// first failure, a lower bound only.
	Goodput float64 `json:"goodput"`
	// Saturated reports that Hi passed, so goodput may be higher.
	Saturated bool `json:"saturated"`
	// NonMonotone reports that the scan passed above a failure.
	NonMonotone bool    `json:"non_monotone"`
	Trials      []Trial `json:"trials"`
}

func (l Ladder) validate() error {
	switch {
	case !(l.Lo > 0 && l.Hi > l.Lo):
		return fmt.Errorf("goodput ladder: need 0 < lo < hi, have [%g, %g]", l.Lo, l.Hi)
	case !(l.Tol > 0 && l.Tol < 1):
		return fmt.Errorf("goodput ladder: tolerance %g not in (0, 1)", l.Tol)
	case l.Runs < 2:
		return fmt.Errorf("goodput ladder: %d runs per rate, need at least 2", l.Runs)
	case l.Step != 0 && l.Step <= 1:
		return fmt.Errorf("goodput ladder: step %g must exceed 1", l.Step)
	case l.Requests <= 0:
		return fmt.Errorf("goodput ladder: %d requests per run, need at least 1", l.Requests)
	}
	return l.SLO.Validate()
}

// Scan returns the rates the ladder scans before it bisects.
func (l Ladder) Scan() []float64 {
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

// Search runs the ladder. measure runs run number run (from 0) at rate,
// with l.Requests requests, and returns its outcome. An outcome that
// measured a different number of requests is an error, not a miss.
func (l Ladder) Search(measure func(rate float64, run int) (GoodputOutcome, error)) (GoodputResult, error) {
	res := GoodputResult{SLO: l.SLO, Requests: l.Requests, Runs: l.Runs}
	if err := l.validate(); err != nil {
		return res, err
	}
	try := func(rate float64) (bool, error) {
		t := Trial{Rate: rate}
		defer func() { res.Trials = append(res.Trials, t) }()
		for run := range l.Runs {
			o, err := measure(rate, run)
			if err != nil {
				return false, fmt.Errorf("goodput ladder: %g req/s run %d: %w", rate, run, err)
			}
			if o.Requests != l.Requests {
				return false, fmt.Errorf("goodput ladder: %g req/s run %d measured %d requests, ladder defines %d", rate, run, o.Requests, l.Requests)
			}
			r := GoodputRun{GoodputOutcome: o, Met: l.SLO.Met(o)}
			t.Runs = append(t.Runs, r)
			if !r.Met {
				break
			}
		}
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
			return res, fmt.Errorf("goodput ladder: %g req/s fails but %g passes: %w", hi, rate, ErrNonMonotone)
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

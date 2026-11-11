package parity

import (
	"fmt"
	"math"
	"slices"
)

// Confidence is the two-sided confidence of the binomial bounds a Floor
// and a Comparison report.
const Confidence = 0.95

// A Comparison counts how two runs' token streams disagree, request by
// request: how many requests differ, and how many positions were compared
// up to and including each first divergence.
type Comparison struct {
	Requests    int // requests compared
	Differing   int // requests whose streams differ
	Positions   int // positions compared, up to each first divergence
	Divergences int // first divergences; equal to Differing
}

// Compare compares two runs of the same requests.
func Compare(a, b [][]int32) (Comparison, error) {
	if len(a) != len(b) {
		return Comparison{}, fmt.Errorf("parity: compare %d requests with %d", len(a), len(b))
	}
	var c Comparison
	for i := range a {
		c.Requests++
		n := min(len(a[i]), len(b[i]))
		j := 0
		for j < n && a[i][j] == b[i][j] {
			j++
		}
		switch {
		case j < n:
			c.Positions += j + 1
		case len(a[i]) != len(b[i]):
			// One stream stops early: the shorter one's end is the
			// divergence.
			c.Positions += n + 1
		default:
			c.Positions += n
			continue
		}
		c.Differing++
		c.Divergences++
	}
	return c, nil
}

// RequestRate returns the fraction of requests that differ and its
// Clopper-Pearson interval at [Confidence].
func (c Comparison) RequestRate() (rate, lo, hi float64) {
	return interval(c.Differing, c.Requests)
}

// PositionRate returns the fraction of compared positions at which a
// first divergence occurred and its interval.
func (c Comparison) PositionRate() (rate, lo, hi float64) {
	return interval(c.Divergences, c.Positions)
}

func (c Comparison) String() string {
	r, lo, hi := c.RequestRate()
	return fmt.Sprintf("%d/%d requests differ (%.4g, %.0f%% CI [%.4g, %.4g]); %d divergences in %d positions",
		c.Differing, c.Requests, r, Confidence*100, lo, hi, c.Divergences, c.Positions)
}

func (c *Comparison) add(d Comparison) {
	c.Requests += d.Requests
	c.Differing += d.Differing
	c.Positions += d.Positions
	c.Divergences += d.Divergences
}

// A Floor is the token-parity A/A floor of an arm: how often its runs
// disagree with each other on the same requests. Runs are compared in
// disjoint pairs, first with second, third with fourth, so that each
// pair is an independent trial of the binomial bound.
type Floor struct {
	Runs  int        // runs measured
	Pairs int        // disjoint pairs compared
	AA    Comparison // summed over the pairs
}

// FloorOf returns the floor of runs of one arm, each run holding every
// request's tokens in the same request order. It needs at least two runs
// and uses an even number of them.
func FloorOf(runs [][][]int32) (Floor, error) {
	if len(runs) < 2 {
		return Floor{}, fmt.Errorf("parity: floor of %d runs, need at least 2", len(runs))
	}
	f := Floor{Runs: len(runs)}
	for i := 0; i+1 < len(runs); i += 2 {
		c, err := Compare(runs[i], runs[i+1])
		if err != nil {
			return Floor{}, fmt.Errorf("parity: floor runs %d and %d: %w", i, i+1, err)
		}
		f.AA.add(c)
		f.Pairs++
	}
	if f.AA.Requests == 0 {
		return Floor{}, fmt.Errorf("parity: floor of runs with no requests")
	}
	return f, nil
}

// MeasureFloor runs an arm n times and returns its floor.
func MeasureFloor(run func() ([][]int32, error), n int) (Floor, error) {
	runs := make([][][]int32, 0, n)
	for i := range n {
		r, err := run()
		if err != nil {
			return Floor{}, fmt.Errorf("parity: floor run %d: %w", i, err)
		}
		runs = append(runs, slices.Clone(r))
	}
	return FloorOf(runs)
}

// Admit judges a comparison of two arms against the floor. It returns
// [Pass] if no request differs, [Fail] if the comparison's lower bound on
// the differing-request rate exceeds the floor's upper bound, and
// [BelowFloor] otherwise: the arms differ, but no more than the arm
// differs from itself.
func (f Floor) Admit(c Comparison) (Verdict, error) {
	if f.AA.Requests == 0 {
		return NoEvidence, fmt.Errorf("parity: unmeasured floor")
	}
	if c.Requests == 0 {
		return NoEvidence, fmt.Errorf("parity: comparison of no requests")
	}
	if c.Differing == 0 {
		return Pass, nil
	}
	_, lo, _ := c.RequestRate()
	_, _, hi := f.AA.RequestRate()
	if lo > hi {
		return Fail, nil
	}
	return BelowFloor, nil
}

func (f Floor) String() string {
	return fmt.Sprintf("A/A floor over %d runs (%d pairs): %v", f.Runs, f.Pairs, f.AA)
}

// interval returns k/n and its two-sided Clopper-Pearson interval at
// Confidence. For n == 0 it returns NaN and the vacuous [0, 1].
func interval(k, n int) (rate, lo, hi float64) {
	if n == 0 {
		return math.NaN(), 0, 1
	}
	alpha := (1 - Confidence) / 2
	rate = float64(k) / float64(n)
	lo, hi = 0, 1
	if k > 0 {
		// The p at which P(X >= k) = alpha.
		lo = solve(func(p float64) float64 { return 1 - binomCDF(k-1, n, p) }, alpha)
	}
	if k < n {
		// The p at which P(X <= k) = alpha; the CDF falls as p rises.
		hi = solve(func(p float64) float64 { return 1 - binomCDF(k, n, p) }, 1-alpha)
	}
	return rate, lo, hi
}

// solve returns the p in [0, 1] at which the increasing function g
// reaches y, by bisection.
func solve(g func(float64) float64, y float64) float64 {
	lo, hi := 0.0, 1.0
	for range 100 {
		mid := (lo + hi) / 2
		if g(mid) < y {
			lo = mid
		} else {
			hi = mid
		}
	}
	return (lo + hi) / 2
}

// binomCDF returns P(X <= k) for X ~ Binomial(n, p).
func binomCDF(k, n int, p float64) float64 {
	switch {
	case k < 0:
		return 0
	case k >= n:
		return 1
	case p <= 0:
		return 1
	case p >= 1:
		return 0
	}
	lgn, _ := math.Lgamma(float64(n + 1))
	lp, lq := math.Log(p), math.Log1p(-p)
	var sum float64
	for i := 0; i <= k; i++ {
		a, _ := math.Lgamma(float64(i + 1))
		b, _ := math.Lgamma(float64(n - i + 1))
		sum += math.Exp(lgn - a - b + float64(i)*lp + float64(n-i)*lq)
	}
	return min(sum, 1)
}

package llmbench

import (
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

// Schedule returns the order in which to start processes for blocks ABBA
// blocks: "ABBA" repeated. Arm A is the baseline and arm B the candidate.
func Schedule(blocks int) string {
	b := make([]byte, 0, 4*blocks)
	for range blocks {
		b = append(b, "ABBA"...)
	}
	return string(b)
}

// A Metric selects the per-process value to compare, such as
// (*Process).TPOT or (*Process).TTFT.
type Metric func(*Process) time.Duration

// A Result is a paired comparison of a baseline arm A with a candidate
// arm B.
type Result struct {
	// Ratio is the median over blocks of the geometric block ratio A/B.
	// Above 1 means the candidate is faster.
	Ratio    float64
	Interval timing.Interval // Level bootstrap interval of Ratio
	Blocks   int
	Wins     int // blocks in which the candidate was faster
	Losses   int // blocks in which the baseline was faster
}

// Level is the coverage Compare's interval declares.
const Level = 0.95

// MinBlocks is the fewest ABBA blocks Compare accepts: the fewest at
// which its interval can reach Level. A percentile bootstrap over n block
// ratios is never wider than their minimum and maximum, which bracket the
// true median with probability 1-2^(1-n) at most: 50% at 2 blocks, 87.5%
// at 4, 96.9% at 6.
const MinBlocks = 6

// AttainableCoverage returns 1-2^(1-n), the largest coverage a percentile
// bootstrap over n blocks can have.
func AttainableCoverage(blocks int) float64 {
	if blocks < 1 {
		return 0
	}
	return 1 - math.Pow(2, float64(1-blocks))
}

// bootstrapDraws and bootstrapSeed fix the resampling so that the same
// processes always give the same interval.
const (
	bootstrapDraws = 10000
	bootstrapSeed  = 1
)

// Compare pairs the processes of baseline a and candidate b, which were
// started in the order [Schedule] returns: a[2i] and a[2i+1] are the A1
// and A2 of block i, and b[2i] and b[2i+1] its B1 and B2. It refuses
// fewer than MinBlocks blocks.
func Compare(a, b []*Process, m Metric) (Result, error) {
	if len(a) != len(b) || len(a) == 0 || len(a)%2 != 0 {
		return Result{}, fmt.Errorf("compare: %d baseline and %d candidate processes, want equal nonzero even counts", len(a), len(b))
	}
	if n := len(a) / 2; n < MinBlocks {
		return Result{}, fmt.Errorf("compare: %d blocks can cover at most %.1f%%, below the %.0f%% interval; need at least %d",
			n, 100*AttainableCoverage(n), 100*Level, MinBlocks)
	}
	blocks := make([]timing.Block, len(a)/2)
	for i := range blocks {
		for _, p := range [...]*Process{a[2*i], a[2*i+1], b[2*i], b[2*i+1]} {
			if err := p.Validate(); err != nil {
				return Result{}, fmt.Errorf("compare: block %d: %w", i, err)
			}
		}
		blocks[i] = timing.Block{
			A1: seconds(m(a[2*i])),
			B1: seconds(m(b[2*i])),
			B2: seconds(m(b[2*i+1])),
			A2: seconds(m(a[2*i+1])),
		}
	}
	s, err := timing.Analyze(blocks, 0)
	if err != nil {
		return Result{}, fmt.Errorf("compare: %w", err)
	}
	iv, err := timing.Bootstrap([]timing.Series{{Name: "compare", Load: "compare", Weight: 1, Blocks: blocks}}, timing.Geometric, bootstrapDraws, bootstrapSeed)
	if err != nil {
		return Result{}, fmt.Errorf("compare: %w", err)
	}
	return Result{Ratio: s.Ratio, Interval: iv, Blocks: len(blocks), Wins: s.Wins, Losses: s.Losses}, nil
}

func seconds(d time.Duration) float64 { return d.Seconds() }

// Floor returns the noise floor F of a set of A/A comparisons, in which
// both arms ran the same engine: the farthest any interval bound lies
// from 1. It returns an error if there are none.
func Floor(aa ...Result) (float64, error) {
	if len(aa) == 0 {
		return 0, errors.New("floor: no A/A comparisons")
	}
	var f float64
	for _, r := range aa {
		f = max(f, math.Abs(r.Interval.Hi-1), math.Abs(1-r.Interval.Lo))
	}
	return f, nil
}

// Beats reports whether the candidate is faster beyond the noise floor:
// the interval's lower bound exceeds 1+floor.
func (r Result) Beats(floor float64) bool { return r.Interval.Lo > 1+floor }

// NotWorse reports whether the candidate is no slower than the noise
// floor allows: the interval's lower bound is at least 1-floor.
func (r Result) NotWorse(floor float64) bool { return r.Interval.Lo >= 1-floor }

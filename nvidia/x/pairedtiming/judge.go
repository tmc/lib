package pairedtiming

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

// An Outcome is what [Judge] concludes about the candidate.
type Outcome int

const (
	NoClaim Outcome = iota // the data do not support a claim either way
	Faster                 // the candidate is faster
	Slower                 // the candidate is slower
)

func (o Outcome) String() string {
	switch o {
	case NoClaim:
		return "NO_CLAIM"
	case Faster:
		return "FASTER"
	case Slower:
		return "SLOWER"
	}
	return fmt.Sprintf("Outcome(%d)", int(o))
}

// MarshalText returns o's name.
func (o Outcome) MarshalText() ([]byte, error) {
	if o < NoClaim || o > Slower {
		return nil, fmt.Errorf("pairedtiming: unknown outcome %d", int(o))
	}
	return []byte(o.String()), nil
}

// A Verdict is [Judge]'s conclusion and the numbers behind it.
type Verdict struct {
	Outcome Outcome `json:"outcome"`
	Reason  string  `json:"reason,omitempty"` // why the outcome is NoClaim

	// Delta is the median over A/B blocks of the relative paired
	// difference (B-A)/A, with A the mean of A1 and A2 and B the mean of
	// B1 and B2. It is negative when the candidate is faster.
	Delta  float64 `json:"delta"`
	Wins   int     `json:"wins"`   // A/B blocks with Delta < 0
	Losses int     `json:"losses"` // A/B blocks with Delta > 0
	P      float64 `json:"sign_p"` // SignTest(Wins, Losses)

	// Floor is the largest |(B-A)/A| among the A/A blocks, the biggest
	// difference seen between two runs of the same arm. AADelta is their
	// median.
	Floor   float64 `json:"aa_floor"`
	AADelta float64 `json:"aa_delta"`

	MedianA float64 `json:"median_a"` // median A/B baseline sample
	MedianB float64 `json:"median_b"` // median A/B candidate sample
	Blocks  int     `json:"blocks"`   // A/B blocks
	AA      int     `json:"aa_blocks"`
}

// Judge compares ab, blocks of baseline A against candidate B, with aa,
// blocks of A against itself run under the same schedule. It claims
// [Faster] or [Slower] only when [Decide] does for the median delta, the
// A/A floor and the sign test at level alpha. Every sample must be finite
// and positive, and alpha must lie in (0, 1).
func Judge(ab, aa []Block, alpha float64) (Verdict, error) {
	if len(ab) == 0 || len(aa) == 0 {
		return Verdict{}, errors.New("judge: need A/B and A/A blocks")
	}
	if !(alpha > 0 && alpha < 1) {
		return Verdict{}, fmt.Errorf("judge: alpha %v not in (0, 1)", alpha)
	}
	for _, b := range slices.Concat(ab, aa) {
		for _, x := range [...]float64{b.A1, b.B1, b.B2, b.A2} {
			if !(x > 0) || math.IsInf(x, 1) {
				return Verdict{}, fmt.Errorf("judge: block %v: sample %v not finite and positive", b, x)
			}
		}
	}
	v := Verdict{Blocks: len(ab), AA: len(aa)}
	deltas := make([]float64, len(ab))
	a := make([]float64, 0, 2*len(ab))
	b := make([]float64, 0, 2*len(ab))
	for i, blk := range ab {
		deltas[i] = blk.delta()
		switch {
		case deltas[i] < 0:
			v.Wins++
		case deltas[i] > 0:
			v.Losses++
		}
		a = append(a, blk.A1, blk.A2)
		b = append(b, blk.B1, blk.B2)
	}
	aaDeltas := make([]float64, len(aa))
	for i, blk := range aa {
		aaDeltas[i] = blk.delta()
		v.Floor = max(v.Floor, math.Abs(aaDeltas[i]))
	}
	v.Delta = median(deltas)
	v.AADelta = median(aaDeltas)
	v.MedianA = median(a)
	v.MedianB = median(b)
	v.P = SignTest(v.Wins, v.Losses)
	v.Outcome, v.Reason = Decide(v.Delta, v.Floor, v.P, alpha)
	return v, nil
}

// delta returns the block's relative paired difference (B-A)/A.
func (b Block) delta() float64 {
	a := (b.A1 + b.A2) / 2
	return ((b.B1+b.B2)/2 - a) / a
}

// Decide is the rule [Judge] applies, for callers that estimate the
// effect and the noise floor another way. effect is signed, negative when
// the candidate is faster, and floor is in the same unit. It returns
// NoClaim, with the reason, when |effect| does not exceed floor or p is
// not below alpha.
func Decide(effect, floor, p, alpha float64) (Outcome, string) {
	switch {
	case !(math.Abs(effect) > floor):
		return NoClaim, "effect within the A/A floor"
	case !(p < alpha):
		return NoClaim, fmt.Sprintf("sign test p=%.3g not below %g", p, alpha)
	case effect < 0:
		return Faster, ""
	default:
		return Slower, ""
	}
}

// ErrBelowResolution reports an effect smaller than the timer can resolve.
var ErrBelowResolution = errors.New("pairedtiming: effect below timer resolution")

// CheckResolution returns an error wrapping [ErrBelowResolution] if v's
// effect on the baseline, |Delta|·MedianA, is below tick, the smallest
// time step the timer reports, in the samples' unit. A tick of zero
// checks nothing.
func (v Verdict) CheckResolution(tick float64) error {
	if effect := math.Abs(v.Delta) * v.MedianA; effect < tick {
		return fmt.Errorf("%w: |delta| %.3g of median %.4g is %.3g, tick %.3g", ErrBelowResolution, v.Delta, v.MedianA, effect, tick)
	}
	return nil
}

func median(x []float64) float64 {
	s := slices.Clone(x)
	slices.Sort(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	a, b := s[n/2-1], s[n/2]
	sum := a + b
	if math.IsInf(sum, 0) {
		return a/2 + b/2
	}
	return sum / 2
}

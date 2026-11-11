package parity

import (
	"fmt"
	"math"
)

// A Verdict is a contract's conclusion.
type Verdict int

const (
	// Pass means the arms met the contract.
	Pass Verdict = iota

	// Fail means the arms broke the contract by more than the A/A floor:
	// the difference is a claim the measurement supports.
	Fail

	// BelowFloor means the arms broke the contract, but by no more than
	// the same arm differs from itself. The contract does not claim a
	// difference the floor cannot resolve.
	BelowFloor

	// NoEvidence means the inputs lack what the contract needs to decide,
	// such as the logits at a first divergence. It is not a pass.
	NoEvidence
)

func (v Verdict) String() string {
	switch v {
	case Pass:
		return "pass"
	case Fail:
		return "fail"
	case BelowFloor:
		return "below-floor"
	case NoEvidence:
		return "no-evidence"
	}
	return fmt.Sprintf("Verdict(%d)", int(v))
}

// A Spread is the A/A floor of a scalar contract: the largest magnitude a
// statistic took over N comparisons of an arm with itself.
type Spread struct {
	N   int
	Max float64
}

// SpreadOf returns the spread of A/A values, such as the total variation
// or loss delta between two runs of one arm.
func SpreadOf(aa []float64) (Spread, error) {
	if len(aa) == 0 {
		return Spread{}, fmt.Errorf("parity: spread of no A/A values")
	}
	s := Spread{N: len(aa)}
	for _, x := range aa {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return Spread{}, fmt.Errorf("parity: nonfinite A/A value %g", x)
		}
		s.Max = max(s.Max, math.Abs(x))
	}
	return s, nil
}

func (s Spread) String() string {
	return fmt.Sprintf("A/A max %.6g over %d", s.Max, s.N)
}

// judge decides a scalar contract: |x| within bound passes, and beyond it
// fails only if |x| also exceeds the floor.
func judge(x, bound float64, floor Spread) (Verdict, error) {
	if floor.N == 0 {
		return NoEvidence, fmt.Errorf("parity: unmeasured A/A floor")
	}
	if math.IsNaN(x) || math.IsNaN(bound) || bound < 0 {
		return NoEvidence, fmt.Errorf("parity: value %g, bound %g", x, bound)
	}
	switch {
	case math.Abs(x) <= bound:
		return Pass, nil
	case math.Abs(x) <= floor.Max:
		return BelowFloor, nil
	}
	return Fail, nil
}

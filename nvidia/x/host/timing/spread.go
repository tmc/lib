package timing

import (
	"fmt"
	"math"
)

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

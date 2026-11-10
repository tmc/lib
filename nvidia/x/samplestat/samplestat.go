package samplestat

import (
	"cmp"
	"fmt"
	"math"
)

// A Method is a rule for computing a quantile of a sorted sample.
type Method int

const (
	// NearestRank is the value of rank ⌈p·n⌉ (1-based), clamped to the
	// sample: always an observed value. A product p·n within a relative
	// 1e-9 of an integer counts as that integer, so that 0.28·25, which is
	// 7.000000000000001 in float64, is rank 7.
	NearestRank Method = iota
	// Linear interpolates between the values at positions ⌊h⌋ and ⌈h⌉
	// (0-based), where h = (n-1)·p (Hyndman and Fan type 7).
	Linear
)

func (m Method) String() string {
	switch m {
	case NearestRank:
		return "nearest_rank"
	case Linear:
		return "linear"
	}
	return fmt.Sprintf("Method(%d)", int(m))
}

// MarshalText returns m's name.
func (m Method) MarshalText() ([]byte, error) {
	if m != NearestRank && m != Linear {
		return nil, fmt.Errorf("samplestat: unknown method %d", int(m))
	}
	return []byte(m.String()), nil
}

// UnmarshalText sets m from its name.
func (m *Method) UnmarshalText(text []byte) error {
	switch string(text) {
	case "nearest_rank":
		*m = NearestRank
	case "linear":
		*m = Linear
	default:
		return fmt.Errorf("samplestat: unknown method %q", text)
	}
	return nil
}

// A Number is a type Quantile can interpolate.
type Number interface {
	~int | ~int8 | ~int16 | ~int32 | ~int64 |
		~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 |
		~float32 | ~float64
}

// Quantile returns the p-quantile of sorted, which must be in ascending
// order, under rule m. p is a fraction: 0.5 is the median, 0.9 the 90th
// percentile. A p at or below 0 gives the minimum and one at or above 1
// the maximum. An empty sample or an unknown method gives NaN.
func Quantile[T Number](sorted []T, p float64, m Method) float64 {
	n := len(sorted)
	if n == 0 {
		return math.NaN()
	}
	switch m {
	case NearestRank:
		return float64(Rank(sorted, p))
	case Linear:
		h := float64(n-1) * min(max(p, 0), 1)
		lo := int(h)
		if lo >= n-1 {
			return float64(sorted[n-1])
		}
		a, b := float64(sorted[lo]), float64(sorted[lo+1])
		return a + (h-float64(lo))*(b-a)
	}
	return math.NaN()
}

// Rank returns the [NearestRank] p-quantile of sorted as a value of the
// sample itself, for callers that keep integer units. An empty sample
// gives the zero value.
func Rank[T cmp.Ordered](sorted []T, p float64) T {
	n := len(sorted)
	if n == 0 {
		var zero T
		return zero
	}
	x := p * float64(n)
	r := math.Ceil(x)
	if k := math.Round(x); math.Abs(x-k) <= 1e-9*max(1, math.Abs(x)) {
		r = k
	}
	return sorted[int(min(max(r, 1), float64(n)))-1]
}

// Median returns the [Linear] median of sorted: the middle value, or the
// mean of the two middle values of an even count.
func Median[T Number](sorted []T) float64 {
	return Quantile(sorted, 0.5, Linear)
}

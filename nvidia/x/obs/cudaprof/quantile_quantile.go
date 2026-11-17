package cudaprof

import (
	"cmp"
	"math"
)

// NearestRank returns the p-th percentile of sorted, which must be in
// ascending order: the value of rank ⌈p·n/100⌉, the smallest value that at
// least p percent of the n values do not exceed. A p at or below 0 gives the
// minimum and one at or above 100 the maximum. An empty sorted gives the zero
// value.
func NearestRank[T cmp.Ordered](sorted []T, p float64) T {
	if len(sorted) == 0 {
		var zero T
		return zero
	}
	rank := int(math.Ceil(p * float64(len(sorted)) / 100))
	return sorted[min(max(rank, 1), len(sorted))-1]
}

// SPDX-License-Identifier: Apache-2.0

package logprob

import (
	"fmt"
	"math"
	"slices"
)

// A Summary describes a distribution of non-negative per-token values,
// such as absolute log-probability differences.
type Summary struct {
	N    int     `json:"n"`
	Mean float64 `json:"mean"`
	// P99 is the nearest-rank 99th percentile.
	P99 float64 `json:"p99"`
	Max float64 `json:"max"`
	// MaxPos is the position of the maximum, -1 when N is 0.
	MaxPos int `json:"max_pos"`
	// Over counts the values greater than Threshold.
	Threshold float64 `json:"threshold"`
	Over      int     `json:"over"`
	// NaN counts values that are NaN, and Inf the infinite ones, such as
	// a processed-mode token one side kept and the other did not (-Inf).
	// Both count as over the threshold and are left out of Mean, P99
	// and Max, which summarize the finite values.
	NaN int `json:"nan,omitempty"`
	Inf int `json:"inf,omitempty"`
}

// Summarize returns the summary of values at positions pos, counting the
// values over threshold.
func Summarize(values []float64, pos []int, threshold float64) Summary {
	s := Summary{N: len(values), Threshold: threshold, MaxPos: -1}
	if len(values) == 0 {
		return s
	}
	sorted := make([]float64, 0, len(values))
	var sum float64
	for i, v := range values {
		switch {
		case math.IsNaN(v):
			s.NaN++
			s.Over++
			continue
		case math.IsInf(v, 0):
			s.Inf++
			s.Over++
			continue
		}
		if v > threshold {
			s.Over++
		}
		if s.MaxPos < 0 || v > s.Max {
			s.Max = v
			s.MaxPos = pos[i]
		}
		sum += v
		sorted = append(sorted, v)
	}
	if len(sorted) == 0 {
		return s
	}
	s.Mean = sum / float64(len(sorted))
	slices.Sort(sorted)
	rank := int(math.Ceil(0.99*float64(len(sorted)))) - 1
	s.P99 = sorted[max(rank, 0)]
	return s
}

// CompareMax reports whether a's maximum exceeds b's. Maxima grow with N,
// so it refuses summaries of different N.
func CompareMax(a, b Summary) (bool, error) {
	if a.N != b.N {
		return false, fmt.Errorf("maxima at different N (%d vs %d) are not comparable", a.N, b.N)
	}
	return a.Max > b.Max, nil
}

// The KL estimators of one token, from log r = log p_ref(x) - log p(x)
// with x drawn from p. Their means estimate KL(p || p_ref); k3 is
// non-negative per token. None of them is additive across a chain of
// paths, so a split's estimates are reported separately.
func k1(logr float64) float64 { return -logr }
func k2(logr float64) float64 { return logr * logr / 2 }
func k3(logr float64) float64 { return math.Expm1(logr) - logr }

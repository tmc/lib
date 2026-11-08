package cudaplan

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync/atomic"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// ContextBindStats tracks OS-thread and CUDA context bind/unbind balance
// across [WithBoundContext] invocations.
type ContextBindStats struct {
	BindCount   int64
	UnbindCount int64
	ActiveBound int64
}

var (
	contextBindCount   atomic.Int64
	contextUnbindCount atomic.Int64
	contextActiveBound atomic.Int64
)

// CurrentContextBindStats returns a snapshot of [WithBoundContext] counters.
func CurrentContextBindStats() ContextBindStats {
	return ContextBindStats{
		BindCount:   contextBindCount.Load(),
		UnbindCount: contextUnbindCount.Load(),
		ActiveBound: contextActiveBound.Load(),
	}
}

// WithBoundContext locks the current goroutine to its OS thread, updates
// [ContextBindStats], and executes fn. When dev is non-nil, fn runs inside
// [cuda.Device.WithContext]; when dev is nil, fn(nil) runs directly on the
// locked OS thread so host tests can verify thread-binding discipline without
// a live CUDA device.
func WithBoundContext(dev *cuda.Device, fn func(dev *cuda.Device) error) error {
	if fn == nil {
		return errors.New("cudaplan: nil context callback")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	contextBindCount.Add(1)
	contextActiveBound.Add(1)
	defer func() {
		contextActiveBound.Add(-1)
		contextUnbindCount.Add(1)
	}()

	if dev != nil {
		return dev.WithContext(func() error {
			return fn(dev)
		})
	}
	return fn(nil)
}

// RepeatedTimingSummary summarizes multi-sample timing distributions (in
// microseconds), baseline speedup, pairwise win count, and two-sided
// Mann-Whitney U significance for a candidate kernel relative to a baseline.
type RepeatedTimingSummary struct {
	Samples                  int
	SamplesUs                []float64
	BaselineSamplesUs        []float64
	MinUs                    float64
	MedianUs                 float64
	MeanUs                   float64
	MaxUs                    float64
	IQRUs                    float64
	StdDevUs                 float64
	BaselineMedianUs         float64
	SpeedupVsBaseline        float64
	BaselineWinCount         int
	PValue                   float64
	StatisticallySignificant bool
}

func validateTimingSamples(label string, samples []float64) error {
	for i, v := range samples {
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
			return fmt.Errorf("cudaplan: non-finite or non-positive %s timing sample at index %d: %v", label, i, v)
		}
	}
	return nil
}

func sortedSampleQuantile(sorted []float64, q float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 || q <= 0 {
		return sorted[0]
	}
	if q >= 1 {
		return sorted[n-1]
	}
	pos := q * float64(n-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi || hi >= n {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1.0-frac) + sorted[hi]*frac
}

func mannWhitneyTwoSidedPValue(baseline, candidate []float64) float64 {
	n1 := len(baseline)
	n2 := len(candidate)
	if n1 == 0 || n2 == 0 {
		return 1.0
	}

	var u1 float64
	for _, b := range baseline {
		for _, c := range candidate {
			if b > c {
				u1 += 1.0
			} else if b == c {
				u1 += 0.5
			}
		}
	}
	u2 := float64(n1*n2) - u1
	u := math.Min(u1, u2)
	meanU := float64(n1*n2) / 2.0

	total := n1 + n2
	if total <= 1 {
		return 1.0
	}
	combined := make([]float64, 0, total)
	combined = append(combined, baseline...)
	combined = append(combined, candidate...)
	slices.Sort(combined)

	var tieCorrection float64
	for i := 0; i < total; {
		j := i + 1
		for j < total && combined[j] == combined[i] {
			j++
		}
		t := float64(j - i)
		if t > 1 {
			tieCorrection += t*t*t - t
		}
		i = j
	}

	nTotal := float64(total)
	variance := (float64(n1*n2) / 12.0) * ((nTotal + 1.0) - tieCorrection/(nTotal*(nTotal-1.0)))
	if variance <= 0 {
		return 1.0
	}
	sigmaU := math.Sqrt(variance)
	z := math.Abs(u-meanU) / sigmaU
	p := math.Erfc(z / math.Sqrt2)
	if p < 0 {
		return 0
	}
	if p > 1.0 {
		return 1.0
	}
	return p
}

// SummarizeRepeatedTimings computes descriptive timing statistics for
// candidateSamplesUs and compares them against baselineSamplesUs when provided.
// All sample values must be finite and strictly positive.
func SummarizeRepeatedTimings(baselineSamplesUs, candidateSamplesUs []float64) (RepeatedTimingSummary, error) {
	if len(candidateSamplesUs) == 0 {
		return RepeatedTimingSummary{}, errors.New("cudaplan: empty candidate timing samples")
	}
	if err := validateTimingSamples("candidate", candidateSamplesUs); err != nil {
		return RepeatedTimingSummary{}, err
	}
	if err := validateTimingSamples("baseline", baselineSamplesUs); err != nil {
		return RepeatedTimingSummary{}, err
	}

	n := len(candidateSamplesUs)
	candCopy := slices.Clone(candidateSamplesUs)
	candSorted := slices.Clone(candidateSamplesUs)
	slices.Sort(candSorted)

	var sum float64
	for _, v := range candSorted {
		sum += v
	}
	meanUs := sum / float64(n)
	medianUs := sortedSampleQuantile(candSorted, 0.5)
	iqrUs := sortedSampleQuantile(candSorted, 0.75) - sortedSampleQuantile(candSorted, 0.25)

	var stdDevUs float64
	if n > 1 {
		var sqSum float64
		for _, v := range candSorted {
			d := v - meanUs
			sqSum += d * d
		}
		stdDevUs = math.Sqrt(sqSum / float64(n-1))
	}

	out := RepeatedTimingSummary{
		Samples:   n,
		SamplesUs: candCopy,
		MinUs:     candSorted[0],
		MedianUs:  medianUs,
		MeanUs:    meanUs,
		MaxUs:     candSorted[n-1],
		IQRUs:     iqrUs,
		StdDevUs:  stdDevUs,
		PValue:    1.0,
	}

	if len(baselineSamplesUs) == 0 {
		return out, nil
	}

	out.BaselineSamplesUs = slices.Clone(baselineSamplesUs)
	baseSorted := slices.Clone(baselineSamplesUs)
	slices.Sort(baseSorted)
	out.BaselineMedianUs = sortedSampleQuantile(baseSorted, 0.5)
	if out.MedianUs > 0 {
		out.SpeedupVsBaseline = out.BaselineMedianUs / out.MedianUs
	}

	wins := 0
	for i := 0; i < n; i++ {
		ref := out.BaselineMedianUs
		if i < len(baselineSamplesUs) {
			ref = baselineSamplesUs[i]
		}
		if candidateSamplesUs[i] < ref {
			wins++
		}
	}
	out.BaselineWinCount = wins
	out.PValue = mannWhitneyTwoSidedPValue(baselineSamplesUs, candidateSamplesUs)
	out.StatisticallySignificant = out.Samples >= 5 && out.SpeedupVsBaseline > 1.0 && out.PValue <= 0.05
	return out, nil
}

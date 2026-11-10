package qualify

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// A SpanSample joins one measured span to the time the plan predicted for it.
type SpanSample struct {
	Op          string  // op class, such as "skinny_gemm" or "row_kernel"
	Bucket      int     // batch row bucket the step ran at
	PredictedNs float64 // plan's analytical time
	MeasuredNs  float64 // IKET region time
}

// SpanSamplesFromIKET returns one sample per binding whose region trace
// recorded: the region's mean range duration against the binding's
// AnalyticalCost, tagged with bucket. Bindings with no recorded range are
// skipped.
func SpanSamplesFromIKET(trace *iket.Trace, bindings []IKETRegionBinding, bucket int) ([]SpanSample, error) {
	if trace == nil {
		return nil, errors.New("span samples: nil trace")
	}
	sums, err := trace.SummarizeRegions()
	if err != nil {
		return nil, fmt.Errorf("span samples: %w", err)
	}
	mean := make(map[string]float64, len(sums))
	for _, s := range sums {
		if s.Ranges > 0 {
			mean[s.Name] = float64(s.TotalDurNs) / float64(s.Ranges)
		}
	}
	var out []SpanSample
	for _, b := range bindings {
		m, ok := mean[strings.TrimSpace(b.Region)]
		if !ok {
			continue
		}
		op := b.Op
		if op == "" {
			op = b.Node.Op
		}
		out = append(out, SpanSample{Op: op, Bucket: bucket, PredictedNs: b.AnalyticalCost, MeasuredNs: m})
	}
	return out, nil
}

// SpanCalibration holds a multiplicative correction per op class: the
// geometric mean of measured over predicted time across the samples fit.
type SpanCalibration struct {
	Factor map[string]float64
	Count  map[string]int
}

// FitSpanCalibration fits a SpanCalibration to samples. Samples with a
// nonpositive or nonfinite time are refused.
func FitSpanCalibration(samples []SpanSample) (SpanCalibration, error) {
	sum := make(map[string]float64)
	c := SpanCalibration{Factor: make(map[string]float64), Count: make(map[string]int)}
	for i, s := range samples {
		if err := s.check(); err != nil {
			return SpanCalibration{}, fmt.Errorf("fit span calibration: sample %d: %w", i, err)
		}
		sum[s.Op] += math.Log(s.MeasuredNs / s.PredictedNs)
		c.Count[s.Op]++
	}
	for op, n := range c.Count {
		c.Factor[op] = math.Exp(sum[op] / float64(n))
	}
	return c, nil
}

func (s SpanSample) check() error {
	for _, v := range []float64{s.PredictedNs, s.MeasuredNs} {
		if !(v > 0) || math.IsInf(v, 0) {
			return fmt.Errorf("op %q bucket %d: invalid time %v", s.Op, s.Bucket, v)
		}
	}
	return nil
}

// PredictNs returns s.PredictedNs corrected by s.Op's factor. An op the
// calibration has not seen keeps its analytical prediction.
func (c SpanCalibration) PredictNs(s SpanSample) float64 {
	if f, ok := c.Factor[s.Op]; ok {
		return s.PredictedNs * f
	}
	return s.PredictedNs
}

// SpanLogError returns the mean absolute log ratio of c's prediction to the
// measured time over samples. The zero SpanCalibration scores the
// uncorrected analytical model.
func SpanLogError(c SpanCalibration, samples []SpanSample) (float64, error) {
	if len(samples) == 0 {
		return 0, errors.New("span log error: no samples")
	}
	var sum float64
	for i, s := range samples {
		if err := s.check(); err != nil {
			return 0, fmt.Errorf("span log error: sample %d: %w", i, err)
		}
		sum += math.Abs(math.Log(c.PredictNs(s) / s.MeasuredNs))
	}
	return sum / float64(len(samples)), nil
}

// HoldOutResult reports a calibration fit on some buckets and scored on the
// rest. Before is the analytical model's error on the held-out samples and
// After the calibrated model's.
type HoldOutResult struct {
	TrainBuckets []int
	TestBuckets  []int
	Train, Test  int
	Before       float64
	After        float64
	Fit          SpanCalibration
}

// Improved reports whether calibration reduced held-out error.
func (r HoldOutResult) Improved() bool { return r.After < r.Before }

// HoldOutSpanCalibration fits on the samples whose bucket held reports false
// and scores on the rest. Both sides must be nonempty.
func HoldOutSpanCalibration(samples []SpanSample, held func(bucket int) bool) (HoldOutResult, error) {
	var r HoldOutResult
	var train, test []SpanSample
	for _, s := range samples {
		if held(s.Bucket) {
			test = append(test, s)
			r.TestBuckets = append(r.TestBuckets, s.Bucket)
		} else {
			train = append(train, s)
			r.TrainBuckets = append(r.TrainBuckets, s.Bucket)
		}
	}
	if len(train) == 0 || len(test) == 0 {
		return HoldOutResult{}, fmt.Errorf("hold out span calibration: %d training and %d held-out samples", len(train), len(test))
	}
	slices.Sort(r.TrainBuckets)
	r.TrainBuckets = slices.Compact(r.TrainBuckets)
	slices.Sort(r.TestBuckets)
	r.TestBuckets = slices.Compact(r.TestBuckets)
	r.Train, r.Test = len(train), len(test)
	var err error
	if r.Fit, err = FitSpanCalibration(train); err != nil {
		return HoldOutResult{}, err
	}
	if r.Before, err = SpanLogError(SpanCalibration{}, test); err != nil {
		return HoldOutResult{}, err
	}
	if r.After, err = SpanLogError(r.Fit, test); err != nil {
		return HoldOutResult{}, err
	}
	return r, nil
}

// ShuffleSpanMeasurements returns a copy of samples with the measured times
// permuted among samples in the same bucket: the span-to-kernel assignment is
// broken while each bucket keeps its set of times. A calibration fit on the
// result must not reduce held-out error; if it does, the fit is learning
// something other than the kernels. The permutation depends only on samples
// and r. A bias shared by every op survives the
// shuffle, so this control can only fail a per-op correction.
func ShuffleSpanMeasurements(samples []SpanSample, r *rand.Rand) []SpanSample {
	out := slices.Clone(samples)
	byBucket := make(map[int][]int)
	var buckets []int
	for i, s := range out {
		if _, ok := byBucket[s.Bucket]; !ok {
			buckets = append(buckets, s.Bucket)
		}
		byBucket[s.Bucket] = append(byBucket[s.Bucket], i)
	}
	for _, b := range buckets {
		idx := byBucket[b]
		r.Shuffle(len(idx), func(i, j int) {
			a, b := idx[i], idx[j]
			out[a].MeasuredNs, out[b].MeasuredNs = out[b].MeasuredNs, out[a].MeasuredNs
		})
	}
	return out
}

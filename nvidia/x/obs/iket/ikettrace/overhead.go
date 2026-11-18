package ikettrace

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

// ABBASpanBlock holds one ABBA-ordered pair of untraced (A) and traced (B)
// device %globaltimer makespans in nanoseconds: Untraced1 (A1), Traced1 (B1),
// Traced2 (B2), and Untraced2 (A2).
type ABBASpanBlock struct {
	Untraced1 uint64
	Traced1   uint64
	Traced2   uint64
	Untraced2 uint64
}

// OverheadSummary summarizes ABBA-ordered traced vs. untraced device
// %globaltimer makespans across N blocks.
type OverheadSummary struct {
	Pairs              int
	MedianUntracedNs   float64
	MedianTracedNs     float64
	MedianDeltaNs      float64
	P95UntracedNs      float64
	P95TracedNs        float64
	P95DeltaNs         float64
	OverheadPct        float64
	ClockUncertaintyNs float64
	TracedSlower       int
	TracedFaster       int
	Ties               int
	SignPValue         float64
}

// IKETOverheadSummary is an alias for [OverheadSummary].
type IKETOverheadSummary = OverheadSummary

// OverheadReport combines an ABBA traced-vs-untraced makespan summary with
// an optional untraced-vs-untraced A/A noise-floor control.
type OverheadReport struct {
	OverheadSummary
	ControlPairs      int
	NoiseFloorDeltaNs float64
	NoiseFloorPct     float64
	ControlSignPValue float64
}

// IKETOverheadReport is an alias for [OverheadReport].
type IKETOverheadReport = OverheadReport

// ComputeABBAOverhead computes median makespans, median per-block delta,
// percentage overhead, and the exact two-sided binomial sign-test p-value over
// ABBA-ordered device %globaltimer span blocks.
func ComputeABBAOverhead(blocks []ABBASpanBlock) (OverheadSummary, error) {
	if len(blocks) == 0 {
		return OverheadSummary{}, errors.New("iket: empty ABBA span block slice")
	}
	untraced := make([]float64, len(blocks))
	traced := make([]float64, len(blocks))
	deltas := make([]float64, len(blocks))
	pcts := make([]float64, len(blocks))
	var slower, faster, ties int

	for i, b := range blocks {
		if b.Untraced1 == 0 || b.Traced1 == 0 || b.Traced2 == 0 || b.Untraced2 == 0 {
			return OverheadSummary{}, fmt.Errorf("iket: block %d has zero device span %+v", i, b)
		}
		uMean := 0.5 * (float64(b.Untraced1) + float64(b.Untraced2))
		tMean := 0.5 * (float64(b.Traced1) + float64(b.Traced2))
		untraced[i] = uMean
		traced[i] = tMean
		delta := tMean - uMean
		deltas[i] = delta
		pcts[i] = (delta / uMean) * 100.0
		switch {
		case tMean > uMean:
			slower++
		case tMean < uMean:
			faster++
		default:
			ties++
		}
	}

	medU := medianFloat64(untraced)
	medT := medianFloat64(traced)
	medD := medianFloat64(deltas)
	medPct := medianFloat64(pcts)
	p95U := percentileFloat64(untraced, 95.0)
	p95T := percentileFloat64(traced, 95.0)
	p95D := percentileFloat64(deltas, 95.0)

	return OverheadSummary{
		Pairs:            len(blocks),
		MedianUntracedNs: medU,
		MedianTracedNs:   medT,
		MedianDeltaNs:    medD,
		P95UntracedNs:    p95U,
		P95TracedNs:      p95T,
		P95DeltaNs:       p95D,
		OverheadPct:      medPct,
		TracedSlower:     slower,
		TracedFaster:     faster,
		Ties:             ties,
		SignPValue:       twoSidedSignPValue(slower, faster),
	}, nil
}

// MeasureInstrumentationOverhead analyzes ABBA-ordered traced vs. untraced
// device %globaltimer span blocks together with an optional untraced-vs-untraced
// A/A control series for the device timing noise floor.
func MeasureInstrumentationOverhead(blocks, control []ABBASpanBlock) (OverheadReport, error) {
	sum, err := ComputeABBAOverhead(blocks)
	if err != nil {
		return OverheadReport{}, err
	}
	rep := OverheadReport{
		OverheadSummary:   sum,
		ControlSignPValue: 1.0,
	}
	if len(control) > 0 {
		ctrlSum, err := ComputeABBAOverhead(control)
		if err != nil {
			return OverheadReport{}, fmt.Errorf("control series: %w", err)
		}
		rep.ControlPairs = ctrlSum.Pairs
		rep.NoiseFloorDeltaNs = ctrlSum.MedianDeltaNs
		rep.NoiseFloorPct = ctrlSum.OverheadPct
		rep.ControlSignPValue = ctrlSum.SignPValue
	}
	return rep, nil
}

// MeasureIKETInstrumentationOverhead is an alias for [MeasureInstrumentationOverhead].
func MeasureIKETInstrumentationOverhead(blocks, control []ABBASpanBlock) (OverheadReport, error) {
	return MeasureInstrumentationOverhead(blocks, control)
}

func medianFloat64(xs []float64) float64 {
	return percentileFloat64(xs, 50.0)
}

func percentileFloat64(xs []float64, pct float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := slices.Clone(xs)
	slices.Sort(cp)
	return timing.Quantile(cp, pct/100.0, timing.Linear)
}

func twoSidedSignPValue(wins, losses int) float64 {
	n := wins + losses
	if n == 0 {
		return 1.0
	}
	k := min(wins, losses)
	lgn, _ := math.Lgamma(float64(n + 1))
	var p float64
	for i := 0; i <= k; i++ {
		a, _ := math.Lgamma(float64(i + 1))
		b, _ := math.Lgamma(float64(n - i + 1))
		p += math.Exp(lgn - a - b - float64(n)*math.Ln2)
	}
	return min(1.0, 2.0*p)
}

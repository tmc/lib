package pdcost

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

// TrainFraction is the chronological share of a learning interval that
// trains a step fit; the rest is held out.
const TrainFraction = 0.7

// StepErrors summarizes the relative error of predicted against measured
// times: the mean and the 95th percentile (linearly interpolated) of
// |predicted-measured|/measured, and |Σpredicted/Σmeasured - 1|.
type StepErrors struct {
	Samples       int     `json:"samples"`
	MeanRelative  float64 `json:"mean_relative"`
	P95Relative   float64 `json:"p95_relative"`
	TotalRelative float64 `json:"total_relative"`
}

// StepFit is a nonnegative linear model of step time over named features.
// HoldoutCoefficients are fitted on the training samples only and produce
// Errors on the held-out ones; Coefficients are refitted on all samples
// after that evaluation, for use from then on.
type StepFit struct {
	Schema              []string   `json:"schema"`
	Coefficients        []float64  `json:"coefficients"`
	HoldoutCoefficients []float64  `json:"holdout_coefficients"`
	Samples             int        `json:"samples"`
	TrainSamples        int        `json:"train_samples"`
	Errors              StepErrors `json:"errors"`
	Rank                int        `json:"rank"`
	Condition           float64    `json:"condition_number"`
	FeatureMin          []float64  `json:"feature_min"`
	FeatureMax          []float64  `json:"feature_max"`
}

// FitSteps fits ms ≈ x·c with c >= 0 on the first train rows of x and
// reports errors on the rest, then refits on all rows. Columns are scaled
// by their training 2-norm before fitting. A training design whose scaled
// rank is less than its column count is refused: accurate predictions
// would not make its coefficients identifiable.
func FitSteps(schema []string, x [][]float64, ms []float64, train int) (StepFit, error) {
	f := StepFit{Schema: schema, Samples: len(x), TrainSamples: train}
	n := len(schema)
	if len(x) != len(ms) || len(x) == 0 {
		return f, errors.New("pdcost: step features and times differ in length")
	}
	for i, row := range x {
		if len(row) != n {
			return f, errors.New("pdcost: step features do not match schema")
		}
		for _, v := range row {
			if !finite(v) {
				return f, errors.New("pdcost: non-finite step feature")
			}
		}
		if !finite(ms[i]) || ms[i] <= 0 {
			return f, errors.New("pdcost: nonpositive step time")
		}
	}
	if train < n || train >= len(x) {
		return f, fmt.Errorf("pdcost: invalid chronological split %d of %d", train, len(x))
	}
	scaled, scale := scaleColumns(x[:train])
	f.Rank, f.Condition = rank(scaled)
	if f.Rank != n {
		return f, fmt.Errorf("pdcost: step coefficients not identifiable: rank %d/%d", f.Rank, n)
	}
	c, err := nnls(scaled, ms[:train])
	if err != nil {
		return f, fmt.Errorf("pdcost: fit training steps: %w", err)
	}
	f.HoldoutCoefficients = unscale(c, scale)
	pred := make([]float64, 0, len(x)-train)
	for _, row := range x[train:] {
		pred = append(pred, dot(f.HoldoutCoefficients, row))
	}
	f.Errors = Errors(pred, ms[train:])
	all, scale := scaleColumns(x)
	if c, err = nnls(all, ms); err != nil {
		return f, fmt.Errorf("pdcost: fit all steps: %w", err)
	}
	f.Coefficients = unscale(c, scale)
	f.FeatureMin, f.FeatureMax = make([]float64, n), make([]float64, n)
	for j := range n {
		f.FeatureMin[j], f.FeatureMax[j] = math.Inf(1), math.Inf(-1)
		for _, row := range x {
			f.FeatureMin[j] = math.Min(f.FeatureMin[j], row[j])
			f.FeatureMax[j] = math.Max(f.FeatureMax[j], row[j])
		}
	}
	return f, nil
}

// Errors returns the relative errors of pred against the positive
// measured times obs.
func Errors(pred, obs []float64) StepErrors {
	e := StepErrors{Samples: len(obs)}
	if len(obs) == 0 {
		return e
	}
	rel := make([]float64, len(obs))
	var sp, so float64
	for i := range obs {
		rel[i] = math.Abs(pred[i]-obs[i]) / obs[i]
		e.MeanRelative += rel[i]
		sp += pred[i]
		so += obs[i]
	}
	e.MeanRelative /= float64(len(obs))
	e.TotalRelative = math.Abs(sp/so - 1)
	sort.Float64s(rel)
	h := 0.95 * float64(len(rel)-1)
	lo := int(h)
	e.P95Relative = rel[lo]
	if lo+1 < len(rel) {
		e.P95Relative += (h - float64(lo)) * (rel[lo+1] - rel[lo])
	}
	return e
}

func scaleColumns(x [][]float64) ([][]float64, []float64) {
	n := len(x[0])
	scale := make([]float64, n)
	for _, row := range x {
		for j, v := range row {
			scale[j] = math.Hypot(scale[j], v)
		}
	}
	for j := range scale {
		scale[j] = math.Max(scale[j], 1e-30)
	}
	out := make([][]float64, len(x))
	for i, row := range x {
		out[i] = make([]float64, n)
		for j, v := range row {
			out[i][j] = v / scale[j]
		}
	}
	return out, scale
}

func unscale(c, scale []float64) []float64 {
	out := make([]float64, len(c))
	for j := range c {
		out[j] = c[j] / scale[j]
	}
	return out
}

func dot(c, x []float64) float64 {
	s := 0.0
	for j := range c {
		s += c[j] * x[j]
	}
	return s
}

// A Window sums the features and times of consecutive steps of one kind.
// Start and End are Unix nanoseconds.
type Window struct {
	Start    int64     `json:"start_unix_ns"`
	End      int64     `json:"end_unix_ns"`
	Steps    int       `json:"steps"`
	MS       float64   `json:"ms"`
	Features []float64 `json:"features"`
}

// chronological splits windows at TrainFraction of their learning
// interval. Windows crossing the split are dropped. It returns the kept
// windows, sorted by start, how many of them train, and the split time.
func chronological(w []Window) ([]Window, int, int64) {
	if len(w) == 0 {
		return nil, 0, 0
	}
	w = append([]Window(nil), w...)
	sort.Slice(w, func(i, j int) bool { return w[i].Start < w[j].Start })
	start, end := w[0].Start, w[0].End
	for _, x := range w {
		end = max(end, x.End)
	}
	split := start + int64(TrainFraction*float64(end-start))
	var kept []Window
	train := 0
	for _, x := range w {
		switch {
		case x.End <= split:
			train++
			kept = append(kept, x)
		case x.Start >= split:
			kept = append(kept, x)
		}
	}
	return kept, train, split
}

// FitWindows fits windows with FitSteps on a chronological split at
// TrainFraction of their learning interval, dropping windows that cross
// it, and returns the split time. It needs minTrain training and minHeld
// held-out windows.
func FitWindows(schema []string, w []Window, minTrain, minHeld int) (StepFit, int64, error) {
	kept, train, split := chronological(w)
	if train < minTrain || len(kept)-train < minHeld {
		return StepFit{Schema: schema}, split, fmt.Errorf("pdcost: need %d training and %d held-out windows, have %d and %d", minTrain, minHeld, train, len(kept)-train)
	}
	x := make([][]float64, len(kept))
	ms := make([]float64, len(kept))
	for i, k := range kept {
		x[i], ms[i] = k.Features, k.MS
	}
	f, err := FitSteps(schema, x, ms, train)
	return f, split, err
}

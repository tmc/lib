package kernelrank

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
)

// A Predictor estimates the time of one candidate at its decision's
// boundary, in nanoseconds. It returns an error wrapping [ErrUnknown] when
// a record it needs is missing and one wrapping [ErrIllegal] when the
// candidate cannot run. The candidate it receives carries no samples.
type Predictor func(d Decision, c Candidate) (ns float64, err error)

// Predict estimates c's time at d's boundary. It declines, with an error
// wrapping [ErrUnknown], a candidate that needs a rate or capacity the
// model has no record of; it never substitutes one.
//
// A time needs a rate for every feature, so a candidate [Model.Rank] can
// order by coverage alone may still be declined here. The fitted rates
// are ceilings, the fastest any fit candidate achieved, so the result is
// closer to a lower bound than to an expectation.
//
// On a device with a measured instruction-cache knee, a candidate whose
// kernel text is at or past it, or cannot be shown to be under it, is
// declined, and so is one with a launch whose text must be fetched
// again. A candidate that records no code bytes at all is priced: the
// record is silent, and the time stands as the lower bound it already is.
func (m *Model) Predict(d Decision, c Candidate) (float64, error) {
	p, err := m.Price(d, c)
	return p.Ns, err
}

// A Price is a predicted time with what it rests on.
type Price struct {
	Ns    float64
	Class string // what binds the candidate

	// Reported lists the device facts the time rests on that are held
	// only as an outside report; see [Features.Reported].
	Reported []string
}

// String returns the time, marked when it rests on a reported fact.
func (p Price) String() string {
	s := fmt.Sprintf("%.0f ns (%s)", p.Ns, p.Class)
	if len(p.Reported) > 0 {
		s += "; rests on reported " + strings.Join(p.Reported, "; ")
	}
	return s
}

// Price is [Model.Predict] with what the time rests on.
func (m *Model) Price(d Decision, c Candidate) (Price, error) {
	if d.Device.Product != m.Product {
		return Price{}, fmt.Errorf("%w: model is calibrated for %q, not %q", ErrUnknown, m.Product, d.Device.Product)
	}
	dev := LookupDeviceFacts(d.Device)
	f, err := Extract(dev, c, m.AllowUnverified)
	if err != nil {
		return Price{}, err
	}
	// The model has no rate for what kernel text costs past the
	// instruction-cache knee or when it is fetched again, so a time for
	// such a candidate would leave that cost out.
	switch {
	case f.Code == CodeOver:
		return Price{}, fmt.Errorf("%w: one SM group cycles through %d bytes of kernel text, and %s pays a penalty from %.0f; the penalty is not priced",
			ErrUnknown, f.CodeBytes, dev.Product, dev.CodePenalized.Value)
	case f.Code == CodeUnknown && f.CodeExact:
		return Price{}, fmt.Errorf("%w: one SM group cycles through %d bytes of kernel text, between the %.0f measured clean and the %.0f measured penalized on %s",
			ErrUnknown, f.CodeBytes, dev.CodeClean.Value, dev.CodePenalized.Value, dev.Product)
	case f.Code == CodeUnknown && f.CodeBytes > 0:
		return Price{}, fmt.Errorf("%w: the candidate's kernels hold %d bytes of text, over the %.0f measured clean on %s, and the record does not say how much one SM group executes",
			ErrUnknown, f.CodeBytes, dev.CodeClean.Value, dev.Product)
	case f.ColdLaunches > 0:
		return Price{}, fmt.Errorf("%w: %d launches run after more than the L2 capacity of other traffic; fetching their text again is not priced", ErrUnknown, f.ColdLaunches)
	}
	e, err := m.estimate(d.Boundary, f)
	if err != nil {
		return Price{}, err
	}
	return Price{Ns: e.ns, Class: e.class, Reported: f.Reported}, nil
}

// Ranker returns a [Ranker] with no band: it picks the smaller predicted
// time and calls times within the relative margin of each other [Equal].
// A candidate p cannot price makes the pair [Unknown] or [Illegal].
func (p Predictor) Ranker(margin float64) Ranker {
	return func(d Decision, a, b Candidate) Verdict {
		ta, err := p(d, a)
		var tb float64
		if err == nil {
			tb, err = p(d, b)
		}
		switch {
		case errors.Is(err, ErrIllegal):
			return Verdict{Call: Illegal, Reason: err.Error()}
		case err != nil:
			return Verdict{Call: Unknown, Reason: err.Error()}
		}
		v := Verdict{Call: Equal}
		if tb > 0 {
			v.Ratio = ta / tb
		}
		switch {
		case math.Abs(ta-tb) <= margin*min(ta, tb):
		case ta < tb:
			v.Call = PickFirst
		default:
			v.Call = PickSecond
		}
		return v
	}
}

// A CandidateError is one candidate's predicted time against its measured
// median.
type CandidateError struct {
	Decision, Candidate string
	Split               string
	MeasuredNs          float64
	PredictedNs         float64 // 0 when the predictor declined
	Ratio               float64 // predicted over measured; 0 when declined
	Floor               float64 // the decision's relative noise floor; 0 when it has none
	Declined            string  // why there is no prediction
}

// An ErrorReport says how far a predictor is from the measurement, in
// absolute time, over a set of candidates. Candidates is the denominator:
// Predicted, Unknown, Illegal and NotRun sum to it.
type ErrorReport struct {
	Candidates int
	Predicted  int // candidates with a prediction and a measurement
	Unknown    int // declined: a needed record is missing
	Illegal    int // declined: the candidate cannot run
	NotRun     int // no measurement to compare with

	// Ratios are predicted over measured, over the Predicted candidates.
	// MedianRatio is their median. WorstRatio is the one farthest from 1
	// in either direction, and WorstFactor says how far: max(r, 1/r).
	// MedianFactor is the median of max(r, 1/r): how far a typical
	// prediction is from the measurement whichever way it errs, which a
	// median ratio near 1 can hide. All are 0 when Predicted is 0.
	MedianRatio  float64
	MedianFactor float64
	Over         float64 // largest ratio: the worst over-prediction when above 1
	Under        float64 // smallest ratio: the worst under-prediction when below 1
	MAPE         float64 // mean of |predicted - measured| / measured, in percent
	WorstRatio   float64
	WorstFactor  float64
	Worst        string // the candidate WorstRatio belongs to

	// WithinFloor counts predictions no farther from the measurement than
	// the decision's noise floor: as right as the measurement can tell.
	// NoFloor counts predictions in decisions that record no floor, or of
	// candidates whose samples are bimodal, where
	// that question has no answer; they are never counted as within.
	WithinFloor int
	NoFloor     int

	Rows []CandidateError
}

func (r ErrorReport) String() string {
	s := fmt.Sprintf("candidates %d: predicted %d, unknown %d, illegal %d, not run %d", r.Candidates, r.Predicted, r.Unknown, r.Illegal, r.NotRun)
	if r.Predicted == 0 {
		return s + " | no ratio"
	}
	return s + fmt.Sprintf(" | predicted/measured median %.3g, range %.3g to %.3g, MAPE %.3g%%, typically x%.3g off, worst %.3g (x%.3g off, %s) | within floor %d, no floor %d",
		r.MedianRatio, r.Under, r.Over, r.MAPE, r.MedianFactor, r.WorstRatio, r.WorstFactor, r.Worst, r.WithinFloor, r.NoFloor)
}

// ScoreError runs predict over every candidate of ds that use selects (all
// when use is nil) and compares each prediction with the candidate's
// measured median. A declined candidate is counted and listed; it never
// contributes a ratio.
func ScoreError(ds []Decision, predict Predictor, use func(d Decision, c Candidate) bool) ErrorReport {
	var r ErrorReport
	var ratios []float64
	for _, d := range ds {
		fl := d.Floors()
		floor := fl.Floor
		for _, c := range d.Candidates {
			if use != nil && !use(d, c) {
				continue
			}
			r.Candidates++
			row := CandidateError{Decision: d.ID, Candidate: c.Name, Split: c.Split, Floor: floor}
			if len(c.Samples) == 0 {
				r.NotRun++
				row.Declined = "candidate has no samples"
				r.Rows = append(r.Rows, row)
				continue
			}
			row.MeasuredNs = c.MedianNs()
			bd, bc := d, c
			bd.Candidates, bd.Control, bc.Samples = nil, nil, nil
			ns, err := predict(bd, bc)
			switch {
			case errors.Is(err, ErrIllegal):
				r.Illegal++
				row.Declined = err.Error()
			case err != nil:
				r.Unknown++
				row.Declined = err.Error()
			case !(ns > 0) || math.IsInf(ns, 0):
				r.Unknown++
				row.Declined = fmt.Sprintf("prediction %g is not a time", ns)
			default:
				r.Predicted++
				row.PredictedNs, row.Ratio = ns, ns/row.MeasuredNs
				ratios = append(ratios, row.Ratio)
				switch {
				case !fl.Repeated || fl.BimodalControl || slices.Contains(fl.Bimodal, c.Name):
					r.NoFloor++
				case math.Abs(row.Ratio-1) <= floor:
					r.WithinFloor++
				}
				if f := max(row.Ratio, 1/row.Ratio); f > r.WorstFactor {
					r.WorstFactor, r.WorstRatio, r.Worst = f, row.Ratio, d.ID+"/"+c.Name
				}
			}
			r.Rows = append(r.Rows, row)
		}
	}
	if len(ratios) > 0 {
		factors := make([]float64, len(ratios))
		for i, x := range ratios {
			factors[i] = max(x, 1/x)
		}
		for _, x := range ratios {
			r.MAPE += 100 * math.Abs(x-1) / float64(len(ratios))
		}
		r.MedianRatio, r.MedianFactor = medianOf(ratios), medianOf(factors)
		r.Under, r.Over = ratios[0], ratios[len(ratios)-1]
	}
	return r
}

// HeldOutCandidates selects the candidates marked [HeldOut].
func HeldOutCandidates(_ Decision, c Candidate) bool { return c.Split == HeldOut }

func medianOf(xs []float64) float64 {
	sort.Float64s(xs)
	n := len(xs)
	if n%2 == 1 {
		return xs[n/2]
	}
	return (xs[n/2-1] + xs[n/2]) / 2
}

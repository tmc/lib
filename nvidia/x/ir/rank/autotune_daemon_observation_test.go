package rank

import (
	"context"
	"errors"
	"math"
	"testing"
)

type observationBuilder struct{}

func (observationBuilder) Build(_ context.Context, c ScheduleCandidate) (TuneVariant, error) {
	return TuneVariant{Candidate: c}, nil
}

type observationCollector struct{ median float64 }

func (s observationCollector) SampleKernel(_ context.Context, _ TuneVariant, _ int) (ProfileObservation, StallHistogram, error) {
	return ProfileObservation{MedianUS: s.median, Metrics: RangeMetrics{DurationNS: 123, RegisterCount: 98}}, StallHistogram{TotalSamples: 100, LongScoreboard: 80}, nil
}
func TestDaemonObservationInvalidMedians(t *testing.T) {
	for _, tc := range []struct {
		name   string
		median float64
	}{{"zero", 0}, {"negative", -1}, {"NaN", math.NaN()}, {"positive_inf", math.Inf(1)}, {"negative_inf", math.Inf(-1)}, {"over_uint64", math.Ldexp(1, 64) / 1000}, {"multiply_overflow", math.MaxFloat64}, {"below_nanosecond", .0001}} {
		t.Run(tc.name, func(t *testing.T) {
			d, err := NewDaemon(DaemonConfig{ShapeKey: "shape", Builder: observationBuilder{}}, observationCollector{tc.median})
			if err != nil {
				t.Fatal(err)
			}
			c := observationCandidate("a", 10)
			res, err := d.Step(context.Background(), []ScheduleCandidate{c})
			if err == nil || len(res.Trials) != 1 || res.Trials[0].Err == nil || res.Trials[0].FeedbackErr != nil || res.Swapped || res.Winner.Name != "" {
				t.Fatalf("invalid timing qualified or feedback lost: %+v %v", res, err)
			}
			r := d.model.shapes["shape"].Candidates["a"]
			if r.LatencyObservations != 0 || r.EMALatencyUS != 0 || r.LastMetrics.DurationNS != 0 || r.LastMetrics.RegisterCount != 98 || r.LastStalls.StallLongScoreboard != 80 {
				t.Fatalf("invalid cast or counters lost: %+v", r)
			}
		})
	}
}
func TestDaemonObservationFeedbackErrorIsSeparate(t *testing.T) {
	d, err := NewDaemon(DaemonConfig{ShapeKey: "shape", Builder: observationBuilder{}}, observationCollector{10})
	if err != nil {
		t.Fatal(err)
	}
	// Geometry is valid; the real measured median remains a winner even when
	// the independently rejected analytical input prevents model feedback.
	c := observationCandidate("a", math.NaN())
	res, err := d.Step(context.Background(), []ScheduleCandidate{c})
	if err != nil || len(res.Trials) != 1 || res.Trials[0].Err != nil || res.Trials[0].FeedbackErr == nil || res.Winner.Name != "a" || res.WinnerUS != 10 {
		t.Fatalf("model error conflated with winner: %+v %v", res, err)
	}
	if d.weights.PreferStages != 3 {
		t.Fatal("independent stall feedback was lost")
	}
	if len(d.model.shapes) != 0 {
		t.Fatal("rejected feedback mutated model")
	}
}
func TestDaemonObservationPositiveTiming(t *testing.T) {
	d, err := NewDaemon(DaemonConfig{ShapeKey: "shape", Builder: observationBuilder{}}, observationCollector{10})
	if err != nil {
		t.Fatal(err)
	}
	c := observationCandidate("a", 0)
	res, err := d.Step(context.Background(), []ScheduleCandidate{c})
	if err != nil || res.WinnerUS != 10 || res.Trials[0].Err != nil || res.Trials[0].FeedbackErr != nil {
		t.Fatalf("positive median rejected: %+v %v", res, err)
	}
	r := d.model.shapes["shape"].Candidates["a"]
	if r.LatencyObservations != 1 || r.EMALatencyUS != 10 || r.LastMetrics.DurationNS != 10000 {
		t.Fatalf("positive timing absent: %+v", r)
	}
}

type observationMedianPair struct{}

func (observationMedianPair) SampleKernel(_ context.Context, v TuneVariant, _ int) (ProfileObservation, StallHistogram, error) {
	us := 50.
	if v.Candidate.Name == "b" {
		us = 10
	}
	return ProfileObservation{MedianUS: us}, StallHistogram{}, nil
}

type observationAgreement bool

func (a observationAgreement) Agree(context.Context, TuneVariant, TuneVariant) error {
	if !a {
		return errors.New("controlled numerical disagreement")
	}
	return nil
}

type observationSwapper struct{ calls int }

func (s *observationSwapper) Swap(context.Context, TuneVariant) error { s.calls++; return nil }
func TestDaemonObservationAgreementStillGatesSwap(t *testing.T) {
	for _, agree := range []bool{false, true} {
		name := "rejected"
		if agree {
			name = "accepted"
		}
		t.Run(name, func(t *testing.T) {
			swap := new(observationSwapper)
			d, err := NewDaemon(DaemonConfig{ShapeKey: "shape", MaxTrials: 2, Builder: observationBuilder{}, Agreement: observationAgreement(agree), Swapper: swap}, observationMedianPair{})
			if err != nil {
				t.Fatal(err)
			}
			res, err := d.Step(context.Background(), []ScheduleCandidate{observationCandidate("a", 10), observationCandidate("b", 20)})
			if err != nil {
				t.Fatal(err)
			}
			if agree {
				if !res.Swapped || swap.calls != 1 || res.Serving.Name != "b" {
					t.Fatalf("valid winner not published: %+v calls=%d", res, swap.calls)
				}
			} else {
				if res.Swapped || swap.calls != 0 || res.Serving.Name != "a" || !errors.Is(d.measured["b"].err, ErrNumericalDrift) {
					t.Fatalf("numerical gate bypassed: %+v calls=%d", res, swap.calls)
				}
			}
		})
	}
}

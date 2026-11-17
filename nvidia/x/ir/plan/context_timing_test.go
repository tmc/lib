package plan_test

import (
	"errors"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	cudaplan "github.com/tmc/lib/nvidia/x/ir/plan"
)

func TestWithBoundContext(t *testing.T) {
	if err := cudaplan.WithBoundContext(nil, nil); err == nil {
		t.Fatal("WithBoundContext(nil, nil) succeeded, want error")
	}

	before := cudaplan.CurrentContextBindStats()
	var innerActive, nestedActive int64

	err := cudaplan.WithBoundContext(nil, func(dev *cuda.Device) error {
		if dev != nil {
			t.Fatalf("expected nil device in host test, got %v", dev)
		}
		innerActive = cudaplan.CurrentContextBindStats().ActiveBound
		return cudaplan.WithBoundContext(nil, func(inner *cuda.Device) error {
			nestedActive = cudaplan.CurrentContextBindStats().ActiveBound
			return nil
		})
	})
	if err != nil {
		t.Fatalf("WithBoundContext unexpected error: %v", err)
	}
	if innerActive < 1 || nestedActive < innerActive+1 {
		t.Fatalf("active bound depths = (%d, %d), want >= (1, 2)", innerActive, nestedActive)
	}

	after := cudaplan.CurrentContextBindStats()
	if after.BindCount != before.BindCount+2 || after.UnbindCount != before.UnbindCount+2 {
		t.Fatalf("bind/unbind = (%d, %d), want (%d, %d)",
			after.BindCount, after.UnbindCount, before.BindCount+2, before.UnbindCount+2)
	}
	if after.ActiveBound != before.ActiveBound {
		t.Fatalf("ActiveBound = %d, want %d", after.ActiveBound, before.ActiveBound)
	}

	sentinel := errors.New("simulated context failure")
	err = cudaplan.WithBoundContext(nil, func(*cuda.Device) error {
		return sentinel
	})
	if !errors.Is(err, sentinel) {
		t.Fatalf("got %v, want %v", err, sentinel)
	}
	afterErr := cudaplan.CurrentContextBindStats()
	if afterErr.BindCount != after.BindCount+1 || afterErr.UnbindCount != after.UnbindCount+1 || afterErr.ActiveBound != before.ActiveBound {
		t.Fatalf("stats after error = %+v, want balanced increment from %+v", afterErr, after)
	}
}

func TestSummarizeRepeatedTimings(t *testing.T) {
	tests := []struct {
		name      string
		baseline  []float64
		candidate []float64
		wantErr   bool
		check     func(t *testing.T, s cudaplan.RepeatedTimingSummary)
	}{
		{
			name:      "empty_candidate",
			baseline:  []float64{10, 11},
			candidate: nil,
			wantErr:   true,
		},
		{
			name:      "non_positive_candidate",
			baseline:  []float64{10, 11},
			candidate: []float64{5, 0, 6},
			wantErr:   true,
		},
		{
			name:      "nan_baseline",
			baseline:  []float64{10, math.NaN()},
			candidate: []float64{5, 6},
			wantErr:   true,
		},
		{
			name:      "inf_candidate",
			baseline:  []float64{10, 11},
			candidate: []float64{5, math.Inf(1)},
			wantErr:   true,
		},
		{
			name:      "candidate_only",
			baseline:  nil,
			candidate: []float64{40.0, 38.0, 39.0, 41.0, 37.0},
			check: func(t *testing.T, s cudaplan.RepeatedTimingSummary) {
				if s.Samples != 5 || s.MinUs != 37.0 || s.MedianUs != 39.0 || s.MeanUs != 39.0 || s.MaxUs != 41.0 {
					t.Fatalf("unexpected candidate-only summary: %+v", s)
				}
				if s.PValue != 1.0 || s.StatisticallySignificant {
					t.Fatalf("expected PValue=1 and StatisticallySignificant=false without baseline, got %+v", s)
				}
			},
		},
		{
			name:      "significant_speedup_5_samples",
			baseline:  []float64{62.0, 64.0, 63.0, 61.5, 63.5},
			candidate: []float64{38.0, 39.0, 38.5, 37.5, 39.5},
			check: func(t *testing.T, s cudaplan.RepeatedTimingSummary) {
				if s.Samples != 5 || s.MinUs != 37.5 || s.MedianUs != 38.5 || s.MaxUs != 39.5 {
					t.Fatalf("unexpected stats: %+v", s)
				}
				if s.BaselineMedianUs != 63.0 || s.BaselineWinCount != 5 {
					t.Fatalf("unexpected baseline comparison: %+v", s)
				}
				if s.IQRUs <= 0 || s.StdDevUs <= 0 || s.SpeedupVsBaseline <= 1.5 {
					t.Fatalf("expected positive IQR/StdDev and >1.5x speedup, got %+v", s)
				}
				if s.PValue > 0.05 || !s.StatisticallySignificant {
					t.Fatalf("expected PValue <= 0.05 and StatisticallySignificant=true, got PValue=%v sig=%v",
						s.PValue, s.StatisticallySignificant)
				}
			},
		},
		{
			name:      "negative_control_slower_candidate",
			baseline:  []float64{38.0, 39.0, 38.5, 37.5, 39.5},
			candidate: []float64{62.0, 64.0, 63.0, 61.5, 63.5},
			check: func(t *testing.T, s cudaplan.RepeatedTimingSummary) {
				if s.BaselineWinCount != 0 || s.SpeedupVsBaseline >= 1.0 || s.StatisticallySignificant {
					t.Fatalf("expected slower candidate not significant, got %+v", s)
				}
			},
		},
		{
			name:      "under_five_samples_not_significant",
			baseline:  []float64{60.0, 61.0, 62.0, 63.0},
			candidate: []float64{30.0, 31.0, 32.0, 33.0},
			check: func(t *testing.T, s cudaplan.RepeatedTimingSummary) {
				if s.Samples != 4 || s.StatisticallySignificant {
					t.Fatalf("expected Samples=4 not statistically significant, got %+v", s)
				}
			},
		},
		{
			name:      "identical_ties",
			baseline:  []float64{50.0, 50.0, 50.0, 50.0, 50.0},
			candidate: []float64{50.0, 50.0, 50.0, 50.0, 50.0},
			check: func(t *testing.T, s cudaplan.RepeatedTimingSummary) {
				if s.PValue != 1.0 || s.StatisticallySignificant {
					t.Fatalf("expected PValue=1.0 and StatisticallySignificant=false on ties, got %+v", s)
				}
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := cudaplan.SummarizeRepeatedTimings(tc.baseline, tc.candidate)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %+v", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("SummarizeRepeatedTimings unexpected error: %v", err)
			}
			if tc.check != nil {
				tc.check(t, got)
			}
		})
	}
}

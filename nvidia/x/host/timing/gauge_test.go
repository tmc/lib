package timing_test

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

func TestGaugeRR(t *testing.T) {
	got, err := timing.GaugeRR([][]timing.GaugePair{
		{{A1: 9, A2: 11}, {A1: 11, A2: 9}},
		{{A1: 13, A2: 15}, {A1: 15, A2: 13}},
	})
	if err != nil {
		t.Fatal(err)
	}
	want := timing.GaugeEstimate{
		Repeat: math.Sqrt(2), Reproduce: math.Sqrt(7.5), Sigma: math.Sqrt(9.5),
		MRE: 6 * math.Sqrt(9.5), Sessions: 2, PairsPerRestart: 2,
	}
	if got != want {
		t.Fatalf("got %+v, want %+v", got, want)
	}
}

func TestGaugeRRRejectsInvalidRuns(t *testing.T) {
	pair := timing.GaugePair{A1: 1, A2: 1}
	session := []timing.GaugePair{pair, pair}
	for _, tt := range []struct {
		name string
		in   [][]timing.GaugePair
	}{
		{"single restart", [][]timing.GaugePair{session}},
		{"unbalanced", [][]timing.GaugePair{session, {pair}}},
		{"invalid reading", [][]timing.GaugePair{session, {pair, {A1: -1, A2: 1}}}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := timing.GaugeRR(tt.in); err == nil {
				t.Fatal("accepted invalid input")
			}
		})
	}
}

func TestAllanVariance(t *testing.T) {
	got, err := timing.AllanVariance([]float64{1, 3, 3, 5, 7, 9, 42}, 0.25, 2)
	if err != nil {
		t.Fatal(err)
	}
	want := timing.AllanPoint{Tau: 0.5, Variance: 5, Differences: 2}
	if got != want {
		t.Fatalf("got %+v, want %+v", got, want)
	}
	if _, err := timing.AllanVariance([]float64{1, 2, 3, 4}, .25, 2); err == nil {
		t.Fatal("accepted undercovered averaging time")
	}
}

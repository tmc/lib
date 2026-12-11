package main

import (
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

func TestRun(t *testing.T) {
	base, effect := 100.0, 20.0
	input := trace{
		Source: "m4max-ioreport", Effect: &effect, Reference: &base,
		Sessions: [][]timing.GaugePair{
			{{A1: 99, A2: 101}, {A1: 101, A2: 99}},
			{{A1: 99, A2: 101}, {A1: 101, A2: 99}},
		},
		Series: series{Interval: .1, Values: make([]float64, 9000)},
	}
	for i := range input.Series.Values {
		input.Series.Values[i] = 100
	}
	raw, err := json.Marshal(input)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := run(bytes.NewReader(raw), &out); err != nil {
		t.Fatal(err)
	}
	var got report
	if err := json.Unmarshal(out.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.GRR == nil || *got.GRR != math.Sqrt2/20 || got.GRRStatus != "pass" {
		t.Fatalf("wrong GRR: %+v", got)
	}
	if got.MREFraction == nil || *got.MREFraction != 6*math.Sqrt2/100 || got.MREComparison != "above_prediction" {
		t.Fatalf("wrong MRE: %+v", got)
	}
	if len(got.Allan) != 17 || got.Allan[16] != (timing.AllanPoint{Tau: 300, Differences: 2}) ||
		got.TauStar != nil || got.TauComparison != "unmeasured" {
		t.Fatalf("wrong Allan sweep: %+v", got)
	}
	if len(got.InputSHA256) != 64 || len(got.Missing) != 1 || got.Missing[0] != "resolved_tau_star" {
		t.Fatalf("wrong provenance or missing fields: %+v", got)
	}
}

func TestRunMissingInputs(t *testing.T) {
	var out bytes.Buffer
	if err := run(strings.NewReader(`{"source":"gb10-abba"}`), &out); err != nil {
		t.Fatal(err)
	}
	var got report
	if err := json.Unmarshal(out.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.Gauge != nil || got.GRR != nil || got.MREFraction != nil || got.TauStar != nil ||
		got.GRRStatus != "unmeasured" || len(got.Missing) != 5 {
		t.Fatalf("missing inputs reported as evidence: %+v", got)
	}
}

func TestAllanKnee(t *testing.T) {
	s := series{Interval: .1, Values: make([]float64, 9000)}
	for i := range s.Values {
		s.Values[i] = 100 + .001*float64(i)
		if i%2 == 0 {
			s.Values[i]++
		} else {
			s.Values[i]--
		}
	}
	var r report
	if err := analyzeSeries(s, &r); err != nil {
		t.Fatal(err)
	}
	// Averaging two points cancels the alternating component. Longer
	// scales have a larger contribution from linear drift.
	if r.TauStar == nil || *r.TauStar != .2 {
		t.Fatalf("got knee %v, sweep %+v", r.TauStar, r.Allan)
	}
}

func TestZeroEnergyWindow(t *testing.T) {
	input := trace{
		Source: "m4max-ioreport",
		Sessions: [][]timing.GaugePair{
			{{A1: 1, A2: 0}, {A1: 2, A2: 1}},
			{{A1: 2, A2: 1}, {A1: 0, A2: 1}},
		},
		Series: series{Interval: 0.1, Values: []float64{1, 0, 2}},
	}
	r, err := analyze(input)
	if err != nil || r.Gauge == nil || len(r.Allan) != 1 {
		t.Fatalf("energy trace: gauge=%+v Allan=%+v err=%v", r.Gauge, r.Allan, err)
	}
	for _, src := range []string{"gb10-abba", "cuda-abba", "sm_90a-abba"} {
		input.Source = src
		if _, err := analyze(input); err == nil {
			t.Fatalf("%s: accepted zero device time in a gauge pair", src)
		}
	}
	input.Sessions = nil
	input.Source = "cuda-abba"
	if _, err := analyze(input); err == nil {
		t.Fatal("accepted zero device time in an Allan series")
	}
}

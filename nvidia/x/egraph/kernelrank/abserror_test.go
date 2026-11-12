package kernelrank_test

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank/stockform"
)

func logErrors(t *testing.T, name string, r kernelrank.ErrorReport) {
	t.Helper()
	t.Logf("%s: %v", name, r)
	if testing.Verbose() {
		for _, row := range r.Rows {
			if row.Declined != "" {
				t.Logf("  %s/%s: measured %.0f ns, declined: %s", row.Decision, row.Candidate, row.MeasuredNs, row.Declined)
				continue
			}
			t.Logf("  %s/%s: measured %.0f ns, predicted %.0f ns, ratio %.3g (floor %.2g)", row.Decision, row.Candidate, row.MeasuredNs, row.PredictedNs, row.Ratio, row.Floor)
		}
	}
}

// summary is the part of a report the tests pin: counts exactly, ratios to
// three significant figures.
func summary(r kernelrank.ErrorReport) string {
	return fmt.Sprintf("%d/%d/%d/%d/%d median %.3g factor %.3g worst %.3g within %d nofloor %d",
		r.Candidates, r.Predicted, r.Unknown, r.Illegal, r.NotRun, r.MedianRatio, r.MedianFactor, r.WorstRatio, r.WithinFloor, r.NoFloor)
}

// TestAbsoluteError reports how far each model's predicted time is from
// the measured one on the L4 held-out candidates and on the synthetic
// stand-in. The synthetic numbers are invented and say nothing about a
// model; they pin the accounting.
func TestAbsoluteError(t *testing.T) {
	ds := readCorpus(t)
	m := kernelrank.Calibrate(l4, ds, true)
	syn := readFile(t, "testdata/synthetic.jsonl")
	synModel := kernelrank.Calibrate("synthetic device", syn, true)
	strict := kernelrank.Calibrate(l4, ds, false)
	slow := *m
	slow.DRAM.NsPerUnit *= 100
	for _, tt := range []struct {
		name    string
		ds      []kernelrank.Decision
		predict kernelrank.Predictor
		use     func(kernelrank.Decision, kernelrank.Candidate) bool
		want    string
	}{
		// The structural model's rates are ceilings, the fastest any fit
		// candidate achieved, so it predicts low: median 0.61.
		{"L4 held out, structural model", ds, m.Predict, kernelrank.HeldOutCandidates, "26/24/2/0/0 median 0.613 factor 1.63 worst 0.167 within 2 nofloor 0"},
		{"L4 held out, structural model, probed capacities only", ds, strict.Predict, kernelrank.HeldOutCandidates, "26/0/26/0/0 median 0 factor 0 worst 0 within 0 nofloor 0"},
		{"L4 held out, stepplan form", ds, stockform.Stepplan, kernelrank.HeldOutCandidates, "26/26/0/0/0 median 0.0463 factor 22.7 worst 0.00321 within 0 nofloor 0"},
		// The cudalower form prices FP16 tensor work at the BF16 peak: a
		// borrowed rate, which is why it has no unknown here.
		{"L4 held out, cudalower form", ds, stockform.Cudalower, kernelrank.HeldOutCandidates, "26/26/0/0/0 median 0.66 factor 6.79 worst 0.028 within 0 nofloor 0"},
		{"synthetic, structural model", syn, synModel.Predict, nil, "20/0/19/0/1 median 0 factor 0 worst 0 within 0 nofloor 0"},
		{"synthetic, stepplan form", syn, stockform.Stepplan, nil, "20/19/0/0/1 median 0.522 factor 1.92 worst 0.485 within 0 nofloor 0"},
		{"synthetic, cudalower form", syn, stockform.Cudalower, nil, "20/0/19/0/1 median 0 factor 0 worst 0 within 0 nofloor 0"},
	} {
		r := kernelrank.ScoreError(tt.ds, tt.predict, tt.use)
		logErrors(t, tt.name, r)
		if got := summary(r); got != tt.want {
			t.Errorf("%s:\n got %s\nwant %s", tt.name, got, tt.want)
		}
		if r.Predicted+r.Unknown+r.Illegal+r.NotRun != r.Candidates || len(r.Rows) != r.Candidates {
			t.Errorf("%s: counts do not sum to %d candidates", tt.name, r.Candidates)
		}
	}

	// Nothing with FP16 tensor work is priced on a device with no FP16
	// record, and every declined row says why.
	r := kernelrank.ScoreError(ds, m.Predict, kernelrank.HeldOutCandidates)
	for _, row := range r.Rows {
		tensor := strings.Contains(row.Decision, "compute-bound-mma")
		if tensor != (row.Declined != "") || row.Declined != "" && (row.Ratio != 0 || !strings.Contains(row.Declined, "no fp16_tensor rate")) {
			t.Errorf("%s/%s: ratio %g, declined %q", row.Decision, row.Candidate, row.Ratio, row.Declined)
		}
	}

	// With probed capacities only, the refusal is the capacity itself.
	for _, row := range kernelrank.ScoreError(ds, strict.Predict, kernelrank.HeldOutCandidates).Rows {
		if !strings.Contains(row.Declined, "are unverified") {
			t.Errorf("%s/%s: declined %q, want a refusal of unverified residency limits", row.Decision, row.Candidate, row.Declined)
		}
	}

	// A model calibrated for one device predicts nothing on another.
	if _, err := m.Predict(syn[0], syn[0].Candidates[0]); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), "calibrated for") {
		t.Errorf("L4 model on a synthetic device: %v, want ErrUnknown", err)
	}

	// Mutant: a DRAM rate 100 times too slow must read as farther off.
	bad := kernelrank.ScoreError(ds, slow.Predict, kernelrank.HeldOutCandidates)
	t.Logf("mutant DRAM rate x100: %v", bad)
	if bad.MedianFactor <= 2*r.MedianFactor || bad.WorstFactor <= r.WorstFactor || bad.WithinFloor > r.WithinFloor {
		t.Errorf("mutant DRAM rate x100: typical x%.3g, worst x%.3g; model x%.3g, x%.3g: the score cannot tell them apart",
			bad.MedianFactor, bad.WorstFactor, r.MedianFactor, r.WorstFactor)
	}
}

func TestScoreError(t *testing.T) {
	sample := func(ns ...int64) []kernelrank.Sample {
		var out []kernelrank.Sample
		for _, n := range ns {
			out = append(out, kernelrank.Sample{Ns: n})
		}
		return out
	}
	repeated := kernelrank.Decision{ID: "repeated", Candidates: []kernelrank.Candidate{
		{Name: "exact", Samples: sample(990, 1000, 1010)},
		{Name: "inside", Samples: sample(990, 1000, 1010)},
		{Name: "half", Samples: sample(990, 1000, 1010)},
		{Name: "triple", Samples: sample(990, 1000, 1010)},
		{Name: "unknown", Samples: sample(1000)},
		{Name: "illegal", Samples: sample(1000)},
		{Name: "nonsense", Samples: sample(1000)},
		{Name: "not run", Outcome: kernelrank.NotRun},
	}}
	single := kernelrank.Decision{ID: "single", Candidates: []kernelrank.Candidate{{Name: "exact", Samples: sample(1000)}}}
	stated := single
	stated.ID, stated.Noise = "stated", &kernelrank.Noise{Relative: 0.05, Marking: kernelrank.Quoted, Note: "test"}
	predict := func(d kernelrank.Decision, c kernelrank.Candidate) (float64, error) {
		if len(c.Samples) != 0 || len(d.Candidates) != 0 || d.Control != nil {
			t.Fatalf("%s/%s: predictor was handed samples, sibling candidates or the control", d.ID, c.Name)
		}
		switch c.Name {
		case "exact":
			return 1000, nil
		case "inside":
			return 1015, nil
		case "half":
			return 500, nil
		case "triple":
			return 3000, nil
		case "unknown":
			return 0, fmt.Errorf("no rate: %w", kernelrank.ErrUnknown)
		case "illegal":
			return 0, fmt.Errorf("too big: %w", kernelrank.ErrIllegal)
		}
		return math.NaN(), nil
	}
	r := kernelrank.ScoreError([]kernelrank.Decision{repeated, single, stated}, predict, nil)
	t.Log(r)
	// repeated: floor 2.2%; exact and inside are within it. single has no
	// floor, so its exact prediction is not counted as within. stated
	// carries a 5% floor from its source.
	want := kernelrank.ErrorReport{Candidates: 10, Predicted: 6, Unknown: 2, Illegal: 1, NotRun: 1,
		MedianRatio: 1, MedianFactor: 1.0075, Under: 0.5, Over: 3, WorstRatio: 3, WorstFactor: 3, Worst: "repeated/triple", WithinFloor: 3, NoFloor: 1}
	got := r
	got.Rows = nil
	// Ratios 1, 1.015, 0.5, 3, 1, 1: absolute errors sum to 2.515 over 6.
	if mape := 251.5 / 6; math.Abs(got.MAPE-mape) > 1e-9 {
		t.Errorf("MAPE %g, want %g", got.MAPE, mape)
	}
	got.MAPE = 0
	if fmt.Sprintf("%+v", got) != fmt.Sprintf("%+v", want) {
		t.Errorf("report:\n got %+v\nwant %+v", got, want)
	}
	for _, row := range r.Rows {
		if (row.Declined == "") != (row.Ratio > 0) {
			t.Errorf("%s/%s: ratio %g with declined %q", row.Decision, row.Candidate, row.Ratio, row.Declined)
		}
	}
	// A candidate with two groups of samples has no median to be near,
	// and its spread is no part of the floor its sibling is judged by:
	// that floor is 1.4826 * 1.2 * 7.5 / 1002.5 = 1.33%, which holds the
	// sibling's 1.25% error.
	split := kernelrank.Decision{ID: "split", Candidates: []kernelrank.Candidate{
		{Name: "exact", Samples: sample(900, 901, 902, 1098, 1099, 1100)},
		{Name: "inside", Samples: sample(985, 995, 1000, 1005, 1010, 1020)},
	}}
	if sr := kernelrank.ScoreError([]kernelrank.Decision{split}, predict, nil); sr.Predicted != 2 || sr.NoFloor != 1 || sr.WithinFloor != 1 {
		t.Errorf("bimodal candidate: %v; want it counted as having no floor and its sibling within", sr)
	}
	fit := repeated
	fit.Candidates = slices.Clone(repeated.Candidates)
	fit.Candidates[2].Split = kernelrank.HeldOut
	for i, row := range kernelrank.ScoreError([]kernelrank.Decision{fit}, predict, nil).Rows {
		if row.Split != fit.Candidates[i].Split {
			t.Errorf("row %s: split %q, want %q", row.Candidate, row.Split, fit.Candidates[i].Split)
		}
	}
	only := kernelrank.ScoreError([]kernelrank.Decision{repeated}, predict, func(_ kernelrank.Decision, c kernelrank.Candidate) bool { return c.Name == "half" })
	if only.Candidates != 1 || only.WorstRatio != 0.5 || only.WorstFactor != 2 || only.MedianFactor != 2 {
		t.Errorf("selected one candidate: %v", only)
	}
}

// TestPredictorRanker checks the ranker a predictor yields: the smaller
// time wins, times inside the margin are equal, and a candidate the
// predictor declines leaves the pair unknown or illegal, never ordered.
func TestPredictorRanker(t *testing.T) {
	times := map[string]float64{"a": 1000, "b": 1004, "c": 2000}
	p := kernelrank.Predictor(func(_ kernelrank.Decision, c kernelrank.Candidate) (float64, error) {
		switch c.Name {
		case "unknown":
			return 0, fmt.Errorf("no rate: %w", kernelrank.ErrUnknown)
		case "illegal":
			return 0, fmt.Errorf("too big: %w", kernelrank.ErrIllegal)
		}
		return times[c.Name], nil
	})
	for _, tt := range []struct {
		a, b   string
		margin float64
		want   kernelrank.Call
		ratio  float64
	}{
		{"a", "c", 0, kernelrank.PickFirst, 0.5},
		{"c", "a", 0, kernelrank.PickSecond, 2},
		{"a", "b", 0, kernelrank.PickFirst, 1000.0 / 1004},
		{"a", "b", 0.005, kernelrank.Equal, 1000.0 / 1004},
		{"b", "a", 0.005, kernelrank.Equal, 1004.0 / 1000},
		{"a", "b", 0.003, kernelrank.PickFirst, 1000.0 / 1004},
		{"a", "a", 0, kernelrank.Equal, 1},
		{"a", "unknown", 0, kernelrank.Unknown, 0},
		{"unknown", "a", 0, kernelrank.Unknown, 0},
		{"a", "illegal", 0, kernelrank.Illegal, 0},
		{"illegal", "unknown", 0, kernelrank.Illegal, 0},
	} {
		v := p.Ranker(tt.margin)(kernelrank.Decision{}, kernelrank.Candidate{Name: tt.a}, kernelrank.Candidate{Name: tt.b})
		if v.Call != tt.want || v.Ratio != tt.ratio {
			t.Errorf("%s vs %s, margin %g: %v ratio %g, want %v ratio %g", tt.a, tt.b, tt.margin, v.Call, v.Ratio, tt.want, tt.ratio)
		}
		if (v.Reason != "") != (tt.want == kernelrank.Unknown || tt.want == kernelrank.Illegal) {
			t.Errorf("%s vs %s: reason %q for %v", tt.a, tt.b, v.Reason, v.Call)
		}
	}
}

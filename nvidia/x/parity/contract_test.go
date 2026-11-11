package parity

import (
	"math"
	"strings"
	"testing"
)

var nan = float32(math.NaN())

func f32(x float32) float32 { return x }

func stream(tokens ...int32) Stream {
	s := make(Stream, len(tokens))
	for i, tok := range tokens {
		s[i] = Step{Token: tok, Gap: nan}
	}
	return s
}

// at returns s with step i's logits and gap set.
func at(s Stream, i int, gap float32, logits map[int32]float32) Stream {
	s[i].Gap, s[i].Logits = gap, logits
	return s
}

func TestFirstDivergence(t *testing.T) {
	for _, tt := range []struct {
		name     string
		ref, got Stream
		want     Divergence
	}{
		{"equal", stream(1, 2, 3), stream(1, 2, 3), Divergence{Verdict: Pass, Step: -1, RefToken: -1, GotToken: -1}},
		{"tie", at(stream(1, 2, 3), 1, 0.01, map[int32]float32{2: 16.38, 9: 16.375}), stream(1, 9, 4),
			Divergence{Verdict: BelowFloor, Step: 1, RefToken: 2, GotToken: 9, Margin: f32(16.38) - f32(16.375), Exact: true}},
		{"wide", at(stream(1, 2), 1, 0.5, map[int32]float32{2: 12, 9: 11}), stream(1, 9),
			Divergence{Verdict: Fail, Step: 1, RefToken: 2, GotToken: 9, Margin: 1, Exact: true}},
		{"gap_bounds_margin", at(stream(1, 2), 1, 0.5, nil), stream(1, 9),
			Divergence{Verdict: Fail, Step: 1, RefToken: 2, GotToken: 9, Margin: 0.5}},
		{"gap_below_tie", at(stream(1, 2), 1, 0.01, nil), stream(1, 9),
			Divergence{Verdict: NoEvidence, Step: 1, RefToken: 2, GotToken: 9, Margin: 0.01}},
		{"got_logit_unrecorded", at(stream(1, 2), 1, 0.01, map[int32]float32{2: 12}), stream(1, 9),
			Divergence{Verdict: NoEvidence, Step: 1, RefToken: 2, GotToken: 9, Margin: 0.01}},
		{"got_shorter", stream(1, 2), stream(1),
			Divergence{Verdict: Fail, Step: 1, RefToken: 2, GotToken: -1}},
		{"got_longer", stream(1), stream(1, 2),
			Divergence{Verdict: Fail, Step: 1, RefToken: -1, GotToken: 2}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tt.want.Tie = 0.1
			got, err := FirstDivergence(tt.ref, tt.got, 0.1)
			if err != nil {
				t.Fatal(err)
			}
			if !(got == tt.want || math.IsNaN(float64(got.Margin)) && math.IsNaN(float64(tt.want.Margin))) {
				t.Errorf("FirstDivergence = %+v\nwant %+v", got, tt.want)
			}
		})
	}
	// A margin equal to the tie floor is not below it.
	if d, err := FirstDivergence(at(stream(2), 0, 0.25, map[int32]float32{2: 1.5, 9: 1.25}), stream(9), 0.25); err != nil || d.Verdict != Fail {
		t.Errorf("FirstDivergence at margin == tie = %v, %v; want fail", d, err)
	}
	for _, tt := range []struct {
		name     string
		ref, got Stream
		tie      float32
	}{
		{"nonfinite", at(stream(1), 0, 1, map[int32]float32{1: nan, 2: 1}), stream(2), 0.1},
		{"ref_not_argmax", at(stream(1), 0, 1, map[int32]float32{1: 1, 2: 2}), stream(2), 0.1},
		{"negative_tie", stream(1), stream(1), -1},
		{"nan_tie", stream(1), stream(1), nan},
	} {
		if d, err := FirstDivergence(tt.ref, tt.got, tt.tie); err == nil {
			t.Errorf("%s: FirstDivergence = %v, want error", tt.name, d)
		}
	}
}

func TestTotalVariation(t *testing.T) {
	tv, err := TotalVariation([]float64{0.5, 0.5, 0}, []float64{0.25, 0.5, 0.25})
	if err != nil || math.Abs(tv-0.25) > 1e-12 {
		t.Fatalf("TotalVariation = %g, %v; want 0.25", tv, err)
	}
	for _, tt := range []struct {
		name string
		p, q []float64
	}{
		{"lengths", []float64{1}, []float64{0.5, 0.5}},
		{"negative", []float64{1.5, -0.5}, []float64{0.5, 0.5}},
		{"nan", []float64{math.NaN(), 1}, []float64{0.5, 0.5}},
		{"sum", []float64{0.5, 0.4}, []float64{0.5, 0.5}},
		{"q_sum", []float64{0.5, 0.5}, []float64{0.5, 0.4}},
	} {
		if tv, err := TotalVariation(tt.p, tt.q); err == nil {
			t.Errorf("%s: TotalVariation = %g, want error", tt.name, tv)
		}
	}
}

func TestTVBound(t *testing.T) {
	p, q := []float64{0.5, 0.5}, []float64{0.25, 0.75} // TV 0.25
	for _, tt := range []struct {
		name  string
		bound float64
		floor Spread
		want  Verdict
	}{
		{"within", 0.3, Spread{N: 10, Max: 0.01}, Pass},
		{"over", 0.2, Spread{N: 10, Max: 0.01}, Fail},
		{"over_within_floor", 0.2, Spread{N: 10, Max: 0.25}, BelowFloor},
		{"at_bound", 0.25, Spread{N: 10}, Pass},
	} {
		r, err := TVBound(p, q, tt.bound, tt.floor)
		if err != nil || r.Verdict != tt.want || r.TV != 0.25 {
			t.Errorf("%s: TVBound = %v, %v; want %v", tt.name, r, err, tt.want)
		}
	}
	if r, err := TVBound(p, q, 0.05, Spread{}); err == nil {
		t.Errorf("TVBound with an unmeasured floor = %v, want error", r)
	}
	if r, err := TVBound(p, q, -1, Spread{N: 1}); err == nil {
		t.Errorf("TVBound with a negative bound = %v, want error", r)
	}
}

func TestCorpusLoss(t *testing.T) {
	ref := []float64{2, 2, 2, 2}
	floor := Spread{N: 8, Max: 0.01}
	for _, tt := range []struct {
		name  string
		got   []float64
		bound float64
		want  Verdict
		delta float64
	}{
		{"equal", []float64{2, 2, 2, 2}, 0, Pass, 0},
		{"lower", []float64{1, 1, 1, 1}, 0, Pass, -1},
		{"within", []float64{2.04, 2, 2, 2}, 0.02, Pass, 0.01},
		{"over", []float64{2.4, 2, 2, 2}, 0.02, Fail, 0.1},
		{"over_within_floor", []float64{2.04, 2, 2, 2}, 0.005, BelowFloor, 0.01},
	} {
		r, err := CorpusLoss(ref, tt.got, tt.bound, floor)
		if err != nil || r.Verdict != tt.want || math.Abs(r.Delta-tt.delta) > 1e-12 || r.Tokens != 4 {
			t.Errorf("%s: CorpusLoss = %v, %v; want %v, delta %g", tt.name, r, err, tt.want, tt.delta)
		}
	}
	r, _ := CorpusLoss(ref, ref, 0, floor)
	if pr, pg := r.PPL(); math.Abs(pr-math.Exp(2)) > 1e-12 || pg != pr {
		t.Errorf("PPL = %g, %g; want e^2", pr, pg)
	}
	for _, tt := range []struct {
		name     string
		ref, got []float64
	}{
		{"lengths", ref, ref[:3]},
		{"empty", nil, nil},
		{"negative", ref, []float64{-1, 2, 2, 2}},
		{"nan", []float64{math.NaN(), 2, 2, 2}, ref},
		{"inf", ref, []float64{math.Inf(1), 2, 2, 2}},
	} {
		if r, err := CorpusLoss(tt.ref, tt.got, 0, floor); err == nil {
			t.Errorf("%s: CorpusLoss = %v, want error", tt.name, r)
		}
	}
	if r, err := CorpusLoss(ref, ref, 0, Spread{}); err == nil {
		t.Errorf("CorpusLoss with an unmeasured floor = %v, want error", r)
	}
}

func TestStrings(t *testing.T) {
	// Every result names its verdict and the floor's denominator.
	floor := Floor{Runs: 4, Pairs: 2, AA: Comparison{Requests: 96, Differing: 2, Positions: 3000, Divergences: 2}}
	for _, tt := range []struct {
		got  string
		want []string
	}{
		{ExactResult{Verdict: BelowFloor, Comparison: Comparison{Requests: 48, Differing: 1}, Floor: floor}.String(), []string{"below-floor", "1/48 requests", "2/96 requests", "4 runs (2 pairs)"}},
		{TVResult{Verdict: Fail, TV: 0.03, Bound: 0.02, Floor: Spread{N: 7, Max: 0.01}}.String(), []string{"fail", "0.03", "over 7"}},
		{LossResult{Verdict: Pass, Tokens: 2048, Floor: Spread{N: 3}}.String(), []string{"pass", "2048 tokens", "over 3"}},
		{Divergence{Verdict: NoEvidence, Step: 4, Margin: 0.01}.String(), []string{"no-evidence", "step 4", "margin >="}},
	} {
		for _, w := range tt.want {
			if !strings.Contains(tt.got, w) {
				t.Errorf("%q lacks %q", tt.got, w)
			}
		}
	}
}

package pdcost

import (
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

// truePairs is the test's own statement of A, independent of CausalPairs.
func truePairs(u, ctx int) float64 { return float64(u)*float64(ctx) + float64(u)*float64(u+1)/2 }

func near(a, b, tol float64) bool { return math.Abs(a-b) <= tol*math.Max(1, math.Abs(b)) }

func TestNNLS(t *testing.T) {
	tests := []struct {
		name string
		a    [][]float64
		b    []float64
		want []float64
	}{
		{"exact", [][]float64{{1, 0, 1}, {1, 1, 0}, {1, 2, 4}, {1, 3, 1}}, []float64{3, 3, 13, 9}, []float64{1, 2, 2}},
		{"zero coefficient", [][]float64{{1, 1}, {1, 2}, {1, 3}}, []float64{2, 2, 2}, []float64{2, 0}},
		// Unconstrained least squares gives x = (3, -1); the nonnegative
		// optimum puts all weight on the first column: x0 = Σa0b/Σa0² = 1.
		{"active bound", [][]float64{{1, 1}, {1, 2}, {1, 3}}, []float64{2, 1, 0}, []float64{1, 0}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := nnls(tt.a, tt.b)
			if err != nil {
				t.Fatal(err)
			}
			for i := range tt.want {
				if !near(got[i], tt.want[i], 1e-9) {
					t.Fatalf("nnls = %v, want %v", got, tt.want)
				}
			}
		})
	}
}

func TestFitStepsRefusesRankDeficient(t *testing.T) {
	tests := []struct {
		name string
		row  func(i int) []float64
	}{
		{"constant column", func(i int) []float64 { return []float64{1, float64(i), 1} }},
		{"zero column", func(i int) []float64 { return []float64{1, float64(i), 0} }},
		{"proportional column", func(i int) []float64 { return []float64{1, float64(i), 3 * float64(i)} }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var x [][]float64
			var y []float64
			for i := range 30 {
				x = append(x, tt.row(i))
				y = append(y, 1+float64(i))
			}
			_, err := FitSteps([]string{"a", "b", "c"}, x, y, 21)
			if err == nil || !strings.Contains(err.Error(), "rank 2/3") {
				t.Fatalf("FitSteps error = %v, want rank 2/3 refusal", err)
			}
		})
	}
}

// plantedPrefill returns n prefill steps with mixed prompt lengths and
// cache hits, timed by the planted model c with pairs computing A. A
// fourth coefficient prices tokens restored from host memory.
func plantedPrefill(n int, c []float64, noise float64, pairs func(u, ctx int) float64) []PrefillStep {
	r := rand.New(rand.NewPCG(1, 2))
	var steps []PrefillStep
	var now int64
	for i := range n {
		s := PrefillStep{ID: uint64(i + 1), Start: now}
		ms := c[0]
		for range 1 + r.IntN(4) {
			u, ctx := 16+r.IntN(1024), r.IntN(3)*r.IntN(1500)
			p := PrefillPart{Uncached: u, Context: ctx, Cached: ctx}
			ms += c[1]*float64(u) + c[2]*pairs(u, ctx)
			if len(c) == 4 {
				p.Restored = r.IntN(ctx + 1)
				ms += c[3] * float64(p.Restored)
			}
			s.Parts = append(s.Parts, p)
		}
		s.MS = ms * (1 + noise*(2*r.Float64()-1))
		s.End = now + int64(s.MS*1e6)
		now = s.End + 1e5
		steps = append(steps, s)
	}
	return steps
}

func TestFitPrefillRecoversPlanted(t *testing.T) {
	for _, c := range [][]float64{{2, 0.01, 2e-6}, {2, 0.01, 2e-6, 0.003}} {
		restore := len(c) == 4
		steps := plantedPrefill(80, c, 0, truePairs)
		m, err := FitPrefill(steps, 1, restore)
		if err != nil {
			t.Fatal(err)
		}
		for i := range c {
			if !near(m.Fit.Coefficients[i], c[i], 1e-6) || !near(m.Fit.HoldoutCoefficients[i], c[i], 1e-6) {
				t.Errorf("restore %v: coefficient %s = %g (holdout %g), want %g", restore, m.Fit.Schema[i], m.Fit.Coefficients[i], m.Fit.HoldoutCoefficients[i], c[i])
			}
		}
		if m.Fit.Errors.MeanRelative > 1e-9 {
			t.Errorf("restore %v: held-out mean relative error %g, want 0", restore, m.Fit.Errors.MeanRelative)
		}
		// The running averages are warm-up (training) statistics only.
		var train int
		for _, s := range steps {
			if s.End <= m.Split {
				train++
			}
		}
		if m.Averages.Steps != train || train == len(steps) {
			t.Errorf("restore %v: averages over %d steps, want the %d of %d before the split", restore, m.Averages.Steps, train, len(steps))
		}
	}
}

// TestWrongCausalPairsRaisesHeldOutError fits steps timed with the true A
// using features from wrong formulas, which must predict held-out steps
// worse than the true one.
func TestWrongCausalPairsRaisesHeldOutError(t *testing.T) {
	c := []float64{2, 0.01, 5e-6}
	steps := plantedPrefill(120, c, 0.005, truePairs)
	fit := func(pairs func(u, ctx int) float64) StepErrors {
		w := windows(steps, 1,
			func(s PrefillStep) uint64 { return s.ID },
			func(s PrefillStep) (int64, int64, float64) { return s.Start, s.End, s.MS },
			func(s PrefillStep) []float64 {
				x := []float64{1, 0, 0}
				for _, p := range s.Parts {
					x[1] += float64(p.Uncached)
					x[2] += pairs(p.Uncached, p.Context)
				}
				return x
			})
		f, _, err := FitWindows(PrefillSchema(false), w, MinPrefillTrain, MinPrefillHeld)
		if err != nil {
			t.Fatal(err)
		}
		return f.Errors
	}
	right := fit(CausalPairs)
	if right.MeanRelative > 0.01 {
		t.Fatalf("true A held-out error %.4f, want <= 1%% noise", right.MeanRelative)
	}
	for _, tt := range []struct {
		name  string
		pairs func(u, ctx int) float64
	}{
		{"no triangle", func(u, ctx int) float64 { return float64(u) * float64(ctx) }},
		{"no context", func(u, ctx int) float64 { return float64(u) * float64(u+1) / 2 }},
		{"square", func(u, ctx int) float64 { return float64(u+ctx) * float64(u+ctx) }},
	} {
		wrong := fit(tt.pairs)
		t.Logf("%s: held-out mean %.4f, true A %.4f", tt.name, wrong.MeanRelative, right.MeanRelative)
		if wrong.MeanRelative < 2*right.MeanRelative || wrong.MeanRelative < 0.01 {
			t.Errorf("%s: held-out mean %.4f, want well above true A's %.4f", tt.name, wrong.MeanRelative, right.MeanRelative)
		}
	}
}

func TestFitPrefillRefusesZeroRestore(t *testing.T) {
	_, err := FitPrefill(plantedPrefill(80, []float64{2, 0.01, 2e-6}, 0, CausalPairs), 1, true)
	if err == nil || !strings.Contains(err.Error(), "rank 3/4") {
		t.Fatalf("FitPrefill with restore = %v, want rank 3/4 refusal", err)
	}
}

func TestFitPrefillMinimumWindows(t *testing.T) {
	for _, tt := range []struct {
		n    int
		fail bool
	}{{18, true}, {40, false}} {
		_, err := FitPrefill(plantedPrefill(tt.n, []float64{2, 0.01, 2e-6}, 0, CausalPairs), 1, false)
		if (err != nil) != tt.fail {
			t.Errorf("FitPrefill(%d steps) error = %v, want failure %v", tt.n, err, tt.fail)
		}
	}
}

func plantedDecode(n int, m *MoE, d []float64) []DecodeStep {
	r := rand.New(rand.NewPCG(3, 4))
	var steps []DecodeStep
	var now int64
	for i := range n {
		b := 1 + r.IntN(8)
		ms := d[0] + d[2]*float64(b)
		if m != nil {
			ms += d[1] * ExpertFraction(float64(b), m)
		}
		end := now + int64(ms*1e6)
		steps = append(steps, DecodeStep{ID: uint64(i + 1), Start: now, End: end, MS: ms, Batch: b, Tokens: 1})
		now = end
	}
	return steps
}

func TestFitDecode(t *testing.T) {
	d := []float64{3, 4, 0.2}
	tests := []struct {
		name string
		moe  *MoE
		want []float64
		err  string
	}{
		{"dense folds phi into steps", nil, []float64{3 + 4, 0.2}, ""},
		{"moe", &MoE{Experts: 64, TopK: 8}, []float64{3, 0.2, 4}, ""},
		{"top_k equals experts", &MoE{Experts: 8, TopK: 8}, nil, "rank 2/3"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			steps := plantedDecode(800, tt.moe, d)
			if tt.moe == nil {
				// A dense model's step costs d0 + d1·1 + d2·B.
				for i := range steps {
					steps[i].MS += d[1]
				}
			}
			m, err := FitDecode(steps, tt.moe)
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("FitDecode error = %v, want %q", err, tt.err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			for i, w := range tt.want {
				if !near(m.Fit.Coefficients[i], w, 1e-6) {
					t.Fatalf("coefficients %v, want %v", m.Fit.Coefficients, tt.want)
				}
			}
		})
	}
}

func TestChronologicalDropsCrossingWindow(t *testing.T) {
	w := []Window{{Start: 0, End: 60}, {Start: 60, End: 75}, {Start: 75, End: 100}}
	kept, train, split := chronological(w)
	if split != 70 || train != 1 || len(kept) != 2 || kept[1].Start != 75 {
		t.Fatalf("chronological = %v, %d, %d", kept, train, split)
	}
}

func TestServiceMS(t *testing.T) {
	m := &PrefillModel{
		Fit:      StepFit{Coefficients: []float64{2, 0.01, 1e-6}},
		Averages: Averages{Steps: 4, Uncached: 2000},
	}
	got, err := m.ServiceMS(PrefillRequest{Uncached: 100, Cached: 400}, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := 2*100.0/500 + 0.01*100 + 1e-6*(100*400+100*101/2)
	if !near(got, want, 1e-12) {
		t.Errorf("prefill ServiceMS = %g, want %g", got, want)
	}
	d := &DecodeModel{Tokens: 1, Fit: StepFit{Coefficients: []float64{5, 0.5}}}
	if got, _ := d.ServiceMS(4, 10); !near(got, 10*(5+0.5*4), 1e-12) {
		t.Errorf("decode ServiceMS = %g, want %g", got, 10*(5+0.5*4))
	}
}

const stepLogFixture = `{"step_id":1,"wall_start_unix_ns":0,"wall_end_unix_ns":15000000,"wall_ms":15,"decode_rows":0,"prompt_rows":12,"graph_or_eager":"graph_capture","prompt_parts":[{"rows":12,"start_pos":0,"first_chunk":true,"prefix_matched_tokens":0}]}
{"step_id":2,"wall_start_unix_ns":15000000,"wall_end_unix_ns":20000000,"wall_ms":5,"decode_rows":0,"prompt_rows":40,"graph_or_eager":"eager","prompt_parts":[{"rows":24,"start_pos":16,"first_chunk":true,"prefix_matched_tokens":16},{"rows":16,"start_pos":512}]}
{"step_id":3,"wall_start_unix_ns":20000000,"wall_end_unix_ns":24000000,"wall_ms":4,"decode_rows":1,"prompt_rows":8,"graph_or_eager":"eager","prompt_parts":[{"rows":8,"start_pos":0,"first_chunk":true,"prefix_matched_tokens":0}]}
{"step_id":4,"wall_start_unix_ns":24000000,"wall_end_unix_ns":26000000,"wall_ms":2,"decode_rows":3,"prompt_rows":0,"graph_or_eager":"graph"}
{"step_id":5,"wall_start_unix_ns":26000000,"wall_end_unix_ns":28000000,"wall_ms":2,"decode_rows":3,"prompt_rows":0,"graph_or_eager":"graph","speculation":{"draft":2}}
`

func TestReadStepLog(t *testing.T) {
	log, err := ReadStepLog(strings.NewReader(stepLogFixture))
	if err != nil {
		t.Fatal(err)
	}
	if log.Capture != 1 || log.Mixed != 1 || log.Speculative != 1 || len(log.Prefill) != 1 || len(log.Decode) != 1 {
		t.Fatalf("step log counts %+v", log)
	}
	p := log.Prefill[0]
	want := []PrefillPart{{Uncached: 24, Context: 16, Cached: 16}, {Uncached: 16, Context: 512}}
	if p.ID != 2 || p.MS != 5 || len(p.Parts) != 2 || p.Parts[0] != want[0] || p.Parts[1] != want[1] {
		t.Errorf("prefill step %+v, want parts %+v", p, want)
	}
	if d := log.Decode[0]; d.ID != 4 || d.Batch != 3 || d.Tokens != 1 || d.MS != 2 {
		t.Errorf("decode step %+v", d)
	}
	for _, bad := range []string{
		`{"step_id":1,"wall_start_unix_ns":0,"wall_end_unix_ns":1,"wall_ms":1,"prompt_rows":9,"prompt_parts":[{"rows":8,"first_chunk":true,"prefix_matched_tokens":0}]}`,
		`{"step_id":1,"wall_start_unix_ns":0,"wall_end_unix_ns":1,"wall_ms":1,"prompt_rows":8,"prompt_parts":[{"rows":8,"first_chunk":true}]}`,
		`{"step_id":1,"wall_start_unix_ns":0,"wall_end_unix_ns":1,"decode_rows":1}`,
	} {
		if _, err := ReadStepLog(strings.NewReader(bad)); err == nil {
			t.Errorf("ReadStepLog(%s) accepted", bad)
		}
	}
}

func TestWindowsBreakOnGap(t *testing.T) {
	var steps []PrefillStep
	for _, id := range []uint64{1, 3, 4, 5} {
		steps = append(steps, PrefillStep{ID: id, Start: int64(id), End: int64(id) + 1, MS: 1, Parts: []PrefillPart{{Uncached: 1}}})
	}
	w := PrefillWindows(steps, 2, false)
	if len(w) != 1 || w[0].Start != 3 || w[0].Steps != 2 || w[0].MS != 2 || w[0].Features[0] != 2 {
		t.Fatalf("windows %+v, want one window of steps 3-4", w)
	}
}

func TestErrors(t *testing.T) {
	tests := []struct {
		name      string
		pred, obs []float64
		want      StepErrors
	}{
		{"exact", []float64{1, 2}, []float64{1, 2}, StepErrors{Samples: 2}},
		{"interpolated p95", []float64{1.1, 2, 3, 4.8, 5}, []float64{1, 2, 3, 4, 5},
			StepErrors{Samples: 5, MeanRelative: (0.1 + 0.2) / 5, P95Relative: 0.1 + 0.8*0.1, TotalRelative: 0.9 / 15}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := Errors(tt.pred, tt.obs)
			if got.Samples != tt.want.Samples || !near(got.MeanRelative, tt.want.MeanRelative, 1e-12) ||
				!near(got.P95Relative, tt.want.P95Relative, 1e-12) || !near(got.TotalRelative, tt.want.TotalRelative, 1e-12) {
				t.Fatalf("Errors = %+v, want %+v", got, tt.want)
			}
		})
	}
}

// TestFitStepsHoldoutUsesTrainingOnly gives the held-out rows a different
// model: the holdout coefficients must be the training model's, and the
// final ones must move toward the held-out rows.
func TestFitStepsHoldoutUsesTrainingOnly(t *testing.T) {
	var x [][]float64
	var y []float64
	for i := range 30 {
		x = append(x, []float64{1, float64(i)})
		if i < 21 {
			y = append(y, 1+float64(i))
		} else {
			y = append(y, 2+2*float64(i))
		}
	}
	f, err := FitSteps([]string{"steps", "b"}, x, y, 21)
	if err != nil {
		t.Fatal(err)
	}
	if !near(f.HoldoutCoefficients[0], 1, 1e-9) || !near(f.HoldoutCoefficients[1], 1, 1e-9) {
		t.Errorf("holdout coefficients %v, want [1 1]", f.HoldoutCoefficients)
	}
	if f.Errors.MeanRelative < 0.4 || f.Coefficients[1] <= 1.1 {
		t.Errorf("held-out errors %+v and final coefficients %v, want large error and refit slope", f.Errors, f.Coefficients)
	}
}

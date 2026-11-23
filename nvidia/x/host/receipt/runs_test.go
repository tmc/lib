package receipt_test

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// sampleV3Receipt returns the sample receipt with a gate-version-3 timing
// section of three runs, the second the worst, and a passing
// assumptions_check.
func sampleV3Receipt() (*receipt.Receipt, []byte, []byte) {
	r, base, cand := withAssumptions(nil, nil, []int64{}, []int64{})
	t := r.Timing
	seeds := receipt.RunSeeds(t.Seed, 3)
	pp := func() *receipt.PostParity { return &receipt.PostParity{Checked: 25, Passed: 25} }
	t.Runs = []receipt.TimingRun{
		{Seed: seeds[0], BaselineMedianUs: 3404.12, CandidateMedianUs: 3272.55, MedianSpeedup: 1.0470, CI95: [2]float64{1.0461, 1.0478}, PostParity: pp()},
		{Seed: seeds[1], BaselineMedianUs: 3401.00, CandidateMedianUs: 3275.10, MedianSpeedup: 1.0452, CI95: [2]float64{1.0436, 1.0464}, PostParity: pp()},
		{Seed: seeds[2], BaselineMedianUs: 3403.50, CandidateMedianUs: 3273.80, MedianSpeedup: 1.0461, CI95: [2]float64{1.0449, 1.0470}, PostParity: pp()},
	}
	setTopLevel(t)
	for i, c := range r.Checks {
		if c.Name == receipt.CheckPairedTiming {
			r.Checks[i].DefinitionDigest = receipt.PairedTimingGateDigest(*t)
		}
	}
	return r, base, cand
}

// setTopLevel recomputes t's top-level numbers and between_run from its
// runs, as the producer does.
func setTopLevel(t *receipt.Timing) {
	w := t.Runs[receipt.WorstRun(t.Runs)]
	t.BaselineMedianUs, t.CandidateMedianUs, t.MedianSpeedup, t.CI95 = w.BaselineMedianUs, w.CandidateMedianUs, w.MedianSpeedup, w.CI95
	pp := *w.PostParity
	t.PostParity = &pp
	b := receipt.SummarizeRuns(t.Runs)
	t.BetweenRun = &b
}

func TestWorstRun(t *testing.T) {
	runs := func(ci0s ...float64) []receipt.TimingRun {
		var rs []receipt.TimingRun
		for _, c := range ci0s {
			rs = append(rs, receipt.TimingRun{CI95: [2]float64{c, 2}})
		}
		return rs
	}
	tests := []struct {
		ci0s []float64
		want int
	}{
		{nil, -1},
		{[]float64{1.1}, 0},
		{[]float64{1.2, 1.1, 1.3}, 1},
		{[]float64{1.1, 1.2, 1.1}, 0}, // first on a tie
		{[]float64{1.3, 1.2, 1.1}, 2},
	}
	for _, tc := range tests {
		if got := receipt.WorstRun(runs(tc.ci0s...)); got != tc.want {
			t.Errorf("WorstRun(%v) = %d, want %d", tc.ci0s, got, tc.want)
		}
	}
}

func TestRunSeedsDistinct(t *testing.T) {
	s := receipt.RunSeeds(1, 8)
	for i := range s {
		if slices.Contains(s[:i], s[i]) {
			t.Fatalf("RunSeeds(1, 8) repeats %d: %v", s[i], s)
		}
	}
	if !slices.Equal(receipt.RunSeeds(1, 3), s[:3]) {
		t.Fatal("RunSeeds(1, 3) is not a prefix of RunSeeds(1, 8)")
	}
}

func TestV3Validate(t *testing.T) {
	r, _, _ := sampleV3Receipt()
	if err := r.Validate(); err != nil {
		t.Fatalf("honest v3 receipt: %v", err)
	}
	if r.Timing.MedianSpeedup != 1.0452 {
		t.Fatalf("top-level median %v, want the worst run's 1.0452", r.Timing.MedianSpeedup)
	}
	tests := []struct {
		name   string
		mutate func(r *receipt.Receipt)
		want   string
	}{
		{
			name: "M23 one run copied three times",
			mutate: func(r *receipt.Receipt) {
				r.Timing.Runs = []receipt.TimingRun{r.Timing.Runs[0], r.Timing.Runs[0], r.Timing.Runs[0]}
				setTopLevel(r.Timing)
			},
			want: "equal seeds",
		},
		{
			name: "M24 top-level CI from the best run",
			mutate: func(r *receipt.Receipt) {
				b := r.Timing.Runs[0]
				r.Timing.MedianSpeedup, r.Timing.CI95 = b.MedianSpeedup, b.CI95
			},
			want: "not the worst run's",
		},
		{
			name: "M25 two runs",
			mutate: func(r *receipt.Receipt) {
				r.Timing.Runs = r.Timing.Runs[:2]
				setTopLevel(r.Timing)
			},
			want: "want >= 3",
		},
		{
			name:   "seed not derived",
			mutate: func(r *receipt.Receipt) { r.Timing.Runs[2].Seed++ },
			want:   "want draw 2",
		},
		{
			name: "worst is the first run",
			mutate: func(r *receipt.Receipt) {
				w := r.Timing.Runs[0]
				r.Timing.BaselineMedianUs, r.Timing.CandidateMedianUs, r.Timing.MedianSpeedup, r.Timing.CI95 =
					w.BaselineMedianUs, w.CandidateMedianUs, w.MedianSpeedup, w.CI95
			},
			want: "not the worst run's",
		},
		{
			name:   "between_run forged",
			mutate: func(r *receipt.Receipt) { r.Timing.BetweenRun.Spread = 0 },
			want:   "timing.between_run=",
		},
		{
			name:   "between_run missing",
			mutate: func(r *receipt.Receipt) { r.Timing.BetweenRun = nil },
			want:   "between_run is missing",
		},
		{
			name:   "a later run's CI does not bracket its median",
			mutate: func(r *receipt.Receipt) { r.Timing.Runs[2].CI95[1] = 1.04 },
			want:   "runs[2].ci95",
		},
		{
			name:   "a later run's post-timing parity failed",
			mutate: func(r *receipt.Receipt) { r.Timing.Runs[2].PostParity.Passed = 24 },
			want:   "runs[2]: timing.post_parity",
		},
		{
			name: "one run below threshold, PASS kept",
			mutate: func(r *receipt.Receipt) {
				r.Timing.Runs[2].CI95[0], r.Timing.Runs[2].MedianSpeedup = 1.0100, 1.0300
				setTopLevel(r.Timing)
			},
			want: "contradicts ci95[0]",
		},
		{
			name: "v3 without assumptions_check",
			mutate: func(r *receipt.Receipt) {
				r.AssumptionsCheck = nil
				r.Checks = slices.DeleteFunc(r.Checks, func(c receipt.Check) bool { return c.Name == receipt.CheckShapeAssumptions })
			},
			want: "without assumptions_check",
		},
		{
			name:   "between_run on v2",
			mutate: func(r *receipt.Receipt) { r.Timing.Runs = nil },
			want:   "between_run without runs",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r, _, _ := sampleV3Receipt()
			tc.mutate(r)
			err := r.Validate()
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Validate = %v, want error containing %q", err, tc.want)
			}
		})
	}
}

// TestRunSeedJSON checks that run seeds are decimal strings in JSON, exact
// above 2^53, and that the receipt round-trips.
func TestRunSeedJSON(t *testing.T) {
	r, _, _ := sampleV3Receipt()
	data, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	want := fmt.Sprintf(`"seed": "%d"`, r.Timing.Runs[0].Seed)
	if !strings.Contains(string(data), want) {
		t.Fatalf("receipt JSON lacks %s", want)
	}
	back, err := receipt.Parse(data)
	if err != nil {
		t.Fatal(err)
	}
	for i := range r.Timing.Runs {
		if back.Timing.Runs[i].Seed != r.Timing.Runs[i].Seed {
			t.Fatalf("runs[%d].seed = %d after round trip, want %d", i, back.Timing.Runs[i].Seed, r.Timing.Runs[i].Seed)
		}
	}
}

func TestV3PairedTimingDigest(t *testing.T) {
	r, _, _ := sampleV3Receipt()
	v3 := receipt.PairedTimingGateDigest(*r.Timing)
	v2 := *r.Timing
	v2.Runs, v2.BetweenRun = nil, nil
	if v3 == receipt.PairedTimingGateDigest(v2) {
		t.Fatal("gate version 3 digest equals version 2")
	}
	four := *r.Timing
	four.Runs = append(slices.Clone(four.Runs), four.Runs[0])
	if v3 == receipt.PairedTimingGateDigest(four) {
		t.Fatal("digest does not depend on the number of runs")
	}
}

func TestV3StatusNote(t *testing.T) {
	r, _, _ := sampleV3Receipt()
	want := "faster in isolation (warm L2), 3 runs, medians 1.0452–1.0470, worst CI [1.0436, 1.0464], not verified end to end"
	if got := r.StatusNote(); got != want {
		t.Fatalf("StatusNote = %q, want %q", got, want)
	}
	v2, _, _ := sampleValidReceipt()
	want = "faster in isolation (warm L2, 1 run; between-run spread not measured), not verified end to end"
	if got := v2.StatusNote(); got != want {
		t.Fatalf("v2 StatusNote = %q, want %q", got, want)
	}
}

func TestVerifyV3(t *testing.T) {
	ctx := context.Background()
	res := receipt.AssumptionsResults{Baseline: receipt.ProbeResult{Failing: []int64{}}, Candidate: receipt.ProbeResult{Failing: []int64{}}}
	runner := func(r *receipt.Receipt, obsRuns []receipt.TimingRun) probeRunner {
		f := matchingRunner(r, false)
		tim := *r.Timing
		tim.Runs = obsRuns
		f.timObs = &tim
		return probeRunner{f, &res}
	}

	t.Run("reproduced", func(t *testing.T) {
		r, base, cand := sampleV3Receipt()
		rep, err := receipt.Verify(ctx, r, base, cand, runner(r, r.Timing.Runs))
		if err != nil {
			t.Fatal(err)
		}
		if !rep.Agree || rep.Timing != receipt.ClaimReproduced {
			t.Fatalf("agree %v timing %s fields %+v", rep.Agree, rep.Timing, rep.Fields)
		}
	})
	t.Run("one re-timed run below threshold", func(t *testing.T) {
		r, base, cand := sampleV3Receipt()
		obs := slices.Clone(r.Timing.Runs)
		obs[2].CI95 = [2]float64{1.0100, 1.0300}
		rep, err := receipt.Verify(ctx, r, base, cand, runner(r, obs))
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "timing.verdict") {
			t.Fatalf("agree %v, want DISAGREE on timing.verdict (worst-run rule)", rep.Agree)
		}
	})
	t.Run("re-timing whose run 2 has a NaN CI does not agree (G43)", func(t *testing.T) {
		r, base, cand := sampleV3Receipt()
		obs := slices.Clone(r.Timing.Runs)
		obs[2].CI95 = [2]float64{math.NaN(), math.NaN()}
		rep, err := receipt.Verify(ctx, r, base, cand, runner(r, obs))
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "timing.verdict") {
			t.Fatalf("agree %v, want DISAGREE on timing.verdict (a NaN run clears nothing)", rep.Agree)
		}
	})
	t.Run("too few re-timed runs", func(t *testing.T) {
		r, base, cand := sampleV3Receipt()
		rep, err := receipt.Verify(ctx, r, base, cand, runner(r, r.Timing.Runs[:1]))
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "timing.runs") {
			t.Fatalf("agree %v, want DISAGREE on timing.runs", rep.Agree)
		}
	})
	t.Run("a re-timed run's post-parity failed", func(t *testing.T) {
		r, base, cand := sampleV3Receipt()
		obs := slices.Clone(r.Timing.Runs)
		obs[1].PostParity = &receipt.PostParity{Checked: 25, Passed: 24}
		rep, err := receipt.Verify(ctx, r, base, cand, runner(r, obs))
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "timing.post_parity") {
			t.Fatalf("agree %v, want DISAGREE on timing.post_parity", rep.Agree)
		}
	})
	t.Run("drift is informational", func(t *testing.T) {
		r, base, cand := sampleV3Receipt()
		obs := slices.Clone(r.Timing.Runs)
		for i := range obs {
			obs[i].MedianSpeedup, obs[i].CI95 = 1.30, [2]float64{1.28, 1.32}
		}
		rep, err := receipt.Verify(ctx, r, base, cand, runner(r, obs))
		if err != nil {
			t.Fatal(err)
		}
		if !rep.Agree || !slices.ContainsFunc(rep.Info, func(s string) bool { return strings.HasPrefix(s, "drift: ") }) {
			t.Fatalf("agree %v info %q, want AGREE with a drift line", rep.Agree, rep.Info)
		}
	})
	t.Run("identical runs flagged", func(t *testing.T) {
		r, base, cand := sampleV3Receipt()
		seed := r.Timing.Runs[1].Seed
		r.Timing.Runs[1] = r.Timing.Runs[0]
		r.Timing.Runs[1].Seed = seed
		setTopLevel(r.Timing)
		rep, err := receipt.Verify(ctx, r, base, cand, runner(r, r.Timing.Runs))
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Contains(rep.Info, "runs identical: not independent (runs[0] and runs[1])") {
			t.Fatalf("info %q", rep.Info)
		}
	})
}

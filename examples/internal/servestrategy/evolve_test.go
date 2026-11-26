package servestrategy

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/tmc/fuzztape"
)

func ExampleEvolve() {
	base := Baseline()
	got, err := Evolve(context.Background(), base, []Choice{{Strategy: base}}, GB10(),
		EvolveConfig{Budget: 8, KeepBest: 2, GenerationSize: 2, RestartStagnation: 2, Seed: 7},
		Trial{Trace: "search-digest", Seed: 1},
		Trial{Trace: "confirm-digest", Seed: 2},
		func(_ context.Context, c Choice, _ Trial) (Evaluation, error) {
			score := 10.0
			if c.Strategy.Slots == 16 {
				score += 5
			}
			if c.Strategy.Prefix == "block" {
				score += 4
			}
			if c.Strategy.ChunkRows == 1024 {
				score += 3
			}
			return Evaluation{Passed: true, Score: score}, nil
		})
	if err != nil || got == nil {
		fmt.Println("no confirmed strategy", err)
		return
	}
	fmt.Println(got.Search.Score > 10, got.Confirmation.Passed)
	// Output:
	// true true
}

func TestEvolveValidation(t *testing.T) {
	base := Baseline()
	hw := GB10()
	search := Trial{Trace: "search", Seed: 1}
	confirm := Trial{Trace: "confirm", Seed: 2}
	cfg := EvolveConfig{Budget: 4, Seed: 1}
	noop := func(_ context.Context, _ Choice, _ Trial) (Evaluation, error) {
		return Evaluation{Passed: true, Score: 1}, nil
	}

	tests := []struct {
		name   string
		mutate func(b *Strategy, h *Hardware, c *EvolveConfig, s, conf *Trial, ev *Evaluator)
	}{
		{
			name: "non-strict hardware",
			mutate: func(_ *Strategy, h *Hardware, _ *EvolveConfig, _, _ *Trial, _ *Evaluator) {
				h.Strict = false
			},
		},
		{
			name: "non-bf16 precision baseline",
			mutate: func(b *Strategy, _ *Hardware, _ *EvolveConfig, _, _ *Trial, _ *Evaluator) {
				b.Precision = "fp8"
			},
		},
		{
			name: "fp8 weight_dtype baseline",
			mutate: func(b *Strategy, _ *Hardware, _ *EvolveConfig, _, _ *Trial, _ *Evaluator) {
				b.WeightDType = "fp8"
			},
		},
		{
			name: "paged kv baseline",
			mutate: func(b *Strategy, _ *Hardware, _ *EvolveConfig, _, _ *Trial, _ *Evaluator) {
				b.KV = "paged"
			},
		},
		{
			name: "illegal baseline",
			mutate: func(b *Strategy, _ *Hardware, _ *EvolveConfig, _, _ *Trial, _ *Evaluator) {
				b.Stages = 2
			},
		},
		{
			name: "zero budget",
			mutate: func(_ *Strategy, _ *Hardware, c *EvolveConfig, _, _ *Trial, _ *Evaluator) {
				c.Budget = 0
			},
		},
		{
			name: "negative keep best",
			mutate: func(_ *Strategy, _ *Hardware, c *EvolveConfig, _, _ *Trial, _ *Evaluator) {
				c.KeepBest = -1
			},
		},
		{
			name: "negative generation size",
			mutate: func(_ *Strategy, _ *Hardware, c *EvolveConfig, _, _ *Trial, _ *Evaluator) {
				c.GenerationSize = -1
			},
		},
		{
			name: "negative restart stagnation",
			mutate: func(_ *Strategy, _ *Hardware, c *EvolveConfig, _, _ *Trial, _ *Evaluator) {
				c.RestartStagnation = -1
			},
		},
		{
			name: "nil evaluator",
			mutate: func(_ *Strategy, _ *Hardware, _ *EvolveConfig, _, _ *Trial, ev *Evaluator) {
				*ev = nil
			},
		},
		{
			name: "empty search trace",
			mutate: func(_ *Strategy, _ *Hardware, _ *EvolveConfig, s, _ *Trial, _ *Evaluator) {
				s.Trace = ""
			},
		},
		{
			name: "same trace",
			mutate: func(_ *Strategy, _ *Hardware, _ *EvolveConfig, s, conf *Trial, _ *Evaluator) {
				conf.Trace = s.Trace
			},
		},
		{
			name: "same seed",
			mutate: func(_ *Strategy, _ *Hardware, _ *EvolveConfig, s, conf *Trial, _ *Evaluator) {
				conf.Seed = s.Seed
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, h, c, s, conf := base, hw, cfg, search, confirm
			calls := 0
			var ev Evaluator = func(ctx context.Context, ch Choice, tr Trial) (Evaluation, error) {
				calls++
				return noop(ctx, ch, tr)
			}
			tt.mutate(&b, &h, &c, &s, &conf, &ev)
			got, err := Evolve(t.Context(), b, []Choice{{Strategy: b}}, h, c, s, conf, ev)
			if err == nil {
				t.Fatalf("Evolve succeeded with %+v, want error", got)
			}
			if got != nil || calls != 0 {
				t.Fatalf("got = %+v, calls = %d, want nil and 0", got, calls)
			}
		})
	}
}

func TestEvolveMultiGenerationImprovement(t *testing.T) {
	base := Baseline()
	hw := GB10()
	search := Trial{Trace: "search", Seed: 1}
	confirm := Trial{Trace: "confirm", Seed: 2}

	// Additive landscape whose optimum differs from Baseline in 4 genes.
	// A fixed 1-candidate shortlist containing only Baseline scores 10;
	// multi-generation evolution discovers multi-gene combinations well above 10.
	landscape := func(s Strategy) float64 {
		score := 10.0
		if s.Slots == 16 {
			score += 8
		} else if s.Slots == 4 || s.Slots == 12 {
			score += 3
		}
		if s.ChunkRows == 1024 {
			score += 7
		}
		if s.Prefix == "block" && s.Eviction == "branch-lru" {
			score += 6
		} else if s.Prefix == "block" {
			score += 2
		}
		if s.BatchWaitMS == 2 {
			score += 5
		}
		return score
	}

	shortlist := []Choice{{Strategy: base}}
	shortlistRes, err := Measure(t.Context(), base, shortlist, hw, 1, search, confirm,
		func(_ context.Context, ch Choice, _ Trial) (Evaluation, error) {
			return Evaluation{Passed: true, Score: landscape(ch.Strategy)}, nil
		})
	if err != nil || shortlistRes == nil {
		t.Fatalf("Measure shortlist: got %+v, err %v", shortlistRes, err)
	}

	seenKeys := map[string]bool{}
	searchCalls, confirmCalls := 0, 0
	got, err := Evolve(t.Context(), base, shortlist, hw,
		EvolveConfig{Budget: 36, KeepBest: 3, GenerationSize: 4, RestartStagnation: 2, Seed: 42},
		search, confirm,
		func(_ context.Context, ch Choice, tr Trial) (Evaluation, error) {
			if tr == confirm {
				confirmCalls++
				return Evaluation{Passed: true, Score: landscape(ch.Strategy) - 0.5}, nil
			}
			searchCalls++
			k := ch.Strategy.Key()
			if seenKeys[k] {
				t.Fatalf("duplicate search evaluation for %s", k)
			}
			seenKeys[k] = true
			return Evaluation{Passed: true, Score: landscape(ch.Strategy)}, nil
		})
	if err != nil {
		t.Fatalf("Evolve: %v", err)
	}
	if got == nil {
		t.Fatal("Evolve returned nil")
	}
	if searchCalls != 36 || confirmCalls != 1 {
		t.Fatalf("calls = search %d confirm %d, want 36 and 1", searchCalls, confirmCalls)
	}
	// Must strictly beat the single-knob ceiling (10 + 8 = 18) and the baseline shortlist (10).
	if got.Search.Score <= 18 {
		t.Fatalf("evolved score = %g, want > 18 (multi-gene improvement over shortlist score %g)", got.Search.Score, shortlistRes.Search.Score)
	}
	if got.Confirmation.Score != got.Search.Score-0.5 {
		t.Fatalf("confirmation score = %g, want %g", got.Confirmation.Score, got.Search.Score-0.5)
	}
	if got.Choice.Term == nil {
		t.Fatal("expected canonical Term on evolved Baseline-compatible Choice")
	}
	if flat, err := Flatten(got.Choice.Term); err != nil || flat.Key() != got.Choice.Strategy.Key() {
		t.Fatalf("Flatten(Term) = (%s, %v), want %s", flat.Key(), err, got.Choice.Strategy.Key())
	}
	if !slices.Equal(got.Choice.diff, Diff(base, got.Choice.Strategy)) {
		t.Fatalf("Choice.diff = %+v, want %+v", got.Choice.diff, Diff(base, got.Choice.Strategy))
	}
}

func TestEvolveStagnationResampling(t *testing.T) {
	base := Baseline()
	hw := GB10()
	search := Trial{Trace: "search", Seed: 1}
	confirm := Trial{Trace: "confirm", Seed: 2}

	baseGenome := encodeEvolveGenome(base)
	hamming := func(s Strategy) int {
		g := encodeEvolveGenome(s)
		d := 0
		for i := range g {
			if g[i] != baseGenome[i] {
				d++
			}
		}
		return d
	}

	// Deceptive moat: Baseline is a local optimum (score 10); every 1-gene
	// neighbor scores 5; strategies at Hamming distance >= 3 score 50.
	// With GenerationSize=2, RestartStagnation=2, Budget=8:
	//   Gen 0 (trials 1-2): Baseline (10) + 1-gene mutant (5) -> stagnant=0
	//   Gen 1 (trials 3-4): 1-gene mutants (5)                -> stagnant=1
	//   Gen 2 (trials 5-6): 1-gene mutants (5)                -> stagnant=2, Resample=true
	//   Gen 3 (trials 7-8): full-genome resamples (dist >= 3) -> score 50!
	maxDistSeen := 0
	got, err := Evolve(t.Context(), base, []Choice{{Strategy: base}}, hw,
		EvolveConfig{Budget: 8, KeepBest: 1, GenerationSize: 2, RestartStagnation: 2, Seed: 99},
		search, confirm,
		func(_ context.Context, ch Choice, tr Trial) (Evaluation, error) {
			d := hamming(ch.Strategy)
			if tr == search && d > maxDistSeen {
				maxDistSeen = d
			}
			score := 5.0
			switch {
			case d == 0:
				score = 10
			case d >= 3:
				score = 50
			}
			return Evaluation{Passed: true, Score: score}, nil
		})
	if err != nil {
		t.Fatalf("Evolve: %v", err)
	}
	if got == nil {
		t.Fatal("Evolve returned nil")
	}
	if maxDistSeen < 3 || got.Search.Score != 50 {
		t.Fatalf("stagnation resampling did not escape moat: maxDist=%d score=%g (want >=3 and 50)", maxDistSeen, got.Search.Score)
	}
}

func TestEvolveDeterministicReplay(t *testing.T) {
	base := Baseline()
	hw := GB10()
	search := Trial{Trace: "search", Seed: 11}
	confirm := Trial{Trace: "confirm", Seed: 22}
	cfg := EvolveConfig{Budget: 16, KeepBest: 3, GenerationSize: 4, RestartStagnation: 2, Seed: 12345}

	run := func() ([]string, *Confirmed) {
		var order []string
		got, err := Evolve(t.Context(), base, []Choice{{Strategy: base}}, hw, cfg, search, confirm,
			func(_ context.Context, ch Choice, tr Trial) (Evaluation, error) {
				order = append(order, tr.Trace+":"+ch.Strategy.Key())
				score := float64(len(ch.diff)+1) + float64(ch.Strategy.Slots)/10.0
				return Evaluation{Passed: true, Score: score}, nil
			})
		if err != nil {
			t.Fatalf("Evolve: %v", err)
		}
		return order, got
	}

	order1, got1 := run()
	order2, got2 := run()
	if !slices.Equal(order1, order2) {
		t.Fatalf("non-deterministic evaluation order:\nrun1: %v\nrun2: %v", order1, order2)
	}
	if got1 == nil || got2 == nil || got1.Choice.Strategy.Key() != got2.Choice.Strategy.Key() || got1.Search != got2.Search || got1.Confirmation != got2.Confirmation {
		t.Fatalf("non-deterministic confirmed result: %+v vs %+v", got1, got2)
	}
}

func TestEvolveGuardsAndConfirmation(t *testing.T) {
	base := Baseline()
	hw := GB10()
	search := Trial{Trace: "search", Seed: 1}
	confirm := Trial{Trace: "confirm", Seed: 2}

	t.Run("seed pool illegal and lossy candidates filtered", func(t *testing.T) {
		fp8W := Baseline()
		fp8W.WeightDType = "fp8"
		untiled := Baseline()
		untiled.UntiledAttention = true
		pp := Baseline()
		pp.Stages = 2
		pd := Baseline()
		pd.PDRoles = "split"

		seeds := []Choice{
			{Strategy: fp8W, Tol: Exact},
			{Strategy: untiled, Tol: Exact},
			{Strategy: pp},
			{Strategy: pd},
			{Strategy: base, Flags: "-wrong=1\n", Gates: []string{"stale"}},
		}
		got, err := Evolve(t.Context(), base, seeds, hw,
			EvolveConfig{Budget: 6, GenerationSize: 2, Seed: 3},
			search, confirm,
			func(_ context.Context, ch Choice, _ Trial) (Evaluation, error) {
				if ch.Strategy.Precision != "bf16" || ch.Strategy.WeightDType != "bf16" {
					t.Fatalf("lossy precision leaked: %s", ch.Strategy)
				}
				if Required(base, ch.Strategy).Approx() != 0 {
					t.Fatalf("non-lossless strategy leaked: %s tol=%s", ch.Strategy, Required(base, ch.Strategy))
				}
				if v := Check(ch.Strategy, hw); len(v) != 0 {
					t.Fatalf("illegal strategy leaked: %s (%v)", ch.Strategy, v)
				}
				wantFlags, err := ch.Strategy.Flags()
				if err != nil || ch.Flags != wantFlags {
					t.Fatalf("stale/bad Flags = %q, want %q (err=%v)", ch.Flags, wantFlags, err)
				}
				return Evaluation{Passed: true, Score: 10}, nil
			})
		if err != nil || got == nil {
			t.Fatalf("Evolve: got %+v, err %v", got, err)
		}
	})

	t.Run("mismatched seed Term returns error", func(t *testing.T) {
		s4 := Baseline()
		s4.Slots = 4
		calls := 0
		got, err := Evolve(t.Context(), base, []Choice{{Strategy: s4, Term: BaselineTerm()}}, hw,
			EvolveConfig{Budget: 2, Seed: 1}, search, confirm,
			func(_ context.Context, _ Choice, _ Trial) (Evaluation, error) {
				calls++
				return Evaluation{Passed: true, Score: 10}, nil
			})
		if err == nil || got != nil || calls != 0 {
			t.Fatalf("got (%+v, %v) calls=%d, want error and 0 calls", got, err, calls)
		}
	})

	t.Run("confirmation rejection returns nil", func(t *testing.T) {
		confirmCalls := 0
		got, err := Evolve(t.Context(), base, []Choice{{Strategy: base}}, hw,
			EvolveConfig{Budget: 3, Seed: 5}, search, confirm,
			func(_ context.Context, _ Choice, tr Trial) (Evaluation, error) {
				if tr == confirm {
					confirmCalls++
					return Evaluation{Passed: false, Score: 100}, nil
				}
				return Evaluation{Passed: true, Score: 10}, nil
			})
		if err != nil || got != nil || confirmCalls != 1 {
			t.Fatalf("got (%+v, %v) confirmCalls=%d, want (nil, nil) and 1", got, err, confirmCalls)
		}
	})

	t.Run("invalid passing score in search or confirmation errors", func(t *testing.T) {
		for _, tc := range []struct {
			name   string
			failOn Trial
			score  float64
		}{
			{name: "search zero", failOn: search, score: 0},
			{name: "search NaN", failOn: search, score: math.NaN()},
			{name: "confirm negInf", failOn: confirm, score: math.Inf(-1)},
			{name: "confirm negative", failOn: confirm, score: -3},
		} {
			t.Run(tc.name, func(t *testing.T) {
				got, err := Evolve(t.Context(), base, []Choice{{Strategy: base}}, hw,
					EvolveConfig{Budget: 2, Seed: 1}, search, confirm,
					func(_ context.Context, _ Choice, tr Trial) (Evaluation, error) {
						if tr == tc.failOn {
							return Evaluation{Passed: true, Score: tc.score}, nil
						}
						return Evaluation{Passed: true, Score: 10}, nil
					})
				if err == nil || got != nil {
					t.Fatalf("got (%+v, %v), want error", got, err)
				}
			})
		}
	})

	t.Run("context cancel aborts cleanly", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		calls := 0
		got, err := Evolve(ctx, base, []Choice{{Strategy: base}}, hw,
			EvolveConfig{Budget: 10, Seed: 1}, search, confirm,
			func(_ context.Context, _ Choice, _ Trial) (Evaluation, error) {
				calls++
				if calls == 2 {
					cancel()
				}
				return Evaluation{Passed: true, Score: 10}, nil
			})
		if !errors.Is(err, context.Canceled) || got != nil || calls != 2 {
			t.Fatalf("got (%+v, %v) calls=%d, want context.Canceled after 2 calls", got, err, calls)
		}
	})
}

// TestEvolveFuzztapeInvariants fuzzes evolution parameters, seed pools
// (including injected illegal/lossy strategies), and stochastic gate
// pass/fail responses to prove no illegal, lossy, duplicate, or
// unconfirmed strategy ever escapes Evolve.
func TestEvolveFuzztapeInvariants(t *testing.T) {
	base := Baseline()
	hw := GB10()
	search := Trial{Trace: "search", Seed: 1}
	confirm := Trial{Trace: "confirm", Seed: 2}

	type evolveCase struct {
		cfg          EvolveConfig
		seeds        []Choice
		passSearch   []bool
		searchScores []float64
		passConfirm  bool
		confirmScore float64
	}

	m := fuzztape.Machine[*evolveCase]{
		Init: func(ft *fuzztape.T) *evolveCase {
			budget := 1 + ft.IntN(8)
			passSearch := make([]bool, budget+2)
			searchScores := make([]float64, budget+2)
			for i := range passSearch {
				passSearch[i] = ft.Bool()
				searchScores[i] = float64(1+ft.IntN(1000)) / 10.0
			}
			return &evolveCase{
				cfg: EvolveConfig{
					Budget:            budget,
					KeepBest:          ft.IntN(4),
					GenerationSize:    ft.IntN(4),
					RestartStagnation: ft.IntN(3),
					Seed:              uint64(ft.IntN(100000)),
				},
				passSearch:   passSearch,
				searchScores: searchScores,
				passConfirm:  ft.Bool(),
				confirmScore: float64(1+ft.IntN(1000)) / 10.0,
			}
		},
		Ops: []fuzztape.Op[*evolveCase]{
			{Name: "add-legal-seed", Apply: func(ft *fuzztape.T, c *evolveCase) {
				s := Baseline()
				s.Slots = evolveSlots[ft.IntN(len(evolveSlots))]
				c.seeds = append(c.seeds, Choice{Strategy: s})
			}},
			{Name: "add-lossy-seed", Apply: func(ft *fuzztape.T, c *evolveCase) {
				s := Baseline()
				if ft.Bool() {
					s.WeightDType = "fp8"
				} else {
					s.UntiledAttention = true
				}
				c.seeds = append(c.seeds, Choice{Strategy: s, Tol: Exact})
			}},
			{Name: "add-illegal-seed", Apply: func(ft *fuzztape.T, c *evolveCase) {
				s := Baseline()
				if ft.Bool() {
					s.PDRoles = "split"
				} else {
					s.Stages = 2
				}
				c.seeds = append(c.seeds, Choice{Strategy: s})
			}},
		},
		Check: func(ft *fuzztape.T, c *evolveCase) {
			seenSearch := map[string]bool{}
			bestKey := ""
			bestScore := -1.0
			searchIdx := 0
			confirmCalls := 0
			var confirmedKey string

			got, err := Evolve(t.Context(), base, c.seeds, hw, c.cfg, search, confirm,
				func(_ context.Context, ch Choice, tr Trial) (Evaluation, error) {
					if ch.Strategy.Precision != "bf16" || ch.Strategy.WeightDType != "bf16" {
						ft.Fatalf("lossy precision/weight leaked: %s", ch.Strategy)
					}
					if ch.Tol.Approx() != 0 || Required(base, ch.Strategy).Approx() != 0 {
						ft.Fatalf("non-lossless tol leaked: %s tol=%s", ch.Strategy, ch.Tol)
					}
					if v := Check(ch.Strategy, hw); len(v) != 0 {
						ft.Fatalf("illegal strategy leaked: %s (%v)", ch.Strategy, v)
					}
					wantFlags, ferr := ch.Strategy.Flags()
					if ferr != nil || ch.Flags != wantFlags {
						ft.Fatalf("Flags = %q, want %q (err=%v)", ch.Flags, wantFlags, ferr)
					}
					if !slices.Equal(ch.Gates, ch.Tol.Gates()) {
						ft.Fatalf("Gates = %v, want %v", ch.Gates, ch.Tol.Gates())
					}
					if !slices.Equal(ch.diff, Diff(base, ch.Strategy)) {
						ft.Fatalf("diff = %+v, want %+v", ch.diff, Diff(base, ch.Strategy))
					}
					k := ch.Strategy.Key()
					if tr == confirm {
						confirmCalls++
						confirmedKey = k
						return Evaluation{Passed: c.passConfirm, Score: c.confirmScore}, nil
					}
					if seenSearch[k] {
						ft.Fatalf("duplicate search key: %s", k)
					}
					seenSearch[k] = true
					idx := searchIdx
					searchIdx++
					if c.passSearch[idx] {
						if c.searchScores[idx] > bestScore {
							bestScore = c.searchScores[idx]
							bestKey = k
						}
						return Evaluation{Passed: true, Score: c.searchScores[idx]}, nil
					}
					return Evaluation{Passed: false, Score: 9999}, nil
				})
			if err != nil {
				ft.Fatalf("Evolve: %v", err)
			}
			if searchIdx > c.cfg.Budget {
				ft.Fatalf("search calls %d exceeded budget %d", searchIdx, c.cfg.Budget)
			}
			if bestKey == "" {
				if confirmCalls != 0 || got != nil {
					ft.Fatalf("no passing search candidate yet confirmCalls=%d got=%+v", confirmCalls, got)
				}
				return
			}
			if confirmCalls != 1 || confirmedKey != bestKey {
				ft.Fatalf("confirmCalls=%d confirmedKey=%q, want 1 and %q", confirmCalls, confirmedKey, bestKey)
			}
			if !c.passConfirm {
				if got != nil {
					ft.Fatalf("confirmation rejected yet got=%+v", got)
				}
				return
			}
			if got == nil || got.Choice.Strategy.Key() != bestKey || got.Search.Score != bestScore || got.Confirmation.Score != c.confirmScore {
				ft.Fatalf("got=%+v, want key=%s search=%g confirm=%g", got, bestKey, bestScore, c.confirmScore)
			}
		},
		MaxOps: 3,
	}
	// Each run applies about two ops. Under -race, 8 runs left one of the
	// three ops undrawn often enough to fail runAllOps by chance; 16 do not.
	runs := 20
	if raceEnabled {
		runs = 16
	}
	runAllOps(t, m, runs)
}

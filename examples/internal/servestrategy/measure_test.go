package servestrategy

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"
)

func ExampleMeasure() {
	a, b := Baseline(), Baseline()
	b.Slots = 4
	got, err := Measure(context.Background(), a, []Choice{{Strategy: a}, {Strategy: b}}, GB10(), 2,
		Trial{Trace: "search-digest", Seed: 1},
		Trial{Trace: "confirmation-digest", Seed: 2},
		func(_ context.Context, c Choice, trial Trial) (Evaluation, error) {
			// Stand in for paired gates on a fixed baseline.
			return Evaluation{Passed: true, Score: float64(12-c.Strategy.Slots) + float64(trial.Seed)}, nil
		})
	if err != nil || got == nil {
		fmt.Println("no confirmed strategy", err)
		return
	}
	fmt.Println(got.Choice.Strategy.Slots, got.Search.Score, got.Confirmation.Score)
	// Output:
	// 4 9 10
}

func TestMeasureValidation(t *testing.T) {
	base := Baseline()
	hw := GB10()
	search := Trial{Trace: "search-digest", Seed: 1}
	confirm := Trial{Trace: "confirm-digest", Seed: 2}
	noopEval := func(_ context.Context, _ Choice, _ Trial) (Evaluation, error) {
		return Evaluation{Passed: true, Score: 1}, nil
	}

	tests := []struct {
		name   string
		mutate func(b *Strategy, h *Hardware, limit *int, s, c *Trial, eval *Evaluator)
		ranked []Choice
	}{
		{
			name: "non-strict hardware",
			mutate: func(_ *Strategy, h *Hardware, _ *int, _, _ *Trial, _ *Evaluator) {
				h.Strict = false
			},
		},
		{
			name: "non-bf16 precision baseline",
			mutate: func(b *Strategy, _ *Hardware, _ *int, _, _ *Trial, _ *Evaluator) {
				b.Precision = "f32"
			},
		},
		{
			name: "fp8 precision baseline",
			mutate: func(b *Strategy, _ *Hardware, _ *int, _, _ *Trial, _ *Evaluator) {
				b.Precision = "fp8"
			},
		},
		{
			name: "fp8 weight_dtype baseline",
			mutate: func(b *Strategy, _ *Hardware, _ *int, _, _ *Trial, _ *Evaluator) {
				b.WeightDType = "fp8"
			},
			// Regression: if WeightDType guard is dropped, an fp8-weight
			// candidate against an fp8-weight baseline has Exact Required tol
			// and would slip through as lossless.
			ranked: []Choice{{Strategy: func() Strategy {
				s := Baseline()
				s.WeightDType = "fp8"
				return s
			}()}},
		},
		{
			name: "paged kv baseline",
			mutate: func(b *Strategy, _ *Hardware, _ *int, _, _ *Trial, _ *Evaluator) {
				b.KV = "paged"
			},
		},
		{
			name: "fp8 kv baseline",
			mutate: func(b *Strategy, _ *Hardware, _ *int, _, _ *Trial, _ *Evaluator) {
				b.KV = "fp8"
			},
		},
		{
			name: "illegal baseline",
			mutate: func(b *Strategy, _ *Hardware, _ *int, _, _ *Trial, _ *Evaluator) {
				b.Stages = 2
			},
		},
		{
			name: "illegal baseline pd roles on single gpu",
			mutate: func(b *Strategy, _ *Hardware, _ *int, _, _ *Trial, _ *Evaluator) {
				b.PDRoles = "split"
			},
		},
		{
			name: "zero limit",
			mutate: func(_ *Strategy, _ *Hardware, limit *int, _, _ *Trial, _ *Evaluator) {
				*limit = 0
			},
		},
		{
			name: "negative limit",
			mutate: func(_ *Strategy, _ *Hardware, limit *int, _, _ *Trial, _ *Evaluator) {
				*limit = -2
			},
		},
		{
			name: "nil evaluator",
			mutate: func(_ *Strategy, _ *Hardware, _ *int, _, _ *Trial, eval *Evaluator) {
				*eval = nil
			},
		},
		{
			name: "empty search trace",
			mutate: func(_ *Strategy, _ *Hardware, _ *int, s, _ *Trial, _ *Evaluator) {
				s.Trace = ""
			},
		},
		{
			name: "empty confirmation trace",
			mutate: func(_ *Strategy, _ *Hardware, _ *int, _, c *Trial, _ *Evaluator) {
				c.Trace = ""
			},
		},
		{
			name: "same trace different seed",
			mutate: func(_ *Strategy, _ *Hardware, _ *int, s, c *Trial, _ *Evaluator) {
				c.Trace = s.Trace
			},
		},
		{
			name: "same seed different trace",
			mutate: func(_ *Strategy, _ *Hardware, _ *int, s, c *Trial, _ *Evaluator) {
				c.Seed = s.Seed
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := base
			h := hw
			limit := 2
			s := search
			c := confirm
			calls := 0
			var eval Evaluator = func(ctx context.Context, ch Choice, tr Trial) (Evaluation, error) {
				calls++
				return noopEval(ctx, ch, tr)
			}
			tt.mutate(&b, &h, &limit, &s, &c, &eval)
			ranked := tt.ranked
			if ranked == nil {
				ranked = []Choice{{Strategy: b}}
			}
			got, err := Measure(t.Context(), b, ranked, h, limit, s, c, eval)
			if err == nil {
				t.Fatalf("Measure succeeded with %+v, want error", got)
			}
			if got != nil {
				t.Fatalf("Measure returned non-nil Confirmed %+v on error %v", got, err)
			}
			if calls != 0 {
				t.Fatalf("evaluator called %d times on invalid input, want 0", calls)
			}
		})
	}
}

func TestMeasureFilteringAndCanonicalization(t *testing.T) {
	base := Baseline()
	hw := GB10()
	search := Trial{Trace: "search", Seed: 1}
	holdout := Trial{Trace: "holdout", Seed: 2}

	f32 := Baseline()
	f32.Precision = "f32"

	fp8Prec := Baseline()
	fp8Prec.Precision = "fp8"

	fp8Weights := Baseline()
	fp8Weights.WeightDType = "fp8"

	ppStages := Baseline()
	ppStages.Stages = 2

	fp8KV := Baseline()
	fp8KV.KV = "fp8"

	// Illegal on single-GPU strict GB10, lossless (Approx()==0), and Flags() succeeds:
	// ensures Check(c.Strategy, hw) itself catches illegal candidates.
	pdSingleGPU := Baseline()
	pdSingleGPU.PDRoles = "split"

	untiled := Baseline()
	untiled.UntiledAttention = true

	slots4 := Baseline()
	slots4.Slots = 4
	slots4Flags, err := slots4.Flags()
	if err != nil {
		t.Fatalf("slots4.Flags: %v", err)
	}
	slots4Term := &Term{
		Op:  "batch",
		Arg: "slots=4,wait=0,coalesce=0",
		Kid: &Term{Op: "serve", Arg: "baseline"},
	}

	t.Run("skipped candidates never evaluated", func(t *testing.T) {
		cases := []struct {
			name   string
			choice Choice
		}{
			{name: "non-bf16 f32", choice: Choice{Strategy: f32}},
			{name: "non-bf16 fp8 precision", choice: Choice{Strategy: fp8Prec}},
			{name: "fp8 weight_dtype", choice: Choice{Strategy: fp8Weights, Tol: Exact}},
			{name: "illegal stages=2", choice: Choice{Strategy: ppStages}},
			{name: "illegal kv=fp8", choice: Choice{Strategy: fp8KV, Tol: Exact}},
			{name: "illegal pd_roles on 1 gpu", choice: Choice{Strategy: pdSingleGPU}},
			{name: "forged Exact on untiled attention", choice: Choice{Strategy: untiled, Tol: Exact}},
			{name: "explicit lossy tol", choice: Choice{Strategy: slots4, Tol: Lossy("kv")}},
			{name: "explicit form tol", choice: Choice{Strategy: slots4, Tol: Form("prefill-attention")}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				calls := 0
				got, err := Measure(t.Context(), base, []Choice{tc.choice}, hw, 1, search, holdout,
					func(_ context.Context, _ Choice, _ Trial) (Evaluation, error) {
						calls++
						return Evaluation{Passed: true, Score: 10}, nil
					})
				if err != nil {
					t.Fatalf("Measure returned error %v, want skip (nil, nil)", err)
				}
				if got != nil {
					t.Fatalf("Measure returned %+v, want nil", got)
				}
				if calls != 0 {
					t.Fatalf("evaluator called %d times, want 0", calls)
				}
			})
		}
	})

	t.Run("stale metadata regenerated before eval and on return", func(t *testing.T) {
		stale := Choice{
			Strategy: slots4,
			Term:     slots4Term,
			Tol:      Exact, // forged; Required upgrades to BatchShape -> BatchVariant
			Gates:    []string{"stale-gate"},
			Flags:    "-precision=fp8 -bogus=1\n",
			diff:     []FieldDiff{{Name: "stale", Old: "x", New: "y"}},
		}
		wantTol := BatchVariant
		wantGates := wantTol.Gates()
		wantDiff := []FieldDiff{{Name: "slots", Old: "8", New: "4"}}

		ranked := []Choice{stale}
		var seenChoices []Choice
		var seenTrials []Trial
		got, err := Measure(t.Context(), base, ranked, hw, 1, search, holdout,
			func(_ context.Context, ch Choice, tr Trial) (Evaluation, error) {
				seenChoices = append(seenChoices, ch)
				seenTrials = append(seenTrials, tr)
				if tr == search {
					return Evaluation{Passed: true, Score: 12}, nil
				}
				return Evaluation{Passed: true, Score: 11}, nil
			})
		if err != nil {
			t.Fatalf("Measure: %v", err)
		}
		if got == nil {
			t.Fatal("Measure returned nil, want confirmed choice")
		}
		if len(seenTrials) != 2 || seenTrials[0] != search || seenTrials[1] != holdout {
			t.Fatalf("trials = %v, want [%v %v]", seenTrials, search, holdout)
		}
		checkChoice := func(label string, ch Choice) {
			t.Helper()
			if ch.Tol.String() != wantTol.String() || ch.Tol.Batch != wantTol.Batch || ch.Tol.Shape != wantTol.Shape {
				t.Errorf("%s: Tol = %+v, want %+v", label, ch.Tol, wantTol)
			}
			if !slices.Equal(ch.Gates, wantGates) {
				t.Errorf("%s: Gates = %v, want %v", label, ch.Gates, wantGates)
			}
			if ch.Flags != slots4Flags {
				t.Errorf("%s: Flags = %q, want %q", label, ch.Flags, slots4Flags)
			}
			if !slices.Equal(ch.diff, wantDiff) {
				t.Errorf("%s: diff = %+v, want %+v", label, ch.diff, wantDiff)
			}
			if ch.Term != slots4Term {
				t.Errorf("%s: Term = %v, want %v", label, ch.Term, slots4Term)
			}
		}
		checkChoice("search eval", seenChoices[0])
		checkChoice("confirmation eval", seenChoices[1])
		checkChoice("Confirmed.Choice", got.Choice)

		// Caller's Choice slice element must not be mutated.
		if ranked[0].Flags != "-precision=fp8 -bogus=1\n" || !slices.Equal(ranked[0].Gates, []string{"stale-gate"}) {
			t.Errorf("caller Choice mutated: Flags=%q Gates=%v", ranked[0].Flags, ranked[0].Gates)
		}
	})

	t.Run("mismatched or ill-formed Term returns error", func(t *testing.T) {
		cases := []struct {
			name   string
			choice Choice
		}{
			{
				name: "term flattens to different strategy",
				choice: Choice{
					Strategy: slots4,
					Term:     BaselineTerm(),
				},
			},
			{
				name: "term flattens to lossy precision",
				choice: Choice{
					Strategy: base,
					Term:     &Term{Op: "precision", Arg: "fp8", Kid: &Term{Op: "serve", Arg: "baseline"}},
				},
			},
			{
				name: "term fails Flatten unknown op",
				choice: Choice{
					Strategy: base,
					Term:     &Term{Op: "bogus", Arg: "1", Kid: &Term{Op: "serve", Arg: "baseline"}},
				},
			},
			{
				name: "term fails Flatten missing serve",
				choice: Choice{
					Strategy: base,
					Term:     &Term{Op: "batch", Arg: "slots=8,wait=0,coalesce=0"},
				},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				calls := 0
				got, err := Measure(t.Context(), base, []Choice{tc.choice}, hw, 1, search, holdout,
					func(_ context.Context, _ Choice, _ Trial) (Evaluation, error) {
						calls++
						return Evaluation{Passed: true, Score: 10}, nil
					})
				if err == nil {
					t.Fatalf("Measure succeeded with %+v, want term mismatch error", got)
				}
				if got != nil {
					t.Fatalf("Measure returned non-nil Confirmed %+v on error %v", got, err)
				}
				if calls != 0 {
					t.Fatalf("evaluator called %d times on mismatched term, want 0", calls)
				}
			})
		}
	})
}

func TestMeasureConfirmation(t *testing.T) {
	a, b, c := Baseline(), Baseline(), Baseline()
	b.Slots, c.Slots = 4, 2
	search := Trial{Trace: "search", Seed: 1}
	holdout := Trial{Trace: "holdout", Seed: 2}
	for _, tt := range []struct {
		name  string
		score float64
		pass  bool
		err   bool
	}{
		{name: "pass", score: 2, pass: true},
		{name: "rejected"},
		{name: "zero", score: 0, pass: true, err: true},
		{name: "negative", score: -1, pass: true, err: true},
		{name: "posInf", score: math.Inf(1), pass: true, err: true},
		{name: "negInf", score: math.Inf(-1), pass: true, err: true},
		{name: "NaN", score: math.NaN(), pass: true, err: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			calls := 0
			got, err := Measure(t.Context(), a, []Choice{{Strategy: c, Tol: Lossy("kv")}, {Strategy: a}, {Strategy: a}, {Strategy: b}, {Strategy: c}}, GB10(), 2, search, holdout,
				func(_ context.Context, choice Choice, trial Trial) (Evaluation, error) {
					calls++
					wantSlots := []int{8, 4, 4}
					if calls > len(wantSlots) || choice.Strategy.Slots != wantSlots[calls-1] {
						t.Fatalf("call %d evaluated %d slots", calls, choice.Strategy.Slots)
					}
					if trial == holdout {
						return Evaluation{Passed: tt.pass, Score: tt.score}, nil
					}
					return Evaluation{Passed: true, Score: float64(calls)}, nil
				})
			if calls != 3 || (err != nil) != tt.err || (got != nil) != (tt.pass && !tt.err) {
				t.Fatalf("calls = %d, got %v, err %v", calls, got, err)
			}
			if got != nil && (got.Search.Score != 2 || got.Confirmation.Score != tt.score) {
				t.Fatalf("scores = search %+v confirm %+v, want 2 and %v", got.Search, got.Confirmation, tt.score)
			}
		})
	}
}

func TestMeasureSearchSemantics(t *testing.T) {
	base := Baseline()
	s4, s2, s1 := Baseline(), Baseline(), Baseline()
	s4.Slots, s2.Slots, s1.Slots = 4, 2, 1
	hw := GB10()
	search := Trial{Trace: "search", Seed: 1}
	holdout := Trial{Trace: "holdout", Seed: 2}

	t.Run("search rejection consumes limit without entering pop", func(t *testing.T) {
		var evaluated []int
		got, err := Measure(t.Context(), base, []Choice{{Strategy: s4}, {Strategy: s2}, {Strategy: s1}}, hw, 2, search, holdout,
			func(_ context.Context, ch Choice, tr Trial) (Evaluation, error) {
				if tr == search {
					evaluated = append(evaluated, ch.Strategy.Slots)
					if ch.Strategy.Slots == 4 {
						// High score on rejected candidate must not enter pop,
						// yet still consumes 1 of limit=2.
						return Evaluation{Passed: false, Score: 999}, nil
					}
					return Evaluation{Passed: true, Score: 5}, nil
				}
				if ch.Strategy.Slots != 2 {
					t.Fatalf("confirmed slots=%d, want 2", ch.Strategy.Slots)
				}
				return Evaluation{Passed: true, Score: 6}, nil
			})
		if err != nil {
			t.Fatalf("Measure: %v", err)
		}
		if got == nil || got.Choice.Strategy.Slots != 2 {
			t.Fatalf("got = %+v, want slots=2", got)
		}
		if !slices.Equal(evaluated, []int{4, 2}) {
			t.Fatalf("search evaluated slots %v, want [4 2] (s1 must not run after limit=2)", evaluated)
		}
		if got.Search.Score != 5 || got.Confirmation.Score != 6 {
			t.Fatalf("scores = search %+v confirm %+v, want 5 and 6", got.Search, got.Confirmation)
		}
	})

	t.Run("higher score wins and ties keep earlier ranked choice", func(t *testing.T) {
		for _, tc := range []struct {
			name      string
			scores    map[int]float64
			wantSlots int
		}{
			{name: "first higher", scores: map[int]float64{4: 20, 2: 10}, wantSlots: 4},
			{name: "second higher", scores: map[int]float64{4: 10, 2: 20}, wantSlots: 2},
			{name: "tie keeps earlier", scores: map[int]float64{4: 15, 2: 15}, wantSlots: 4},
		} {
			t.Run(tc.name, func(t *testing.T) {
				got, err := Measure(t.Context(), base, []Choice{{Strategy: s4}, {Strategy: s2}}, hw, 2, search, holdout,
					func(_ context.Context, ch Choice, tr Trial) (Evaluation, error) {
						if tr == holdout {
							return Evaluation{Passed: true, Score: 99}, nil
						}
						return Evaluation{Passed: true, Score: tc.scores[ch.Strategy.Slots]}, nil
					})
				if err != nil {
					t.Fatalf("Measure: %v", err)
				}
				if got == nil || got.Choice.Strategy.Slots != tc.wantSlots {
					t.Fatalf("got = %+v, want slots=%d", got, tc.wantSlots)
				}
			})
		}
	})

	t.Run("all search rejected returns nil with zero confirmation calls", func(t *testing.T) {
		confirmCalls := 0
		searchCalls := 0
		got, err := Measure(t.Context(), base, []Choice{{Strategy: base}, {Strategy: s4}}, hw, 2, search, holdout,
			func(_ context.Context, _ Choice, tr Trial) (Evaluation, error) {
				if tr == holdout {
					confirmCalls++
					return Evaluation{Passed: true, Score: 10}, nil
				}
				searchCalls++
				return Evaluation{Passed: false, Score: 100}, nil
			})
		if err != nil {
			t.Fatalf("Measure: %v", err)
		}
		if got != nil {
			t.Fatalf("got = %+v, want nil", got)
		}
		if searchCalls != 2 || confirmCalls != 0 {
			t.Fatalf("calls = search %d confirm %d, want 2 and 0", searchCalls, confirmCalls)
		}
	})

	t.Run("invalid passing scores in search return error without confirmation", func(t *testing.T) {
		badScores := []struct {
			name  string
			score float64
		}{
			{name: "zero", score: 0},
			{name: "negative", score: -1},
			{name: "posInf", score: math.Inf(1)},
			{name: "negInf", score: math.Inf(-1)},
			{name: "NaN", score: math.NaN()},
		}
		for _, tc := range badScores {
			t.Run(tc.name, func(t *testing.T) {
				confirmCalls := 0
				got, err := Measure(t.Context(), base, []Choice{{Strategy: base}}, hw, 1, search, holdout,
					func(_ context.Context, _ Choice, tr Trial) (Evaluation, error) {
						if tr == holdout {
							confirmCalls++
						}
						return Evaluation{Passed: true, Score: tc.score}, nil
					})
				if err == nil {
					t.Fatalf("Measure succeeded with %+v, want error for score %v", got, tc.score)
				}
				if got != nil {
					t.Fatalf("got = %+v, want nil on error", got)
				}
				if confirmCalls != 0 {
					t.Fatalf("confirmCalls = %d, want 0", confirmCalls)
				}
			})
		}
	})

	t.Run("evaluator errors wrap and stop", func(t *testing.T) {
		boom := errors.New("harness failed")
		for _, failOn := range []Trial{search, holdout} {
			t.Run(failOn.Trace, func(t *testing.T) {
				got, err := Measure(t.Context(), base, []Choice{{Strategy: base}}, hw, 1, search, holdout,
					func(_ context.Context, _ Choice, tr Trial) (Evaluation, error) {
						if tr == failOn {
							return Evaluation{}, boom
						}
						return Evaluation{Passed: true, Score: 10}, nil
					})
				if !errors.Is(err, boom) {
					t.Fatalf("err = %v, want wrapped %v", err, boom)
				}
				if got != nil {
					t.Fatalf("got = %+v, want nil on error", got)
				}
			})
		}
	})
}

type cancelAfterErrContext struct {
	context.Context
	remaining int
}

func (c *cancelAfterErrContext) Err() error {
	if c.remaining <= 0 {
		return context.Canceled
	}
	c.remaining--
	return nil
}

func TestMeasureContextCancel(t *testing.T) {
	base := Baseline()
	hw := GB10()
	search := Trial{Trace: "search", Seed: 1}
	holdout := Trial{Trace: "holdout", Seed: 2}

	t.Run("canceled before search eval", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		calls := 0
		got, err := Measure(ctx, base, []Choice{{Strategy: base}}, hw, 1, search, holdout,
			func(_ context.Context, _ Choice, _ Trial) (Evaluation, error) {
				calls++
				return Evaluation{Passed: true, Score: 10}, nil
			})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if got != nil || calls != 0 {
			t.Fatalf("got = %+v, calls = %d, want nil and 0", got, calls)
		}
	})

	t.Run("canceled during search eval", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		calls := 0
		got, err := Measure(ctx, base, []Choice{{Strategy: base}}, hw, 1, search, holdout,
			func(_ context.Context, _ Choice, _ Trial) (Evaluation, error) {
				calls++
				cancel()
				return Evaluation{Passed: true, Score: 10}, nil
			})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if got != nil || calls != 1 {
			t.Fatalf("got = %+v, calls = %d, want nil and 1", got, calls)
		}
	})

	t.Run("canceled before confirmation eval", func(t *testing.T) {
		// Allow the two Err checks around search eval, then cancel before confirmation eval.
		ctx := &cancelAfterErrContext{Context: t.Context(), remaining: 2}
		calls := 0
		got, err := Measure(ctx, base, []Choice{{Strategy: base}}, hw, 1, search, holdout,
			func(_ context.Context, _ Choice, tr Trial) (Evaluation, error) {
				calls++
				if tr == holdout {
					t.Fatal("confirmation eval called after context canceled")
				}
				return Evaluation{Passed: true, Score: 10}, nil
			})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if got != nil || calls != 1 {
			t.Fatalf("got = %+v, calls = %d, want nil and 1", got, calls)
		}
	})

	t.Run("canceled during confirmation eval", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		calls := 0
		got, err := Measure(ctx, base, []Choice{{Strategy: base}}, hw, 1, search, holdout,
			func(_ context.Context, _ Choice, tr Trial) (Evaluation, error) {
				calls++
				if tr == holdout {
					cancel()
				}
				return Evaluation{Passed: true, Score: 10}, nil
			})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if got != nil || calls != 2 {
			t.Fatalf("got = %+v, calls = %d, want nil and 2", got, calls)
		}
	})
}

package servestrategy

import (
	"context"
	"fmt"
	"math"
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
		})
	}
}

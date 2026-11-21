package servestrategy

import (
	"context"
	"fmt"
	"math"

	"github.com/tmc/lib/egraphcore"
)

// Trial identifies a workload and its paired-run seed. Trace identifies
// the prompt set by digest, as resolved by the evaluator.
type Trial struct {
	Trace string
	Seed  uint64
}

// Evaluation is the outcome of the evaluator's correctness and timing
// gates. A passing score is goodput at the configured latency limit.
type Evaluation struct {
	Passed bool
	Score  float64
}

// Evaluator runs the required gates against a fixed baseline. A gate
// rejection returns Passed false. An incomplete run returns an error.
type Evaluator func(context.Context, Choice, Trial) (Evaluation, error)

// Confirmed holds a strategy and its separately gated scores.
type Confirmed struct {
	Choice       Choice
	Search       Evaluation
	Confirmation Evaluation
}

// Measure evaluates up to limit distinct, executable, lossless choices
// from a Search run with strict hardware, in their existing order. It
// returns the best measured choice only if that choice passes the
// confirmation trial. Confirmation validates the winner against
// baseline only, not pairwise superiority over runner-up ties. It
// returns nil when no candidate qualifies or confirmation fails.
func Measure(ctx context.Context, baseline Strategy, ranked []Choice, hw Hardware, limit int, search, confirmation Trial, eval Evaluator) (*Confirmed, error) {
	if !hw.Strict || baseline.Precision != "bf16" || baseline.WeightDType != "bf16" || baseline.KV != "dense" || len(Check(baseline, hw)) != 0 {
		return nil, fmt.Errorf("servestrategy: measurement requires a legal dense bf16 baseline on strict hardware")
	}
	if limit < 1 || eval == nil {
		return nil, fmt.Errorf("servestrategy: need a positive trial limit and an evaluator")
	}
	if search.Trace == "" || confirmation.Trace == "" || search.Trace == confirmation.Trace || search.Seed == confirmation.Seed {
		return nil, fmt.Errorf("servestrategy: confirmation needs a distinct prompt set and seed")
	}
	pop, err := egraphcore.NewMeasuredSearch[Choice](egraphcore.MeasuredSearchConfig{Descending: true})
	if err != nil {
		return nil, err
	}
	seen := make(map[string]bool)
	for _, c := range ranked {
		if len(seen) == limit {
			break
		}
		key := c.Strategy.Key()
		c.Tol = c.Tol.Join(Required(baseline, c.Strategy)).Resolve(baseline.BatchInvariant && c.Strategy.BatchInvariant)
		if seen[key] || c.Strategy.Precision != "bf16" || c.Tol.Approx() != 0 || len(Check(c.Strategy, hw)) != 0 {
			continue
		}
		if c.Term != nil {
			s, err := Flatten(c.Term)
			if err != nil {
				return nil, fmt.Errorf("servestrategy: choice %s term disagrees with strategy: %w", key, err)
			}
			if s.Key() != key {
				return nil, fmt.Errorf("servestrategy: choice %s term disagrees with strategy: term flattens to %s", key, s.Key())
			}
		}
		c.Gates = c.Tol.Gates()
		c.Flags, err = c.Strategy.Flags()
		if err != nil {
			return nil, err
		}
		c.diff = Diff(baseline, c.Strategy)
		seen[key] = true
		got, err := measureTrial(ctx, eval, c, search)
		if err != nil {
			return nil, fmt.Errorf("search trial for %s: %w", key, err)
		}
		if got.Passed {
			if _, err := pop.Record(egraphcore.MeasuredCandidate[Choice]{ID: key, Score: got.Score, Value: c}); err != nil {
				return nil, err
			}
		}
	}
	best, ok := pop.Best()
	if !ok {
		return nil, nil
	}
	got, err := measureTrial(ctx, eval, best.Value, confirmation)
	if err != nil {
		return nil, fmt.Errorf("confirmation trial for %s: %w", best.ID, err)
	}
	if !got.Passed {
		return nil, nil
	}
	return &Confirmed{Choice: best.Value, Search: Evaluation{Passed: true, Score: best.Score}, Confirmation: got}, nil
}

func measureTrial(ctx context.Context, eval Evaluator, choice Choice, trial Trial) (Evaluation, error) {
	if err := ctx.Err(); err != nil {
		return Evaluation{}, err
	}
	got, err := eval(ctx, choice, trial)
	if err != nil {
		return Evaluation{}, err
	}
	if err := ctx.Err(); err != nil {
		return Evaluation{}, err
	}
	if got.Passed && (got.Score <= 0 || math.IsNaN(got.Score) || math.IsInf(got.Score, 0)) {
		return Evaluation{}, fmt.Errorf("invalid goodput %g from passing trial", got.Score)
	}
	return got, nil
}

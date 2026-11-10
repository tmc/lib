package continuousbatch

import (
	"fmt"
	"math"
	"slices"
	"sync/atomic"

	"github.com/tmc/lib/examples/internal/pdcost"
)

// StepPredictor predicts the time of one step. *pdcost.Evaluator and
// *pdcost.Model implement it; the Evaluator is the one cheap enough to call
// on every step.
type StepPredictor interface {
	Predict(pdcost.Composition) (pdcost.Prediction, error)
}

// StepShape is one candidate step composition. Separate runs the prompt
// rows as a prefill-only step before the decode step, so each decode row
// waits for both steps; otherwise the prompt rows join the decode step.
type StepShape struct {
	DecodeRows int  `json:"decode_rows"`
	PromptRows int  `json:"prompt_rows"`
	Separate   bool `json:"separate,omitempty"`
}

// Plan reasons.
const (
	PlanDecode      = "decode"       // no prompt work pending
	PlanSLO         = "slo"          // most prompt rows within the target
	PlanHold        = "slo_hold"     // no prompt chunk fits the target
	PlanInfeasible  = "infeasible"   // decode-only already exceeds the target
	PlanPrefillOnly = "prefill_only" // no decode rows, so no ITL constraint
	PlanOutOfHull   = "out_of_hull"  // fallback: the model was not calibrated here
)

// StepPlan is the planner's choice for one step. PredictedITLMS is the
// predicted delay between consecutive tokens of a decode row, or the
// prefill-only step time when there are no decode rows. It is zero for a
// fallback plan. Excluded counts candidates rejected because their
// composition lies outside the model's calibrated range.
type StepPlan struct {
	StepShape
	PredictedITLMS float64 `json:"predicted_itl_ms"`
	Reason         string  `json:"reason"`
	Excluded       int     `json:"excluded,omitempty"`
}

// PlannerStats counts plans, fallback plans, and excluded candidates.
type PlannerStats struct {
	Plans     uint64 `json:"plans"`
	Fallbacks uint64 `json:"fallbacks"`
	Excluded  uint64 `json:"excluded"`
}

// StepPlanner chooses each step's prompt chunk and whether prompt rows run
// mixed into the decode step or as a separate prefill step. Among the
// candidates whose predicted ITL is at most the target, it picks the one
// admitting the most prompt rows, then the lowest predicted ITL.
//
// A prediction outside the cost model's calibrated range is not trusted.
// Such candidates are excluded. When the decode-only step itself is outside
// that range, the planner falls back to a fixed mixed chunk and counts it.
//
// StepPlanner is safe for concurrent use. Use NewStepPlanner to create one.
type StepPlanner struct {
	cost     StepPredictor
	targetMS float64
	chunks   []int
	fallback int

	plans, fallbacks, excluded atomic.Uint64
}

// NewStepPlanner returns a planner for the given ITL target in
// milliseconds. Chunks lists the prompt row counts a step may carry,
// typically the shapes captured as graphs. Fallback is the prompt row
// count used when the model cannot be trusted; zero holds prompts.
func NewStepPlanner(cost StepPredictor, targetMS float64, chunks []int, fallback int) (*StepPlanner, error) {
	if cost == nil {
		return nil, fmt.Errorf("step planner: nil cost model")
	}
	if math.IsNaN(targetMS) || math.IsInf(targetMS, 0) || targetMS <= 0 {
		return nil, fmt.Errorf("step planner: invalid itl target %g", targetMS)
	}
	if len(chunks) == 0 {
		return nil, fmt.Errorf("step planner: no prompt chunks")
	}
	chunks = slices.Clone(chunks)
	slices.Sort(chunks)
	if chunks[0] <= 0 {
		return nil, fmt.Errorf("step planner: invalid prompt chunk %d", chunks[0])
	}
	if fallback < 0 {
		return nil, fmt.Errorf("step planner: invalid fallback chunk %d", fallback)
	}
	return &StepPlanner{cost: cost, targetMS: targetMS, chunks: slices.Compact(chunks), fallback: fallback}, nil
}

// Stats returns the planner's counters.
func (p *StepPlanner) Stats() PlannerStats {
	return PlannerStats{Plans: p.plans.Load(), Fallbacks: p.fallbacks.Load(), Excluded: p.excluded.Load()}
}

// Plan chooses the next step's shape for decodeRows active decode rows with
// mean context length contextTokens and pendingPrompt prompt tokens waiting.
// The same context length is used for every candidate.
func (p *StepPlanner) Plan(decodeRows, contextTokens, pendingPrompt int) (StepPlan, error) {
	if decodeRows < 0 || contextTokens < 0 || pendingPrompt < 0 || decodeRows == 0 && pendingPrompt == 0 {
		return StepPlan{}, fmt.Errorf("step planner: invalid step (decode %d, context %d, prompt %d)", decodeRows, contextTokens, pendingPrompt)
	}
	plan, err := p.plan(decodeRows, contextTokens, pendingPrompt)
	if err != nil {
		return StepPlan{}, err
	}
	p.plans.Add(1)
	p.excluded.Add(uint64(plan.Excluded))
	if plan.Reason == PlanOutOfHull {
		p.fallbacks.Add(1)
	}
	return plan, nil
}

func (p *StepPlanner) plan(decodeRows, contextTokens, pendingPrompt int) (StepPlan, error) {
	predict := func(d, rows int) (pdcost.Prediction, error) {
		pred, err := p.cost.Predict(pdcost.Composition{DecodeRows: d, PromptRows: rows, ContextTokens: contextTokens})
		if err != nil {
			return pred, fmt.Errorf("step planner: predict decode %d prompt %d: %w", d, rows, err)
		}
		return pred, nil
	}
	fallback := StepPlan{StepShape: StepShape{DecodeRows: decodeRows, PromptRows: min(p.fallback, pendingPrompt)}, Reason: PlanOutOfHull}

	var best StepPlan
	if decodeRows == 0 {
		best.Reason = PlanPrefillOnly
		for _, rows := range p.rows(pendingPrompt) {
			pred, err := predict(0, rows)
			if err != nil {
				return StepPlan{}, err
			}
			if pred.Extrapolated {
				best.Excluded++
				continue
			}
			best.StepShape = StepShape{PromptRows: rows, Separate: true}
			best.PredictedITLMS = pred.StepMS
		}
		if best.PromptRows == 0 {
			fallback.Separate = true
			fallback.Excluded = best.Excluded
			return fallback, nil
		}
		return best, nil
	}

	base, err := predict(decodeRows, 0)
	if err != nil {
		return StepPlan{}, err
	}
	if base.Extrapolated {
		return fallback, nil
	}
	best = StepPlan{StepShape: StepShape{DecodeRows: decodeRows}, PredictedITLMS: base.StepMS, Reason: PlanDecode}
	if base.StepMS > p.targetMS {
		best.Reason = PlanInfeasible
		return best, nil
	}
	if pendingPrompt == 0 {
		return best, nil
	}
	best.Reason = PlanHold
	consider := func(shape StepShape, itl float64) {
		if itl > p.targetMS || shape.PromptRows < best.PromptRows || shape.PromptRows == best.PromptRows && itl >= best.PredictedITLMS {
			return
		}
		best.StepShape, best.PredictedITLMS, best.Reason = shape, itl, PlanSLO
	}
	for _, rows := range p.rows(pendingPrompt) {
		mixed, err := predict(decodeRows, rows)
		if err != nil {
			return StepPlan{}, err
		}
		if mixed.Extrapolated {
			best.Excluded++
		} else {
			consider(StepShape{DecodeRows: decodeRows, PromptRows: rows}, mixed.StepMS)
		}
		prefill, err := predict(0, rows)
		if err != nil {
			return StepPlan{}, err
		}
		if prefill.Extrapolated {
			best.Excluded++
		} else {
			consider(StepShape{DecodeRows: decodeRows, PromptRows: rows, Separate: true}, base.StepMS+prefill.StepMS)
		}
	}
	return best, nil
}

// rows returns the distinct prompt row counts a step may carry with
// pending prompt tokens waiting, in increasing order.
func (p *StepPlanner) rows(pending int) []int {
	var rows []int
	for _, c := range p.chunks {
		rows = append(rows, min(c, pending))
		if c >= pending {
			break
		}
	}
	return rows
}

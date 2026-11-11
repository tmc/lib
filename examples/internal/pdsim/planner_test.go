package pdsim

import (
	"errors"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/pdcost"
)

func newPlanner(t *testing.T, cost continuousbatch.StepPredictor, targetMS float64) *continuousbatch.StepPlanner {
	t.Helper()
	p, err := continuousbatch.NewStepPlanner(cost, targetMS, []int{32, 64, 128, 256, 512}, 64)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// mixedPenalty prices steps with a CostModel but charges mixed steps an
// extra 0.02 ms per prompt row, as a planner's own fit might, so that it
// sometimes prefers a separate prefill step.
type mixedPenalty struct{ m *CostModel }

func (c mixedPenalty) Predict(x pdcost.Composition) (pdcost.Prediction, error) {
	p, err := c.m.Predict(x)
	if x.DecodeRows > 0 {
		p.StepMS += 0.02 * float64(x.PromptRows)
	}
	return p, err
}

// TestPlannerDrivesSteps checks that every unified step pdsim runs is the
// step the serving planner chooses for that state: an independent planner
// given each recorded state must return the recorded plan, and the step
// must carry exactly the plan's rows. A simulator that chose or trimmed
// its own steps would diverge.
func TestPlannerDrivesSteps(t *testing.T) {
	model := DefaultL4Llama1BCostModel()
	cfg := DefaultSimConfig(model, LevelGPU, 1)
	cfg.MaxBatch = 32
	cfg.Planner = newPlanner(t, mixedPenalty{model}, 40)
	var recs []StepRecord
	cfg.ObserveStep = func(r StepRecord) { recs = append(recs, r) }
	reqs := GenerateServebenchSet("plan", 1, 1, 96, UniformDist(100, 900), UniformDist(16, 64))
	// More clients than slots, so some arrived prompts wait without one.
	m := RunClosedLoop(cfg, NewStaticMixedPolicy(), reqs, 48)
	if m.Error != "" || m.NumRequests != len(reqs) {
		t.Fatalf("run: %d of %d requests, planner error %q", m.NumRequests, len(reqs), m.Error)
	}
	if m.PlannedSteps != len(recs) || int(cfg.Planner.Stats().Plans) != len(recs) {
		t.Fatalf("planned steps %d, planner plans %d, records %d", m.PlannedSteps, cfg.Planner.Stats().Plans, len(recs))
	}
	oracle := newPlanner(t, mixedPenalty{model}, 40)
	reasons := map[string]int{}
	var separate, mixed, unslotted int
	for i, r := range recs {
		if r.Waiting > 0 {
			unslotted++
		}
		if r.Plan == nil {
			t.Fatalf("step %d has no plan", i)
		}
		want, err := oracle.Plan(r.DecodeRows, r.ContextTokens, r.PendingPrompt)
		if err != nil {
			t.Fatal(err)
		}
		if *r.Plan != want {
			t.Fatalf("step %d plan %+v, planner gives %+v for decode %d context %d pending %d", i, *r.Plan, want, r.DecodeRows, r.ContextTokens, r.PendingPrompt)
		}
		if r.DecodeRows != want.DecodeRows || r.PromptRows != want.PromptRows || r.Separate != (want.Separate && want.PromptRows > 0) {
			t.Fatalf("step %d ran decode %d prompt %d separate %v, plan %+v", i, r.DecodeRows, r.PromptRows, r.Separate, want)
		}
		reasons[want.Reason]++
		if r.PromptRows > 0 && r.DecodeRows > 0 {
			if r.Separate {
				separate++
			} else {
				mixed++
			}
		}
	}
	if separate == 0 || mixed == 0 || unslotted == 0 || reasons[continuousbatch.PlanSLO] == 0 || reasons[continuousbatch.PlanPrefillOnly] == 0 {
		t.Fatalf("workload did not exercise the planner: %d separate, %d mixed, %d with unslotted prompts, reasons %v", separate, mixed, unslotted, reasons)
	}
}

// splitCost is a step predictor that makes mixed steps slow, so a planner
// runs prompt rows as a separate prefill step.
type splitCost struct{ err error }

func (c splitCost) Predict(x pdcost.Composition) (pdcost.Prediction, error) {
	if c.err != nil {
		return pdcost.Prediction{}, c.err
	}
	ms := 1.0
	if x.DecodeRows > 0 && x.PromptRows > 0 {
		ms = 100
	}
	return pdcost.Prediction{StepMS: ms}, nil
}

// TestSeparatePromptFinishesFirst checks the timing of a separate prompt
// step: its prompt's first token comes at the end of the prefill step,
// and the decode row's token after both steps.
func TestSeparatePromptFinishesFirst(t *testing.T) {
	model := DefaultL4Llama1BCostModel()
	cfg := DefaultSimConfig(model, LevelGPU, 1)
	cfg.Planner = newPlanner(t, splitCost{}, 10)
	var recs []StepRecord
	cfg.ObserveStep = func(r StepRecord) { recs = append(recs, r) }
	reqs := []RequestSpec{
		{ID: 1, PromptTokens: 8, OutputTokens: 40},
		{ID: 2, PromptTokens: 8, OutputTokens: 2, ArrivalTime: 50 * time.Millisecond},
	}
	m := RunOpenLoop(cfg, NewStaticMixedPolicy(), reqs)
	if m.Error != "" || m.NumRequests != 2 {
		t.Fatalf("run: %d requests, planner error %q", m.NumRequests, m.Error)
	}
	var b *StepRecord
	for i := range recs {
		if recs[i].Separate && recs[i].DecodeRows > 0 {
			if b != nil {
				t.Fatalf("two separate steps with decode rows: %+v and %+v", *b, recs[i])
			}
			b = &recs[i]
		}
	}
	if b == nil || b.PromptRows != 8 || b.Plan.Reason != continuousbatch.PlanSLO {
		t.Fatalf("no separate step for b: %+v", recs)
	}
	ttftA := model.StepDurationWithHistoryMS(0, 8, 1)
	ttftB := b.StartMS + model.StepDurationWithHistoryMS(0, 8, 1) - 50
	if want := Quantile([]float64{ttftA, ttftB}, 0.99); math.Abs(m.TTFTP99MS-want) > 1e-6 {
		t.Fatalf("ttft p99 %g, want %g (a %g, b %g)", m.TTFTP99MS, want, ttftA, ttftB)
	}
	// a's token in b's step waits for the prefill and then its decode.
	itl := model.StepDurationWithHistoryMS(0, 8, 1) + model.StepDurationMS(1, 0)
	if m.ITLP99MS < itl-1e-6 {
		t.Fatalf("itl p99 %g, want at least the two steps %g", m.ITLP99MS, itl)
	}
}

func TestPlannerErrors(t *testing.T) {
	model := DefaultL4Llama1BCostModel()
	reqs := GenerateServebenchSet("plan", 1, 1, 8, FixedDist(64), FixedDist(8))

	cfg := DefaultSimConfig(model, LevelGPU, 1)
	boom := errors.New("boom")
	cfg.Planner = newPlanner(t, splitCost{err: boom}, 10)
	if m := RunClosedLoop(cfg, NewStaticMixedPolicy(), reqs, 4); !strings.Contains(m.Error, "boom") || m.NumRequests != 0 {
		t.Fatalf("predictor error: %d requests, planner error %q", m.NumRequests, m.Error)
	}

	// A planner that cannot trust any prefill step and holds prompts
	// when it falls back would leave the GPU idle with work waiting.
	cfg = DefaultSimConfig(model, LevelGPU, 1)
	hold, err := continuousbatch.NewStepPlanner(model.ScaleModel("estimate", 1, 1), 40, []int{64}, 0)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Planner = hold
	if m := RunClosedLoop(cfg, NewStaticMixedPolicy(), reqs, 4); !strings.Contains(m.Error, "held") {
		t.Fatalf("holding planner: %d requests, planner error %q", m.NumRequests, m.Error)
	}

	cfg = DefaultSimConfig(model, LevelNode, 2)
	cfg.Planner = newPlanner(t, model, 10)
	if m := RunClosedLoop(cfg, NewStaticMixedPolicy(), reqs, 4); !strings.Contains(m.Error, "single-GPU") {
		t.Fatalf("multi-GPU run with planner: error %q", m.Error)
	}
}

func TestCostModelPredict(t *testing.T) {
	m := DefaultL4Llama1BCostModel()
	tests := []struct {
		name         string
		c            pdcost.Composition
		extrapolated bool
	}{
		{"mixed inside", pdcost.Composition{DecodeRows: 16, PromptRows: 256}, false},
		{"prefill inside", pdcost.Composition{PromptRows: 512}, false},
		{"step outside", pdcost.Composition{DecodeRows: 16, PromptRows: 512}, true},
		{"batch outside", pdcost.Composition{DecodeRows: 65}, true},
	}
	for _, tt := range tests {
		got, err := m.Predict(tt.c)
		if err != nil {
			t.Fatal(err)
		}
		if got.Extrapolated != tt.extrapolated || got.StepMS != m.StepDurationMS(tt.c.DecodeRows, tt.c.PromptRows) {
			t.Errorf("%s: %+v, want extrapolated %v at %g ms", tt.name, got, tt.extrapolated, m.StepDurationMS(tt.c.DecodeRows, tt.c.PromptRows))
		}
	}
	owed := m.ScaleModel("estimate", 2, 2)
	if got, err := owed.Predict(pdcost.Composition{DecodeRows: 1}); err != nil || !got.Extrapolated {
		t.Errorf("owed envelope: %+v %v, want extrapolated", got, err)
	}
	if _, err := m.Predict(pdcost.Composition{}); err == nil {
		t.Error("empty composition priced")
	}
}

package continuousbatch

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/pdcost"
)

// The synthetic cost the test model is fitted from. The oracle below
// recomputes it independently of the fit and of the planner.
//
//	decode band (1..64 rows):  host 0.3, gemm 2.0+0.15D+0.02P, attn 0.1+0.05D+0.002C
//	prefill band (0 rows):     host 0.2, gemm 1.5+0.012P,      attn 0.1+0.002C
//
// Prompt rows are calibrated to 256 in the decode band and 512 in the
// prefill band; context to 128..1024.
func oracleStepMS(d, p, c int) float64 {
	D, P, C := float64(d), float64(p), float64(c)
	if d == 0 {
		return 0.2 + 1.5 + 0.012*P + 0.1 + 0.002*C
	}
	return 0.3 + 2.0 + 0.15*D + 0.02*P + 0.1 + 0.05*D + 0.002*C
}

func oracleInHull(d, p, c int) bool {
	if c < 128 || c > 1024 {
		return false
	}
	if d == 0 {
		return p >= 64 && p <= 512
	}
	return d <= 64 && p <= 256
}

// oracleITL is the delay a decode row sees between tokens under shape.
func oracleITL(s StepShape, c int) float64 {
	if s.DecodeRows == 0 {
		return oracleStepMS(0, s.PromptRows, c)
	}
	if s.Separate {
		return oracleStepMS(s.DecodeRows, 0, c) + oracleStepMS(0, s.PromptRows, c)
	}
	return oracleStepMS(s.DecodeRows, s.PromptRows, c)
}

func syntheticCostModel(t testing.TB) *pdcost.Model {
	t.Helper()
	c := pdcost.Capture{Provenance: pdcost.Provenance{
		Kind: pdcost.MeasurementSynthetic, Commit: "synthetic", GPU: "test-gpu", Driver: "synthetic", Workload: "planner",
		Shape:   pdcost.Shape{ConfigSHA256: strings.Repeat("b", 64), Model: "tiny", DType: "bf16", Layers: 1, KVHeads: 1, HeadDim: 1, ElementBytes: 2},
		Sources: []pdcost.Source{{Path: "synthetic", SHA256: strings.Repeat("a", 64)}},
	}}
	add := func(d, p, ctx int) {
		host, gemm, attn := 0.3, 2.0+0.15*float64(d)+0.02*float64(p), 0.1+0.05*float64(d)+0.002*float64(ctx)
		if d == 0 {
			host, gemm, attn = 0.2, 1.5+0.012*float64(p), 0.1+0.002*float64(ctx)
		}
		c.Samples = append(c.Samples, pdcost.Sample{
			ID:          fmt.Sprintf("d%d-p%d-c%d", d, p, ctx),
			Composition: pdcost.Composition{DecodeRows: d, PromptRows: p, ContextTokens: ctx},
			HostMS:      host, StepMS: host + gemm + attn,
			OpMS: map[string]float64{"gemm": gemm, "attn": attn},
		})
	}
	for _, ctx := range []int{128, 512, 1024} {
		for _, d := range []int{1, 8, 16, 32, 64} {
			for _, p := range []int{0, 64, 128, 256} {
				add(d, p, ctx)
			}
		}
		for _, p := range []int{64, 128, 256, 512} {
			add(0, p, ctx)
		}
	}
	m, err := pdcost.Fit(c, []int{0, 64})
	if err != nil {
		t.Fatal(err)
	}
	return m
}

var testChunks = []int{64, 128, 256, 512}

func TestStepPlannerPlan(t *testing.T) {
	model := syntheticCostModel(t)
	tests := []struct {
		name                     string
		target                   float64
		decode, context, pending int
		want                     StepShape
		reason                   string
		excluded                 int
	}{
		{"mixed largest under target", 12, 16, 512, 1000, StepShape{16, 256, false}, PlanSLO, 1},
		{"mixed beats separate on ties", 13, 16, 512, 1000, StepShape{16, 256, false}, PlanSLO, 1},
		{"smaller chunk under tight target", 10, 16, 512, 1000, StepShape{16, 128, false}, PlanSLO, 1},
		{"separate prefill beyond mixed hull", 16, 16, 512, 1000, StepShape{16, 512, true}, PlanSLO, 1},
		{"prompt clipped to pending", 12, 16, 512, 100, StepShape{16, 100, false}, PlanSLO, 0},
		{"hold prompts", 7, 16, 512, 1000, StepShape{16, 0, false}, PlanHold, 1},
		{"decode exceeds target", 6, 16, 512, 1000, StepShape{16, 0, false}, PlanInfeasible, 0},
		{"no prompt pending", 12, 16, 512, 0, StepShape{16, 0, false}, PlanDecode, 0},
		{"prefill only", 1, 0, 512, 1000, StepShape{0, 512, true}, PlanPrefillOnly, 0},
		{"decode rows out of hull", 12, 100, 512, 1000, StepShape{100, 128, false}, PlanOutOfHull, 0},
		{"context out of hull", 12, 16, 4096, 1000, StepShape{16, 128, false}, PlanOutOfHull, 0},
		{"prefill only out of hull", 12, 0, 4096, 1000, StepShape{0, 128, true}, PlanOutOfHull, 4},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := NewStepPlanner(model, tt.target, testChunks, 128)
			if err != nil {
				t.Fatal(err)
			}
			got, err := p.Plan(tt.decode, tt.context, tt.pending)
			if err != nil {
				t.Fatal(err)
			}
			if got.StepShape != tt.want || got.Reason != tt.reason || got.Excluded != tt.excluded {
				t.Fatalf("Plan = %+v, want %+v reason %s excluded %d", got, tt.want, tt.reason, tt.excluded)
			}
			checkPlanAgainstOracle(t, got, tt.target, tt.context, tt.pending)
		})
	}
}

// checkPlanAgainstOracle checks a plan against the synthetic cost directly:
// its predicted ITL, that it holds the target, and that no calibrated
// candidate with more prompt rows also holds it.
func checkPlanAgainstOracle(t *testing.T, got StepPlan, target float64, context, pending int) {
	t.Helper()
	if got.Reason == PlanOutOfHull {
		if got.PredictedITLMS != 0 {
			t.Errorf("fallback predicted ITL = %g, want 0", got.PredictedITLMS)
		}
		return
	}
	itl := oracleITL(got.StepShape, context)
	if math.Abs(got.PredictedITLMS-itl) > 1e-6 {
		t.Errorf("predicted ITL = %g, oracle %g", got.PredictedITLMS, itl)
	}
	if got.DecodeRows == 0 || got.Reason == PlanInfeasible {
		return
	}
	if itl > target {
		t.Errorf("oracle ITL %g breaches target %g", itl, target)
	}
	for _, chunk := range testChunks {
		rows := min(chunk, pending)
		for _, sep := range []bool{false, true} {
			s := StepShape{got.DecodeRows, rows, sep}
			inHull := oracleInHull(got.DecodeRows, 0, context) && (sep && oracleInHull(0, rows, context) || !sep && oracleInHull(got.DecodeRows, rows, context))
			if inHull && rows > got.PromptRows && oracleITL(s, context) <= target {
				t.Errorf("plan %+v admits fewer rows than %+v (oracle ITL %g)", got.StepShape, s, oracleITL(s, context))
			}
		}
	}
}

// invertedPrompt predicts with the prompt-row term inverted: cost falls as
// prompt rows grow. It is the control that the oracle check catches a
// wrong cost model.
type invertedPrompt struct{}

func (invertedPrompt) Predict(c pdcost.Composition) (pdcost.Prediction, error) {
	ms := oracleStepMS(c.DecodeRows, 0, c.ContextTokens)
	if c.PromptRows > 0 {
		ms = oracleStepMS(c.DecodeRows, 512-c.PromptRows, c.ContextTokens)
	}
	return pdcost.Prediction{StepMS: ms}, nil
}

func TestStepPlannerInvertedCostBreachesTarget(t *testing.T) {
	const target = 12.0
	p, err := NewStepPlanner(invertedPrompt{}, target, testChunks, 128)
	if err != nil {
		t.Fatal(err)
	}
	got, err := p.Plan(16, 512, 1000)
	if err != nil {
		t.Fatal(err)
	}
	if got.PredictedITLMS > target {
		t.Fatalf("planner predicted ITL %g above target %g", got.PredictedITLMS, target)
	}
	if itl := oracleITL(got.StepShape, 512); itl <= target {
		t.Fatalf("inverted cost plan %+v: oracle ITL %g holds target %g; want a breach", got, itl, target)
	}
}

func TestStepPlannerStats(t *testing.T) {
	p, err := NewStepPlanner(syntheticCostModel(t), 12, testChunks, 128)
	if err != nil {
		t.Fatal(err)
	}
	for _, step := range [][3]int{{16, 512, 1000}, {100, 512, 1000}, {0, 4096, 1000}, {16, 512, 0}} {
		if _, err := p.Plan(step[0], step[1], step[2]); err != nil {
			t.Fatal(err)
		}
	}
	if got, want := p.Stats(), (PlannerStats{Plans: 4, Fallbacks: 2, Excluded: 5}); got != want {
		t.Fatalf("Stats = %+v, want %+v", got, want)
	}
}

func TestStepPlannerErrors(t *testing.T) {
	model := syntheticCostModel(t)
	for _, tt := range []struct {
		name     string
		cost     StepPredictor
		target   float64
		chunks   []int
		fallback int
	}{
		{"nil cost", nil, 12, testChunks, 0},
		{"zero target", model, 0, testChunks, 0},
		{"nan target", model, math.NaN(), testChunks, 0},
		{"no chunks", model, 12, nil, 0},
		{"zero chunk", model, 12, []int{0, 64}, 0},
		{"negative fallback", model, 12, testChunks, -1},
	} {
		if _, err := NewStepPlanner(tt.cost, tt.target, tt.chunks, tt.fallback); err == nil {
			t.Errorf("%s: NewStepPlanner succeeded", tt.name)
		}
	}
	p, err := NewStepPlanner(model, 12, testChunks, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, step := range [][3]int{{0, 512, 0}, {-1, 512, 10}, {1, -1, 10}, {1, 512, -1}} {
		if _, err := p.Plan(step[0], step[1], step[2]); err == nil {
			t.Errorf("Plan%v succeeded", step)
		}
	}
	if got := p.Stats(); got.Plans != 0 {
		t.Errorf("failed plans counted: %+v", got)
	}
}

type linearCost struct{}

func (linearCost) Predict(c pdcost.Composition) (pdcost.Prediction, error) {
	return pdcost.Prediction{StepMS: oracleStepMS(c.DecodeRows, c.PromptRows, c.ContextTokens)}, nil
}

// BenchmarkStepPlannerPlan measures one per-step decision. The model case
// revalidates the model on every Predict call; the linear case is the
// planner's own cost.
func BenchmarkStepPlannerPlan(b *testing.B) {
	model := syntheticCostModel(b)
	evaluator, err := model.Evaluator()
	if err != nil {
		b.Fatal(err)
	}
	for _, bc := range []struct {
		name string
		cost StepPredictor
	}{
		{"model", model},
		{"evaluator", evaluator},
		{"linear", linearCost{}},
	} {
		b.Run(bc.name, func(b *testing.B) {
			p, err := NewStepPlanner(bc.cost, 12, testChunks, 128)
			if err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := p.Plan(16, 512, 1000); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

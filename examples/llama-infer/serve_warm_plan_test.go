//go:build !tpu

package main

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/pdcost"
)

// warmTestTile is Llama 3.2 1B's prefill attention tile: 64 queries of
// groups of 4.
const warmTestTile = 16

// warmCostModel fits a pdcost model to a synthetic affine cost, as the
// continuousbatch planner tests do: a decode band of 1..64 rows with up to
// 256 prompt rows, and a prefill band of 64..512 prompt rows.
func warmCostModel(t testing.TB) *pdcost.Model {
	t.Helper()
	c := pdcost.Capture{Provenance: pdcost.Provenance{
		Kind: pdcost.MeasurementSynthetic, Commit: "synthetic", GPU: "test-gpu", Driver: "synthetic", Workload: "warm",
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

func warmPlanner(t testing.TB, targetMS float64) *continuousbatch.StepPlanner {
	t.Helper()
	p, err := continuousbatch.NewStepPlanner(warmCostModel(t), targetMS, []int{64, 128, 256, 512}, 64)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// warmTestLoad is a load of 1..63 decode rows at 512 tokens of context,
// half the steps with no prompt waiting and half with 600 tokens waiting.
func warmTestLoad() []serveLoadPoint {
	var load []serveLoadPoint
	for d := 1; d < 64; d++ {
		w := 1.0 / float64(d) // light load is the common case
		load = append(load, serveLoadPoint{decode: d, context: 512, weight: w}, serveLoadPoint{decode: d, context: 512, pending: 600, weight: w})
	}
	return load
}

func TestServeStepShapes(t *testing.T) {
	tests := []struct {
		name  string
		s     continuousbatch.StepShape
		tiled bool
		want  []serveShape
	}{
		{"decode", continuousbatch.StepShape{DecodeRows: 3}, true, []serveShape{{rows: 4, outputs: 4, singles: 4}}},
		{"mixed tiled", continuousbatch.StepShape{DecodeRows: 3, PromptRows: 64}, true, []serveShape{{rows: 68, outputs: 4, singles: 4, tiles: true}}}, // 3 and 4 outputs pad alike
		{"mixed tiled tail", continuousbatch.StepShape{DecodeRows: 2, PromptRows: 17}, true, []serveShape{{rows: 24, outputs: 2, singles: 4, tiles: true}, {rows: 24, outputs: 4, singles: 4, tiles: true}}},
		{"mixed untiled", continuousbatch.StepShape{DecodeRows: 2, PromptRows: 5}, false, []serveShape{{rows: 8, outputs: 2, singles: 8}, {rows: 8, outputs: 4, singles: 8}}},
		{"separate", continuousbatch.StepShape{DecodeRows: 1, PromptRows: 64, Separate: true}, true, []serveShape{{rows: 1, outputs: 1, singles: 1}, {rows: 64, tiles: true}, {rows: 64, outputs: 1, tiles: true}}},
		{"prefill only", continuousbatch.StepShape{PromptRows: 128, Separate: true}, true, []serveShape{{rows: 128, tiles: true}, {rows: 128, outputs: 1, tiles: true}}},
		{"held", continuousbatch.StepShape{}, true, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := serveStepShapes(tt.s, tt.tiled, warmTestTile); !slices.Equal(got, tt.want) {
				t.Errorf("serveStepShapes(%+v) = %+v, want %+v", tt.s, got, tt.want)
			}
		})
	}
}

func TestServeCostWarmSet(t *testing.T) {
	load := warmTestLoad()
	planner := warmPlanner(t, 12)
	all, err := serveCostWarmSet(planner, load, true, warmTestTile, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	if all.uncovered != 0 {
		t.Fatalf("unbounded budget left %g of %g load weight uncovered", all.uncovered, all.total)
	}
	// Every load point's planned step, planned again, needs only warm shapes.
	warm := make(map[serveShape]bool)
	for _, sh := range all.warm {
		warm[sh] = true
	}
	for _, lp := range load {
		plan, err := planner.Plan(lp.decode, lp.context, lp.pending)
		if err != nil {
			t.Fatal(err)
		}
		for _, sh := range serveStepShapes(plan.StepShape, true, warmTestTile) {
			if !warm[sh] {
				t.Fatalf("load point %+v plans %+v needing cold shape %+v", lp, plan.StepShape, sh)
			}
		}
	}
	// The hand-written frontier captures every shape the planner picks.
	frontier := make(map[serveShape]bool)
	for _, sh := range settingsWarmShapes(defaultPlanSnapshot(t, true), true, 64) {
		frontier[sh] = true
	}
	for _, sh := range all.warm {
		if !frontier[sh] {
			t.Errorf("planned shape %+v outside settingsWarmShapes", sh)
		}
	}
	t.Logf("cost-model warm set: %d graphs; hand-written pre-capture set: %d", len(all.warm), len(frontier))

	// A budget keeps the most-weighted shapes and reports what it drops.
	const budget = 8
	cut, err := serveCostWarmSet(planner, load, true, warmTestTile, budget)
	if err != nil {
		t.Fatal(err)
	}
	if len(cut.warm) != budget || !slices.Equal(cut.warm, all.warm[:budget]) {
		t.Fatalf("budget %d warm set %+v, want the first %d of %+v", budget, cut.warm, budget, all.warm)
	}
	for i := 1; i < len(all.warm); i++ {
		if all.weight[all.warm[i]] > all.weight[all.warm[i-1]] {
			t.Fatalf("warm set not ordered by load weight at %d", i)
		}
	}
	if cut.uncovered <= 0 || cut.uncovered >= cut.total {
		t.Fatalf("budget %d: uncovered %g of %g, want strictly between", budget, cut.uncovered, cut.total)
	}
}

// TestServeCostWarmSetFollowsCostModel is the control that the cost model
// chooses the warm set: a looser ITL target admits larger prompt chunks,
// which lay out as other shapes.
func TestServeCostWarmSetFollowsCostModel(t *testing.T) {
	load := warmTestLoad()
	tight, err := serveCostWarmSet(warmPlanner(t, 5), load, true, warmTestTile, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	loose, err := serveCostWarmSet(warmPlanner(t, 20), load, true, warmTestTile, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Equal(tight.warm, loose.warm) {
		t.Fatalf("ITL targets 5 and 20 ms chose the same %d-graph warm set", len(tight.warm))
	}
	maxRows := func(c serveWarmChoice) int {
		m := 0
		for _, sh := range c.warm {
			m = max(m, sh.rows)
		}
		return m
	}
	if maxRows(loose) <= maxRows(tight) {
		t.Errorf("widest warm shape: %d rows at 20 ms, %d at 5 ms; want wider at the looser target", maxRows(loose), maxRows(tight))
	}
}

func TestServeCostWarmSetPlan(t *testing.T) {
	c, err := serveCostWarmSet(warmPlanner(t, 12), warmTestLoad(), true, warmTestTile, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	buckets := settingsWarmShapes(defaultPlanSnapshot(t, true), true, 64)
	p, err := newServeStepPlan(planTestModel(), false, true, buckets, c.warm)
	if err != nil {
		t.Fatal(err)
	}
	for _, sh := range c.warm {
		if got := p.bucket(sh); got != "warm" {
			t.Fatalf("cost-model warm shape %+v in bucket %q", sh, got)
		}
	}
	t.Logf("plan %s: %d buckets, %d warm", p.hash, len(p.plan.Buckets), len(p.plan.WarmSet))
}

func TestServeCostWarmSetNegativeWeight(t *testing.T) {
	_, err := serveCostWarmSet(warmPlanner(t, 12), []serveLoadPoint{{decode: 1, context: 512, weight: -1}}, true, warmTestTile, 8)
	if err == nil {
		t.Fatal("negative load weight accepted")
	}
}

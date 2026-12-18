//go:build !tpu

package main

import (
	"math/rand/v2"
	"testing"

	stepplan "github.com/tmc/lib/nvidia/x/ir/plan"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

const stepPlanPrefillTile = 16 // Llama 3.2 1B's prefill attention tile

// stepPlanDescriptors returns the descriptors stepplan.LowerStep writes for
// n random steps of decode rows and one prompt chunk, under a mixed and a
// decode-then-prefill schedule. Every row's slot is below 64 and every
// token below 1000.
func stepPlanDescriptors(t *testing.T, n int) []*mega.Descriptor {
	t.Helper()
	r := rand.New(rand.NewPCG(1, 92))
	var out []*mega.Descriptor
	for _, kind := range []stepplan.ScheduleKind{stepplan.ScheduleMixed, stepplan.ScheduleSeqDecodePrefill} {
		plan, err := stepplan.LowerPlan(stepplan.PlanConfig{
			Name:      "llama-infer",
			ConfigID:  "key",
			Model:     stepplan.DefaultLlama1BModelDims(),
			Schedule:  stepplan.ScheduleSpec{Kind: kind, CUDAGraph: true},
			Placement: stepplan.PlacementSpec{Ranks: 1, TP: 1, EP: 1, DP: 1},
			Buckets:   []stepplan.BucketKey{{DecodeRows: 1, PaddedRows: 1, OutputRows: 1, SingleRows: 1}},
		})
		if err != nil {
			t.Fatal(err)
		}
		for range n {
			d, p := r.IntN(33), r.IntN(41)
			if d+p == 0 {
				d = 1
			}
			var rows []stepplan.RowDescriptor
			for i := range d {
				rows = append(rows, stepplan.RowDescriptor{Row: mega.Row{Token: 1, Pos: int32(r.IntN(4000)), Slot: int32(i), Seq: uint32(i)}, EmitOutput: true})
			}
			start := r.IntN(2000)
			for j := range p {
				rows = append(rows, stepplan.RowDescriptor{Row: mega.Row{Token: 2, Pos: int32(start + j), Slot: int32(d), Seq: uint32(d)}, IsPrompt: true, EmitOutput: j == p-1 && r.IntN(2) == 0})
			}
			outputs, singles := 0, d
			for _, row := range rows {
				if row.EmitOutput {
					outputs++
				}
			}
			if p == 1 {
				singles++
			}
			descs, _, err := stepplan.LowerStep(plan, stepplan.StepInput{
				DecodeRows: d,
				PromptRows: p,
				PaddedRows: mega.PadRows(d + p),
				OutputRows: outputs,
				SingleRows: singles,
				Tiles:      p > 1,
				Rows:       rows,
			})
			if err != nil {
				t.Fatalf("%s d=%d p=%d: %v", kind, d, p, err)
			}
			for _, sd := range descs {
				if len(sd.Rows) > 0 {
					out = append(out, &sd.Descriptor)
				}
			}
		}
	}
	return out
}

// TestStepPlanDescriptorGraphKey checks that a descriptor stepplan writes
// carries the graph key llama-infer's planner writes for the same rows, so
// that the executor's key check accepts it. TestPlanGraphKeyMatchesLayout
// ties the planner's key to the executor's own layout, and
// TestStepPlanDescriptorLayout runs stepplan's descriptors through it.
func TestStepPlanDescriptorGraphKey(t *testing.T) {
	descs := stepPlanDescriptors(t, 500)
	if len(descs) < 1000 {
		t.Fatalf("%d descriptors, want at least 1000", len(descs))
	}
	for i, d := range descs {
		sh := serveShapeOfGraphKey(servePlanGraphKey(d.Rows, len(d.Outputs), true, stepPlanPrefillTile))
		if err := checkGraphKey(d.GraphKey, sh); err != nil {
			t.Fatalf("descriptor %d (%d rows, %d outputs): %v", i, len(d.Rows), len(d.Outputs), err)
		}
		if err := checkGraphKey(d.GraphKey^1, sh); err == nil {
			t.Fatalf("descriptor %d: checkGraphKey accepted a wrong graph key", i)
		}
	}
}

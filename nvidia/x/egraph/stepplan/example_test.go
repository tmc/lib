package stepplan_test

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/egraph"
	"github.com/tmc/lib/nvidia/x/egraph/stepplan"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

func Example() {
	plan, err := stepplan.LowerPlan(stepplan.PlanConfig{
		Name:      "default-bf16",
		ConfigID:  "C01",
		Model:     stepplan.DefaultLlama1BModelDims(),
		Schedule:  stepplan.ScheduleSpec{Kind: stepplan.ScheduleMixed, PrefillChunk: 512, IdlePrefillRows: 2048, CUDAGraph: true},
		Partition: stepplan.PartitionSpec{TotalSMs: 58, DecodeSMs: 58},
		Placement: stepplan.PlacementSpec{Group: "gpu0", Ranks: 1, TP: 1, EP: 1, DP: 1},
		Buckets:   []stepplan.BucketKey{{DecodeRows: 1, PromptRows: 0, PaddedRows: 1, OutputRows: 1, SingleRows: 1}},
	})
	if err != nil {
		panic(err)
	}
	descs, ops, err := stepplan.LowerStep(plan, stepplan.StepInput{
		Epoch:      1,
		StepID:     42,
		DecodeRows: 1,
		PromptRows: 0,
		PaddedRows: 1,
		OutputRows: 1,
		SingleRows: 1,
		GraphHit:   false,
	})
	if err != nil {
		panic(err)
	}
	fmt.Printf("config=%s substeps=%d launches=%d first=%s last=%s wire_valid=%t\n",
		plan.ConfigID, len(descs), len(ops[0]), ops[0][0].Kernel, ops[0][len(ops[0])-1].Kernel, descs[0].Validate() == nil)
	// Output:
	// config=C01 substeps=1 launches=164 first=ServeEmbed last=ServeArgmax wire_valid=true
}

func ExampleLowerStep_wireDescriptorRoundTrip() {
	plan, err := stepplan.LowerPlan(stepplan.PlanConfig{
		Name:      "par-split",
		ConfigID:  "C08",
		Model:     stepplan.DefaultLlama1BModelDims(),
		Schedule:  stepplan.ScheduleSpec{Kind: stepplan.ScheduleParSplit, PrefillChunk: 512, CUDAGraph: true},
		Partition: stepplan.PartitionSpec{TotalSMs: 56, DecodeSMs: 14, PrefillSMs: 42, GreenContext: true},
		Placement: stepplan.PlacementSpec{Group: "gpu0", Ranks: 1, TP: 1, EP: 1, DP: 1},
		Buckets:   []stepplan.BucketKey{{DecodeRows: 4, PromptRows: 64, PaddedRows: 68, OutputRows: 5, SingleRows: 4, Tiles: true}},
	})
	if err != nil {
		panic(err)
	}
	descs, _, err := stepplan.LowerStep(plan, stepplan.StepInput{
		Epoch:      3,
		StepID:     7,
		NowNS:      1_000_000,
		DecodeRows: 4,
		PromptRows: 64,
		PaddedRows: 68,
		OutputRows: 5,
		SingleRows: 4,
		Tiles:      true,
		Correlate:  true,
		Theta:      stepplan.ThetaValues{StepBudgetNS: 500_000},
	})
	if err != nil {
		panic(err)
	}
	raw, err := descs[0].MarshalBinary()
	if err != nil {
		panic(err)
	}
	var decoded stepdesc.Descriptor
	if err := decoded.UnmarshalBinary(raw); err != nil {
		panic(err)
	}
	fmt.Printf("substeps=%d stream0_sms=%d stream1_sms=%d epoch=%d step=%d rows=%d\n",
		len(descs), descs[0].Partition.SMs, descs[1].Partition.SMs,
		decoded.Epoch, decoded.StepID, len(decoded.Rows))
	// Output:
	// substeps=2 stream0_sms=14 stream1_sms=42 epoch=3 step=7 rows=4
}

func ExampleSaturateAndExtract() {
	b := stepplan.NewBuilder()
	d := b.Decode(2, 2)
	p := b.Prefill(2, 0, 2)
	root := b.Mixed(d, p)

	opts := stepplan.DefaultRuleOptions()
	rules := stepplan.Rules(opts)
	sched := stepplan.DefaultSaturationSchedule(rules, 4)
	cm := stepplan.Steered{
		Cost:   stepplan.DefaultLocalCostModel(stepplan.DefaultLlama1BModelDims()),
		Policy: stepplan.Policy{Schedule: stepplan.ScheduleParSplit},
	}

	expr, _, satRes, _, err := stepplan.SaturateAndExtract(context.Background(), b.G, root, sched, egraph.SaturationOptions{
		MaxIterations: 6,
		MaxNodes:      2000,
	}, cm)
	if err != nil {
		panic(err)
	}
	m := stepplan.NewToyModel(1)
	st := stepplan.NewToyState(1, m)
	origExpr := &egraph.Expr{
		Op: "mixed",
		Children: []*egraph.Expr{
			{Op: "decode:M=2:ctx=2"},
			{Op: "prefill:req=2:start=0:len=2"},
		},
	}
	resOrig, err := stepplan.Interpret(origExpr, m, st)
	if err != nil {
		panic(err)
	}
	resExt, err := stepplan.Interpret(expr, m, st)
	if err != nil {
		panic(err)
	}
	fmt.Printf("extracted_root=%s stop=%s equiv=%t\n",
		expr.Op, satRes.StopReason, stepplan.EquivalentExec(resOrig, resExt) == nil)
	// Output:
	// extracted_root=par stop=schedule done equiv=true
}

func ExampleSteered() {
	cost := stepplan.DefaultLocalCostModel(stepplan.DefaultLlama1BModelDims())
	policy := stepplan.Policy{Schedule: stepplan.ScheduleParSplit}
	steered := stepplan.Steered{Cost: cost, Policy: policy}

	for _, op := range []string{"mixed", "par"} {
		node := egraph.NewNode(op)
		fmt.Printf("%s: estimate=%g us penalty=%g steered=%g\n",
			op, cost.NodeCost(node, nil), policy.Penalty(node), steered.NodeCost(node, nil))
	}
	// Output:
	// mixed: estimate=6 us penalty=18 steered=24
	// par: estimate=4.5 us penalty=0 steered=4.5
}

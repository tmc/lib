//go:build !tpu

package main

import (
	"fmt"

	"github.com/tmc/lib/examples/internal/servesettings"
	stepplan "github.com/tmc/lib/nvidia/x/ir/plan"
)

// A serveStepPlan is the generated step plan of a serving step: the
// stepplan.LowerPlan output for every shape the scheduler can give the
// step, with the shapes captured at startup as its warm set. It is built
// when serve.step_plan is set and changes no launch: the step still runs
// serve.cu, and the plan is consulted only to stamp each step's spans with
// the plan hash and the bucket the step fell in. With serve.step_plan off
// the step has no plan and its spans are unchanged.
type serveStepPlan struct {
	plan *stepplan.Plan
	hash string
}

// newServeStepPlan lowers the step plan of a step of model cfg under
// snapshot. buckets are the shapes the scheduler can request and warm the
// shapes captured at startup. fp8 and tiled are the step's weight dtype and
// attention layout.
func newServeStepPlan(cfg ModelConfig, fp8, tiled bool, buckets, warm []serveShape) (*serveStepPlan, error) {
	dtype := "bf16"
	if fp8 {
		dtype = "fp8"
	}
	pc := stepplan.PlanConfig{
		Name:     "llama-infer",
		ConfigID: "serve",
		Model: stepplan.ModelDims{
			Layers:       cfg.NumHiddenLayers,
			Hidden:       cfg.HiddenSize,
			Intermediate: cfg.IntermediateSize,
			Heads:        cfg.NumAttentionHeads,
			KVHeads:      cfg.NumKeyValueHeads,
			HeadDim:      cfg.HeadDim(),
			Vocab:        cfg.VocabSize,
			MaxSeqLen:    cfg.MaxSeqLen,
			DType:        dtype,
			TiledPrefill: tiled,
			Eps:          cfg.RmsNormEps,
		},
		Schedule: stepplan.ScheduleSpec{Kind: stepplan.ScheduleMixed, CUDAGraph: true},
	}
	seen := make(map[stepplan.BucketKey]bool)
	for _, sh := range buckets {
		if k := serveBucketKey(sh); !seen[k] {
			seen[k] = true
			pc.Buckets = append(pc.Buckets, k)
		}
	}
	for _, sh := range warm {
		k := serveBucketKey(sh)
		if !seen[k] {
			return nil, fmt.Errorf("step plan: warm shape %+v is not a bucket", sh)
		}
		pc.WarmSet = append(pc.WarmSet, k)
	}
	p, err := stepplan.LowerPlan(pc)
	if err != nil {
		return nil, fmt.Errorf("step plan: %w", err)
	}
	return &serveStepPlan{plan: p, hash: p.PlanHashHex()}, nil
}

// newServeStepPlanFromSnapshot lowers the step plan of a step of model
// cfg with slots KV slots under snapshot: its buckets are
// settingsWarmShapes, the shapes the scheduler can request, and its warm
// set the shapes plannedWarmShapes captures at startup.
func newServeStepPlanFromSnapshot(cfg ModelConfig, fp8, tiled bool, slots int, snapshot *servesettings.Snapshot) (*serveStepPlan, error) {
	buckets := settingsWarmShapes(snapshot, tiled, slots)
	warm, _ := plannedWarmShapes(snapshot, fp8, tiled, slots, false)
	buckets = append(buckets, warm...)
	return newServeStepPlan(cfg, fp8, tiled, buckets, warm)
}

// serveBucketKey returns the plan bucket of a step laid out as sh. The
// layout does not say which rows decode, so a step's singleton rows are
// counted as its decode rows and the rest as prompt rows; a plan looks a
// bucket up by its padded geometry, which sh states exactly.
func serveBucketKey(sh serveShape) stepplan.BucketKey {
	return stepplan.BucketKey{
		DecodeRows: sh.singles,
		PromptRows: max(0, sh.rows-sh.singles),
		PaddedRows: sh.rows,
		OutputRows: sh.outputs,
		SingleRows: sh.singles,
		Tiles:      sh.tiles,
	}
}

// Step span attributes a step plan stamps.
const (
	attrStepPlanHash   = "step.plan_hash"
	attrStepPlanBucket = "step.plan_bucket"
)

// bucket returns where a step laid out as sh falls in p: "warm" for a
// bucket captured at startup, "cold" for a bucket captured on first use,
// and "none" for a shape the plan has no bucket for.
func (p *serveStepPlan) bucket(sh serveShape) string {
	k := serveBucketKey(sh)
	if p.plan.InWarmSet(k) {
		return "warm"
	}
	if _, ok := p.plan.LookupBucket(k); ok {
		return "cold"
	}
	return "none"
}

// stamp adds p's hash and the bucket of sh to the attributes of a step
// span. A nil p adds nothing.
func (p *serveStepPlan) stamp(attrs map[string]any, sh serveShape) {
	if p == nil {
		return
	}
	attrs[attrStepPlanHash] = p.hash
	attrs[attrStepPlanBucket] = p.bucket(sh)
}

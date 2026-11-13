//go:build !tpu

package main

import (
	"reflect"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func defaultPlanSnapshot(t *testing.T, preCapture bool) *servesettings.Snapshot {
	t.Helper()
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.pre_capture_graphs": preCapture}})
	if err != nil {
		t.Fatal(err)
	}
	return m.Snapshot()
}

// planTestModel is Llama-3.2-1B's configuration.
func planTestModel() ModelConfig {
	return ModelConfig{
		HiddenSize: 2048, IntermediateSize: 8192, NumHiddenLayers: 16,
		NumAttentionHeads: 32, NumKeyValueHeads: 8, VocabSize: 128256,
		RmsNormEps: 1e-5, MaxSeqLen: 2048,
	}
}

func TestServeStepPlanDeterministic(t *testing.T) {
	buckets := []serveShape{
		{rows: 1, outputs: 1, singles: 1},
		{rows: 16, outputs: 16, singles: 16},
		{rows: 512, outputs: 1, tiles: true},
	}
	warm := buckets[:2]
	build := func(cfg ModelConfig, fp8, tiled bool, warm []serveShape) string {
		t.Helper()
		p, err := newServeStepPlan(cfg, fp8, tiled, buckets, warm)
		if err != nil {
			t.Fatal(err)
		}
		return p.hash
	}
	base := build(planTestModel(), false, true, warm)
	if again := build(planTestModel(), false, true, warm); again != base {
		t.Fatalf("same input, hashes %s and %s", base, again)
	}
	tests := []struct {
		name  string
		cfg   func(*ModelConfig)
		fp8   bool
		tiled bool
		warm  []serveShape
	}{
		{name: "hidden", cfg: func(c *ModelConfig) { c.HiddenSize = 4096 }, tiled: true, warm: warm},
		{name: "layers", cfg: func(c *ModelConfig) { c.NumHiddenLayers = 15 }, tiled: true, warm: warm},
		{name: "kv heads", cfg: func(c *ModelConfig) { c.NumKeyValueHeads = 4 }, tiled: true, warm: warm},
		{name: "eps", cfg: func(c *ModelConfig) { c.RmsNormEps = 1e-6 }, tiled: true, warm: warm},
		{name: "fp8", fp8: true, tiled: true, warm: warm},
		{name: "untiled", warm: warm},
		{name: "warm set", tiled: true, warm: warm[:1]},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := planTestModel()
			if tt.cfg != nil {
				tt.cfg(&cfg)
			}
			if got := build(cfg, tt.fp8, tt.tiled, tt.warm); got == base {
				t.Errorf("hash unchanged by %s: %s", tt.name, got)
			}
		})
	}
}

func TestServeStepPlanBuckets(t *testing.T) {
	tests := []struct {
		name     string
		snap     *servesettings.Snapshot
		fp8      bool
		tiled    bool
		wantWarm bool // every bucket captured at startup
	}{
		{"pre-capture tiled", defaultPlanSnapshot(t, true), false, true, true},
		{"pre-capture untiled", defaultPlanSnapshot(t, true), false, false, true},
		{"lazy bf16", defaultPlanSnapshot(t, false), false, true, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := newServeStepPlanFromSnapshot(planTestModel(), tt.fp8, tt.tiled, 64, tt.snap)
			if err != nil {
				t.Fatal(err)
			}
			// settingsWarmShapes covers every shape the scheduler can
			// request (TestWarmMixedShapeCoverage); each must be a bucket.
			shapes := settingsWarmShapes(tt.snap, tt.tiled, 64)
			want := "cold"
			if tt.wantWarm {
				want = "warm"
			}
			for _, sh := range shapes {
				if got := p.bucket(sh); got != want {
					t.Fatalf("shape %+v in bucket %q, want %q", sh, got, want)
				}
			}
			if got := p.bucket(serveShape{rows: 4096, outputs: 3, singles: 5}); got != "none" {
				t.Errorf("unschedulable shape in bucket %q, want none", got)
			}
			t.Logf("%d shapes, %d buckets, %d warm", len(shapes), len(p.plan.Buckets), len(p.plan.WarmSet))
		})
	}
}

func TestServeStepPlanStamp(t *testing.T) {
	sh := serveShape{rows: 1, outputs: 1, singles: 1}
	var off *serveStepPlan
	attrs := map[string]any{"step.index": 1}
	off.stamp(attrs, sh)
	if len(attrs) != 1 {
		t.Fatalf("plan off stamped %v", attrs)
	}
	on, err := newServeStepPlan(planTestModel(), false, true, []serveShape{sh}, []serveShape{sh})
	if err != nil {
		t.Fatal(err)
	}
	on.stamp(attrs, sh)
	if attrs[attrStepPlanHash] != on.plan.PlanHashHex() || attrs[attrStepPlanBucket] != "warm" {
		t.Fatalf("plan on stamped %v, want hash %s in a warm bucket", attrs, on.plan.PlanHashHex())
	}
}

func TestServeStepPlanWarmOutsideBuckets(t *testing.T) {
	a := serveShape{rows: 1, outputs: 1, singles: 1}
	b := serveShape{rows: 2, outputs: 2, singles: 2}
	if _, err := newServeStepPlan(planTestModel(), false, true, []serveShape{a}, []serveShape{b}); err == nil {
		t.Fatal("warm shape outside the buckets accepted")
	}
}

// planStepSpans builds a step's spans from a synthetic trace, as
// TestRequestTraceServingSpanPipeline does.
func planStepSpans(t *testing.T, plan *serveStepPlan, sh serveShape) []cudaotlp.Span {
	t.Helper()
	step := &serveStep{serveShared: serveShared{cfg: ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256}, layers: make([]serveLayer, 1)}, stepPlan: plan}
	tr := &iket.Trace{LocationTable: []iket.Location{{}}}
	var ranges []iket.Range
	for i, op := range step.expectedStepOps(sh) {
		if op.isGEMM {
			continue
		}
		idx := len(tr.StringTable)
		tr.StringTable = append(tr.StringTable, op.coarseStage)
		start := uint64(1000 + i*1000)
		ranges = append(ranges, iket.Range{RangeID: i, RangeNameIdx: idx, WarpLocIdxs: []int{0}, StartTs: start, EndTs: start + 100, RangeType: iket.RangePushPop})
	}
	tr.Launches = []iket.Launch{{KernelName: "llama_serve_step", Ranges: ranges}}
	spans, _, err := step.stepHierarchyToOTLP(sh, tr, &ServeStepOTLPOptions{TraceID: cudaotlp.DeterministicTraceID("plan"), SessionSpanID: cudaotlp.DeterministicSpanID("plan"), BatchRows: 1, Phase: "decode"})
	if err != nil {
		t.Fatal(err)
	}
	return spans
}

func TestServeStepPlanStepSpan(t *testing.T) {
	sh := serveShape{rows: 1, outputs: 1, singles: 1}
	plan, err := newServeStepPlan(planTestModel(), false, true, []serveShape{sh}, nil)
	if err != nil {
		t.Fatal(err)
	}
	// Each build calibrates the device clock anew; drop what that moves.
	untimed := func(spans []cudaotlp.Span) []cudaotlp.Span {
		for i := range spans {
			spans[i].Start, spans[i].End = 0, 0
			delete(spans[i].Attrs, "clock.offset_ns")
		}
		return spans
	}
	off := untimed(planStepSpans(t, nil, sh))
	on := untimed(planStepSpans(t, plan, sh))
	if len(on) != len(off) {
		t.Fatalf("plan on: %d spans, off: %d", len(on), len(off))
	}
	steps := 0
	for i := range on {
		if _, ok := off[i].Attrs[attrStepPlanHash]; ok {
			t.Errorf("plan off: span %s has %s", off[i].Name, attrStepPlanHash)
		}
		if on[i].Attrs["span_kind"] != cudaotlp.SpanKindStep {
			if !reflect.DeepEqual(on[i], off[i]) {
				t.Errorf("plan on changed span %s", on[i].Name)
			}
			continue
		}
		steps++
		if on[i].Attrs[attrStepPlanHash] != plan.hash || on[i].Attrs[attrStepPlanBucket] != "cold" {
			t.Errorf("step span plan attributes %v %v, want %s cold", on[i].Attrs[attrStepPlanHash], on[i].Attrs[attrStepPlanBucket], plan.hash)
		}
		delete(on[i].Attrs, attrStepPlanHash)
		delete(on[i].Attrs, attrStepPlanBucket)
		if !reflect.DeepEqual(on[i], off[i]) {
			t.Errorf("plan on changed step span beyond its plan attributes")
		}
	}
	if steps != 1 {
		t.Fatalf("%d step spans, want 1", steps)
	}
}

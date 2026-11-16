package plan_test

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	stepplan "github.com/tmc/lib/nvidia/x/ir/plan"
)

// costNodes holds one op of every node kind [stepplan.LocalCostModel]
// prices, with the cost the default model adds to the sum of the node's
// child costs. The values are the model's arithmetic for the default
// Llama 1B dimensions (hidden 2048, intermediate 8192, 16 layers), a 3 us
// kernel launch, an 8 us collective launch, 8000 GB/s HBM, 2500 TFLOPS, and
// 1800 GB/s NVLink. hbm is one layer's weight bytes over HBM bandwidth:
// (4*2048*2048 + 3*2048*8192) * 2 / 8e6.
const hbm = 16.777216

var costNodes = []struct {
	op    string
	local float64
}{
	{"step:M=1:P=0:ctx=1", 1},
	{"part:sms=14", 0.1},
	{"part:sms=28", 0.1},
	{"part:sms=42", 0.1},
	{"decode:M=2:ctx=2", 2*3 + hbm*1.04},
	{"decode_slot:req=3:ctx=2", 2*3 + hbm*1.02},
	{"prefill:req=2:start=0:len=4", 2*3 + hbm + 0.2147483648},
	{"serve:req=3:P=2:ctx=2", 8*3 + 2*hbm + 1.5},
	{"mixed", 2 * 3},
	{"seq", 3 * 3},
	{"par", 1.5 * 3},
	{"layer_slice:lo=0:hi=2", 2 * (hbm + 3)},
	{"layer_block", 16 * (hbm + 4*3)},
	{"moe_layer", 16 * (hbm + 5*3)},
	{"shard:axis=tp:ways=2:fusion=red.add", 0.5 * 3},
	{"shard:axis=tp:ways=2:fusion=none", 3},
	{"shard:axis=ep:ways=2:fusion=none", 3},
	{"shard:axis=ep:ways=2:fusion=red.add", 3},
	{"shard_allreduce:ways=2", 0.5 * 8},
	{"ep_dispatch:ways=2", 0.25 * 8},
	{"ep_combine:ways=2", 0.25 * 8},
	{"kvxfer:src=prefill0:dst=decode1:req=3:start=0:len=4:bytes=450000", 0.5*3 + 0.25},
	{"place:group=gpu0:tp=1:ep=1:dp=1", 0.1},
	{"collective:op=allreduce:comm=world:gen=1:rank=0:world=2:dtype=f32:count=225000:inplace=1:stream=0:token=1", 8 + 0.5},
	{"residual_add", 0.1},
}

func near(got, want float64) bool {
	return math.Abs(got-want) <= 1e-9*math.Max(1, math.Abs(want))
}

func TestLocalCostModelDefaults(t *testing.T) {
	models := []struct {
		name string
		cm   stepplan.LocalCostModel
	}{
		{"default", stepplan.DefaultLocalCostModel(stepplan.DefaultLlama1BModelDims())},
		{"default zero dims", stepplan.DefaultLocalCostModel(stepplan.ModelDims{})},
		{"zero value", stepplan.LocalCostModel{}},
	}
	children := [][]float64{nil, {1.5, 2.25}}
	for _, m := range models {
		for _, n := range costNodes {
			for _, cc := range children {
				var sum float64
				for _, c := range cc {
					sum += c
				}
				got := m.cm.NodeCost(egraph.ENode{Op: n.op}, cc)
				if want := sum + n.local; !near(got, want) {
					t.Errorf("%s: NodeCost(%s, %v) = %v, want %v", m.name, n.op, cc, got, want)
				}
			}
		}
	}
}

func TestPolicyPenalty(t *testing.T) {
	const (
		mixed   = "mixed"
		par     = "par"
		part14  = "part:sms=14"
		part28  = "part:sms=28"
		part42  = "part:sms=42"
		fusedTP = "shard:axis=tp:ways=2:fusion=red.add"
		serve   = "serve:req=3:P=2:ctx=2"
	)
	tests := []struct {
		name   string
		policy stepplan.Policy
		want   map[string]float64 // penalised ops; every other op must get 0
	}{
		{"zero", stepplan.Policy{}, nil},
		{"schedule mixed", stepplan.Policy{Schedule: stepplan.ScheduleMixed}, nil},
		{"schedule par", stepplan.Policy{Schedule: stepplan.ScheduleParSplit}, map[string]float64{mixed: 18}},
		{"schedule seq decode prefill", stepplan.Policy{Schedule: stepplan.ScheduleSeqDecodePrefill}, map[string]float64{mixed: 18, par: 7.5}},
		{"schedule seq prefill decode", stepplan.Policy{Schedule: stepplan.ScheduleSeqPrefillDecode}, map[string]float64{mixed: 18, par: 7.5}},
		{"decode sms 14", stepplan.Policy{DecodeSMs: 14}, map[string]float64{part28: 0.05, part42: 0.05}},
		{"decode sms 28", stepplan.Policy{DecodeSMs: 28}, map[string]float64{part14: 0.05, part42: 0.05}},
		{"decode sms negative", stepplan.Policy{DecodeSMs: -1}, nil},
		{"unfused tp", stepplan.Policy{UnfusedTP: true}, map[string]float64{fusedTP: 10.5}},
		{"disagg", stepplan.Policy{Disagg: true}, map[string]float64{serve: 50}},
		{
			"all",
			stepplan.Policy{Schedule: stepplan.ScheduleSeqDecodePrefill, DecodeSMs: 42, UnfusedTP: true, Disagg: true},
			map[string]float64{mixed: 18, par: 7.5, part14: 0.05, part28: 0.05, fusedTP: 10.5, serve: 50},
		},
	}
	for _, tt := range tests {
		for op := range tt.want {
			found := false
			for _, n := range costNodes {
				found = found || n.op == op
			}
			if !found {
				t.Fatalf("%s: op %q is not in costNodes", tt.name, op)
			}
		}
		for _, n := range costNodes {
			got := tt.policy.Penalty(egraph.ENode{Op: n.op})
			if want := tt.want[n.op]; got != want {
				t.Errorf("%s: Penalty(%s) = %v, want %v", tt.name, n.op, got, want)
			}
			if got < 0 {
				t.Errorf("%s: Penalty(%s) = %v, want >= 0", tt.name, n.op, got)
			}
		}
	}
}

func TestSteeredNodeCost(t *testing.T) {
	base := stepplan.DefaultLocalCostModel(stepplan.DefaultLlama1BModelDims())
	policy := stepplan.Policy{Schedule: stepplan.ScheduleSeqDecodePrefill, DecodeSMs: 14, UnfusedTP: true, Disagg: true}
	children := []float64{1.5, 2.25}
	for _, n := range costNodes {
		node := egraph.ENode{Op: n.op}
		want := base.NodeCost(node, children) + policy.Penalty(node)
		for _, cm := range []egraph.CostModel{
			stepplan.Steered{Cost: base, Policy: policy},
			&stepplan.Steered{Cost: base, Policy: policy},
			stepplan.Steered{Policy: policy}, // nil Cost is the default model
		} {
			got := cm.NodeCost(node, children)
			if got != want {
				t.Errorf("%T NodeCost(%s) = %v, want %v", cm, n.op, got, want)
			}
			if got < 3.75 {
				t.Errorf("%T NodeCost(%s) = %v, below the sum of its child costs", cm, n.op, got)
			}
		}
		if got := (stepplan.Steered{Cost: base}).NodeCost(node, children); got != base.NodeCost(node, children) {
			t.Errorf("zero Policy NodeCost(%s) = %v, want %v", n.op, got, base.NodeCost(node, children))
		}
	}
}

// exprPrice folds cm over e, pricing each child once per read.
func exprPrice(cm egraph.CostModel, e *egraph.Expr) float64 {
	costs := make([]float64, len(e.Children))
	for i, c := range e.Children {
		costs[i] = exprPrice(cm, c)
	}
	return cm.NodeCost(egraph.ENode{Op: e.Op, Data: e.Data}, costs)
}

func TestSaturateAndExtractSteered(t *testing.T) {
	const (
		decode2  = 2*3 + hbm*1.04
		decode3  = 2*3 + hbm*1.06
		prefill2 = 2*3 + hbm + 0.1073741824
	)
	small := stepplan.DefaultLlama1BModelDims()
	large := small
	large.Hidden, large.Intermediate, large.Heads, large.Layers = 8192, 28672, 64, 80

	mixed := func(b *stepplan.Builder) egraph.Id { return b.Mixed(b.Decode(2, 2), b.Prefill(2, 0, 2)) }
	mixed3 := func(b *stepplan.Builder) egraph.Id { return b.Mixed(b.Decode(3, 3), b.Prefill(2, 0, 2)) }
	block := func(b *stepplan.Builder) egraph.Id { return b.LayerBlock(b.Decode(2, 2)) }
	serve := func(b *stepplan.Builder) egraph.Id { return b.Place("prefill0", 1, 1, 1, b.Serve(3, 2, 2)) }

	const (
		parAny = "(par part:sms=%d decode:M=2:ctx=2 part:sms=%d prefill:req=2:start=0:len=2)"
		fused  = "(shard:axis=tp:ways=2:fusion=red.add decode:M=2:ctx=2)"
		split  = "(shard_allreduce:ways=2 (shard:axis=tp:ways=2:fusion=none decode:M=2:ctx=2))"
		coloc  = "(place:group=prefill0:tp=1:ep=1:dp=1 serve:req=3:P=2:ctx=2)"
		disagg = "(seq (kvxfer:src=prefill0:dst=decode1:req=3:start=0:len=2:bytes=128 (place:group=prefill0:tp=1:ep=1:dp=1 prefill:req=3:start=0:len=2)) (place:group=decode1:tp=1:ep=1:dp=1 decode_slot:req=3:ctx=2))"
	)
	tests := []struct {
		name     string
		dims     stepplan.ModelDims
		build    func(*stepplan.Builder) egraph.Id
		policy   stepplan.Policy
		want     []string // acceptable extracted expressions
		wantCost float64  // base cost of the extracted expression; 0 to skip
		steers   bool     // the plan differs from the zero Policy's
		penalty  float64  // penalty the extracted plan still carries
	}{
		{name: "no preference", dims: small, build: mixed, want: []string{fmt.Sprintf(parAny, 14, 42), fmt.Sprintf(parAny, 28, 28), fmt.Sprintf(parAny, 42, 14)}, wantCost: 1.5*3 + 0.2 + decode2 + prefill2},
		// A mixed preference adds no penalty: par stays cheaper than mixed.
		{name: "schedule mixed", dims: small, build: mixed, policy: stepplan.Policy{Schedule: stepplan.ScheduleMixed}, want: []string{fmt.Sprintf(parAny, 14, 42), fmt.Sprintf(parAny, 28, 28), fmt.Sprintf(parAny, 42, 14)}, wantCost: 1.5*3 + 0.2 + decode2 + prefill2},
		{name: "schedule par", dims: small, build: mixed, policy: stepplan.Policy{Schedule: stepplan.ScheduleParSplit}, want: []string{fmt.Sprintf(parAny, 14, 42), fmt.Sprintf(parAny, 28, 28), fmt.Sprintf(parAny, 42, 14)}, wantCost: 1.5*3 + 0.2 + decode2 + prefill2},
		{
			name: "schedule seq", dims: small, build: mixed, policy: stepplan.Policy{Schedule: stepplan.ScheduleSeqDecodePrefill},
			want: []string{
				"(seq decode:M=2:ctx=2 prefill:req=2:start=0:len=2)",
				"(seq prefill:req=2:start=0:len=2 decode:M=2:ctx=2)",
			},
			wantCost: 3*3 + decode2 + prefill2, steers: true,
		},
		{name: "decode sms 28", dims: small, build: mixed, policy: stepplan.Policy{DecodeSMs: 28}, want: []string{fmt.Sprintf(parAny, 28, 28)}, wantCost: 1.5*3 + 0.2 + decode2 + prefill2, steers: true},
		{name: "decode sms 14", dims: small, build: mixed, policy: stepplan.Policy{DecodeSMs: 14}, want: []string{fmt.Sprintf(parAny, 14, 42), fmt.Sprintf(parAny, 42, 14)}, wantCost: 1.5*3 + 0.2 + decode2 + prefill2, penalty: 0.05},
		// No rewrite applies to a three-row decode, so the penalised mixed
		// node is the only plan and its penalty must not reach the cost.
		{name: "schedule par without alternative", dims: small, build: mixed3, policy: stepplan.Policy{Schedule: stepplan.ScheduleParSplit}, want: []string{"(mixed decode:M=3:ctx=3 prefill:req=2:start=0:len=2)"}, wantCost: 2*3 + decode3 + prefill2, penalty: 18},
		{name: "fused tp", dims: small, build: block, want: []string{fused}, wantCost: 0.5*3 + decode2},
		{name: "unfused tp", dims: small, build: block, policy: stepplan.Policy{UnfusedTP: true}, want: []string{split}, wantCost: 0.5*8 + 3 + decode2, steers: true},
		{name: "colocated", dims: large, build: serve, want: []string{coloc}},
		{name: "disagg", dims: large, build: serve, policy: stepplan.Policy{Disagg: true}, want: []string{disagg}, steers: true},
	}
	rules := stepplan.Rules(stepplan.DefaultRuleOptions())
	extract := func(t *testing.T, build func(*stepplan.Builder) egraph.Id, cm egraph.CostModel) (*egraph.Expr, float64) {
		t.Helper()
		b := stepplan.NewBuilder()
		root := build(b)
		expr, cost, _, _, err := stepplan.SaturateAndExtract(context.Background(), b.G, root,
			stepplan.DefaultSaturationSchedule(rules, 4),
			egraph.SaturationOptions{MaxIterations: 6, MaxNodes: 4000}, cm)
		if err != nil {
			t.Fatal(err)
		}
		return expr, cost
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			base := stepplan.DefaultLocalCostModel(tt.dims)
			steered := stepplan.Steered{Cost: base, Policy: tt.policy}
			plain, plainCost := extract(t, tt.build, base)
			for _, cm := range []egraph.CostModel{steered, &steered} {
				expr, cost := extract(t, tt.build, cm)
				got := expr.String()
				ok := false
				for _, w := range tt.want {
					ok = ok || got == w
				}
				if !ok {
					t.Fatalf("%T extracted %s, want one of %q", cm, got, tt.want)
				}
				if changed := got != plain.String(); changed != tt.steers {
					t.Errorf("%T plan differs from unsteered plan %s: %t, want %t", cm, plain, changed, tt.steers)
				}
				if want := exprPrice(base, expr); cost != want {
					t.Errorf("%T cost = %v, want base price %v", cm, cost, want)
				}
				if tt.wantCost != 0 && !near(cost, tt.wantCost) {
					t.Errorf("%T cost = %v, want %v", cm, cost, tt.wantCost)
				}
				if pen := exprPrice(steered, expr) - cost; !near(pen, tt.penalty) {
					t.Errorf("%T extracted plan carries penalty %v, want %v", cm, pen, tt.penalty)
				}
				if tt.policy == (stepplan.Policy{}) && cost != plainCost {
					t.Errorf("%T zero Policy cost = %v, want unsteered cost %v", cm, cost, plainCost)
				}
				if tt.steers && cost < plainCost {
					t.Errorf("%T cost %v is below the unsteered minimum %v", cm, cost, plainCost)
				}
			}
		})
	}
}

// TestSteeredSharedPlan checks that a steered extraction is priced by the
// extractor's own rule where the plan shares a subexpression. Folding
// NodeCost over the expression tree would count the shared part once per
// reader and report a different number for the same plan.
func TestSteeredSharedPlan(t *testing.T) {
	build := func() (*stepplan.Builder, egraph.Id) {
		b := stepplan.NewBuilder()
		work := b.Decode(4, 128)
		for i := 0; i < 12; i++ {
			work = b.Seq(work, work)
		}
		return b, work
	}
	extract := func(cm egraph.CostModel) (*egraph.Expr, float64) {
		b, root := build()
		expr, cost, _, _, err := stepplan.SaturateAndExtract(context.Background(), b.G, root,
			stepplan.DefaultSaturationSchedule(nil, 1), egraph.SaturationOptions{MaxIterations: 1, MaxNodes: 4000}, cm)
		if err != nil {
			t.Fatal(err)
		}
		return expr, cost
	}
	base := stepplan.DefaultLocalCostModel(stepplan.ModelDims{})
	plain, plainCost := extract(base)
	steered, steeredCost := extract(stepplan.Steered{Cost: base})
	if plain.String() != steered.String() {
		t.Fatalf("zero policy changed the plan")
	}
	if steeredCost != plainCost {
		t.Errorf("zero policy: cost %v, unsteered %v", steeredCost, plainCost)
	}
	if tree := exprPrice(base, plain); tree == plainCost {
		t.Errorf("tree fold %v equals the extractor's cost: this plan does not exercise sharing", tree)
	}
}

package egraph_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/egraph"
)

// Llama-3.2-1B-Instruct widths.
const (
	llamaHidden = 2048
	llamaInter  = 8192
	llamaHeads  = 32
	llamaSplits = 4
)

type epilogueCase struct {
	name   string
	op     string // the fused operator
	build  func(g *egraph.EGraph) egraph.Id
	leaves func(rows int) map[string]egraph.EpilogueTensor
	// unfused and fused are the DRAM bytes of the two plans for rows rows
	// and intermediates of interm bytes, written out from the shapes.
	unfused, fused func(rows, interm uint64) uint64
	launches       int // kernels in the unfused plan
}

func leaf(g *egraph.EGraph, v any) egraph.Id { return g.Add(egraph.NewLeaf(v)) }

func epilogueCases() []epilogueCase {
	const H, I, P, S = llamaHidden, llamaInter, llamaHeads, llamaSplits
	return []epilogueCase{
		{
			name: "add_rmsnorm_fp8",
			op:   "fused_add_rmsnorm_fp8",
			build: func(g *egraph.EGraph) egraph.Id {
				sum := g.Add(egraph.NewNode("add", leaf(g, "h"), leaf(g, "r")))
				norm := g.Add(egraph.NewNode("rmsnorm", sum, leaf(g, "w"), leaf(g, 1e-5)))
				return g.Add(egraph.NewNode("quant_fp8", norm))
			},
			leaves: func(rows int) map[string]egraph.EpilogueTensor {
				return map[string]egraph.EpilogueTensor{
					"h": {Shape: []int{rows, H}, ElemBytes: 4},
					"r": {Shape: []int{rows, H}, ElemBytes: 4},
					"w": {Shape: []int{H}, ElemBytes: 2},
				}
			},
			// add reads h and r and writes h+r; rmsnorm reads it and w
			// and writes the intermediate; quant reads that and writes
			// codes and scales.
			unfused: func(R, i uint64) uint64 {
				return (8*R*H + 4*R*H) + (4*R*H + 2*H + i*R*H) + (i*R*H + R*H + 4*R)
			},
			// The fused kernel reads h, r and w and writes h+r, codes and scales.
			fused:    func(R, _ uint64) uint64 { return 8*R*H + 2*H + 4*R*H + R*H + 4*R },
			launches: 3,
		},
		{
			name: "swiglu_fp8",
			op:   "fused_swiglu_fp8",
			build: func(g *egraph.EGraph) egraph.Id {
				return g.Add(egraph.NewNode("quant_fp8", g.Add(egraph.NewNode("swiglu", leaf(g, "gu")))))
			},
			leaves: func(rows int) map[string]egraph.EpilogueTensor {
				return map[string]egraph.EpilogueTensor{"gu": {Shape: []int{rows, 2 * I}, ElemBytes: 4}}
			},
			unfused:  func(R, i uint64) uint64 { return (8*R*I + i*R*I) + (i*R*I + R*I + 4*R) },
			fused:    func(R, _ uint64) uint64 { return 8*R*I + R*I + 4*R },
			launches: 2,
		},
		{
			name: "attention_combine_fp8",
			op:   "fused_attention_combine_fp8",
			build: func(g *egraph.EGraph) egraph.Id {
				return g.Add(egraph.NewNode("quant_fp8", g.Add(egraph.NewNode("attention_combine", leaf(g, "p"), leaf(g, "lse")))))
			},
			leaves: func(rows int) map[string]egraph.EpilogueTensor {
				return map[string]egraph.EpilogueTensor{
					"p":   {Shape: []int{rows, S, H}, ElemBytes: 4},
					"lse": {Shape: []int{rows, S, P}, ElemBytes: 4},
				}
			},
			unfused: func(R, i uint64) uint64 {
				return (4*R*S*H + 4*R*S*P + i*R*H) + (i*R*H + R*H + 4*R)
			},
			fused:    func(R, _ uint64) uint64 { return 4*R*S*H + 4*R*S*P + R*H + 4*R },
			launches: 2,
		},
	}
}

// epiloguePlan extracts the root of c.build, saturated with rules, and
// returns its expression, cost and kernels.
func epiloguePlan(t *testing.T, c epilogueCase, rules []*egraph.Rewrite, m *cudaroofline.Model, launchNs float64, rows, interm int) (*egraph.Expr, float64, []cudaroofline.Operation) {
	t.Helper()
	g := egraph.New()
	root := c.build(g)
	if _, err := egraph.SaturateWithReport(g, rules, egraph.SaturationOptions{}); err != nil {
		t.Fatal(err)
	}
	cost, err := egraph.NewEpilogueCost(g, m, launchNs, interm, c.leaves(rows))
	if err != nil {
		t.Fatal(err)
	}
	e, ns, err := egraph.ExtractBest(g, root, cost)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := cost.Plan(e)
	if err != nil {
		t.Fatal(err)
	}
	return e, ns, plan
}

func planBytes(plan []cudaroofline.Operation) uint64 {
	var n uint64
	for _, op := range plan {
		n += op.Bytes
	}
	return n
}

// TestEpilogueFP8Extraction saturates each Llama epilogue sub-graph and
// checks that extraction picks the fused kernel on an L4 and a GB10, that
// the plans move the bytes their shapes imply, and that each cost is the
// roofline floor of those bytes plus one launch per kernel.
func TestEpilogueFP8Extraction(t *testing.T) {
	l4, err := cudaroofline.LookupDeviceCeiling("NVIDIA L4", cudaroofline.DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	gb10, err := cudaroofline.NewModel("sm_121a", cudaroofline.DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	models := map[string]*cudaroofline.Model{"L4": cudaroofline.NewModelWithCeiling(l4), "GB10": gb10}
	const launchNs = 2000
	for _, c := range epilogueCases() {
		for mname, m := range models {
			for _, rows := range []int{1, 64} {
				for _, interm := range []int{4, 2} {
					t.Run(fmt.Sprintf("%s/%s/rows%d/interm%d", c.name, mname, rows, interm), func(t *testing.T) {
						e, ns, plan := epiloguePlan(t, c, egraph.EpilogueFP8Rules(), m, launchNs, rows, interm)
						if e.Op != c.op || len(plan) != 1 {
							t.Fatalf("extracted %s (%d kernels), want %s", e, len(plan), c.op)
						}
						base, baseNs, basePlan := epiloguePlan(t, c, nil, m, launchNs, rows, interm)
						if len(basePlan) != c.launches {
							t.Fatalf("unfused %s has %d kernels, want %d", base, len(basePlan), c.launches)
						}
						R, i := uint64(rows), uint64(interm)
						if got, want := planBytes(basePlan), c.unfused(R, i); got != want {
							t.Errorf("unfused %s moves %d bytes, want %d", base, got, want)
						}
						if got, want := planBytes(plan), c.fused(R, i); got != want {
							t.Errorf("%s moves %d bytes, want %d", e, got, want)
						}
						for _, p := range []struct {
							ops []cudaroofline.Operation
							ns  float64
						}{{plan, ns}, {basePlan, baseNs}} {
							want := 0.0
							for _, op := range p.ops {
								want += float64(op.Bytes)/m.Ceiling.PeakMemoryGBps + launchNs
							}
							if diff := p.ns - want; diff > 1e-6*want || diff < -1e-6*want {
								t.Errorf("cost %g ns, want %g", p.ns, want)
							}
						}
						if ns >= baseNs {
							t.Errorf("fused cost %g ns is not below unfused %g ns", ns, baseNs)
						}
						t.Logf("%s: %d -> %d bytes (%.2fx), %.0f -> %.0f ns", c.name, planBytes(basePlan), planBytes(plan),
							float64(planBytes(basePlan))/float64(planBytes(plan)), baseNs, ns)
					})
				}
			}
		}
	}
}

func TestEpilogueCostErrors(t *testing.T) {
	gb10, err := cudaroofline.NewModel("sm_121a", cudaroofline.DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	add := epilogueCases()[0]
	for _, tc := range []struct {
		name   string
		build  func(g *egraph.EGraph)
		leaves map[string]egraph.EpilogueTensor
		model  *cudaroofline.Model
		launch float64
		interm int
		want   string
	}{
		{"unknown op", func(g *egraph.EGraph) { g.Add(egraph.NewNode("gemv", leaf(g, "h"), leaf(g, "w"))) }, add.leaves(1), gb10, 0, 4, "cannot price"},
		{"arity", func(g *egraph.EGraph) { g.Add(egraph.NewNode("quant_fp8", leaf(g, "h"), leaf(g, "r"))) }, add.leaves(1), gb10, 0, 4, "operands"},
		{"shape", func(g *egraph.EGraph) { add.build(g) }, map[string]egraph.EpilogueTensor{
			"h": {Shape: []int{1, 2048}, ElemBytes: 4}, "r": {Shape: []int{1, 1024}, ElemBytes: 4}, "w": {Shape: []int{2048}, ElemBytes: 2},
		}, gb10, 0, 4, "adds"},
		{"scalar", func(g *egraph.EGraph) { add.build(g) }, map[string]egraph.EpilogueTensor{"h": {Shape: []int{1, 2048}, ElemBytes: 4}}, gb10, 0, 4, "scalar"},
		{"odd", func(g *egraph.EGraph) { g.Add(egraph.NewNode("swiglu", leaf(g, "h"))) }, map[string]egraph.EpilogueTensor{"h": {Shape: []int{1, 7}, ElemBytes: 4}}, gb10, 0, 4, "odd"},
		{"leaf", func(g *egraph.EGraph) { add.build(g) }, map[string]egraph.EpilogueTensor{"h": {Shape: []int{1, 0}, ElemBytes: 4}}, gb10, 0, 4, "leaf h"},
		{"model", func(g *egraph.EGraph) { add.build(g) }, add.leaves(1), nil, 0, 4, "model"},
		{"launch", func(g *egraph.EGraph) { add.build(g) }, add.leaves(1), gb10, -1, 4, "launch"},
		{"interm", func(g *egraph.EGraph) { add.build(g) }, add.leaves(1), gb10, 0, 0, "intermediate"},
	} {
		g := egraph.New()
		tc.build(g)
		_, err := egraph.NewEpilogueCost(g, tc.model, tc.launch, tc.interm, tc.leaves)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: NewEpilogueCost error = %v, want one containing %q", tc.name, err, tc.want)
		}
	}
}

// TestEpilogueCostStale checks that a node added after NewEpilogueCost is
// unavailable to extraction rather than priced from missing shapes.
func TestEpilogueCostStale(t *testing.T) {
	gb10, err := cudaroofline.NewModel("sm_121a", cudaroofline.DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	c := epilogueCases()[1]
	g := egraph.New()
	c.build(g)
	cost, err := egraph.NewEpilogueCost(g, gb10, 0, 4, c.leaves(1))
	if err != nil {
		t.Fatal(err)
	}
	other := g.Add(egraph.NewNode("swiglu", leaf(g, "x")))
	if _, err := cost.Kernel(egraph.NewNode("swiglu", g.Find(leaf(g, "x")))); err == nil {
		t.Error("Kernel priced a node whose operand has no shape")
	}
	if _, err := cost.Kernel(egraph.NewLeaf("gu")); err == nil {
		t.Error("Kernel priced a leaf")
	}
	if _, _, err := egraph.ExtractBest(g, other, cost); err == nil {
		t.Error("extracted a class priced after the cost was built")
	}
}

func ExampleEpilogueFP8Rules() {
	g := egraph.New()
	x := g.Add(egraph.NewNode("add", g.Add(egraph.NewLeaf("h")), g.Add(egraph.NewLeaf("r"))))
	norm := g.Add(egraph.NewNode("rmsnorm", x, g.Add(egraph.NewLeaf("w")), g.Add(egraph.NewLeaf(1e-5))))
	root := g.Add(egraph.NewNode("quant_fp8", norm))
	egraph.Saturate(g, egraph.EpilogueFP8Rules(), 0)

	gb10, err := cudaroofline.NewModel("sm_121a", cudaroofline.DeviceResident)
	if err != nil {
		fmt.Println(err)
		return
	}
	row := egraph.EpilogueTensor{Shape: []int{1, 2048}, ElemBytes: 4}
	cost, err := egraph.NewEpilogueCost(g, gb10, 2000, 4, map[string]egraph.EpilogueTensor{
		"h": row, "r": row, "w": {Shape: []int{2048}, ElemBytes: 2},
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	best, _, err := egraph.ExtractBest(g, root, cost)
	if err != nil {
		fmt.Println(err)
		return
	}
	plan, err := cost.Plan(best)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(best)
	fmt.Println(plan[0].Name, plan[0].Bytes)
	// Output:
	// (fused_add_rmsnorm_fp8 h r w 1e-05)
	// fused_add_rmsnorm_fp8 30724
}

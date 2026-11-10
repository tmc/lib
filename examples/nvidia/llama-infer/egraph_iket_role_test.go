package main

import (
	"fmt"
	"maps"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/spanschema"
)

// TestEgraphIKETRoles checks that every kernel and stage span of a traced
// decode step has a registered kernel.role and a span name built from the
// plan's fused ops, while kernel.name keeps the generated name.
func TestEgraphIKETRoles(t *testing.T) {
	roles := spanschema.KernelRoles()
	for _, tt := range []struct {
		target string
		opt    egraphOptions
		want   []string // span names, each at least once
	}{
		{"L4", egraphOptions{}, []string{"egraph.norm", "egraph.qkv", "egraph.rope_kv", "egraph.attention", "egraph.attn_combine",
			"egraph.o_proj+residual+norm", "egraph.gate_up+swiglu", "egraph.down+residual+norm", "egraph.lm_head"}},
		{"GB10", egraphOptions{}, []string{"egraph.qkv", "egraph.o_proj+residual+norm", "egraph.gate_up+swiglu", "egraph.down+residual+norm", "egraph.lm_head"}},
		{"GB10", egraphOptions{Mega: true}, []string{"egraph.norm", "egraph.qkv", "egraph.mega.o_proj+gate_up+down", "egraph.lm_head",
			"egraph.stage.o_proj+residual+norm", "egraph.stage.gate_up+swiglu", "egraph.stage.down+residual+norm"}},
		{"sm_100a", egraphOptions{}, []string{"egraph.norm", "egraph.qkv", "egraph.cast", "egraph.o_proj+residual", "egraph.gate_up", "egraph.swiglu",
			"egraph.down+residual", "egraph.lm_head"}},
	} {
		t.Run(fmt.Sprintf("%s/mega=%v", tt.target, tt.opt.Mega), func(t *testing.T) {
			cfg := llama32_1B
			opt := tt.opt
			opt.Profile, opt.Attn, opt.AttnSplits, opt.IKET = mustProfile(t, tt.target), true, -1, true
			eg := newBoundIKETDecoder(t, &cfg, opt)
			ik := eg.ik
			ik.traceID = egraphSpanID("test", "trace", 0)
			ts, err := ik.timings(eg, fakeStepBuffers(t, eg, func(i int) uint64 { return 3000 }))
			if err != nil {
				t.Fatal(err)
			}
			names := make(map[string]int)
			byRole := make(map[string]int)
			for _, s := range ik.spans(eg, 0, 9, ts) {
				kind := s.Attrs["span_kind"]
				if kind != cudaotlp.SpanKindKernel && kind != cudaotlp.SpanKindIKETStage {
					continue
				}
				role, _ := s.Attrs["kernel.role"].(string)
				if !slices.Contains(roles, role) {
					t.Errorf("%s (%v): kernel.role %q is not registered", s.Name, s.Attrs["kernel.name"], role)
				}
				if gen, _ := s.Attrs["kernel.name"].(string); gen == "" || strings.HasPrefix(gen, "egraph.") {
					t.Errorf("%s: kernel.name %q, want the generated name", s.Name, gen)
				}
				names[s.Name]++
				byRole[role]++
			}
			for _, n := range tt.want {
				if names[n] == 0 {
					t.Errorf("no span named %s; have %v", n, slices.Sorted(maps.Keys(names)))
				}
			}
			t.Logf("roles: %v", byRole)
		})
	}
}

// TestEgraphPlanKernelRoles checks that every kernel of the decode plans
// has a role, with and without a qkv bias and cross-layer fusion, whose
// steps -egraph-iket does not trace.
func TestEgraphPlanKernelRoles(t *testing.T) {
	for _, tt := range []struct {
		target      string
		bias, cross bool
	}{{"GB10", true, false}, {"L4", true, false}, {"GB10", false, true}, {"sm_100a", true, false}} {
		plans, err := buildEgraphPlans(&llama32_1B, tt.bias, egraphOptions{Profile: mustProfile(t, tt.target), Attn: true, AttnSplits: -1, CrossLayer: tt.cross})
		if err != nil {
			t.Fatal(err)
		}
		if tt.cross && plans.cross == nil {
			t.Fatalf("%s: no cross-layer plan", tt.target)
		}
		eg := &egraphDecoder{plans: plans}
		var names []string
		for _, p := range eg.planList() {
			for _, k := range p.Kernels {
				r, err := planKernelRole(k)
				if err != nil {
					t.Errorf("%s bias=%v cross=%v plan %s: %v", tt.target, tt.bias, tt.cross, p.Name, err)
				}
				names = append(names, r.name())
			}
		}
		if tt.bias && !slices.Contains(names, "egraph.qkv+bias") {
			t.Errorf("%s with a qkv bias: no egraph.qkv+bias in %v", tt.target, names)
		}
	}
}

// TestEgraphPlanKernelRoleUnknown checks that a gemm over a weight the
// role table lacks, and a kernel of no known kind, have no role.
func TestEgraphPlanKernelRoleUnknown(t *testing.T) {
	for _, k := range []cudalower.PlanKernel{
		{GEMM: &cudalower.SkinnyGEMM{}, Args: []string{"x", "w_router", "out"}, ChosenENode: "gemm"},
		{TopK: &cudalower.RowTopK{}, ChosenENode: "topk"},
		{Row: &cudalower.RowKernel{}, ChosenENode: "map", Args: []string{"x", "out"}, FusedMembers: []string{"map:fn:(exp $0)"}},
	} {
		if r, err := planKernelRole(k); err == nil {
			t.Errorf("%s over %v: role %+v, want an error", k.ChosenENode, k.Args, r)
		}
	}
}

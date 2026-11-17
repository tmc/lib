package main

import (
	"fmt"
	"slices"
	"strings"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

// egraphWeightRoles maps the projection weights the decode terms read
// (examples/internal/llamaegraph) to the kernel.role of the GEMM that reads
// them, the vocabulary of [spanschema.KernelRoles].
var egraphWeightRoles = map[string]string{
	"w_qkv":   "qkv",
	"w_o":     "o_proj",
	"w_gu":    "gate_up",
	"w_down":  "down",
	"lm_head": "lm_head",
}

// An egraphRole is what a generated kernel does: its kernel.role, and the
// operations it performs, the role's first and then the epilogues fused
// into it, as a span name such as egraph.o_proj+residual+norm says.
type egraphRole struct {
	role string
	ops  []string
}

// name returns r's span name.
func (r egraphRole) name() string { return "egraph." + strings.Join(r.ops, "+") }

// egraphNormWeights are the RMSNorm weights the decode terms read.
var egraphNormWeights = []string{"norm", "ffn_norm", "next_norm"}

// planKernelRole returns the role of plan kernel k, from the plan's
// metadata: a GEMM's role is that of the weight it reads, and its fused
// members add the epilogues it absorbed, a SwiGLU (silu), an add (the
// residual of o_proj and down, the bias of qkv) and an RMSNorm (rsqrt). A
// row kernel is a swiglu if it computes a silu, a norm if it computes an
// rsqrt or reads a norm weight, and a cast if it computes nothing: a
// cross-layer plan's row kernels list no members, and the BF16 copy of
// the attention output a tcgen05 o_proj reads is a member "t:attn".
func planKernelRole(k cudalower.PlanKernel) (egraphRole, error) {
	var r egraphRole
	add := func(op string) {
		if !slices.Contains(r.ops, op) {
			r.ops = append(r.ops, op)
		}
	}
	has := func(sub string) bool {
		return slices.ContainsFunc(k.FusedMembers, func(m string) bool { return strings.Contains(m, sub) })
	}
	switch {
	case k.GEMM != nil || k.Tile != nil || k.MMA != nil || k.UMMA != nil:
		for _, a := range k.Args {
			if role, ok := egraphWeightRoles[a]; ok {
				r.role = role
				break
			}
		}
		if r.role == "" {
			return r, fmt.Errorf("e-graph gemm over %v reads no known weight", k.Args)
		}
		add(r.role)
		for _, m := range k.FusedMembers {
			switch {
			case strings.Contains(m, "silu"):
				add("swiglu")
			case strings.Contains(m, "(add $0 $1)") && r.role == "qkv":
				add("bias")
			case strings.Contains(m, "(add $0 $1)"):
				add("residual")
			case strings.Contains(m, "rsqrt"):
				add("norm")
			}
		}
		return r, nil
	case k.Quant != nil:
		r.role = "cast"
	case k.Row == nil:
		return r, fmt.Errorf("e-graph kernel %s with members %v has no role", k.ChosenENode, k.FusedMembers)
	case has("silu"):
		r.role = "swiglu"
	case has("rsqrt") || slices.ContainsFunc(k.Args, func(a string) bool { return slices.Contains(egraphNormWeights, a) }):
		r.role = "norm"
	case !has("fn:") && !has("reduce"):
		r.role = "cast"
	default:
		return r, fmt.Errorf("e-graph row kernel %s with members %v has no role", k.ChosenENode, k.FusedMembers)
	}
	add(r.role)
	return r, nil
}

// launchRoles returns the role of launch l and, for a megakernel, of each
// of its stages. A megakernel of one stage has that stage's role; one of
// several is a megakernel, named for its stages' roles. The generated
// attention kernels belong to no plan: they are rope (which also appends
// to the KV cache), attention and attn_combine.
func (eg *egraphDecoder) launchRoles(l egraphStepLaunch) (egraphRole, []egraphRole, error) {
	if l.plan == nil {
		switch baseName(l.name) {
		case eg.plans.rope.Name:
			return egraphRole{role: "rope", ops: []string{"rope_kv"}}, nil, nil
		case eg.plans.sdpa.Name:
			return egraphRole{role: "attention", ops: []string{"attention"}}, nil, nil
		case eg.plans.sdpa.Name + "_combine":
			return egraphRole{role: "attn_combine", ops: []string{"attn_combine"}}, nil, nil
		}
		return egraphRole{}, nil, fmt.Errorf("e-graph launch %s belongs to no plan and is no attention kernel", l.name)
	}
	m, ok := eg.megas[l.plan]
	if !ok {
		if l.kern == nil {
			return egraphRole{}, nil, fmt.Errorf("e-graph launch %s has no plan kernel", l.name)
		}
		r, err := planKernelRole(*l.kern)
		return r, nil, err
	}
	var stages []egraphRole
	var roles []string
	for _, st := range m.Stages {
		r, err := planKernelRole(st.Kernel)
		if err != nil {
			return egraphRole{}, nil, fmt.Errorf("megakernel %s stage %s: %w", m.Name, st.Name, err)
		}
		stages = append(stages, r)
		roles = append(roles, r.role)
	}
	if len(stages) == 1 {
		return stages[0], stages, nil
	}
	return egraphRole{role: "megakernel", ops: []string{"mega." + strings.Join(roles, "+")}}, stages, nil
}

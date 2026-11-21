package sass

import (
	"fmt"
	"maps"
	"strings"
)

// PublishIssue identifies a possible single-thread publication of preceding
// CTA writes. Whether the atomic is a publication is a kernel contract and
// cannot be determined from its opcode.
type PublishIssue struct {
	Address uint64
	Opcode  string
}

// CheckPublish finds leader atomics preceded by a global fence but missing
// the store, whole-CTA barrier, fence ordering. It follows forward branches
// with predicates determined by threadIdx.x. Calls, loops, and unknown
// predicates are outside its scope.
// A zero block shape checks the leader predicate against the architectural
// range of threadIdx.x without asserting that the launch had multiple threads.
func CheckPublish(fn *Function, block [3]int) ([]PublishIssue, error) {
	if block[1] > 1 || block[2] > 1 || block[0] == 1 {
		return nil, nil
	}
	limit := block[0]
	if limit == 0 {
		limit = 1024
	}
	if limit < 2 || limit > 1024 {
		return nil, nil
	}

	if fn == nil {
		return nil, fmt.Errorf("check publish: nil function")
	}
	var fence, atomic bool
	for _, inst := range fn.Instructions {
		switch BaseOpcode(inst.Opcode) {
		case "MEMBAR":
			fence = fence || publishFence(inst)
		case "ATOMG", "REDG":
			atomic = true
		}
	}
	if !fence || !atomic {
		return nil, nil
	}
	g, err := NewCFG(fn)
	if err != nil {
		return nil, err
	}
	if g.IsDegenerate {
		return nil, ErrDegenerate
	}
	flow, err := newSymFlow(g)
	if err != nil {
		return nil, err
	}
	edges := make([][]FlowEdge, len(g.Blocks))
	for _, edge := range g.Edges {
		edges[edge.From] = append(edges[edge.From], edge)
	}

	// Propagate the set of threadIdx.x values down forward control flow.
	// Process joins after all predecessors. A barrier counts as whole CTA
	// only when all thread indices execute it.
	active := make([][]int, len(g.Blocks))
	for tid := range limit {
		active[0] = append(active[0], tid)
	}
	predicates := make([]map[string]pcond, len(g.Blocks))
	var state publishState
	var issues []PublishIssue
	for b := range active {
		tids := active[b]
		if len(tids) == 0 {
			continue
		}
		for _, edge := range edges[b] {
			if edge.Kind == Call || edge.To <= b {
				return nil, nil
			}
		}
		known := true
		transferred := false
		ctx := &instCtx{st: flow.in[b].clone(), conds: maps.Clone(predicates[b]), guarded: make(map[Register]guardedVal)}
		if ctx.conds == nil {
			ctx.conds = make(map[string]pcond)
		}
		evaluate := func(i int, inst Instruction, c *instCtx) {
			if !known {
				return
			}
			op := BaseOpcode(inst.Opcode)
			class, _ := Classify(inst.Opcode)
			control := op == "BRA" || op == "JMP" || op == "EXIT"
			if class.Branch && !control && op != "BSSY" && op != "BSYNC" {
				known = false
				return
			}
			if control && i != len(g.Blocks[b].Instructions)-1 {
				known = false
				return
			}
			if (op == "BRA" || op == "JMP") && len(splitOperands(inst.Operands)) != 1 {
				known = false
				return
			}
			_, barrier := ctaBarrier(inst)
			if !control && !barrier && op != "STG" && op != "ATOMG" && op != "REDG" && !publishFence(inst) {
				return
			}
			cond, ok := c.guardCond(inst.Predicate)
			if !ok {
				known = false
				return
			}
			n := 0
			leader := false
			for _, tid := range tids {
				runs, ok := cond.eval(int64(tid))
				if !ok {
					known = false
					return
				}
				if runs {
					n++
					leader = leader || tid == 0
				}
				if control {
					for _, edge := range edges[b] {
						if runs && edge.Kind == Taken || !runs && edge.Kind == FallThrough {
							active[edge.To] = append(active[edge.To], tid)
						}
					}
				}
			}
			if control {
				transferred = true
				return
			}
			if n == limit || leader || op == "STG" && n > 0 {
				if state.observe(inst, n == limit, leader && n == 1) {
					issues = append(issues, PublishIssue{Address: inst.Address, Opcode: inst.Opcode})
				}
			}
		}
		for i, inst := range g.Blocks[b].Instructions {
			if guardNever(inst.Predicate) {
				continue
			}
			evaluate(i, inst, ctx)
			ctx.note(inst)
			ctx.st.step(inst)
		}
		if !known {
			return nil, nil
		}
		if !transferred {
			for _, edge := range edges[b] {
				active[edge.To] = append(active[edge.To], tids...)
			}
		}
		for _, edge := range edges[b] {
			if predicates[edge.To] == nil {
				predicates[edge.To] = maps.Clone(ctx.conds)
				continue
			}
			for name, cond := range predicates[edge.To] {
				if other, ok := ctx.conds[name]; !ok || !samePublishCond(other, cond) {
					delete(predicates[edge.To], name)
				}
			}
		}
	}
	return issues, nil
}

type publishState struct {
	stores    bool
	barrier   bool
	fence     bool
	ordered   bool
	allFenced bool
}

func samePublishCond(a, b pcond) bool {
	return a.cmp == b.cmp && a.unsigned == b.unsigned && a.neg == b.neg &&
		a.a.equal(b.a) && a.b.equal(b.b)
}

func (s *publishState) observe(inst Instruction, all, leaderOnly bool) bool {
	switch BaseOpcode(inst.Opcode) {
	case "STG":
		*s = publishState{stores: s.stores || all}
	case "ATOMG", "REDG":
		return leaderOnly && s.stores && s.fence && !s.ordered
	}
	if _, ok := ctaBarrier(inst); ok && all && s.stores {
		s.barrier = true
		s.ordered = s.ordered || s.allFenced
	}
	if publishFence(inst) {
		s.fence = true
		s.allFenced = s.allFenced || all
		s.ordered = s.barrier
	}
	return false
}

func publishFence(inst Instruction) bool {
	if BaseOpcode(inst.Opcode) != "MEMBAR" {
		return false
	}
	mods := opcodeMods(inst.Opcode)
	return strings.Contains(mods, ".GPU.") || strings.Contains(mods, ".SYS.") || strings.Contains(mods, ".GL.")
}

func (p PublishIssue) String() string {
	return fmt.Sprintf("%s may publish preceding CTA stores without an intervening full CTA barrier before the global fence", p.Opcode)
}

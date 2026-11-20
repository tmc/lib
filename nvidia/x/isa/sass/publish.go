package sass

import (
	"fmt"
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
// the store, whole-CTA barrier, fence ordering. It recognizes a predicate
// in the entry block or a direct successor selected by the entry block's
// thread predicate. Calls, loops and other shapes are outside its scope.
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
	for _, edge := range g.Edges {
		if edge.Kind == Call || edge.To == 0 {
			return nil, nil
		}
	}
	var issues []PublishIssue
	var prefix publishState
	var branch pcond
	branchKnown := false
	flow.each(0, func(i int, inst Instruction, c *instCtx) {
		if !flow.reaches(0, i) {
			return
		}
		class, _ := Classify(inst.Opcode)
		if class.Branch || exits(inst) {
			if i == len(g.Blocks[0].Instructions)-1 && BaseOpcode(inst.Opcode) == "BRA" {
				branch, branchKnown = c.guardCond(inst.Predicate)
			}
			return
		}
		cond, ok := c.guardCond(inst.Predicate)
		if prefix.observe(inst, true, ok && publishLeader(cond, limit)) {
			issues = append(issues, PublishIssue{Address: inst.Address, Opcode: inst.Opcode})
		}
	})
	if !branchKnown {
		return issues, nil
	}
	for _, edge := range g.Edges {
		if edge.From != 0 {
			continue
		}
		cond := branch
		if edge.Kind == FallThrough {
			cond.neg = !cond.neg
		}
		if !publishLeader(cond, limit) {
			continue
		}
		incoming := 0
		for _, other := range g.Edges {
			if other.To == edge.To {
				incoming++
			}
		}
		if incoming != 1 {
			continue
		}
		state := prefix
		flow.each(edge.To, func(i int, inst Instruction, c *instCtx) {
			if !flow.reaches(edge.To, i) {
				return
			}
			class, _ := Classify(inst.Opcode)
			if class.Branch || exits(inst) {
				return
			}
			guard, ok := c.guardCond(inst.Predicate)
			runs, eval := guard.eval(0)
			if ok && eval && runs && state.observe(inst, false, true) {
				issues = append(issues, PublishIssue{Address: inst.Address, Opcode: inst.Opcode})
			}
		})
	}
	return issues, nil
}

func publishLeader(cond pcond, width int) bool {
	for t := range width {
		active, ok := cond.eval(int64(t))
		if !ok || active != (t == 0) {
			return false
		}
	}
	return true
}

type publishState struct {
	stores    bool
	barrier   bool
	fence     bool
	ordered   bool
	allFenced bool
}

func (s *publishState) observe(inst Instruction, allMayReach, leader bool) bool {
	always, never := guard(inst.Predicate)
	if never {
		return false
	}
	if BaseOpcode(inst.Opcode) == "STG" {
		if allMayReach && always {
			s.stores = true
		}
		if s.stores {
			s.barrier = false
			s.fence = false
			s.ordered = false
			s.allFenced = false
		}
	}
	if _, ok := ctaBarrier(inst); ok && always && allMayReach && s.stores {
		s.barrier = true
		s.ordered = s.ordered || s.allFenced
	}
	if (always || leader) && publishFence(inst) {
		s.fence = true
		s.allFenced = s.allFenced || allMayReach && always
		s.ordered = s.barrier
	}
	switch BaseOpcode(inst.Opcode) {
	case "ATOMG", "REDG":
		return leader && s.stores && s.fence && !s.ordered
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

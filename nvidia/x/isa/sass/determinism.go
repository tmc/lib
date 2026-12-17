package sass

import (
	"fmt"
	"maps"
	"strings"
)

// DeterminismFinding describes one static batch-size nondeterminism hazard
// found in a SASS function.
type DeterminismFinding struct {
	PC     uint64
	Kind   string // "fp-atomic" or "grid-tainted-reduction"
	Opcode string
	Detail string
}

func (f DeterminismFinding) String() string {
	return fmt.Sprintf("%#04x %s [%s]: %s", f.PC, f.Opcode, f.Kind, f.Detail)
}

// DeterminismReport is the result of [AuditDeterminism].
type DeterminismReport struct {
	Function string
	Pass     bool
	Findings []DeterminismFinding
}

// AuditDeterminism performs static taint analysis from grid-size reads
// (SR_NCTAID) into floating-point reduction order and checks for
// non-associative floating-point atomics/reductions (REDG/RED/ATOMG/ATOM).
//
// Reads of SR_CTAID (block index) are not tainted, so kernels that use
// blockIdx to index disjoint output rows pass cleanly.
func AuditDeterminism(fn *Function) DeterminismReport {
	rep := DeterminismReport{Pass: true}
	if fn == nil {
		return rep
	}

	rep.Function = fn.Name
	var readsGrid bool
	for _, inst := range fn.Instructions {
		if strings.Contains(inst.Operands, "SR_NCTAID") {
			readsGrid = true
		}
		if isFPAtomic(inst.Opcode) {
			rep.Findings = append(rep.Findings, DeterminismFinding{
				PC:     inst.Address,
				Kind:   "fp-atomic",
				Opcode: inst.Opcode,
				Detail: "non-associative floating-point atomic/reduction depends on thread/CTA schedule",
			})
		}
	}

	if readsGrid {
		sources := gridReductions(fn)
		for _, inst := range fn.Instructions {
			if src := sources[inst.Address]; src != nil && isFPReduction(inst.Opcode) {
				rep.Findings = append(rep.Findings, DeterminismFinding{
					PC:     inst.Address,
					Kind:   "grid-tainted-reduction",
					Opcode: inst.Opcode,
					Detail: fmt.Sprintf("SR_NCTAID (%#04x %s) taints floating-point reduction", src.Address, src.Operands),
				})
			}
		}
	}
	rep.Pass = len(rep.Findings) == 0
	return rep
}

// gridReductions records one grid-size read reaching each dependent
// reduction. A register reused elsewhere need not carry the same value.
func gridReductions(fn *Function) map[uint64]*Instruction {
	g, err := NewCFG(fn)
	complete := err == nil && !g.IsDegenerate
	if complete {
		for _, b := range g.Blocks {
			if BaseOpcode(b.Instructions[len(b.Instructions)-1].Opcode) == "CALL" {
				// The CFG does not connect returns to call sites.
				complete = false
				break
			}
		}
	}
	if !complete {
		// With missing edges, keep all definitions and allow a use
		// to precede its definition in the listing.
		g = &CFG{Blocks: []BasicBlock{{Instructions: fn.Instructions}}, Edges: []FlowEdge{{From: 0, To: 0}}}
	}

	// At a join a register may depend on the grid size if it does
	// on any incoming path. Each block input only grows.
	type state map[Register]*Instruction
	succ := make([][]int, len(g.Blocks))
	for _, e := range g.Edges {
		succ[e.From] = append(succ[e.From], e.To)
	}
	in := make([]state, len(g.Blocks))
	in[0] = state{}
	work := []int{0}
	sources := make(map[uint64]*Instruction)
	for len(work) > 0 {
		b := work[0]
		work = work[1:]
		regs := maps.Clone(in[b])
		cleared := make(map[Register]string)
		insts := g.Blocks[b].Instructions
		for i := range insts {
			inst := &insts[i]
			always, never := guard(inst.Predicate)
			if never {
				continue
			}
			defs, uses, ok := DefsUses(*inst)
			if !ok {
				clear(cleared)
				continue
			}
			var src *Instruction
			for _, r := range uses {
				if regs[r] != nil && (always || cleared[r] != inst.Predicate) {
					src = regs[r]
					break
				}
			}
			if src != nil && isFPReduction(inst.Opcode) {
				sources[inst.Address] = src
			}
			if strings.Contains(inst.Operands, "SR_NCTAID") {
				src = inst
			}
			for _, r := range defs {
				delete(cleared, r)
				switch {
				case src != nil:
					regs[r] = src
				case complete && always:
					delete(regs, r)
				case complete && regs[r] != nil:
					// A guarded write leaves the old value available
					// except to a use under the same unchanged guard.
					cleared[r] = inst.Predicate
				}
			}
			for _, r := range defs {
				if r.Class == Pred || r.Class == UPred {
					clear(cleared)
				}
			}
		}
		for _, next := range succ[b] {
			changed := in[next] == nil
			if changed {
				in[next] = state{}
			}
			for r, src := range regs {
				if in[next][r] == nil {
					in[next][r] = src
					changed = true
				}
			}
			if changed {
				work = append(work, next)
			}
		}
	}
	return sources
}

func isFPAtomic(opcode string) bool {
	parts := strings.Split(strings.ToUpper(opcode), ".")
	switch parts[0] {
	case "RED", "REDG", "ATOM", "ATOMG":
	default:
		return false
	}
	for _, mod := range parts[1:] {
		if mod == "SHARED" {
			return false
		}
	}
	for _, mod := range parts[1:] {
		switch mod {
		case "F16", "F16X2", "BF16", "BF16X2", "F32", "F64", "FP16", "FP32", "FP64":
			return true
		}
	}
	return false
}

func isFPReduction(opcode string) bool {
	if c, ok := Classify(opcode); ok && c.FloatAccum {
		return true
	}
	base := BaseOpcode(opcode)
	return base == "HMMA" || base == "DMMA" || base == "QMMA" || base == "HADD2"
}

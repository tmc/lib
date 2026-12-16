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
	Kind   string // "fp-atomic", "grid-tainted-reduction", or "streamk-grid-taint"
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
// (SR_NCTAID) into floating-point reduction order and stream-k/split-k fixups,
// checks SR_CTAID.Y taint into cross-CTA atomics/reductions, and checks for
// non-associative floating-point atomics/reductions (REDG/RED/ATOMG/ATOM).
func AuditDeterminism(fn *Function) DeterminismReport {
	rep := DeterminismReport{Pass: true}
	if fn == nil {
		return rep
	}
	rep.Function = fn.Name
	var grid, rows []string
	for _, inst := range fn.Instructions {
		if strings.Contains(inst.Operands, "SR_NCTAID") {
			grid = append(grid, fmt.Sprintf("%#04x %s", inst.Address, inst.Operands))
		}
		if strings.Contains(inst.Operands, "SR_CTAID.Y") {
			rows = append(rows, fmt.Sprintf("%#04x %s", inst.Address, inst.Operands))
		}
		if isFPAtomic(inst.Opcode) {
			rep.Findings = append(rep.Findings, DeterminismFinding{
				PC: inst.Address, Kind: "fp-atomic", Opcode: inst.Opcode,
				Detail: "non-associative floating-point atomic/reduction depends on thread/CTA schedule",
			})
		}
	}
	if len(grid)+len(rows) != 0 {
		gridSource, rowSource := strings.Join(grid, ", "), strings.Join(rows, ", ")
		inputs := gridInputs(fn)
		for _, inst := range fn.Instructions {
			input := inputs[inst.Address]
			add := func(kind, detail string) {
				rep.Findings = append(rep.Findings, DeterminismFinding{
					PC: inst.Address, Kind: kind, Opcode: inst.Opcode, Detail: detail,
				})
			}
			atomic := isGlobalAtomic(inst.Opcode)
			if input&gridSize != 0 {
				switch {
				case isFPReduction(inst.Opcode):
					add("grid-tainted-reduction", "SR_NCTAID ("+gridSource+") taints floating-point reduction")
				case atomic && !isFPAtomic(inst.Opcode) || BaseOpcode(inst.Opcode) == "STG":
					add("streamk-grid-taint", "SR_NCTAID ("+gridSource+") taints stream-k/split-k fixup atomic or store")
				}
			}
			if atomic && !isFPAtomic(inst.Opcode) && input&(rowIndex|rowData) != 0 || isFPReduction(inst.Opcode) && input&rowIndex != 0 {
				add("streamk-grid-taint", "SR_CTAID.Y ("+rowSource+") taints cross-CTA atomic or FP reduction")
			}
		}
	}
	rep.Pass = len(rep.Findings) == 0
	return rep
}

type gridTaint uint8

const (
	gridSize gridTaint = 1 << iota
	gridSum
	rowIndex
	rowData
)

// gridInputs reports the sources reaching each instruction. An unconditional
// write replaces a register's old value. Guarded writes and control flow joins
// must retain both alternatives.
func gridInputs(fn *Function) map[uint64]gridTaint {
	g, err := NewCFG(fn)
	complete := err == nil && !g.IsDegenerate
	if complete {
		// CALL has a fall-through edge, but RET doesn't name its
		// continuation. Merge every callee exit at each possible
		// return site, retaining the caller's state for external calls.
		var returns, sites []int
		for i, b := range g.Blocks {
			switch BaseOpcode(b.Instructions[len(b.Instructions)-1].Opcode) {
			case "RET":
				returns = append(returns, i)
			case "CALL":
				if i+1 < len(g.Blocks) {
					sites = append(sites, i+1)
				}
			}
		}
		for _, from := range returns {
			for _, to := range sites {
				g.Edges = append(g.Edges, FlowEdge{From: from, To: to, Kind: Taken})
			}
		}
	}
	if !complete {
		// With incomplete edges, conservatively let every definition
		// reach every use, even one earlier in the listing.
		g = &CFG{Blocks: []BasicBlock{{Instructions: fn.Instructions}}, Edges: []FlowEdge{{From: 0, To: 0}}}
	}
	type state map[Register]gridTaint
	type conditional struct {
		guard string
		value gridTaint
	}
	in := make([]state, len(g.Blocks))
	in[0] = state{}
	work := []int{0}
	inputs := make(map[uint64]gridTaint)
	for len(work) != 0 {
		b := work[0]
		work = work[1:]
		regs := maps.Clone(in[b])
		writes := make(map[Register]conditional)
		for _, inst := range g.Blocks[b].Instructions {
			always, never := guard(inst.Predicate)
			if never {
				continue
			}
			defs, uses, ok := DefsUses(inst)
			if !ok {
				clear(writes)
				continue
			}
			var t gridTaint
			for _, r := range uses {
				// Two instructions guarded by the same unchanged
				// predicate execute together within a basic block.
				if w, ok := writes[r]; ok && inst.Predicate == w.guard {
					t |= w.value
				} else {
					t |= regs[r]
				}
			}
			inputs[inst.Address] |= t
			if strings.Contains(inst.Operands, "SR_NCTAID") {
				t |= gridSize
			}
			if strings.Contains(inst.Operands, "SR_CTAID.Y") {
				t |= rowIndex
			}
			// Loading a row selected by blockIdx.y does not make an
			// accumulator over that row a split-K reduction. Retain
			// the dependency for atomics. A grid-size-dependent load
			// can still change the reduction when the grid changes.
			if c, _ := Classify(inst.Opcode); c.Loads && !c.Stores && t&rowIndex != 0 {
				t = t&^rowIndex | rowData
			}
			if t&gridSize != 0 && isFPReduction(inst.Opcode) {
				t |= gridSum
			}
			for _, r := range defs {
				delete(writes, r)
				if !always && complete {
					writes[r] = conditional{inst.Predicate, t}
				}
				if always && complete {
					delete(regs, r)
				}
				if t != 0 {
					regs[r] |= t
				}
			}
			for _, r := range defs {
				if r.Class == Pred || r.Class == UPred {
					for k, w := range writes {
						if p, ok := parseRegister(strings.TrimPrefix(w.guard, "@")); !ok || p == r {
							delete(writes, k)
						}
					}
				}
			}
		}
		for _, succ := range g.Successors(b) {
			changed := in[succ] == nil
			if changed {
				in[succ] = state{}
			}
			for r, t := range regs {
				if t&^in[succ][r] != 0 {
					in[succ][r] |= t
					changed = true
				}
			}
			if changed {
				work = append(work, succ)
			}
		}
	}
	return inputs
}

func isGlobalAtomic(opcode string) bool {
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
	return true
}

func isFPAtomic(opcode string) bool {
	if !isGlobalAtomic(opcode) {
		return false
	}
	for _, mod := range strings.Split(strings.ToUpper(opcode), ".")[1:] {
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

package sass

import (
	"cmp"
	"fmt"
	"maps"
	"slices"
	"strconv"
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
	var readsGrid bool
	for _, inst := range fn.Instructions {
		if strings.Contains(inst.Operands, "SR_NCTAID") || strings.Contains(inst.Operands, "SR_CTAID.Y") {
			readsGrid = true
		}
		if isFPAtomic(inst.Opcode) {
			rep.Findings = append(rep.Findings, DeterminismFinding{
				PC: inst.Address, Kind: "fp-atomic", Opcode: inst.Opcode,
				Detail: "non-associative floating-point atomic/reduction depends on thread/CTA schedule",
			})
		}
	}
	if readsGrid {
		inputs := gridInputs(fn)
		for _, inst := range fn.Instructions {
			in := inputs[inst.Address]
			add := func(kind string, src *Instruction, what string) {
				rep.Findings = append(rep.Findings, DeterminismFinding{
					PC: inst.Address, Kind: kind, Opcode: inst.Opcode,
					Detail: fmt.Sprintf("%#04x %s taints %s", src.Address, src.Operands, what),
				})
			}
			atomic := isGlobalAtomic(inst.Opcode)
			if in.grid != nil {
				switch {
				case isFPReduction(inst.Opcode):
					add("grid-tainted-reduction", in.grid, "floating-point reduction")
				case atomic && !(isFPAtomic(inst.Opcode) && in.sum) || BaseOpcode(inst.Opcode) == "STG":
					add("streamk-grid-taint", in.grid, "stream-k/split-k fixup atomic or store")
				}
			}
			if atomic && (in.row != nil || in.data != nil) || isFPReduction(inst.Opcode) && in.row != nil {
				add("streamk-grid-taint", cmp.Or(in.row, in.data), "cross-CTA atomic or FP reduction")
			}
		}
	}
	rep.Pass = len(rep.Findings) == 0
	return rep
}

// A gridTaint keeps one reaching read per source, so the diagnostic
// names an instruction that can affect the result.
type gridTaint struct {
	grid *Instruction // grid size
	row  *Instruction // block index along y
	data *Instruction // value loaded from a row selected by that index
	sum  bool         // a grid-dependent reduction contributed to the value
}

func (t gridTaint) join(u gridTaint) gridTaint {
	return gridTaint{
		grid: cmp.Or(t.grid, u.grid),
		row:  cmp.Or(t.row, u.row),
		data: cmp.Or(t.data, u.data),
		sum:  t.sum || u.sum,
	}
}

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
		insts := g.Blocks[b].Instructions
		for i := range insts {
			inst := &insts[i]
			always, never := guard(inst.Predicate)
			if never {
				continue
			}
			defs, uses, ok := DefsUses(*inst)
			if !ok {
				clear(writes)
				continue
			}
			var t gridTaint
			for _, r := range uses {
				// Two instructions guarded by the same unchanged
				// predicate execute together within a basic block.
				if w, ok := writes[r]; ok && inst.Predicate == w.guard {
					t = t.join(w.value)
				} else {
					t = t.join(regs[r])
				}
			}
			inputs[inst.Address] = inputs[inst.Address].join(t)
			if strings.Contains(inst.Operands, "SR_NCTAID") {
				t.grid = inst
			}
			if strings.Contains(inst.Operands, "SR_CTAID.Y") {
				t.row = inst
			}
			// Loading a row selected by blockIdx.y does not make an
			// accumulator over that row a split-K reduction. Retain
			// the dependency for atomics. A grid-size-dependent load
			// can still change the reduction when the grid changes.
			if c, _ := Classify(inst.Opcode); c.Loads && !c.Stores && t.row != nil {
				t.data, t.row = t.row, nil
			}
			if complete && !always && len(defs) == 1 && writes[defs[0]].guard != "" && splitLoad(insts, i, defs[0]) {
				// Both paths replace the old destination with the same
				// input data. Keep grid-size and atomic dependencies.
				t = t.join(writes[defs[0]].value)
				t.data, t.row = cmp.Or(t.data, t.row), nil
				always = true
			}
			if t.grid != nil && isFPReduction(inst.Opcode) {
				t.sum = true
			}
			for _, r := range defs {
				delete(writes, r)
				if !always && complete {
					writes[r] = conditional{inst.Predicate, t}
				}
				if always && complete {
					delete(regs, r)
				}
				if t != (gridTaint{}) {
					regs[r] = regs[r].join(t)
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
				if v := in[succ][r].join(t); v != in[succ][r] {
					in[succ][r] = v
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

// splitLoad reports whether the last two definitions of a register form a
// conditional load of the same four bytes. To handle an unaligned address
// ptxas can load either one word or two halves and combine the halves with
// IMAD. Which form runs can depend on the row, even for a fixed reduction.
func splitLoad(block []Instruction, i int, dst Register) bool {
	x := block[i]
	if x.Opcode != "LDG.E" && x.Opcode != "IMAD" {
		return false
	}
	prev := func(before int, r Register) int {
		for j := before - 1; j >= 0; j-- {
			defs, _, ok := DefsUses(block[j])
			if !ok {
				return -1
			}
			if slices.Contains(defs, r) {
				return j
			}
		}
		return -1
	}
	mul, word := i, prev(i, dst)
	if word < 0 {
		return false
	}
	if x.Opcode == "LDG.E" {
		mul, word = word, mul
	}
	m, w := block[mul], block[word]
	if m.Opcode != "IMAD" || w.Opcode != "LDG.E" {
		return false
	}
	p, ok := parseRegister(strings.TrimPrefix(m.Predicate, "@"))
	if !ok || p.Class != Pred || p.Sink() || m.Predicate != "@"+p.String() || w.Predicate != "@!"+p.String() {
		return false
	}
	args := splitOperands(m.Operands)
	if len(args) != 4 || args[2] != "0x10000" {
		return false
	}
	source := func(s string) int {
		r, ok := parseRegister(s)
		if !ok || r.Class != GPR || r.Sink() || r.String() != strings.TrimSuffix(s, ".reuse") {
			return -1
		}
		return prev(mul, r)
	}
	lo, hi := source(args[3]), source(args[1])
	if lo < 0 || hi < 0 {
		return false
	}
	var base string
	var addr []Register
	var off [3]uint64
	for k, j := range []int{word, lo, hi} {
		ins := block[j]
		if k > 0 && (ins.Opcode != "LDG.E.U16" || ins.Predicate != m.Predicate) {
			return false
		}
		ops := splitOperands(ins.Operands)
		if len(ops) != 2 || !strings.HasSuffix(ops[1], "]") {
			return false
		}
		b, add, has := strings.Cut(strings.TrimSuffix(ops[1], "]"), "+")
		if k == 0 {
			base, addr = b, addressRegisters(ops[1])
			if !strings.HasPrefix(b, "desc[UR") || !strings.HasSuffix(b, ".64") || len(addr) != 4 {
				return false
			}
		} else if b != base {
			return false
		}
		if has {
			n, err := strconv.ParseUint(add, 0, 32)
			if err != nil {
				return false
			}
			off[k] = n
		}
	}
	if off[0] != off[1] || off[0]+2 != off[2] {
		return false
	}
	// Check the predicate up to the last write and the address through
	// its last use. Both can be reused in the same basic block.
	last := max(word, lo, hi)
	for j := min(word, lo, hi); j < i; j++ {
		ins := block[j]
		c, ok := Classify(ins.Opcode)
		if !ok || c.Fence || c.Branch || c.Stores {
			return false
		}
		defs, _, ok := DefsUses(ins)
		if !ok {
			return false
		}
		for _, d := range defs {
			if d == p || j < last && slices.Contains(addr, d) {
				return false
			}
		}
	}
	return true
}

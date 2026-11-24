package sass

import (
	"slices"
	"strings"
)

// countedSharedUpper bounds a direct uniform-register address in a
// single-block loop with an incrementing counter and a fixed exit value.
// It is used only to prove in-bounds accesses. Reaching a particular
// iteration is a separate question.
func (f *symFlow) countedSharedUpper(b, at int, address string) (int64, bool) {
	reg, ok := parseRegister(strings.TrimSuffix(strings.TrimPrefix(address, "["), "]"))
	if !ok || reg.Class != UGPR || reg.Sink() || address != "["+reg.String()+"]" || b == 0 {
		return 0, false
	}
	entry := -1
	for _, edge := range f.g.Edges {
		if edge.To != b || edge.From == b {
			continue
		}
		if entry >= 0 || edge.Kind == Call {
			return 0, false
		}
		entry = edge.From
	}
	if entry < 0 || !f.seen[entry] || !f.g.hasEdge(b, b, Taken) || !f.g.hasEdge(b, b+1, FallThrough) {
		return 0, false
	}
	insts := f.g.Blocks[b].Instructions
	branch := insts[len(insts)-1]
	pred, neg, ok := branchPredicate(branch)
	if !ok || neg || pred.Class != UPred || branch.Opcode != "BRA.U" {
		return 0, false
	}

	// Find the predicate definition that controls the back edge. Refuse
	// any other write to that predicate, including guarded definitions.
	var counter Register
	var limit int64
	test := -1
	for i, inst := range insts[:len(insts)-1] {
		defs, _, ok := DefsUses(inst)
		class, known := Classify(inst.Opcode)
		if !ok || !known || class.Branch || exits(inst) {
			return 0, false
		}
		if !slices.Contains(defs, pred) {
			continue
		}
		ops := splitOperands(inst.Operands)
		always, _ := guard(inst.Predicate)
		if test >= 0 || !always || inst.Opcode != "UISETP.NE.U32.AND" ||
			len(ops) != 5 || ops[0] != pred.String() || ops[1] != "UPT" || ops[4] != "UPT" {
			return 0, false
		}
		counter, ok = parseRegister(ops[2])
		if !ok || counter.Class != UGPR || counter.Sink() || ops[2] != counter.String() || counter == reg {
			return 0, false
		}
		limit, ok = effectImmediate(ops[3])
		if !ok || limit <= 0 || limit >= 1<<windowBits {
			return 0, false
		}
		test = i
	}

	if test < 0 {
		return 0, false
	}
	var addrStep int64
	addrUpdate, countUpdate := -1, -1
	for i, inst := range insts[:len(insts)-1] {
		defs, _, _ := DefsUses(inst)
		if slices.Contains(defs, counter) {
			step, ok := uniformIncrement(inst, counter)
			if !ok || step != 1 || countUpdate >= 0 || i >= test {
				return 0, false
			}
			countUpdate = i
		}
		if slices.Contains(defs, reg) {
			step, ok := uniformIncrement(inst, reg)
			if !ok || addrUpdate >= 0 {
				return 0, false
			}
			addrStep, addrUpdate = step, i
		}
	}
	if countUpdate < 0 || addrUpdate < 0 {
		return 0, false
	}

	seed := f.in[entry].clone()
	for _, inst := range f.g.Blocks[entry].Instructions {
		if !guardNever(inst.Predicate) {
			seed.step(inst)
		}
	}
	count := seed.get(counter)
	base, ok := window(seed.get(reg))
	if !ok || !base.isConst() || !count.isConst() || count.c < 0 || count.c >= limit {
		return 0, false
	}
	// The body runs limit-count times. The instruction that increments
	// the address sees its old value if it also reads it.
	first := base.c
	if addrUpdate < at {
		first += addrStep
	}
	last := first + (limit-count.c-1)*addrStep
	if first < 0 || last >= 1<<windowBits {
		return 0, false
	}
	return last, true
}

func uniformIncrement(inst Instruction, reg Register) (int64, bool) {
	ops := splitOperands(inst.Operands)
	always, _ := guard(inst.Predicate)
	if inst.Opcode != "UIADD3" || !always || len(ops) != 6 || ops[0] != reg.String() ||
		ops[1] != "UPT" || ops[2] != "UPT" || ops[3] != reg.String() || ops[5] != "URZ" {
		return 0, false
	}
	step, ok := effectImmediate(ops[4])
	return step, ok && step > 0 && step < 1<<windowBits
}

package sass

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strconv"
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

// parsePhiKey parses a register phi atom key "phi@B:R" into block B and register R.
func parsePhiKey(key string) (int, Register, bool) {
	rest, ok := strings.CutPrefix(key, "phi@")
	if !ok {
		return 0, Register{}, false
	}
	bStr, rStr, ok := strings.Cut(rest, ":")
	if !ok {
		return 0, Register{}, false
	}
	b, err := strconv.Atoi(bStr)
	if err != nil || b <= 0 {
		return 0, Register{}, false
	}
	r, ok := parseRegister(rStr)
	if !ok || (r.Class != GPR && r.Class != UGPR) || r.Sink() || r.String() != rStr {
		return 0, Register{}, false
	}
	return b, r, true
}

// edgeSymUpper reports an unsigned 32-bit upper bound on target established
// by the branch or exit guarding the single CFG edge p -> to.
func edgeSymUpper(g *CFG, o asyncState, p, to int, match func(sym) bool) (int64, bool) {
	var kinds []FlowKind
	i, _ := slices.BinarySearchFunc(g.Edges, [2]int{p, to}, func(e FlowEdge, t [2]int) int {
		return cmp.Or(cmp.Compare(e.From, t[0]), cmp.Compare(e.To, t[1]))
	})
	for ; i < len(g.Edges) && g.Edges[i].From == p && g.Edges[i].To == to; i++ {
		kinds = append(kinds, g.Edges[i].Kind)
	}
	blk := g.Blocks[p].Instructions
	if len(kinds) != 1 || len(blk) == 0 {
		return 0, false
	}
	last := blk[len(blk)-1]
	if always, never := guard(last.Predicate); always || never {
		return 0, false
	}
	op, _, _ := strings.Cut(last.Opcode, ".")
	predTok := strings.TrimPrefix(strings.TrimSpace(last.Predicate), "@")
	rf, ok := o.regFactTok(predTok)
	if !ok || !match(rf.val) {
		return 0, false
	}
	var rng tidRange
	switch {
	case op == "BRA" && !slices.ContainsFunc(splitOperands(last.Operands), isPredicateOperand) && kinds[0] == Taken:
		rng = rf.t
	case (op == "BRA" && !slices.ContainsFunc(splitOperands(last.Operands), isPredicateOperand) || op == "EXIT") && kinds[0] == FallThrough:
		rng = rf.f
	default:
		return 0, false
	}
	if rng.empty() || rng.lo < 0 || rng.hi >= math.MaxUint32 {
		return 0, false
	}
	return rng.hi, true
}

// phiRange computes a sound non-negative [lo, hi] bound for a loop phi atom
// "phi@H:R" when every reachable predecessor of H is either:
//   - bounded directly by an unsigned branch guard on the edge into H
//     (pre-increment or post-increment),
//   - a logical right shift shr(phi@H:R, k) with k >= 1 (halving reduction), or
//   - an entry value (possibly referencing an enclosing phi) bounded in [0, MaxUint32].
func (f *symFlow) phiRange(phiKey string, maxX int64) (int64, int64, bool) {
	return f.phiRangeVisit(phiKey, maxX, make(map[string]bool))
}

func (f *symFlow) phiRangeVisit(phiKey string, maxX int64, visiting map[string]bool) (int64, int64, bool) {
	if visiting[phiKey] {
		return 0, 0, false
	}
	h, reg, ok := parsePhiKey(phiKey)
	if !ok || h >= len(f.preds) || len(f.preds[h]) == 0 {
		return 0, 0, false
	}
	visiting[phiKey] = true
	defer delete(visiting, phiKey)

	phiPrefix := fmt.Sprintf("phi@%d:", h)
	minLo, maxHi := int64(math.MaxInt64), int64(math.MinInt64)
	hasNonHalving, hasHalving := false, false
	for _, p := range f.preds[h] {
		if !f.seen[p] {
			continue
		}
		v := f.outs[p].get(reg)
		if v.unknown {
			return 0, 0, false
		}
		// 0. Loop-invariant self-edge: register unmodified along this cycle.
		if v.c == 0 && len(v.terms) == 1 && v.terms[0].coef == 1 && v.terms[0].key == phiKey {
			continue
		}
		// 1. Halving self-shift: shr(phiKey, k) with k >= 1.
		if v.c == 0 && len(v.terms) == 1 && v.terms[0].coef == 1 && v.terms[0].shrSrc == phiKey && v.terms[0].shrShift >= 1 {
			hasHalving = true
			continue
		}
		// 1b. General post-increment edge guard: unsigned branch bounds v <= u directly.
		if u, ok := edgeSymUpper(f.g, f.outs[p], p, h, func(s sym) bool { return s.equal(v) }); ok && u <= math.MaxUint32 {
			minLo = min(minLo, 0)
			maxHi = max(maxHi, u)
			hasNonHalving = true
			continue
		}
		// 2. Edge-guarded pre-increment (x + step with x <= u) or post-increment (v <= u).
		if v.c > 0 && v.c < 1<<windowBits && len(v.terms) == 1 && v.terms[0].coef == 1 {
			step := v.c
			atomKey := v.terms[0].key
			isAtom := func(s sym) bool {
				return !s.unknown && s.c == 0 && len(s.terms) == 1 && s.terms[0].coef == 1 && s.terms[0].key == atomKey
			}
			isStepped := func(s sym) bool {
				return !s.unknown && s.c == step && len(s.terms) == 1 && s.terms[0].coef == 1 && s.terms[0].key == atomKey
			}
			if u, ok := edgeSymUpper(f.g, f.outs[p], p, h, isAtom); ok && u+step <= math.MaxUint32 {
				minLo = min(minLo, step)
				maxHi = max(maxHi, u+step)
				hasNonHalving = true
				continue
			}
			if u, ok := edgeSymUpper(f.g, f.outs[p], p, h, isStepped); ok && u <= math.MaxUint32 {
				minLo = min(minLo, 0)
				maxHi = max(maxHi, u)
				hasNonHalving = true
				continue
			}
		}
		// 3. Entry or enclosing-phi value not mentioning phi@h:.
		if !v.mentions(phiPrefix) {
			tRng := f.outs[p].tid.meet(tidRange{0, maxX - 1})
			if tRng.empty() {
				continue
			}
			a, b, ok := f.phiSpanVisit(v, tRng.lo, tRng.hi, maxX, tidRelCond{}, false, visiting)
			if !ok || a < 0 || b > math.MaxUint32 {
				return 0, 0, false
			}
			minLo = min(minLo, a)
			maxHi = max(maxHi, b)
			hasNonHalving = true
			continue
		}
		return 0, 0, false
	}
	if !hasNonHalving {
		return 0, 0, false
	}
	if hasHalving {
		minLo = min(minLo, 0)
	}
	return minLo, maxHi, true
}

// phiSpan bounds addr over [runLo, runHi] by resolving loop phi atoms via
// phiRange and, when hasRel holds, tightening tid against rel.phiKey.
func (f *symFlow) phiSpan(addr sym, runLo, runHi, maxX int64, rel tidRelCond, hasRel bool) (int64, int64, bool) {
	return f.phiSpanVisit(addr, runLo, runHi, maxX, rel, hasRel, make(map[string]bool))
}

func (f *symFlow) phiSpanVisit(addr sym, runLo, runHi, maxX int64, rel tidRelCond, hasRel bool, visiting map[string]bool) (int64, int64, bool) {
	if addr.unknown {
		return 0, 0, false
	}
	lo, hi := addr.c, addr.c
	tMax := runHi
	if hasRel {
		pLo, pHi, ok := f.phiRangeVisit(rel.phiKey, maxX, visiting)
		if ok && pLo >= 0 {
			if rel.strict {
				if pHi <= 0 {
					return 0, 0, true
				}
				tMax = min(tMax, pHi-1)
			} else {
				tMax = min(tMax, pHi)
			}
			if tMax < runLo {
				return 0, 0, true
			}
		}
	}
	for _, t := range addr.terms {
		var a, b int64
		switch {
		case t.key == "tid":
			a, b = runLo, tMax
		case t.tidShift != 0:
			a, b = runLo>>t.tidShift, tMax>>t.tidShift
		case t.deps != nil:
			a, b = 0, t.mask
		case t.hasRange:
			a, b = t.rangeLo, t.rangeHi
		case strings.HasPrefix(t.key, "phi@"):
			var ok bool
			a, b, ok = f.phiRangeVisit(t.key, maxX, visiting)
			if !ok {
				return 0, 0, false
			}
		case t.shrSrc != "" && strings.HasPrefix(t.shrSrc, "phi@"):
			var ok bool
			a, b, ok = f.phiRangeVisit(t.shrSrc, maxX, visiting)
			if !ok || a < 0 || b > math.MaxUint32 {
				return 0, 0, false
			}
			a, b = a>>t.shrShift, b>>t.shrShift
		default:
			return 0, 0, false
		}
		addLo, addHi := t.coef*a, t.coef*b
		if t.coef < 0 {
			addLo, addHi = addHi, addLo
		}
		var ok bool
		lo, ok = addNoOverflow(lo, addLo)
		if !ok {
			return 0, 0, false
		}
		hi, ok = addNoOverflow(hi, addHi)
		if !ok {
			return 0, 0, false
		}
	}
	return lo, hi, true
}

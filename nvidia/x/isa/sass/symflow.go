package sass

import (
	"fmt"
	"slices"
	"strings"
)

// This file runs the symbolic register values of async.go forward over a
// whole function, for the analyses that need the value of an operand at
// one instruction: shared memory bounds and barrier participation.

// A symFlow holds the symbolic register state on entry to each block of a
// control flow graph, and the graph's shape with explicit exits.
type symFlow struct {
	g     *CFG
	in    []asyncState // state on entry to each block; zero for one no path reaches
	outs  []asyncState // state on exit from each block
	preds [][]int      // inner predecessors of each block
	seen  []bool       // the block is reachable from the entry
	succ  [][]int      // successors, with exit standing for the function exit
	exit  int          // len(g.Blocks): the function exit
	ipdom []int        // immediate post-dominators over succ, exit included
}

// exits reports whether inst can leave the function.
func exits(inst Instruction) bool {
	switch BaseOpcode(inst.Opcode) {
	case "EXIT", "RET", "KILL", "BPT":
		return !guardNever(inst.Predicate)
	}
	return false
}

// newSymFlow computes the fixpoint of [asyncState.step] over g.
func newSymFlow(g *CFG) (*symFlow, error) {
	return newSymFlowWithLimits(g, "", symUnknown, 0, 0)
}

// newSymFlowWithLimits computes the fixpoint of [asyncState.step] over g,
// optionally binding constant-bank word ntidKey (blockDim.x) to ntidVal
// and bounding SR_TID.Y / SR_TID.Z to [0, maxY-1] / [0, maxZ-1].
func newSymFlowWithLimits(g *CFG, ntidKey string, ntidVal sym, maxY, maxZ int64) (*symFlow, error) {
	n := len(g.Blocks)
	f := &symFlow{g: g, exit: n, in: make([]asyncState, n), seen: make([]bool, n), succ: make([][]int, n+1)}
	for _, e := range g.Edges {
		if !slices.Contains(f.succ[e.From], e.To) {
			f.succ[e.From] = append(f.succ[e.From], e.To)
		}
	}
	// An exit anywhere in a block, even a guarded one, and a block with no
	// successors, can end the thread there.
	for b := range n {
		if len(f.succ[b]) == 0 || slices.ContainsFunc(g.Blocks[b].Instructions, exits) {
			f.succ[b] = append(f.succ[b], n)
		}
	}
	f.ipdom = postDominators(f.succ)

	flow := f.succ[:n:n]
	inner := make([][]int, n) // successors without the exit, for the dataflow
	for b := range n {
		inner[b] = slices.DeleteFunc(slices.Clone(flow[b]), func(s int) bool { return s == n })
	}
	preds := make([][]int, n)
	for b, ss := range inner {
		for _, s := range ss {
			preds[s] = append(preds[s], b)
		}
	}
	f.preds = preds
	callSums := calleeClobbers(g)
	work := &blockQueue{pos: reversePostorder(inner), queued: make([]bool, n)}
	outs := make([]asyncState, n)
	done := make([]bool, n)
	sticky := make([]phis, n)
	work.add(0)
	for steps := 0; work.Len() > 0; steps++ {
		if steps > 64*n+1024 {
			return nil, fmt.Errorf("%s: register value analysis did not converge", g.Function)
		}
		b := work.next()
		var from []asyncState
		if b == 0 {
			entry := newAsyncState()
			if ntidKey != "" && !ntidVal.unknown {
				entry.ntidXKey = ntidKey
				entry.ntidXVal = ntidVal
			}
			entry.tidYMax = maxY
			entry.tidZMax = maxZ
			entry.callSummaries = callSums
			from = append(from, entry)
		}
		for _, p := range preds[b] {
			if done[p] {
				from = append(from, refine(g, outs[p], p, b))
			}
		}
		if sticky[b].regs == nil {
			sticky[b] = phis{make(map[Register]bool), make(map[slot]bool)}
		}
		f.in[b], f.seen[b] = merge(from, b, sticky[b], true), true
		st := f.in[b].clone()
		for _, inst := range g.Blocks[b].Instructions {
			if !guardNever(inst.Predicate) {
				st.step(inst)
			}
		}
		if done[b] && st.equal(outs[b]) {
			continue
		}
		outs[b], done[b] = st, true
		for _, s := range inner[b] {
			work.add(s)
		}
	}
	f.outs = outs
	return f, nil
}

// A tidRelCond records an unsigned comparison between tid and an
// immutable phi atom (such as tid < phi@B:R or tid <= phi@B:R).
type tidRelCond struct {
	phiKey string
	strict bool // true for tid < phiKey, false for tid <= phiKey
}

// An instCtx is what is known before one instruction of a block.
type instCtx struct {
	st asyncState

	// conds holds the conditions ISETPs earlier in the block wrote to
	// predicates, by name, until the predicate is written again.
	conds map[string]pcond

	// tidRel holds unsigned comparisons between tid and a phi atom that
	// ISETPs earlier in the block wrote to predicates.
	tidRel map[string]tidRelCond
}

type guardedVal struct {
	guard string // as written: "@!P0"
	v     sym
}

// under returns the register state an instruction guarded by g sees.
func (c *instCtx) under(g string) asyncState {
	return c.st.underGuard(g)
}

// guardTidRel returns a tid < phiKey or tid <= phiKey relation implied
// when guard g holds.
func (c *instCtx) guardTidRel(g string) (tidRelCond, bool) {
	if always, never := guard(g); always || never {
		return tidRelCond{}, false
	}
	p := strings.TrimPrefix(strings.TrimSpace(g), "@")
	rc, ok := c.tidRel[p]
	return rc, ok
}

// guardCond returns the condition under which guard g, such as "@!P0",
// holds: true for no guard, and from an ISETP of the block otherwise.
func (c *instCtx) guardCond(g string) (pcond, bool) {
	if always, _ := guard(g); always {
		return pcond{cmp: "EQ"}, true // 0 == 0
	}
	p := strings.TrimPrefix(strings.TrimSpace(g), "@")
	neg := strings.HasPrefix(p, "!")
	c0, ok := c.conds[strings.TrimPrefix(p, "!")]
	if !ok {
		return pcond{}, false
	}
	c0.neg = c0.neg != neg
	return c0, true
}

// each calls fn with every instruction of block b that can run and what
// is known before it. The context passed is reused; fn must not keep it.
func (f *symFlow) each(b int, fn func(i int, inst Instruction, c *instCtx)) {
	c := &instCtx{st: f.in[b].clone(), conds: make(map[string]pcond), tidRel: make(map[string]tidRelCond)}
	for i, inst := range f.g.Blocks[b].Instructions {
		if guardNever(inst.Predicate) {
			continue
		}
		fn(i, inst, c)
		c.note(inst)
		c.st.step(inst)
	}
}

// note records what inst tells conds and tidRel, before its effect on
// the register state.
func (c *instCtx) note(inst Instruction) {
	always, _ := guard(inst.Predicate)
	if dst, ic, ok := isetp(inst, c.st); ok && always {
		for k, d := range dst {
			if d != "PT" && d != "UPT" {
				ic.neg = k == 1
				c.forget(d)
				c.conds[d] = ic
			}
		}
		if BaseOpcode(inst.Opcode) == "ISETP" {
			c.noteTidPhiRel(inst)
		}
		return
	}
	if always && BaseOpcode(inst.Opcode) == "ISETP" {
		if c.noteTidPhiRel(inst) {
			return
		}
	}
	defs, _, ok := DefsUses(inst)
	if !ok {
		clear(c.conds)
		clear(c.tidRel)
		return
	}
	for _, r := range defs {
		if r.Class == Pred || r.Class == UPred {
			c.forget(r.String())
		}
	}
}

// noteTidPhiRel records an unsigned ISETP comparing tid with a phi atom.
func (c *instCtx) noteTidPhiRel(inst Instruction) bool {
	_, mods, _ := strings.Cut(inst.Opcode, ".")
	ops := splitOperands(inst.Operands)
	if len(ops) != 5 || strings.TrimSpace(ops[4]) != "PT" {
		return false
	}
	var cmp string
	unsigned, andOp := false, false
	for _, m := range strings.Split(mods, ".") {
		switch m {
		case "LT", "LE", "GT", "GE":
			cmp = m
		case "U32":
			unsigned = true
		case "AND":
			andOp = true
		default:
			return false
		}
	}
	if !unsigned || !andOp || cmp == "" {
		return false
	}
	a, b := c.st.operand(ops[2]), c.st.operand(ops[3])
	if b.equal(tidAtom) {
		a, b = b, a
		cmp = map[string]string{"LT": "GT", "LE": "GE", "GT": "LT", "GE": "LE"}[cmp]
	}
	if !a.equal(tidAtom) || b.unknown || b.c != 0 || len(b.terms) != 1 || b.terms[0].coef != 1 || !strings.HasPrefix(b.terms[0].key, "phi@") {
		return false
	}
	phiKey := b.terms[0].key
	for k, d := range ops[:2] {
		d = strings.TrimSpace(d)
		if d == "PT" || d == "UPT" {
			continue
		}
		delete(c.tidRel, d)
		delete(c.tidRel, "!"+d)
		// For k==0 (Pd), predicate d holds when cmp holds; !d holds when !cmp holds.
		// For k==1 (Pq), reversed.
		tKey, fKey := d, "!"+d
		if k == 1 {
			tKey, fKey = fKey, tKey
		}
		switch cmp {
		case "LT":
			c.tidRel[tKey] = tidRelCond{phiKey: phiKey, strict: true}
		case "LE":
			c.tidRel[tKey] = tidRelCond{phiKey: phiKey, strict: false}
		case "GE":
			c.tidRel[fKey] = tidRelCond{phiKey: phiKey, strict: true}
		case "GT":
			c.tidRel[fKey] = tidRelCond{phiKey: phiKey, strict: false}
		}
	}
	return true
}

// forget drops what is known through predicate p.
func (c *instCtx) forget(p string) {
	delete(c.conds, p)
	delete(c.tidRel, p)
	delete(c.tidRel, "!"+p)
}

// postDominates reports whether every path from block from to the
// function exit passes block b (or b is from).
func (f *symFlow) postDominates(b, from int) bool {
	for x := from; ; x = f.ipdom[x] {
		if x == b {
			return true
		}
		if x >= f.exit || x < 0 {
			return false
		}
	}
}

// runsAll reports whether every thread that enters block b and does not
// leave the function first runs its instruction i: it is unguarded and
// reached (see [symFlow.reaches]).
func (f *symFlow) runsAll(b, i int) bool {
	always, _ := guard(f.g.Blocks[b].Instructions[i].Predicate)
	return always && f.reaches(b, i)
}

// reaches reports whether every thread that enters block b reaches its
// instruction i: no earlier instruction of the block can leave or branch
// away.
func (f *symFlow) reaches(b, i int) bool {
	for _, inst := range f.g.Blocks[b].Instructions[:i] {
		if exits(inst) {
			return false
		}
		if c, ok := Classify(inst.Opcode); ok && c.Branch && !guardNever(inst.Predicate) {
			return false
		}
	}
	return true
}

// evalTid returns s for threadIdx.x = t, if s depends on nothing but
// threadIdx.x.
func evalTid(s sym, t int64) (int64, bool) {
	if s.unknown {
		return 0, false
	}
	v := s.c
	for _, tm := range s.terms {
		if tm.key != "tid" {
			return 0, false
		}
		v += tm.coef * t
	}
	return v, true
}

// isBarrier reports whether inst is a CTA barrier instruction of any kind.
func isBarrier(inst Instruction) bool {
	return BaseOpcode(inst.Opcode) == "BAR"
}

// opcodeMods returns the modifiers of an opcode, dot-separated, with a
// leading and trailing dot: ".SYNC.DEFER_BLOCKING.".
func opcodeMods(op string) string {
	_, mods, _ := strings.Cut(op, ".")
	return "." + mods + "."
}

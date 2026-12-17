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
			from = append(from, newAsyncState())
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
	return f, nil
}

// An instCtx is what is known before one instruction of a block.
type instCtx struct {
	st asyncState

	// conds holds the conditions ISETPs earlier in the block wrote to
	// predicates, by name, until the predicate is written again.
	conds map[string]pcond

	// guarded holds register values that guarded instructions earlier in
	// the block wrote, which hold wherever the same guard does: ptxas
	// if-converts a short branch into a run of instructions under one
	// guard.
	guarded map[Register]guardedVal
}

type guardedVal struct {
	guard string // as written: "@!P0"
	v     sym
}

// under returns the register state an instruction guarded by g sees.
func (c *instCtx) under(g string) asyncState {
	if always, _ := guard(g); always || len(c.guarded) == 0 {
		return c.st
	}
	g = strings.TrimSpace(g)
	st := c.st.clone()
	for r, gv := range c.guarded {
		if gv.guard == g {
			st.set(r, gv.v)
		}
	}
	return st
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
	f.eachGuarded(b, make(map[Register]guardedVal), fn)
}

// eachGuarded is each with the known guarded values on entry to b.
// It leaves the values on exit in guarded.
func (f *symFlow) eachGuarded(b int, guarded map[Register]guardedVal, fn func(i int, inst Instruction, c *instCtx)) {
	c := &instCtx{st: f.in[b].clone(), conds: make(map[string]pcond), guarded: guarded}
	for i, inst := range f.g.Blocks[b].Instructions {
		if guardNever(inst.Predicate) {
			continue
		}
		fn(i, inst, c)
		c.note(inst)
		c.st.step(inst)
	}
}

// note records what inst tells conds and guarded, before its effect on
// the register state.
func (c *instCtx) note(inst Instruction) {
	always, _ := guard(inst.Predicate)
	g := strings.TrimSpace(inst.Predicate)
	var v sym
	var modelled bool
	if !always {
		v, modelled = c.under(g).value(inst)
	}
	if dst, ic, ok := isetp(inst, c.st); ok && always {
		for k, d := range dst {
			if d != "PT" && d != "UPT" {
				ic.neg = k == 1
				c.forget(d)
				c.conds[d] = ic
			}
		}
		return
	}
	defs, _, ok := DefsUses(inst)
	if !ok {
		clear(c.conds)
		clear(c.guarded)
		return
	}
	for k, r := range defs {
		switch {
		case r.Class == Pred || r.Class == UPred:
			c.forget(r.String())
		case r.Class == GPR || r.Class == UGPR:
			delete(c.guarded, r)
			if k == 0 && modelled && !r.Sink() {
				c.guarded[r] = guardedVal{g, v}
			}
		}
	}
}

// forget drops what is known through predicate p.
func (c *instCtx) forget(p string) {
	delete(c.conds, p)
	for r, gv := range c.guarded {
		if strings.TrimPrefix(strings.TrimPrefix(gv.guard, "@"), "!") == p {
			delete(c.guarded, r)
		}
	}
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

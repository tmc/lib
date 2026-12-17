package ptxdrf

import (
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// A laneCond is a lane predicate an instruction executes under: the
// guard g of instruction at, which holds or fails as want says.
type laneCond struct {
	at   int
	g    *ptxast.Guard
	want bool
}

// taken returns the successor of branch b when its guard holds, or -1.
func (ic *instCFG) taken(b int) int {
	for _, s := range ic.succs[b] {
		if s != b+1 {
			return s
		}
	}
	return -1
}

// laneConds returns the lane predicates instruction i executes under:
// its own guard and the arm of each lane-selective branch whose region
// holds it.
func (ic *instCFG) laneConds(i int) []laneCond {
	var conds []laneCond
	if g := ic.ins[i].Guard; g != nil && ic.laneGuard[i] {
		conds = append(conds, laneCond{i, g, true})
	}
	for b, in := range ic.ins {
		if in.Mnemonic != "bra" || !ic.laneGuard[b] || len(ic.succs[b]) != 2 {
			continue
		}
		inTaken := ic.region(b, ic.taken(b))[i]
		inFall := ic.region(b, b+1)[i]
		if inTaken != inFall {
			conds = append(conds, laneCond{b, in.Guard, inTaken})
		}
	}
	return conds
}

// waiterLanes reports whether some thread of the CTA executes
// instruction i under its lane predicates (see waiters).
func (ic *instCFG) waiterLanes(i int) bool {
	_, sel, ok := ic.waiters(i)
	return ok && (sel == nil || slices.Contains(sel, 1))
}

// waiters evaluates the lane predicates instruction i executes under
// (see laneConds) for every thread of a CTA of .reqntid or .maxntid
// threads, from the one definition of each register that reaches its
// use. With neither, it evaluates thread 0 alone, which every CTA has.
// sel[t] is 1 when thread t executes i, 0 when it does not and -1 when
// unknown. ok is false when a predicate cannot be evaluated exactly;
// sel is nil when i runs under elect.sync alone, which selects some
// thread but not a known one.
func (ic *instCFG) waiters(i int) (e *laneEval, sel []int8, ok bool) {
	e = newLaneEval(ic)
	sel = make([]int8, e.p.n)
	for t := range sel {
		sel[t] = 1
	}
	conds := ic.laneConds(i)
	if len(conds) == 1 && e.elected(conds[0].at, conds[0].g.Pred, conds[0].want != conds[0].g.Neg) {
		return e, nil, true
	}
	for _, c := range conds {
		_, pv, ok := e.at(c.at, c.g.Pred)
		if !ok || pv == nil || pv.cond != "" {
			return e, nil, false
		}
		flip := c.g.Neg != !c.want
		for t := range sel {
			b := pv.bits[t]
			if b >= 0 && flip {
				b = 1 - b
			}
			switch {
			case sel[t] == 0 || b == 0:
				sel[t] = 0
			case b < 0:
				sel[t] = -1
			}
		}
	}
	return e, sel, true
}

// region returns the instructions reachable from s, an arm of branch b,
// before b's post-dominators.
func (ic *instCFG) region(b, s int) []bool {
	n := len(ic.ins)
	vis := make([]bool, n)
	queue := []int{s}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		if u < 0 || vis[u] || ic.pdom[b][u] {
			continue
		}
		vis[u] = true
		queue = append(queue, ic.succs[u]...)
	}
	return vis
}

// A laneEval evaluates registers for every thread of a CTA using the
// prog evaluator, from the one definition that reaches each use.
type laneEval struct {
	ic      *instCFG
	p       *prog
	all     []int
	noShape bool
	memo    map[int]*group
	busy    map[int]bool
}

func newLaneEval(ic *instCFG) *laneEval {
	n, dims := blockThreads(ic.f)
	e := &laneEval{ic: ic, memo: map[int]*group{}, busy: map[int]bool{}}
	if n == 0 {
		n, dims, e.noShape = 1, [3]int{1, 1, 1}, true
	}
	e.p = &prog{f: ic.f, n: n, dims: dims, shared: map[string]bool{}, conds: map[string]*cond{}}
	for t := range n {
		e.all = append(e.all, t)
	}
	return e
}

// reachingDef returns the one instruction whose write of r reaches i on
// every path from the entry, or false.
func (ic *instCFG) reachingDef(i int, r string) (int, bool) {
	def := -1
	vis := make([]bool, len(ic.ins))
	queue := append([]int(nil), ic.preds[i]...)
	if len(queue) == 0 {
		return 0, false
	}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		if vis[u] {
			continue
		}
		vis[u] = true
		defs, _, _ := ptxpass.Access(ic.ins[u])
		if slices.Contains(defs, r) {
			if def >= 0 && def != u {
				return 0, false
			}
			def = u
			continue
		}
		if len(ic.preds[u]) == 0 {
			return 0, false
		}
		queue = append(queue, ic.preds[u]...)
	}
	return def, def >= 0
}

// at returns the value of r at entry to instruction i for every thread:
// an integer or a predicate.
func (e *laneEval) at(i int, r string) (*val, *pval, bool) {
	d, ok := e.ic.reachingDef(i, r)
	if !ok {
		return nil, nil, false
	}
	g, ok := e.def(d)
	if !ok {
		return nil, nil, false
	}
	if pv := g.preds[r]; pv != nil {
		return nil, pv, true
	}
	if v := g.regs[r]; v != nil && !v.unknown {
		return v, nil, true
	}
	return nil, nil, false
}

// def evaluates instruction d, unguarded, for every thread.
func (e *laneEval) def(d int) (*group, bool) {
	if g, ok := e.memo[d]; ok {
		return g, g != nil
	}
	if e.busy[d] {
		return nil, false
	}
	e.busy[d] = true
	defer delete(e.busy, d)
	g, ok := e.eval(e.ic.ins[d], d)
	if !ok {
		g = nil
	}
	e.memo[d] = g
	return g, ok
}

func (e *laneEval) eval(in *ptxast.Instr, d int) (*group, bool) {
	if in.Guard != nil || len(in.Args) < 2 {
		return nil, false
	}
	pred := in.Mnemonic == "setp" || in.HasMod("pred") && slices.Contains([]string{"mov", "and", "or", "xor", "not"}, in.Mnemonic)
	if !pred && !modeled(in) {
		return nil, false
	}
	g := &group{members: e.all, regs: map[string]*val{}, preds: map[string]*pval{}}
	for _, a := range in.Args[1:] {
		if x, ok := a.(*ptxast.Not); ok {
			a = x.X
		}
		r, ok := a.(*ptxast.Reg)
		if !ok {
			continue
		}
		if ptx.IsSpecialRegister(r.Base()) {
			// %ntid is the CTA shape, which no shape leaves unknown.
			if e.noShape && !isTidReg(r.Name) {
				return nil, false
			}
			continue
		}
		v, pv, ok := e.at(d, r.Name)
		if !ok {
			return nil, false
		}
		if pv != nil {
			g.preds[r.Name] = pv
		} else {
			g.regs[r.Name] = v
		}
	}
	e.p.define(g, in, e.all, nil)
	return g, true
}

// elected reports whether r at i is, with polarity want, the predicate
// of an unguarded elect.sync over a full warp mask, possibly through
// mov.pred and not.pred. Some thread of each warp that executes the
// elect.sync is elected (PTX 9.7.13.10).
func (e *laneEval) elected(i int, r string, want bool) bool {
	for range len(e.ic.ins) {
		d, ok := e.ic.reachingDef(i, r)
		if !ok {
			return false
		}
		in := e.ic.ins[d]
		if in.Guard != nil {
			return false
		}
		switch {
		case in.Mnemonic == "elect":
			pr, ok := in.Args[0].(*ptxast.Pair)
			if !ok || len(in.Args) != 2 {
				return false
			}
			dst, ok := pr.B.(*ptxast.Reg)
			m, ok2 := in.Args[1].(*ptxast.Imm)
			if !ok || !ok2 || dst.Name != r {
				return false
			}
			k, ok := m.Int()
			return want && ok && uint32(k) == 0xffffffff
		case in.HasMod("pred") && (in.Mnemonic == "mov" || in.Mnemonic == "not") && len(in.Args) == 2:
			src, ok := in.Args[1].(*ptxast.Reg)
			if !ok {
				return false
			}
			if in.Mnemonic == "not" {
				want = !want
			}
			i, r = d, src.Name
		default:
			return false
		}
	}
	return false
}

// skipsPoll returns the instructions that every thread executing
// poll p can reach from the entry without executing p or another
// unguarded poll. A data branch or a data guard may skip a poll in any
// thread. Each lane branch is followed along the arm the thread takes;
// when the threads that execute p are not known, along the arm that
// leads to p for the branches over p, and both arms for the others.
func (ic *instCFG) skipsPoll(p int, polls []bool) []bool {
	e, sel, ok := ic.waiters(p)
	if !ok || sel == nil {
		return ic.bypass(p, polls, nil, -1)
	}
	var out []bool
	seen := map[string]bool{}
	for t, s := range sel {
		if s != 1 {
			continue
		}
		arm := ic.laneArms(e, t)
		key := fmt.Sprint(arm)
		if seen[key] {
			continue
		}
		seen[key] = true
		r := ic.bypass(p, polls, arm, t)
		if out == nil {
			out = r
			continue
		}
		for i := range out {
			out[i] = out[i] && r[i]
		}
	}
	if out == nil {
		out = make([]bool, len(ic.ins))
	}
	return out
}

// laneArms returns, for each lane branch whose predicate is known for
// thread t, the successor t takes.
func (ic *instCFG) laneArms(e *laneEval, t int) map[int]int {
	arm := map[int]int{}
	for b, in := range ic.ins {
		if in.Mnemonic != "bra" || !ic.laneGuard[b] || len(ic.succs[b]) != 2 {
			continue
		}
		_, pv, ok := e.at(b, in.Guard.Pred)
		if !ok || pv == nil || pv.cond != "" || pv.bits[t] < 0 {
			continue
		}
		if (pv.bits[t] == 1) != in.Guard.Neg {
			arm[b] = ic.taken(b)
		} else {
			arm[b] = b + 1
		}
	}
	return arm
}

// bypass returns the instructions a thread executing poll p can reach
// from the entry without executing p or another unguarded poll, taking
// the successor arm[b] at each lane branch b in arm. With arm nil, it
// follows each lane branch over p along the arm that leads to p.
func (ic *instCFG) bypass(p int, polls []bool, arm map[int]int, t int) []bool {
	if arm == nil {
		arm = map[int]int{}
		for _, c := range ic.laneConds(p) {
			if c.at == p {
				continue
			}
			if c.want {
				arm[c.at] = ic.taken(c.at)
			} else {
				arm[c.at] = c.at + 1
			}
		}
	}
	stop := func(i int) bool {
		if i == p {
			return ic.ins[i].Guard == nil || ic.laneGuard[i]
		}
		return polls[i] && ic.ins[i].Guard == nil
	}
	vis := make([]bool, len(ic.ins))
	queue := []int{0}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		if vis[u] || stop(u) {
			continue
		}
		vis[u] = true
		for _, s := range ic.succs[u] {
			if a, ok := arm[u]; ok && s != a {
				continue
			}
			queue = append(queue, s)
		}
	}
	return vis
}

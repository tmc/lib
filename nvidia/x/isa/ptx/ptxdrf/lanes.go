package ptxdrf

import (
	"slices"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// waiterLanes reports whether some thread of the CTA executes
// instruction i under the lane predicates that guard it: its own guard
// and the arm of each lane-selective branch whose region holds it.
//
// It evaluates each predicate for every thread of a CTA of .reqntid or
// .maxntid threads, from the one definition of each register that
// reaches its use. With neither, it evaluates thread 0 alone, which
// every CTA has. It reports false, unknown, for a predicate it cannot
// evaluate exactly.
func (ic *instCFG) waiterLanes(i int) bool {
	type laneCond struct {
		at   int
		g    *ptxast.Guard
		want bool
	}
	var conds []laneCond
	if g := ic.ins[i].Guard; g != nil && ic.laneGuard[i] {
		conds = append(conds, laneCond{i, g, true})
	}
	for b, in := range ic.ins {
		if in.Mnemonic != "bra" || !ic.laneGuard[b] || len(ic.succs[b]) != 2 {
			continue
		}
		taken := ic.succs[b][0]
		if taken == b+1 {
			taken = ic.succs[b][1]
		}
		inTaken := ic.region(b, taken)[i]
		inFall := ic.region(b, b+1)[i]
		if inTaken != inFall {
			conds = append(conds, laneCond{b, in.Guard, inTaken})
		}
	}
	if len(conds) == 0 {
		return true
	}

	e := newLaneEval(ic)
	if len(conds) == 1 && e.elected(conds[0].at, conds[0].g.Pred, conds[0].want != conds[0].g.Neg) {
		return true
	}
	sel := make([]int8, e.p.n)
	for t := range sel {
		sel[t] = 1
	}
	for _, c := range conds {
		_, pv, ok := e.at(c.at, c.g.Pred)
		if !ok || pv == nil || pv.cond != "" {
			return false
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
	return slices.Contains(sel, 1)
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
		if u < 0 || u >= n || vis[u] || ic.pdom[b][u] {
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

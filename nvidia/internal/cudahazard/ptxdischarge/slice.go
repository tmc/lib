package ptxdischarge

import (
	"context"
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
	"github.com/tmc/lib/nvidia/x/host/equiv"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// A slicer encodes the values of registers at program points as
// bit-vector terms over the kernel's inputs, exactly as PTX computes
// them, 32-bit wraps included. A value it cannot encode, such as a load
// from memory or the result of an operation it does not model, is a
// fresh variable: any value at all. Fresh variables only add behaviors,
// so a property proved over the terms holds of the kernel.
//
// A loop's iteration is a variable. A basic induction variable of the
// loop at iteration t is its value on entry plus t times its step. Facts
// about the iteration, such as the down-counter staying positive, are
// candidates that z3 must prove: true on entry, and kept by every
// iteration that takes the back edge (Houdini's algorithm). A loop the
// value may have bypassed has a Boolean that says it ran, and its facts
// hold only when it did.
type slicer struct {
	*shared
	iter  map[*loop]*equiv.Term
	ran   map[*loop]*equiv.Term
	cache map[valKey]*equiv.Term
	facts []*equiv.Term // side conditions of the terms built so far
	depth int
}

// shared is the state a slicer and the slicers it starts for loop
// invariants have in common.
type shared struct {
	p      *prog
	k      *ptxhazard.Contract
	b      *equiv.Builder
	solver equiv.Solver
	ctx    context.Context
	assume []*equiv.Term // bounds of inputs; always true
	syms   map[string]*equiv.Term
	fresh  int
	inv    map[*loop][]cand // proved invariants
	q      int
	time   time.Duration
	err    error
}

type valKey struct {
	r     string
	pc, w int
}

// A cand is a candidate loop invariant: a relation between an
// induction variable at iteration t and its value on entry.
type cand struct {
	r    string
	kind int
}

const (
	candPosS = iota // v >s 0
	candNonNegS
	candPosU
	candLeS // v <=s init
	candGeS
	candLeU
	candGeU
	candAligned // v & (|step|-1) == 0, for a power-of-two step
	numCands
)

// maxDepth bounds the nesting of value lookups; deeper values are fresh.
const maxDepth = 400

func newShared(ctx context.Context, p *prog, k *ptxhazard.Contract, s equiv.Solver) *shared {
	return &shared{p: p, k: k.ForFunc(p.fn), b: equiv.NewBuilder(), solver: s, ctx: ctx,
		syms: map[string]*equiv.Term{}, inv: map[*loop][]cand{}}
}

// slicer returns a slicer with no loops bound.
func (sh *shared) slicer() *slicer {
	return &slicer{shared: sh, iter: map[*loop]*equiv.Term{}, ran: map[*loop]*equiv.Term{}, cache: map[valKey]*equiv.Term{}}
}

// child returns a slicer that shares s's inputs but binds l, and the
// loops inside it, afresh.
func (s *slicer) child(l *loop) *slicer {
	c := &slicer{shared: s.shared, iter: map[*loop]*equiv.Term{}, ran: map[*loop]*equiv.Term{}, cache: map[valKey]*equiv.Term{}, depth: s.depth}
	for m, t := range s.iter {
		if !l.body[m.head] {
			c.iter[m] = t
			if r, ok := s.ran[m]; ok {
				c.ran[m] = r
			}
		}
	}
	return c
}

func (s *slicer) freshVar(w int) *equiv.Term {
	s.fresh++
	name := "free" + strconv.Itoa(s.fresh)
	if w == 0 {
		return s.b.Var(name, equiv.BoolSort)
	}
	return s.b.Var(name, equiv.BVSort(w))
}

// sym returns the variable of a contract symbol of width w, bounded by
// its contract interval.
func (s *slicer) sym(name string, w int) *equiv.Term {
	key := name + "/" + strconv.Itoa(w)
	if v, ok := s.syms[key]; ok {
		return v
	}
	v := s.b.Var(key, equiv.BVSort(w))
	s.syms[key] = v
	iv, ok := s.k.Bounds(name, w)
	if ok && (w >= 64 || iv.Lo >= -(1<<(w-1)) && iv.Hi < 1<<w) {
		lo, hi := s.b.BV(uint64(iv.Lo), w), s.b.BV(uint64(iv.Hi), w)
		if iv.Lo >= 0 {
			s.assume = append(s.assume, s.b.Ule(lo, v), s.b.Ule(v, hi))
		} else {
			s.assume = append(s.assume, s.b.Sle(lo, v), s.b.Sle(v, hi))
		}
	}
	return v
}

// products returns the contract's product bounds over the symbols
// declared so far. A bound with an undeclared symbol or one that can be
// negative is left out, which only weakens the assumptions.
func (s *slicer) products() []*equiv.Term {
	var out []*equiv.Term
	const w = 4 * 64
next:
	for _, pr := range s.k.Products {
		if len(pr.Terms) == 0 || len(pr.Terms) > 3 || pr.Max < 0 {
			continue
		}
		t := s.b.BV(1, w)
		for _, name := range pr.Terms {
			var v *equiv.Term
			for _, bits := range []int{32, 64, 16, 8} {
				if x, ok := s.syms[name+"/"+strconv.Itoa(bits)]; ok {
					v = x
					break
				}
			}
			iv, ok := s.k.Bounds(name, 32)
			if v == nil || !ok || iv.Lo < 0 {
				continue next
			}
			t = s.b.Mul(t, s.b.ZeroExt(v, w))
		}
		out = append(out, s.b.Ule(t, s.b.BV(uint64(pr.Max), w)))
	}
	return out
}

// bind returns the iteration variable of l, binding it, with l's proved
// invariants, on first use.
func (s *slicer) bind(l *loop) *equiv.Term {
	if t, ok := s.iter[l]; ok {
		return t
	}
	t := s.freshVar(64)
	s.iter[l] = t
	ran := s.freshVar(0)
	s.ran[l] = ran
	cs, ok := s.inv[l]
	if !ok {
		cs = s.houdini(l)
		s.inv[l] = cs
	}
	inits := s.inits(l)
	for _, c := range cs {
		if f := s.candTerm(l, c, inits, t); f != nil {
			s.facts = append(s.facts, s.b.Or(s.b.Not(ran), f))
		}
	}
	return t
}

// running returns the condition that l ran: true for a loop bound
// directly, as the one whose invariants are being proved is.
func (s *slicer) running(l *loop) *equiv.Term {
	s.bind(l)
	if r, ok := s.ran[l]; ok {
		return r
	}
	return s.b.Bool(true)
}

// inits returns the values of l's induction variables on entry.
func (s *slicer) inits(l *loop) map[string]*equiv.Term {
	out := map[string]*equiv.Term{}
	for r, v := range l.ivs {
		out[r] = s.entry(r, l, v.width)
	}
	return out
}

// ivTerm returns induction variable r of l at iteration t.
func (s *slicer) ivTerm(l *loop, r string, init, t *equiv.Term) *equiv.Term {
	v := l.ivs[r]
	step := s.b.BV(uint64(v.step), v.width)
	return s.b.Add(init, s.b.Mul(step, s.b.Resize(t, v.width, false)))
}

func (s *slicer) candTerm(l *loop, c cand, inits map[string]*equiv.Term, t *equiv.Term) *equiv.Term {
	init := inits[c.r]
	if init == nil {
		return nil
	}
	v := l.ivs[c.r]
	x := s.ivTerm(l, c.r, init, t)
	zero := s.b.BV(0, v.width)
	switch c.kind {
	case candPosS:
		return s.b.Slt(zero, x)
	case candNonNegS:
		return s.b.Sle(zero, x)
	case candPosU:
		return s.b.Ult(zero, x)
	case candLeS:
		return s.b.Sle(x, init)
	case candGeS:
		return s.b.Sle(init, x)
	case candLeU:
		return s.b.Ule(x, init)
	case candGeU:
		return s.b.Ule(init, x)
	case candAligned:
		step := v.step
		if step < 0 {
			step = -step
		}
		if step < 2 || step&(step-1) != 0 {
			return nil
		}
		m := s.b.BV(uint64(step-1), v.width)
		return s.b.Eq(s.b.BVAnd(x, m), zero)
	}
	return nil
}

// houdini returns the candidates that hold on entry to l and that every
// iteration taking the back edge keeps.
func (s *slicer) houdini(l *loop) []cand {
	if len(l.ivs) == 0 {
		return nil
	}
	c := s.child(l)
	t := c.freshVar(64)
	c.iter[l] = t
	c.inv[l] = nil // while proving l's invariants, assume none of them
	entry := c.pathFacts(l.head)
	inits := c.inits(l)
	var cs []cand
	for r := range l.ivs {
		for k := range numCands {
			cs = append(cs, cand{r, k})
		}
	}
	// Entry: t = 0.
	zero := c.b.BV(0, 64)
	var keep []cand
	for _, x := range cs {
		f := c.candTerm(l, x, inits, zero)
		if f == nil {
			continue
		}
		if c.valid(append(entry, c.facts...), f) {
			keep = append(keep, x)
		}
	}
	// Step: the candidates at t and the back edge give them at t+1.
	latch := c.p.ins[l.latch()]
	cont := c.b.Bool(true)
	if g := latch.Guard; g != nil {
		cont = c.value(g.Pred, l.latch(), 0)
		if g.Neg {
			cont = c.b.Not(cont)
		}
	}
	next := c.b.Add(t, c.b.BV(1, 64))
	for changed := true; changed && len(keep) > 0; {
		changed = false
		hyp := append(append(entry, c.facts...), cont)
		for _, x := range keep {
			hyp = append(hyp, c.candTerm(l, x, inits, t))
		}
		var out []cand
		for _, x := range keep {
			if c.valid(hyp, c.candTerm(l, x, inits, next)) {
				out = append(out, x)
			} else {
				changed = true
			}
		}
		keep = out
	}
	s.inv[l] = keep
	return keep
}

// valid reports whether the assumptions and hyp imply f, by z3.
func (s *slicer) valid(hyp []*equiv.Term, f *equiv.Term) bool {
	q := &equiv.Query{Assert: append(append(append(append([]*equiv.Term(nil), s.assume...), s.products()...), hyp...), s.b.Not(f))}
	res, err := s.solve(q)
	return err == nil && res.Status == equiv.Unsat
}

func (s *slicer) solve(q *equiv.Query) (*equiv.Result, error) {
	start := time.Now()
	res, err := s.solver.Solve(s.ctx, q)
	s.time += time.Since(start)
	s.q++
	if err != nil && s.err == nil {
		s.err = err
	}
	return res, err
}

// pathFacts returns the conditions of the guarded branches whose
// outcome every path from the entry to pc takes.
func (s *slicer) pathFacts(pc int) []*equiv.Term {
	var out []*equiv.Term
	for b, in := range s.p.ins {
		if in.Mnemonic != "bra" || in.Guard == nil || len(s.p.succ[b]) != 2 {
			continue
		}
		taken, fall := s.p.succ[b][0], s.p.succ[b][1]
		if taken == fall {
			continue
		}
		for _, e := range [2]int{taken, fall} {
			if s.p.reachableWithout(pc, b, e) {
				continue
			}
			g := s.value(in.Guard.Pred, b, 0)
			if in.Guard.Neg != (e == fall) {
				g = s.b.Not(g)
			}
			out = append(out, g)
		}
	}
	return out
}

// value returns the value of register r at the start of pc, as a w-bit
// term, or a Boolean for w = 0.
func (s *slicer) value(r string, pc, w int) *equiv.Term {
	key := valKey{r, pc, w}
	if t, ok := s.cache[key]; ok {
		return t
	}
	var t *equiv.Term
	if s.depth > maxDepth {
		t = s.freshVar(w)
	} else {
		s.depth++
		l := s.p.innermost(pc)
		switch {
		case l != nil && l.irreducible:
			t = s.freshVar(w)
		case l != nil && pc == l.head:
			t = s.header(r, l, w)
		default:
			t = s.reach(r, s.p.pred[pc], l, w)
		}
		s.depth--
	}
	s.cache[key] = t
	return t
}

// reach returns the value of r at the end of the instructions starts,
// all in the current iteration of l (nil l: outside every loop).
func (s *slicer) reach(r string, starts []int, l *loop, w int) *equiv.Term {
	if l != nil && l.irreducible {
		return s.freshVar(w)
	}
	defs, open := s.p.within(r, starts, l)
	var alts []alt
	for _, d := range defs {
		v, cond := s.def(r, d, l, w)
		alts = append(alts, alt{v, cond})
	}
	if open {
		if l == nil {
			alts = append(alts, alt{}) // unset at the entry
		} else {
			alts = append(alts, alt{v: s.header(r, l, w)})
		}
	}
	return s.oneOf(alts, w)
}

// An alt is a value a register may hold, when cond (if not nil) holds.
// A nil value is any value.
type alt struct {
	v, cond *equiv.Term
}

// oneOf returns a term equal to one of alts.
func (s *slicer) oneOf(alts []alt, w int) *equiv.Term {
	if len(alts) == 1 && alts[0].v != nil && alts[0].cond == nil {
		return alts[0].v
	}
	v := s.freshVar(w)
	var eqs []*equiv.Term
	for _, a := range alts {
		if a.v == nil {
			return v
		}
		e := s.b.Eq(v, a.v)
		if a.cond != nil {
			e = s.b.And(e, a.cond)
		}
		eqs = append(eqs, e)
	}
	if len(eqs) > 0 {
		s.facts = append(s.facts, s.b.Or(eqs...))
	}
	return v
}

// header returns the value of r at the start of the current iteration
// of l: for a basic induction variable, its value on entry plus the
// iteration times its step; for a register l does not write, its value
// on entry; otherwise unknown.
func (s *slicer) header(r string, l *loop, w int) *equiv.Term {
	if l.irreducible {
		return s.freshVar(w)
	}
	if v, ok := l.ivs[r]; ok && v.width == w {
		return s.ivTerm(l, r, s.entry(r, l, w), s.bind(l))
	}
	if s.p.writesIn(l, r) {
		return s.freshVar(w)
	}
	return s.entry(r, l, w)
}

// entry returns the value of r on entry to l.
func (s *slicer) entry(r string, l *loop, w int) *equiv.Term {
	key := valKey{r, -1 - l.head, w}
	if t, ok := s.cache[key]; ok {
		return t
	}
	t := s.reach(r, s.p.outside(l), s.p.parent(l), w)
	s.cache[key] = t
	return t
}

// def returns the value instruction d writes to r, in the current
// iteration of l, or nil if it is unknown. If d is in a loop nested in l,
// its value is the one from that loop's last iteration, if it runs there,
// and cond is that the loop ran.
func (s *slicer) def(r string, d int, l *loop, w int) (v, cond *equiv.Term) {
	if in := s.p.innermost(d); in != l {
		if in == nil || s.p.parent(in) != l || !s.p.lastIteration(in, d) {
			return nil, nil
		}
		cond = s.running(in)
	}
	if !s.p.exact[d] && s.p.ins[d].Guard == nil {
		return nil, nil
	}
	t := s.trans(r, d)
	if t == nil || termWidth(t) != w {
		return nil, nil
	}
	return t, cond
}

func termWidth(t *equiv.Term) int {
	if t.Sort().Kind == equiv.KindBool {
		return 0
	}
	return t.Sort().Width
}

// operand returns operand a of the instruction at pc as a w-bit term,
// or nil.
func (s *slicer) operand(a ptxast.Operand, pc, w int) *equiv.Term {
	switch a := a.(type) {
	case *ptxast.Imm:
		x, ok := immArg(a)
		if !ok || w == 0 {
			return nil
		}
		return s.b.BV(uint64(x), w)
	case *ptxast.Reg:
		if t, ok := s.special(a.Name, w); ok {
			return t
		}
		if strings.Contains(a.Name, ".") {
			return nil // a vector component
		}
		return s.value(a.Name, pc, w)
	case *ptxast.Not:
		x := s.operand(a.X, pc, 0)
		if x == nil {
			return nil
		}
		return s.b.Not(x)
	}
	return nil
}

// special returns a special register as a w-bit term.
func (s *slicer) special(name string, w int) (*equiv.Term, bool) {
	base, d, _ := strings.Cut(name, ".")
	var t *equiv.Term
	switch base {
	case "%tid", "%ctaid":
		n := "ntid." + d
		if base == "%ctaid" {
			n = "nctaid." + d
		}
		t = s.b.Var(strings.TrimPrefix(base, "%")+"."+d, equiv.BVSort(32))
		if _, ok := s.syms["idx/"+name]; !ok {
			s.syms["idx/"+name] = t
			s.assume = append(s.assume, s.b.Ult(t, s.sym(n, 32)))
		}
	case "%ntid", "%nctaid":
		t = s.sym(strings.TrimPrefix(base, "%")+"."+d, 32)
	case "%laneid":
		t = s.b.Var("laneid", equiv.BVSort(32))
		if _, ok := s.syms["idx/laneid"]; !ok {
			s.syms["idx/laneid"] = t
			s.assume = append(s.assume, s.b.Ult(t, s.b.BV(32, 32)))
		}
	default:
		if strings.HasPrefix(name, "%") && isSpecial(name) {
			return s.freshVar(w), true
		}
		return nil, false
	}
	if w == 0 {
		return nil, true
	}
	return s.b.Resize(t, w, false), true
}

// trans returns the value the instruction at pc writes to r, or nil.
func (s *slicer) trans(r string, pc int) *equiv.Term {
	in := s.p.ins[pc]
	if len(in.Args) == 0 {
		return nil
	}
	b := s.b
	w, signed, ok := intType(in, 0)
	arg := func(i, w int) *equiv.Term {
		if i >= len(in.Args) {
			return nil
		}
		return s.operand(in.Args[i], pc, w)
	}
	pred := in.HasMod("pred")
	if pred {
		w, ok = 0, true
	}
	if !ok && in.Mnemonic != "setp" {
		return nil
	}
	if !isReg(in.Args[0], r) && in.Mnemonic != "setp" && in.Mnemonic != "ld" {
		return nil
	}
	two := func(f func(x, y *equiv.Term) *equiv.Term) *equiv.Term {
		x, y := arg(1, w), arg(2, w)
		if x == nil || y == nil {
			return nil
		}
		return f(x, y)
	}
	switch in.Mnemonic {
	case "mov":
		if _, ok := in.Args[1].(*ptxast.Sym); ok {
			return nil // an address
		}
		return arg(1, w)
	case "add":
		if in.HasMod("cc") || in.HasMod("sat") || isFloat(in) {
			return nil
		}
		return two(b.Add)
	case "sub":
		if in.HasMod("cc") || in.HasMod("sat") || isFloat(in) {
			return nil
		}
		return two(b.Sub)
	case "mul", "mad":
		if isFloat(in) || in.HasMod("cc") || in.HasMod("sat") {
			return nil
		}
		x, y := arg(1, w), arg(2, w)
		if x == nil || y == nil {
			return nil
		}
		var p *equiv.Term
		dw := w
		switch {
		case in.HasMod("lo"):
			p = b.Mul(x, y)
		case in.HasMod("wide"):
			dw = 2 * w
			p = b.Mul(b.Resize(x, dw, signed), b.Resize(y, dw, signed))
		case in.HasMod("hi"):
			p = b.Extract(b.Mul(b.Resize(x, 2*w, signed), b.Resize(y, 2*w, signed)), 2*w-1, w)
		default:
			return nil
		}
		if in.Mnemonic == "mad" {
			z := arg(3, dw)
			if z == nil {
				return nil
			}
			p = b.Add(p, z)
		}
		return p
	case "shl", "shr":
		x := arg(1, w)
		y := arg(2, 32)
		if x == nil || y == nil {
			return nil
		}
		y = b.Resize(y, w, false)
		switch {
		case in.Mnemonic == "shl":
			return b.Shl(x, y)
		case signed:
			return b.AShr(x, y)
		}
		return b.LShr(x, y)
	case "and", "or", "xor":
		if pred {
			x, y := arg(1, 0), arg(2, 0)
			if x == nil || y == nil {
				return nil
			}
			switch in.Mnemonic {
			case "and":
				return b.And(x, y)
			case "or":
				return b.Or(x, y)
			}
			return b.Not(b.Eq(x, y))
		}
		switch in.Mnemonic {
		case "and":
			return two(b.BVAnd)
		case "or":
			return two(b.BVOr)
		}
		return two(b.BVXor)
	case "not":
		x := arg(1, w)
		if x == nil {
			return nil
		}
		if pred {
			return b.Not(x)
		}
		return b.BVNot(x)
	case "neg":
		if isFloat(in) {
			return nil
		}
		x := arg(1, w)
		if x == nil {
			return nil
		}
		return b.Neg(x)
	case "min", "max":
		if isFloat(in) || len(in.Args) != 3 {
			return nil
		}
		return two(func(x, y *equiv.Term) *equiv.Term {
			lt := b.Ult(x, y)
			if signed {
				lt = b.Slt(x, y)
			}
			if in.Mnemonic == "min" {
				return b.Ite(lt, x, y)
			}
			return b.Ite(lt, y, x)
		})
	case "selp":
		if isFloat(in) {
			return nil
		}
		x, y, c := arg(1, w), arg(2, w), arg(3, 0)
		if x == nil || y == nil || c == nil {
			return nil
		}
		return b.Ite(c, x, y)
	case "setp":
		return s.setp(r, pc)
	case "cvt":
		if isFloat(in) || in.HasMod("sat") {
			return nil
		}
		sw, ssigned, ok := intType(in, 1)
		if !ok {
			return nil
		}
		x := arg(1, sw)
		if x == nil {
			return nil
		}
		return b.Resize(x, w, ssigned)
	case "div", "rem":
		if signed || isFloat(in) {
			return nil
		}
		y, ok := immArg(in.Args[2])
		if !ok || y == 0 {
			return nil
		}
		if in.Mnemonic == "div" {
			return two(b.UDiv)
		}
		return two(b.URem)
	case "ld":
		return s.loadParam(r, pc)
	}
	return nil
}

func isFloat(in *ptxast.Instr) bool {
	for _, m := range in.Mods {
		switch m {
		case "f16", "f16x2", "bf16", "bf16x2", "f32", "f64", "tf32", "e4m3", "e5m2":
			return true
		}
	}
	return false
}

// setp returns the predicate a setp writes to r.
func (s *slicer) setp(r string, pc int) *equiv.Term {
	in := s.p.ins[pc]
	if isFloat(in) || len(in.Args) != 3 {
		return nil // a float compare, or one combined with a predicate
	}
	neg := false
	switch d := in.Args[0].(type) {
	case *ptxast.Reg:
		if d.Base() != r {
			return nil
		}
	case *ptxast.Pair:
		switch {
		case isReg(d.A, r):
		case isReg(d.B, r):
			neg = true
		default:
			return nil
		}
	default:
		return nil
	}
	w, signed, ok := intType(in, 0)
	if !ok {
		return nil
	}
	x, y := s.operand(in.Args[1], pc, w), s.operand(in.Args[2], pc, w)
	if x == nil || y == nil {
		return nil
	}
	b := s.b
	lt, le := b.Ult, b.Ule
	if signed {
		lt, le = b.Slt, b.Sle
	}
	var t *equiv.Term
	for _, m := range in.Mods {
		switch m {
		case "eq":
			t = b.Eq(x, y)
		case "ne":
			t = b.Not(b.Eq(x, y))
		case "lt":
			t = lt(x, y)
		case "le":
			t = le(x, y)
		case "gt":
			t = lt(y, x)
		case "ge":
			t = le(y, x)
		case "lo":
			t = b.Ult(x, y)
		case "ls":
			t = b.Ule(x, y)
		case "hi":
			t = b.Ult(y, x)
		case "hs":
			t = b.Ule(y, x)
		}
	}
	if t == nil {
		return nil
	}
	if neg {
		t = b.Not(t)
	}
	return t
}

// loadParam returns the contract symbol a ld.param writes to r.
func (s *slicer) loadParam(r string, pc int) *equiv.Term {
	in := s.p.ins[pc]
	if !in.HasMod("param") && !in.HasMod("param::entry") || len(in.Args) != 2 || isFloat(in) {
		return nil
	}
	w, _, ok := intType(in, 0)
	if !ok {
		return nil
	}
	a, ok := in.Args[1].(*ptxast.Addr)
	if !ok {
		return nil
	}
	param, off, ok := s.paramAddr(a.Base, pc, 0)
	if !ok {
		return nil
	}
	dst := []ptxast.Operand{in.Args[0]}
	if v, ok := in.Args[0].(*ptxast.Vec); ok {
		dst = v.Elems
	}
	for i, d := range dst {
		if !isReg(d, r) {
			continue
		}
		sym := param
		if o := off + a.Offset + int64(i*w/8); o != 0 || len(dst) > 1 || a.Offset != 0 {
			sym += "@" + strconv.FormatInt(o, 10)
		}
		return s.sym(sym, w)
	}
	return nil
}

// paramAddr resolves an address operand to a parameter and offset, as
// the range pass names them.
func (s *slicer) paramAddr(a ptxast.Operand, pc, depth int) (string, int64, bool) {
	if depth > 16 {
		return "", 0, false
	}
	switch a := a.(type) {
	case *ptxast.Sym:
		if i, ok := s.p.params[a.Name]; ok {
			return "p" + strconv.Itoa(i), a.Offset, true
		}
	case *ptxast.Reg:
		defs, open := s.p.within(a.Base(), s.p.pred[pc], s.p.innermost(pc))
		if len(defs) != 1 || open {
			return "", 0, false
		}
		in := s.p.ins[defs[0]]
		switch in.Mnemonic {
		case "mov", "cvta":
			if len(in.Args) == 2 {
				return s.paramAddr(in.Args[1], defs[0], depth+1)
			}
		case "add":
			if len(in.Args) == 3 {
				if c, ok := immArg(in.Args[2]); ok {
					p, off, ok := s.paramAddr(in.Args[1], defs[0], depth+1)
					return p, off + c, ok
				}
			}
		}
	}
	return "", 0, false
}

func isSpecial(name string) bool {
	switch strings.SplitN(name, ".", 2)[0] {
	case "%clock", "%clock64", "%smid", "%nsmid", "%gridid", "%globaltimer", "%warpid", "%nwarpid",
		"%lanemask_eq", "%lanemask_lt", "%lanemask_le", "%lanemask_gt", "%lanemask_ge",
		"%cluster_ctaid", "%cluster_nctaid", "%cluster_ctarank", "%cluster_nctarank",
		"%clusterid", "%nclusterid", "%is_explicit_cluster", "%dynamic_smem_size", "%total_smem_size":
		return true
	}
	return false
}

// sliceSite decides site s of the entry by the slice: whether its
// product, computed from its 32-bit operands as integers, can leave the
// range that its widening keeps.
func (s *slicer) sliceSite(site ptxhazard.Site) (Verdict, string) {
	pc, ok := s.p.pcOf[site.Line]
	if !ok {
		return Unknown, "slice: site not found"
	}
	in := s.p.ins[pc]
	signed := site.Bound == math.MaxInt32
	const w = 66
	ext := func(i int) *equiv.Term {
		if i >= len(in.Args) {
			return nil
		}
		x := s.operand(in.Args[i], pc, 32)
		if x == nil {
			return nil
		}
		return s.b.Resize(x, w, signed)
	}
	x, y := ext(1), ext(2)
	if x == nil || y == nil {
		return Unknown, "slice: operand not encoded"
	}
	exact := s.b.Mul(x, y)
	if in.Mnemonic == "mad" {
		z := ext(3)
		if z == nil {
			return Unknown, "slice: operand not encoded"
		}
		exact = s.b.Add(exact, z)
	}
	// The constants are built from non-negative values: equiv.BV
	// takes at most 64 bits.
	lo := s.b.BV(0, w)
	if signed {
		lo = s.b.Neg(s.b.BV(1<<31, w))
	}
	bad := s.b.Or(s.b.Slt(exact, lo), s.b.Slt(s.b.BV(uint64(site.Bound), w), exact))
	facts := s.pathFacts(pc)
	// The loops around the site run.
	for _, l := range s.p.loops {
		if r, ok := s.ran[l]; ok && l.body[pc] {
			facts = append(facts, r)
		}
	}
	facts = append(facts, s.facts...)
	if s.err != nil {
		return Unknown, "slice: " + s.err.Error()
	}
	hyp := append(append(append([]*equiv.Term(nil), s.assume...), s.products()...), facts...)
	res, err := s.solve(&equiv.Query{Assert: append(hyp, bad)})
	if err != nil {
		return Unknown, "slice: " + err.Error()
	}
	switch res.Status {
	case equiv.Sat:
		return Unknown, "slice: sat"
	case equiv.Unknown:
		return Unknown, "slice: solver unknown"
	}
	res, err = s.solve(&equiv.Query{Assert: hyp})
	if err != nil || res.Status != equiv.Sat {
		return Unknown, fmt.Sprintf("slice: facts %v", res.Status)
	}
	return Proved, ""
}

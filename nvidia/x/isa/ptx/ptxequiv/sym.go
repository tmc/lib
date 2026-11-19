package ptxequiv

import (
	"bytes"
	"fmt"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/equiv"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// A Kernel is a PTX kernel under the semantics of this package. It
// implements equiv.Kernel.
type Kernel struct {
	name   string
	params []string // parameter names, by position
	insts  []inst
	widths map[string]int
	loop   *loopShape
	fused  string // why ptxas may contract mul and add, or ""
}

type loopShape struct {
	head, back int // first instruction and the backward bra
}

// Parse parses the PTX module src and returns its entry kernel named
// name, or its only entry kernel if name is empty.
func Parse(src []byte, name string) (*Kernel, error) {
	m, err := ptx.ParseBytes(src)
	if err != nil {
		return nil, fmt.Errorf("parse ptx: %w", err)
	}
	var pk *ptx.Kernel
	var entries []string
	for _, k := range m.Kernels {
		if !k.Entry || !k.Body {
			continue
		}
		entries = append(entries, k.Name)
		if k.Name == name || name == "" {
			if pk != nil && name == "" {
				return nil, fmt.Errorf("module has several kernels (%s); name one", strings.Join(entries, ", "))
			}
			pk = k
		}
	}
	if pk == nil {
		return nil, fmt.Errorf("no entry kernel %q in module (have %s)", name, strings.Join(entries, ", "))
	}
	insts, err := decode(pk)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", pk.Name, err)
	}
	lines := bytes.Split(src, []byte("\n"))
	body := string(bytes.Join(lines[pk.StartLine-1:min(pk.EndLine, len(lines))], []byte("\n")))
	widths, err := regWidths(body)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", pk.Name, err)
	}
	k := &Kernel{name: pk.Name, insts: insts, widths: widths}
	for _, p := range pk.Params {
		k.params = append(k.params, p.Name)
	}
	k.fused = contractible(insts)
	for i, in := range insts {
		if in.mnem == "bra" && in.target <= i {
			if k.loop != nil {
				return nil, fmt.Errorf("%s: more than one loop", pk.Name)
			}
			k.loop = &loopShape{head: in.target, back: i}
		}
	}
	return k, nil
}

// Name implements equiv.Kernel.
func (k *Kernel) Name() string { return k.name }

// Params returns the kernel's parameter names in order.
func (k *Kernel) Params() []string { return k.params }

type state struct {
	pc   *equiv.Term
	regs map[string]*equiv.Term
}

func (s *state) clone(pc *equiv.Term) *state {
	r := make(map[string]*equiv.Term, len(s.regs))
	for k, v := range s.regs {
		r[k] = v
	}
	return &state{pc: pc, regs: r}
}

type sym struct {
	k    *Kernel
	b    *equiv.Builder
	th   *equiv.Thread
	eff  *equiv.Effect
	rec  bool // record accesses
	inLp bool // executing the loop body
	post bool // after the loop
	note map[string]bool
}

func (x *sym) unsupported(format string, args ...any) {
	m := fmt.Sprintf(format, args...)
	if !x.note[m] {
		x.note[m] = true
		x.eff.Unsupported = append(x.eff.Unsupported, m)
	}
}

// Effect implements equiv.Kernel.
func (k *Kernel) Effect(b *equiv.Builder, th *equiv.Thread) (*equiv.Effect, error) {
	if len(th.Params) != len(k.params) {
		return nil, fmt.Errorf("%s has %d parameters, launch maps %d", k.name, len(k.params), len(th.Params))
	}
	x := &sym{k: k, b: b, th: th, eff: &equiv.Effect{}, rec: true, note: make(map[string]bool)}
	cur := &state{pc: b.Bool(true), regs: make(map[string]*equiv.Term)}
	pending := make(map[int][]*state)
	for i := 0; i < len(k.insts); i++ {
		if in := pending[i]; len(in) > 0 {
			cur = x.merge(append(in, cur))
			delete(pending, i)
		}
		if k.loop != nil && i == k.loop.head {
			next, err := x.loop(cur, pending)
			if err != nil {
				return nil, err
			}
			cur = next
			i = k.loop.back
			continue
		}
		in := &k.insts[i]
		if err := x.step(cur, in, pending, i); err != nil {
			return nil, fmt.Errorf("%s: line %d: %w", k.name, in.line, err)
		}
	}
	for t := range pending {
		if t > len(k.insts) {
			return nil, fmt.Errorf("%s: branch past end", k.name)
		}
	}
	if k.fused != "" {
		x.unsupported("%s", k.fused)
	}
	sort.Strings(x.eff.Unsupported)
	return x.eff, nil
}

// contractible reports whether ptxas may fuse a multiply and an add of
// the kernel into fma: add, sub and mul without a rounding modifier may
// be contracted (PTX ISA, add.f32 and mul.f32). It does not trace data
// flow; any such mul and any such add or sub in one kernel count.
func contractible(insts []inst) string {
	mul, add := 0, 0
	for _, in := range insts {
		if in.typ() != "f32" {
			continue
		}
		if _, explicit := rounding(&in); explicit {
			continue
		}
		switch in.mnem {
		case "mul":
			mul = in.line
		case "add", "sub":
			add = in.line
		}
		if mul != 0 && add != 0 {
			return fmt.Sprintf("line %d mul.f32 and line %d add.f32 or sub.f32 have no rounding modifier; ptxas may contract them into fma", mul, add)
		}
	}
	return ""
}

func (x *sym) merge(ss []*state) *state {
	b := x.b
	var live []*state
	for _, s := range ss {
		if c, ok := s.pc.Const(); ok && c == 0 {
			continue
		}
		live = append(live, s)
	}
	switch len(live) {
	case 0:
		return &state{pc: b.Bool(false), regs: ss[len(ss)-1].regs}
	case 1:
		return live[0]
	}
	var pcs []*equiv.Term
	names := make(map[string]bool)
	for _, s := range live {
		pcs = append(pcs, s.pc)
		for r := range s.regs {
			names[r] = true
		}
	}
	out := &state{pc: b.Or(pcs...), regs: make(map[string]*equiv.Term)}
	for r := range names {
		var v *equiv.Term
		for i := len(live) - 1; i >= 0; i-- {
			t, ok := live[i].regs[r]
			if !ok {
				continue
			}
			if v == nil || v.Sort() != t.Sort() {
				v = t
				continue
			}
			v = b.Ite(live[i].pc, t, v)
		}
		out.regs[r] = v
	}
	return out
}

// guard returns the condition under which in executes in s.
func (x *sym) guard(s *state, in *inst) (*equiv.Term, error) {
	if in.pred == "" {
		return s.pc, nil
	}
	p, err := x.pred(s, in.pred)
	if err != nil {
		return nil, err
	}
	if in.negp {
		p = x.b.Not(p)
	}
	return x.b.And(s.pc, p), nil
}

func (x *sym) pred(s *state, name string) (*equiv.Term, error) {
	p, ok := s.regs[name]
	if !ok {
		return nil, fmt.Errorf("predicate %s read before written", name)
	}
	if p.Sort() != equiv.BoolSort {
		return nil, fmt.Errorf("%s is not a predicate", name)
	}
	return p, nil
}

func (x *sym) step(s *state, in *inst, pending map[int][]*state, i int) error {
	b := x.b
	switch in.mnem {
	case "bra":
		if in.target <= i {
			return fmt.Errorf("backward branch outside the loop shape")
		}
		g, err := x.guard(s, in)
		if err != nil {
			return err
		}
		pending[in.target] = append(pending[in.target], s.clone(g))
		s.pc = b.And(s.pc, b.Not(g))
		return nil
	case "ret", "exit":
		g, err := x.guard(s, in)
		if err != nil {
			return err
		}
		s.pc = b.And(s.pc, b.Not(g))
		return nil
	}
	return x.exec(s, in)
}

// loop executes the loop starting at the current instruction from state
// s0 and returns the state after it. See the package documentation for
// the shape accepted and the obligations emitted.
func (x *sym) loop(s0 *state, pending map[int][]*state) (*state, error) {
	b, k := x.b, x.k
	lp := k.loop
	back := &k.insts[lp.back]
	if back.pred == "" {
		return nil, fmt.Errorf("%s: line %d: unconditional backward branch", k.name, back.line)
	}
	for t := range pending {
		if t > lp.head && t <= lp.back {
			return nil, fmt.Errorf("%s: branch into loop body", k.name)
		}
	}
	body := k.insts[lp.head:lp.back]
	written := make(map[string]bool)
	readFirst := make(map[string]bool)
	for _, in := range body {
		switch in.mnem {
		case "bra", "ret", "exit":
			return nil, fmt.Errorf("%s: line %d: %s inside loop body", k.name, in.line, in.mnem)
		}
		for _, r := range reads(&in) {
			if !written[r] {
				readFirst[r] = true
			}
		}
		if d := dest(&in); d != "" {
			if in.pred != "" && !written[d] {
				readFirst[d] = true // a guarded write keeps the old value
			}
			written[d] = true
		}
		for _, d := range vecDests(&in) {
			written[d] = true
		}
	}
	if !readFirst[back.pred] && !written[back.pred] {
		return nil, fmt.Errorf("%s: loop condition %s is loop-invariant", k.name, back.pred)
	}
	// Pass 1: a symbol for each loop-carried register.
	carried := make(map[string]*equiv.Term)
	syms := make(map[*equiv.Term]bool)
	s1 := s0.clone(b.Bool(true))
	var names []string
	for r := range readFirst {
		if written[r] {
			names = append(names, r)
		}
	}
	sort.Strings(names)
	for _, r := range names {
		v, ok := s0.regs[r]
		if !ok {
			return nil, fmt.Errorf("%s: loop reads %s before it is written", k.name, r)
		}
		sym := b.Var(fmt.Sprintf("%s.loop.%s", x.th.Prefix, r), v.Sort())
		carried[r] = sym
		syms[sym] = true
		s1.regs[r] = sym
	}
	x.rec, x.inLp = false, true
	for i := range body {
		if err := x.exec(s1, &body[i]); err != nil {
			return nil, fmt.Errorf("%s: line %d: %w", k.name, body[i].line, err)
		}
	}
	step := make(map[string]*equiv.Term)
	for _, r := range names {
		next := s1.regs[r]
		sym := carried[r]
		var st *equiv.Term
		if next.Op() == equiv.OpBVAdd {
			a := next.Args()
			switch {
			case a[0] == sym && !equiv.Mentions(a[1], syms):
				st = a[1]
			case a[1] == sym && !equiv.Mentions(a[0], syms):
				st = a[0]
			}
		}
		if st == nil {
			return nil, fmt.Errorf("%s: loop-carried register %s is not an induction variable (r += invariant)", k.name, r)
		}
		step[r] = st
	}
	p1, err := x.pred(s1, back.pred)
	if err != nil {
		return nil, err
	}
	if back.negp {
		p1 = b.Not(p1)
	}
	cont, err := x.matchCond(p1, carried, s1, syms)
	if err != nil {
		return nil, fmt.Errorf("%s: line %d: %w", k.name, back.line, err)
	}

	// Pass 2: iteration Iter, with each induction variable in closed form.
	// Iterations are counted in iterBits bits; an obligation below shows
	// the loop never runs that long.
	iter := b.Extract(x.th.Iter, iterBits-1, 0)
	s2 := s0.clone(s0.pc)
	for _, r := range names {
		w := s0.regs[r].Sort().Width
		s2.regs[r] = b.Add(s0.regs[r], b.Mul(b.Resize(iter, w, false), step[r]))
	}
	short := b.Eq(b.LShr(x.th.Iter, b.BV(iterBits, 64)), b.BV(0, 64))
	exe := b.Or(b.Eq(iter, b.BV(0, iterBits)), b.And(b.Not(b.Eq(iter, b.BV(0, iterBits))), cont.math(b, s0, step, b.Sub(iter, b.BV(1, iterBits)))))
	s2.pc = b.And(s0.pc, short, exe)
	x.rec, x.eff.Loop = true, true
	for i := range body {
		if err := x.exec(s2, &body[i]); err != nil {
			return nil, fmt.Errorf("%s: line %d: %w", k.name, body[i].line, err)
		}
	}
	x.inLp = false
	p2, err := x.pred(s2, back.pred)
	if err != nil {
		return nil, err
	}
	if back.negp {
		p2 = b.Not(p2)
	}
	ivw := s0.regs[cont.reg].Sort().Width
	sign := cont.signed
	zero := b.BV(0, ivw)
	stepPos := b.Not(b.Eq(step[cont.reg], zero))
	if sign {
		stepPos = b.Slt(zero, step[cont.reg])
	}
	x.eff.Obligations = append(x.eff.Obligations,
		equiv.Obligation{
			Name:    fmt.Sprintf("loop at line %d: induction step of %s is positive", back.line, cont.reg),
			Formula: b.Implies(s0.pc, stepPos),
		},
		equiv.Obligation{
			Name:    fmt.Sprintf("loop at line %d: runs fewer than 2^%d iterations", back.line, iterBits),
			Formula: b.Implies(s0.pc, b.Not(cont.math(b, s0, step, b.BV(1<<iterBits-1, iterBits)))),
		},
		equiv.Obligation{
			Name:    fmt.Sprintf("loop at line %d: exit test agrees with unbounded integers (no wraparound)", back.line),
			Formula: b.Implies(s2.pc, b.Eq(p2, cont.math(b, s0, step, iter))),
		})
	// After the loop every thread that entered it has left; registers
	// the body wrote are no longer known.
	out := s0.clone(s0.pc)
	for r := range written {
		delete(out.regs, r)
	}
	x.post = true
	return out, nil
}

// A loopCond is a loop continuation test "iv <(=) bound", where iv is an
// induction variable's value at the start (delta 0) or end (delta 1) of
// an iteration.
type loopCond struct {
	reg    string
	delta  uint64
	strict bool
	signed bool
	bound  *equiv.Term
}

func (x *sym) matchCond(p *equiv.Term, carried map[string]*equiv.Term, s1 *state, syms map[*equiv.Term]bool) (*loopCond, error) {
	neg := false
	if p.Op() == equiv.OpNot {
		neg, p = true, p.Args()[0]
	}
	var strict, signed bool
	switch p.Op() {
	case equiv.OpBVSlt:
		strict, signed = true, true
	case equiv.OpBVSle:
		signed = true
	case equiv.OpBVUlt:
		strict = true
	case equiv.OpBVUle:
	default:
		return nil, fmt.Errorf("loop condition is not an integer comparison")
	}
	iv := func(t *equiv.Term) (string, uint64, bool) {
		for r, sym := range carried {
			if t == sym {
				return r, 0, true
			}
			if t == s1.regs[r] {
				return r, 1, true
			}
		}
		return "", 0, false
	}
	a := p.Args()
	c := &loopCond{signed: signed}
	if r, d, ok := iv(a[0]); ok && !neg && !equiv.Mentions(a[1], syms) {
		// iv < bound or iv <= bound
		c.reg, c.delta, c.strict, c.bound = r, d, strict, a[1]
		return c, nil
	}
	if r, d, ok := iv(a[1]); ok && neg && !equiv.Mentions(a[0], syms) {
		// !(bound < iv) is iv <= bound; !(bound <= iv) is iv < bound.
		c.reg, c.delta, c.strict, c.bound = r, d, !strict, a[0]
		return c, nil
	}
	return nil, fmt.Errorf("loop condition is not 'induction variable < (or <=) invariant'")
}

// iterBits is the width of loop iteration counts.
const iterBits = 33

// math returns the continuation test of iteration it (an iterBits-bit
// term) evaluated on unbounded integers: the induction variable is
// ext(init) + (it+delta)·ext(step), compared with ext(bound).
func (c *loopCond) math(b *equiv.Builder, s0 *state, step map[string]*equiv.Term, it *equiv.Term) *equiv.Term {
	init := s0.regs[c.reg]
	w := init.Sort().Width
	// |ext(init)| < 2^w and (it+delta)·step < 2^(w+iterBits+1), so W bits
	// hold every value and a signed comparison is exact.
	W := w + iterBits + 3
	ext := func(t *equiv.Term) *equiv.Term { return b.Resize(t, W, c.signed) }
	n := b.Add(b.ZeroExt(it, W), b.BV(c.delta, W))
	v := b.Add(ext(init), b.Mul(n, ext(step[c.reg])))
	bound := ext(c.bound)
	// Both sides are exact in W bits, so a signed comparison is right
	// for either signedness: unsigned values were zero-extended.
	if c.strict {
		return b.Slt(v, bound)
	}
	return b.Sle(v, bound)
}

// reads returns the registers in reads, including its guard.
func reads(in *inst) []string {
	var rs []string
	if in.pred != "" {
		rs = append(rs, in.pred)
	}
	start := 1
	if in.mnem == "st" {
		start = 0
	}
	for i := start; i < len(in.ops); i++ {
		rs = append(rs, opRegs(in.ops[i])...)
	}
	return rs
}

func opRegs(o operand) []string {
	switch o.kind {
	case opReg:
		return []string{o.name}
	case opMem:
		if !o.param {
			return []string{o.name}
		}
	case opVec:
		var rs []string
		for _, e := range o.elems {
			rs = append(rs, opRegs(e)...)
		}
		return rs
	}
	return nil
}

// dest returns the scalar destination register of in, or "".
func dest(in *inst) string {
	if in.mnem == "st" || len(in.ops) == 0 || in.ops[0].kind != opReg {
		return ""
	}
	return in.ops[0].name
}

func vecDests(in *inst) []string {
	if in.mnem == "st" || len(in.ops) == 0 || in.ops[0].kind != opVec {
		return nil
	}
	var rs []string
	for _, e := range in.ops[0].elems {
		rs = append(rs, e.name)
	}
	return rs
}

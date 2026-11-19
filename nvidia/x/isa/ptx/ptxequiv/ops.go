package ptxequiv

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/equiv"
)

// exec executes one non-control instruction in state s.
func (x *sym) exec(s *state, in *inst) error {
	b := x.b
	g, err := x.guard(s, in)
	if err != nil {
		return err
	}
	switch in.mnem {
	case "ld":
		return x.ld(s, in, g)
	case "st":
		return x.st(s, in, g)
	case "cvta":
		// Generic and global addresses coincide (modeled).
		if !in.has("to") || !in.has("global") {
			return fmt.Errorf("unsupported %s", in.text)
		}
		v, err := x.src(s, in, 1, 64, false)
		if err != nil {
			return err
		}
		return x.set(s, in, v, false)
	case "mov":
		t := in.typ()
		w := typeWidth[t]
		if w == 1 {
			p, err := x.pred(s, in.ops[1].name)
			if err != nil {
				return err
			}
			return x.setPred(s, in, p)
		}
		v, err := x.src(s, in, 1, w, isSigned(t))
		if err != nil {
			return err
		}
		return x.set(s, in, v, isSigned(t))
	case "setp":
		return x.setp(s, in)
	case "selp":
		t := in.typ()
		w := typeWidth[t]
		a, err := x.src(s, in, 1, w, false)
		if err != nil {
			return err
		}
		c, err := x.src(s, in, 2, w, false)
		if err != nil {
			return err
		}
		p, err := x.pred(s, in.ops[3].name)
		if err != nil {
			return err
		}
		return x.set(s, in, b.Ite(p, a, c), false)
	case "cvt":
		return x.cvt(s, in)
	}
	if isFloat(in.typ()) {
		return x.float(s, in)
	}
	return x.integer(s, in)
}

// set writes v to the destination of in, extending or truncating it to
// the register's width (sign-extending if sign is set). A guarded write
// keeps the old value when the guard is false.
func (x *sym) set(s *state, in *inst, v *equiv.Term, sign bool) error {
	if len(in.ops) == 0 || in.ops[0].kind != opReg {
		return fmt.Errorf("destination is not a register")
	}
	return x.setReg(s, in, in.ops[0].name, v, sign)
}

func (x *sym) setReg(s *state, in *inst, name string, v *equiv.Term, sign bool) error {
	if name == "_" {
		return nil
	}
	w, ok := widthOf(x.k.widths, name)
	if !ok {
		return fmt.Errorf("undeclared register %s", name)
	}
	if w == 1 {
		return fmt.Errorf("%s is a predicate", name)
	}
	v = x.b.Resize(v, w, sign)
	if in.pred != "" {
		if old, ok := s.regs[name]; ok {
			p, _ := x.pred(s, in.pred)
			if in.negp {
				p = x.b.Not(p)
			}
			v = x.b.Ite(p, v, old)
		}
	}
	s.regs[name] = v
	return nil
}

func (x *sym) setPred(s *state, in *inst, v *equiv.Term) error {
	name := in.ops[0].name
	if w, ok := widthOf(x.k.widths, name); !ok || w != 1 {
		return fmt.Errorf("%s is not a declared predicate", name)
	}
	if in.pred != "" {
		if old, ok := s.regs[name]; ok {
			p, _ := x.pred(s, in.pred)
			if in.negp {
				p = x.b.Not(p)
			}
			v = x.b.Ite(p, v, old)
		}
	}
	s.regs[name] = v
	return nil
}

// src returns operand i as a w-bit value; a narrower register is
// extended (sign-extended if sign) and a wider one truncated.
func (x *sym) src(s *state, in *inst, i, w int, sign bool) (*equiv.Term, error) {
	if i >= len(in.ops) {
		return nil, fmt.Errorf("missing operand %d", i)
	}
	return x.operand(s, in.ops[i], w, sign)
}

func (x *sym) operand(s *state, o operand, w int, sign bool) (*equiv.Term, error) {
	b, th := x.b, x.th
	switch o.kind {
	case opImm:
		if o.float && w == 32 && o.imm>>32 != 0 {
			return nil, fmt.Errorf("double literal used as 32-bit value")
		}
		return b.BV(o.imm, w), nil
	case opReg:
		v, ok := s.regs[o.name]
		if !ok {
			return nil, fmt.Errorf("register %s read before written", o.name)
		}
		if v.Sort().Kind != equiv.KindBV {
			return nil, fmt.Errorf("register %s is not a bit vector", o.name)
		}
		return b.Resize(v, w, sign), nil
	case opSpecial:
		var v *equiv.Term
		dim := o.name[len(o.name)-1]
		switch strings.TrimSuffix(strings.TrimPrefix(o.name, "%"), "."+string(dim)) {
		case "tid":
			v = th.TID
		case "ctaid":
			v = th.CTAID
		case "ntid":
			v = th.NTID
		case "nctaid":
			v = th.NCTAID
		}
		if dim != 'x' {
			// One-dimensional launches: y and z ids are 0, counts 1.
			if strings.HasPrefix(o.name, "%n") {
				v = b.BV(1, 32)
			} else {
				v = b.BV(0, 32)
			}
		}
		return b.Resize(v, w, false), nil
	}
	return nil, fmt.Errorf("unsupported operand %q", o.name)
}

func (x *sym) param(o operand) (*equiv.Term, error) {
	for i, p := range x.k.params {
		if p == o.name {
			v := x.th.Params[i]
			if o.imm != 0 {
				return nil, fmt.Errorf("parameter offset %d unsupported", o.imm)
			}
			return v, nil
		}
	}
	return nil, fmt.Errorf("unknown parameter %q", o.name)
}

var memMods = map[string]bool{
	"global": true, "param": true, "nc": true, "ca": true, "cg": true, "cs": true, "lu": true, "cv": true,
	"v2": true, "v4": true,
}

func (x *sym) memOK(in *inst) error {
	for _, m := range in.mods {
		if _, ok := typeWidth[m]; ok || memMods[m] || strings.HasPrefix(m, "L1::") || strings.HasPrefix(m, "L2::") {
			continue
		}
		return fmt.Errorf("unsupported memory qualifier .%s", m)
	}
	return nil
}

func lanes(in *inst) int {
	switch {
	case in.has("v2"):
		return 2
	case in.has("v4"):
		return 4
	}
	return 1
}

func (x *sym) addr(s *state, o operand) (*equiv.Term, error) {
	if o.kind != opMem || o.param {
		return nil, fmt.Errorf("bad address operand")
	}
	base, err := x.operand(s, operand{kind: opReg, name: o.name}, 64, false)
	if err != nil {
		return nil, err
	}
	return x.b.Add(base, x.b.BV(o.imm, 64)), nil
}

func (x *sym) ld(s *state, in *inst, g *equiv.Term) error {
	if err := x.memOK(in); err != nil {
		return err
	}
	t := in.typ()
	w := typeWidth[t]
	if w < 8 || len(in.ops) != 2 {
		return fmt.Errorf("unsupported %s", in.text)
	}
	if in.has("param") {
		v, err := x.param(in.ops[1])
		if err != nil {
			return err
		}
		return x.set(s, in, x.b.Resize(v, w, false), isSigned(t))
	}
	if !in.has("global") {
		return fmt.Errorf("only global and param loads are supported: %s", in.text)
	}
	if x.post {
		return fmt.Errorf("load after the loop is unsupported")
	}
	a, err := x.addr(s, in.ops[1])
	if err != nil {
		return err
	}
	n := lanes(in)
	dst := []operand{in.ops[0]}
	if in.ops[0].kind == opVec {
		dst = in.ops[0].elems
	}
	if len(dst) != n {
		return fmt.Errorf("%d destinations for %d lanes", len(dst), n)
	}
	acc := equiv.Access{Site: in.site(), Guard: g, Addr: a, ElemBytes: w / 8, Lanes: n}
	for l := 0; l < n; l++ {
		v := x.th.Load(x.b.Add(a, x.b.BV(uint64(l*w/8), 64)), w/8)
		acc.Values = append(acc.Values, v)
		if err := x.setReg(s, in, dst[l].name, v, isSigned(t)); err != nil {
			return err
		}
	}
	if x.rec {
		x.eff.Loads = append(x.eff.Loads, acc)
	}
	return nil
}

func (x *sym) st(s *state, in *inst, g *equiv.Term) error {
	if err := x.memOK(in); err != nil {
		return err
	}
	t := in.typ()
	w := typeWidth[t]
	if !in.has("global") || w < 8 || len(in.ops) != 2 {
		return fmt.Errorf("only global stores are supported: %s", in.text)
	}
	if x.post || (x.k.loop != nil && !x.inLp) {
		return fmt.Errorf("store outside the loop of a looping kernel is unsupported")
	}
	a, err := x.addr(s, in.ops[0])
	if err != nil {
		return err
	}
	n := lanes(in)
	srcs := []operand{in.ops[1]}
	if in.ops[1].kind == opVec {
		srcs = in.ops[1].elems
	}
	if len(srcs) != n {
		return fmt.Errorf("%d sources for %d lanes", len(srcs), n)
	}
	acc := equiv.Access{Site: in.site(), Guard: g, Addr: a, ElemBytes: w / 8, Lanes: n}
	for l := 0; l < n; l++ {
		v, err := x.operand(s, srcs[l], w, false)
		if err != nil {
			return err
		}
		acc.Values = append(acc.Values, v)
	}
	if x.rec {
		x.eff.Stores = append(x.eff.Stores, acc)
	}
	return nil
}

func (x *sym) integer(s *state, in *inst) error {
	b := x.b
	t := in.typ()
	w, ok := typeWidth[t]
	if !ok || w == 1 {
		if t == "pred" {
			return x.predOp(s, in)
		}
		return fmt.Errorf("unsupported instruction %s", in.text)
	}
	sign := isSigned(t)
	arg := func(i int) (*equiv.Term, error) { return x.src(s, in, i, w, sign) }
	for _, m := range in.mods {
		switch m {
		case "lo", "wide", "hi", t:
		default:
			return fmt.Errorf("unsupported instruction %s", in.text)
		}
	}
	switch in.mnem {
	case "add", "sub", "and", "or", "xor", "min", "max":
		a, err := arg(1)
		if err != nil {
			return err
		}
		c, err := arg(2)
		if err != nil {
			return err
		}
		var v *equiv.Term
		switch in.mnem {
		case "add":
			v = b.Add(a, c)
		case "sub":
			v = b.Sub(a, c)
		case "and":
			v = b.BVAnd(a, c)
		case "or":
			v = b.BVOr(a, c)
		case "xor":
			v = b.BVXor(a, c)
		case "min", "max":
			lt := b.Ult(a, c)
			if sign {
				lt = b.Slt(a, c)
			}
			if in.mnem == "min" {
				v = b.Ite(lt, a, c)
			} else {
				v = b.Ite(lt, c, a)
			}
		}
		return x.set(s, in, v, sign)
	case "not", "neg":
		a, err := arg(1)
		if err != nil {
			return err
		}
		if in.mnem == "not" {
			return x.set(s, in, b.BVNot(a), sign)
		}
		return x.set(s, in, b.Neg(a), sign)
	case "shl", "shr":
		a, err := arg(1)
		if err != nil {
			return err
		}
		// The shift amount is an unsigned 32-bit value; amounts past the
		// width clamp, as SMT-LIB shifts do.
		n, err := x.src(s, in, 2, 32, false)
		if err != nil {
			return err
		}
		amt := b.Resize(n, w, false)
		if w < 32 {
			amt = b.Ite(b.Ult(n, b.BV(uint64(w), 32)), amt, b.BV(uint64(w), w))
		}
		switch {
		case in.mnem == "shl":
			return x.set(s, in, b.Shl(a, amt), sign)
		case sign:
			return x.set(s, in, b.AShr(a, amt), sign)
		}
		return x.set(s, in, b.LShr(a, amt), sign)
	case "mul", "mad":
		a, err := arg(1)
		if err != nil {
			return err
		}
		c, err := arg(2)
		if err != nil {
			return err
		}
		var v *equiv.Term
		switch {
		case in.has("wide"):
			v = b.Mul(b.Resize(a, 2*w, sign), b.Resize(c, 2*w, sign))
		case in.has("hi"):
			v = b.Extract(b.Mul(b.Resize(a, 2*w, sign), b.Resize(c, 2*w, sign)), 2*w-1, w)
		case in.has("lo"):
			v = b.Mul(a, c)
		default:
			return fmt.Errorf("unsupported instruction %s", in.text)
		}
		if in.mnem == "mad" {
			if in.has("hi") {
				return fmt.Errorf("unsupported instruction %s", in.text)
			}
			d, err := x.src(s, in, 3, v.Sort().Width, sign)
			if err != nil {
				return err
			}
			v = b.Add(v, d)
		}
		return x.set(s, in, v, sign)
	}
	return fmt.Errorf("unsupported instruction %s", in.text)
}

func (x *sym) predOp(s *state, in *inst) error {
	b := x.b
	get := func(i int) (*equiv.Term, error) {
		if i >= len(in.ops) || in.ops[i].kind != opReg {
			return nil, fmt.Errorf("bad predicate operand")
		}
		return x.pred(s, in.ops[i].name)
	}
	a, err := get(1)
	if err != nil {
		return err
	}
	if in.mnem == "not" {
		return x.setPred(s, in, b.Not(a))
	}
	c, err := get(2)
	if err != nil {
		return err
	}
	switch in.mnem {
	case "and":
		return x.setPred(s, in, b.And(a, c))
	case "or":
		return x.setPred(s, in, b.Or(a, c))
	case "xor":
		return x.setPred(s, in, b.Not(b.Eq(a, c)))
	}
	return fmt.Errorf("unsupported instruction %s", in.text)
}

func (x *sym) setp(s *state, in *inst) error {
	b := x.b
	if len(in.ops) != 3 || strings.Contains(in.ops[0].name, "|") || len(in.mods) != 2 {
		return fmt.Errorf("unsupported %s", in.text)
	}
	cmp, t := in.mods[0], in.mods[1]
	w, ok := typeWidth[t]
	if !ok || w == 1 {
		return fmt.Errorf("unsupported %s", in.text)
	}
	if isFloat(t) {
		if w != 32 {
			return fmt.Errorf("unsupported %s", in.text)
		}
		a, err := x.fsrc(s, in, 1, false)
		if err != nil {
			return err
		}
		c, err := x.fsrc(s, in, 2, false)
		if err != nil {
			return err
		}
		nan := b.Or(b.FIsNaN(a), b.FIsNaN(c))
		var r *equiv.Term
		base := strings.TrimSuffix(cmp, "u")
		if cmp == "num" || cmp == "nan" {
			base = cmp
		}
		switch base {
		case "eq":
			r = b.FEq(a, c)
		case "ne":
			r = b.And(b.Not(nan), b.Not(b.FEq(a, c)))
		case "lt":
			r = b.FLt(a, c)
		case "le":
			r = b.FLeq(a, c)
		case "gt":
			r = b.FLt(c, a)
		case "ge":
			r = b.FLeq(c, a)
		case "num":
			r = b.Not(nan)
		case "nan":
			r = nan
		default:
			return fmt.Errorf("unsupported %s", in.text)
		}
		if strings.HasSuffix(cmp, "u") && base != cmp {
			r = b.Or(nan, r)
		}
		return x.setPred(s, in, r)
	}
	sign := isSigned(t)
	a, err := x.src(s, in, 1, w, sign)
	if err != nil {
		return err
	}
	c, err := x.src(s, in, 2, w, sign)
	if err != nil {
		return err
	}
	lt, le := b.Ult, b.Ule
	switch cmp {
	case "lt", "le", "gt", "ge":
		if sign {
			lt, le = b.Slt, b.Sle
		}
	}
	var r *equiv.Term
	switch cmp {
	case "eq":
		r = b.Eq(a, c)
	case "ne":
		r = b.Not(b.Eq(a, c))
	case "lt", "lo":
		r = lt(a, c)
	case "le", "ls":
		r = le(a, c)
	case "gt", "hi":
		r = lt(c, a)
	case "ge", "hs":
		r = le(c, a)
	default:
		return fmt.Errorf("unsupported %s", in.text)
	}
	return x.setPred(s, in, r)
}

func (x *sym) cvt(s *state, in *inst) error {
	b := x.b
	ts := in.types()
	if len(ts) != 2 {
		return fmt.Errorf("unsupported %s", in.text)
	}
	dt, st := ts[0], ts[1]
	dw, sw := typeWidth[dt], typeWidth[st]
	switch {
	case !isFloat(dt) && !isFloat(st) && dw > 1 && sw > 1:
		if len(in.mods) != 2 {
			return fmt.Errorf("unsupported %s", in.text)
		}
		v, err := x.src(s, in, 1, sw, isSigned(st))
		if err != nil {
			return err
		}
		return x.set(s, in, b.Resize(v, dw, isSigned(st)), isSigned(dt))
	case dt == "f32" && !isFloat(st) && sw > 1:
		rm, explicit := rounding(in)
		if !explicit || in.has("ftz") || in.has("sat") || len(in.mods) != 3 {
			return fmt.Errorf("unsupported %s", in.text)
		}
		v, err := x.src(s, in, 1, sw, isSigned(st))
		if err != nil {
			return err
		}
		return x.set(s, in, b.ToBits(b.FFromInt(rm, v, isSigned(st), 32)), false)
	}
	return fmt.Errorf("unsupported %s", in.text)
}

// rounding returns the SMT rounding mode of in's IEEE rounding modifier,
// and whether one is present. The default is round to nearest even.
func rounding(in *inst) (int, bool) {
	for _, m := range in.mods {
		switch m {
		case "rn":
			return equiv.RNE, true
		case "rz":
			return equiv.RTZ, true
		case "rm":
			return equiv.RTN, true
		case "rp":
			return equiv.RTP, true
		}
	}
	return equiv.RNE, false
}

// fsrc returns operand i as a binary32 value, flushing subnormals to
// sign-preserving zero if ftz is set.
func (x *sym) fsrc(s *state, in *inst, i int, ftz bool) (*equiv.Term, error) {
	v, err := x.src(s, in, i, 32, false)
	if err != nil {
		return nil, err
	}
	f := x.b.FromBits(v)
	if ftz {
		f = x.flush(f)
	}
	return f, nil
}

func (x *sym) flush(f *equiv.Term) *equiv.Term {
	b := x.b
	z := b.Ite(b.FIsNegative(f), b.FZero(f.Sort(), true), b.FZero(f.Sort(), false))
	return b.Ite(b.FIsSubnormal(f), z, f)
}

func (x *sym) float(s *state, in *inst) error {
	b := x.b
	if in.typ() != "f32" {
		return fmt.Errorf("unsupported %s: only f32 floating point", in.text)
	}
	ftz := in.has("ftz")
	rm, explicit := rounding(in)
	for _, m := range in.mods {
		switch m {
		case "f32", "ftz", "rn", "rz", "rm", "rp":
		default:
			return fmt.Errorf("unsupported %s", in.text)
		}
	}
	nargs := map[string]int{"add": 2, "sub": 2, "mul": 2, "div": 2, "fma": 3, "sqrt": 1, "neg": 1, "abs": 1, "rcp": 1}[in.mnem]
	if nargs == 0 {
		return fmt.Errorf("unsupported instruction %s", in.text)
	}
	switch in.mnem {
	case "div", "fma", "sqrt", "rcp":
		// PTX requires an IEEE rounding modifier for these to be exact;
		// .approx and .full forms are not modeled.
		if !explicit {
			return fmt.Errorf("unsupported %s: only IEEE-rounded forms", in.text)
		}
	case "neg", "abs":
		if explicit {
			return fmt.Errorf("unsupported %s", in.text)
		}
	}
	var a, raw []*equiv.Term
	for i := 1; i <= nargs; i++ {
		v, err := x.src(s, in, i, 32, false)
		if err != nil {
			return err
		}
		raw = append(raw, v)
		f := b.FromBits(v)
		if ftz {
			f = x.flush(f)
		}
		a = append(a, f)
	}
	var r *equiv.Term
	switch in.mnem {
	case "add":
		r = b.FAdd(rm, a[0], a[1])
	case "sub":
		r = b.FSub(rm, a[0], a[1])
	case "mul":
		r = b.FMul(rm, a[0], a[1])
	case "div":
		r = b.FDiv(rm, a[0], a[1])
	case "fma":
		r = b.FFma(rm, a[0], a[1], a[2])
	case "sqrt":
		r = b.FSqrt(rm, a[0])
	case "rcp":
		r = b.FDiv(rm, b.FromBits(b.BV(0x3f800000, 32)), a[0])
	case "neg":
		r = b.FNeg(a[0])
	case "abs":
		r = b.FAbs(a[0])
	}
	if ftz {
		r = x.flush(r)
	}
	// add, sub and mul without a rounding modifier may be contracted
	// into fma by the code generator (PTX ISA, add.f32 and mul.f32).
	bits := b.ToBits(r)
	if !explicit {
		switch in.mnem {
		case "mul":
			x.fmul[bits] = in.line
		case "add", "sub":
			for _, o := range raw[:2] {
				if line, ok := x.fmul[o]; ok {
					x.unsupported("line %d mul.f32 feeds line %d %s.f32 without rounding modifiers; ptxas may contract them into fma", line, in.line, in.mnem)
				}
			}
		}
	}
	return x.set(s, in, bits, false)
}

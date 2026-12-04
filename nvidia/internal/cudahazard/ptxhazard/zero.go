package ptxhazard

import (
	"fmt"
	"maps"
	"reflect"
	"slices"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// A host extent can be zero: an empty page table, a batch without keys, a
// sequence of length 0. checkZero follows such values through integer
// arithmetic and reports two uses that are wrong when the value is zero:
//
//   - zero-extent-index: n-1 (an add of a negative immediate to n) reaches
//     a global or generic address while no guard proves n > 0.
//     The value comes from a kernel parameter.
//   - div-zero: an integer div or rem by a value computed from data
//     (a global or shared load, an atomic or a float-to-integer
//     conversion) while no guard, max or selp clamp proves it non-zero.
//     PTX leaves the quotient unspecified, and C++ makes it undefined.
//
// The analysis tracks a lower bound for each value, assuming every source
// is non-negative. A guard raises the bound on the path where its
// comparison holds. The bound ignores wraparound. A parameter divisor is
// not reported: launchers commonly validate such scalars.
func checkZero(c *ptxCheck) {
	if !slices.ContainsFunc(c.ins, zeroCandidate) {
		return
	}
	merge := func(dst, src *zeroState) bool {
		changed := false
		if !sameMap(dst.vals, src.vals) {
			// A write may replace dst.vals with a copy; the range
			// goes on over the original.
			for r, old := range dst.vals {
				w, wok := src.vals[r]
				m, ok := joinZero(old, true, w, wok)
				switch {
				case !ok:
					dst.delVal(r)
					changed = true
				case !m.equal(old):
					dst.setVal(r, m)
					changed = true
				}
			}
			for r, w := range src.vals {
				if _, ok := dst.vals[r]; ok {
					continue
				}
				if m, ok := joinZero(zeroVal{}, false, w, true); ok {
					// Absent in dst: either untracked there, or deleted above.
					dst.setVal(r, m)
					changed = true
				}
			}
		}
		if !sameMap(dst.preds, src.preds) {
			// A predicate the paths disagree on is unknown.
			for p, pc := range dst.preds {
				if o, ok := src.preds[p]; !ok || o != pc {
					dst.delPred(p)
					changed = true
				}
			}
		}
		return changed
	}
	assume := func(s *zeroState, g *ptxast.Guard, taken bool) {
		pc, ok := s.preds[g.Pred]
		if !ok {
			return
		}
		s.assumePred(c, pc, taken != g.Neg, 8)
	}
	step := func(s *zeroState, pc int, in *ptxast.Instr) {
		s.step(c, pc, in)
	}
	flow(c, newZeroState(), (*zeroState).clone, merge, assume, step, nil)
}

// zeroCandidate reports whether in can complete a finding of checkZero.
func zeroCandidate(in *ptxast.Instr) bool {
	switch in.Mnemonic {
	case "div", "rem":
		return zeroIntOp(in)
	case "add", "sub":
		return len(in.Args) == 3
	}
	return false
}

// zeroIntOp reports whether in has a 16-, 32- or 64-bit integer type.
func zeroIntOp(in *ptxast.Instr) bool {
	for _, t := range []string{"s16", "u16", "s32", "u32", "s64", "u64", "b32", "b64"} {
		if in.HasMod(t) {
			return true
		}
	}
	return false
}

// A zeroVal is what checkZero knows about a register.
type zeroVal struct {
	lo    int64 // lower bound, valid when tracked
	param bool  // derived from a kernel parameter
	data  bool  // derived from loaded or converted data
	minus []int // pcs of n-1 sites whose result reaches this value

	// comp records n-1 plus a register, as in a ceiling division
	// (n-1+d)/d. Dividing it yields a non-negative quotient.
	comp bool

	// roots are registers that hold a source this value vanishes with:
	// the value is zero when any root is. A guard proving the value
	// positive proves its roots positive.
	roots []string
}

func (v zeroVal) tracked() bool { return v.param || v.data }

// joinZero joins the values of a register on two paths. A register
// untracked on one path keeps only the n-1 sites of the other.
func joinZero(v zeroVal, vok bool, w zeroVal, wok bool) (zeroVal, bool) {
	switch {
	case vok && wok:
		return zeroVal{
			lo:    min(v.lo, w.lo),
			param: v.param || w.param,
			data:  v.data || w.data,
			minus: addOrigins(v.minus, w.minus),
			comp:  v.comp && w.comp,
			roots: intersect(v.roots, w.roots),
		}, true
	case vok:
		return zeroVal{minus: v.minus, comp: v.comp}, len(v.minus) != 0
	case wok:
		return zeroVal{minus: w.minus, comp: w.comp}, len(w.minus) != 0
	}
	return zeroVal{}, false
}

func (v zeroVal) equal(w zeroVal) bool {
	return v.lo == w.lo && v.param == w.param && v.data == w.data &&
		v.comp == w.comp && slices.Equal(v.minus, w.minus) && slices.Equal(v.roots, w.roots)
}

func intersect(a, b []string) []string {
	var out []string
	for _, x := range a {
		if slices.Contains(b, x) {
			out = append(out, x)
		}
	}
	return out
}

func union(a, b []string) []string {
	out := slices.Clip(a)
	for _, x := range b {
		if !slices.Contains(out, x) {
			out = append(out, x)
		}
	}
	return out
}

// A zeroState is checkZero's state on one path. States share vals and
// preds until one of them writes to the map.
type zeroState struct {
	vals  map[string]zeroVal
	preds map[string]int // predicate to the pc of the setp that wrote it, if known

	ownVals, ownPreds bool // the maps are this state's own

	// joins maps the pc of an or.pred or and.pred to the predicates it
	// combines, or to nil when paths reaching it disagree.
	joins map[int][]predTerm

	// minusOf maps an n-1 site to the register holding n.
	minusOf map[int]string
}

func newZeroState() *zeroState {
	return &zeroState{vals: map[string]zeroVal{}, preds: map[string]int{}, ownVals: true, ownPreds: true,
		minusOf: map[int]string{}, joins: map[int][]predTerm{}}
}

func (s *zeroState) clone() *zeroState {
	s.ownVals, s.ownPreds = false, false
	return &zeroState{vals: s.vals, preds: s.preds, minusOf: s.minusOf, joins: s.joins}
}

func (s *zeroState) setVal(r string, v zeroVal) {
	if !s.ownVals {
		s.vals, s.ownVals = maps.Clone(s.vals), true
	}
	s.vals[r] = v
}

func (s *zeroState) delVal(r string) {
	if _, ok := s.vals[r]; !ok {
		return
	}
	if !s.ownVals {
		s.vals, s.ownVals = maps.Clone(s.vals), true
	}
	delete(s.vals, r)
}

func (s *zeroState) setPred(p string, pc int) {
	if !s.ownPreds {
		s.preds, s.ownPreds = maps.Clone(s.preds), true
	}
	s.preds[p] = pc
}

func (s *zeroState) delPred(p string) {
	if _, ok := s.preds[p]; !ok {
		return
	}
	if !s.ownPreds {
		s.preds, s.ownPreds = maps.Clone(s.preds), true
	}
	delete(s.preds, p)
}

// sameMap reports whether a and b are one map.
func sameMap[M ~map[K]V, K comparable, V any](a, b M) bool {
	return reflect.ValueOf(a).UnsafePointer() == reflect.ValueOf(b).UnsafePointer()
}

// operand returns what is known about x. Immediates are tracked
// constants, with neither origin set.
func (s *zeroState) operand(x ptxast.Operand) (v zeroVal, imm, ok bool) {
	switch x := x.(type) {
	case *ptxast.Imm:
		n, ok := x.Int()
		return zeroVal{lo: n}, true, ok
	case *ptxast.Reg:
		v, ok := s.vals[x.Base()]
		return v, false, ok
	}
	return zeroVal{}, false, false
}

func (s *zeroState) step(c *ptxCheck, pc int, in *ptxast.Instr) {
	// Sinks first: they read the values before this instruction's writes.
	switch in.Mnemonic {
	case "div", "rem":
		if zeroIntOp(in) && len(in.Args) == 3 {
			if v, _, ok := s.operand(in.Args[2]); ok && v.data && v.lo <= 0 {
				c.report(pc, ruleDiv, "integer divisor computed from data may be zero")
			}
		}
	case "ld", "st", "atom", "red", "cp", "prefetch":
		if in.HasMod("shared") || in.HasMod("shared::cta") || in.HasMod("shared::cluster") ||
			in.HasMod("local") || in.HasMod("param") || in.HasMod("const") || in.HasMod("tensor") {
			break
		}
		for _, arg := range in.Args {
			a, ok := arg.(*ptxast.Addr)
			if !ok {
				continue
			}
			r, ok := a.Base.(*ptxast.Reg)
			if !ok {
				continue
			}
			for _, origin := range s.vals[r.Base()].minus {
				c.report(origin, ruleZeroIndex, "index n-1 reaches a global address while n may be zero")
			}
		}
	}

	if in.Mnemonic == "setp" && len(in.Args) >= 3 {
		ptxast.Regs(in.Args[0], func(r *ptxast.Reg) { s.setPred(r.Base(), pc) })
	}
	if in.Mnemonic != "setp" && len(s.preds) != 0 {
		defs, _, _ := ptxpass.Access(in)
		for _, d := range defs {
			s.delPred(d)
		}
	}
	s.join(pc, in)

	if len(in.Args) == 0 {
		return
	}
	dst, ok := in.Args[0].(*ptxast.Reg)
	if !ok || in.Mnemonic == "setp" || in.Mnemonic == "st" || in.Mnemonic == "red" {
		return
	}
	v, ok := s.value(pc, in)
	if ok && s.nonzeroSelp(c, in) {
		v.lo = max(v.lo, 1)
	}
	if in.Guard != nil {
		// A guarded write may leave the old value.
		old, had := s.vals[dst.Base()]
		v, ok = joinZero(old, had, v, ok)
	}
	if key, isParam := paramKey(in); isParam && ok && in.Guard == nil {
		// Every load of the parameter shares one root, so a guard on
		// one load bounds the others.
		if _, seen := s.vals[key]; !seen {
			s.setVal(key, zeroVal{param: true, roots: []string{key}})
		}
		v.lo = max(v.lo, s.vals[key].lo)
		v.roots = []string{dst.Base(), key}
	}
	if ok {
		if v.tracked() && len(v.roots) == 0 {
			v.roots = []string{dst.Base()}
		}
		s.setVal(dst.Base(), v)
	} else {
		s.delVal(dst.Base())
	}
}

// paramKey returns the name under which checkZero tracks the kernel
// parameter that in, an ld.param of a scalar, reads.
func paramKey(in *ptxast.Instr) (string, bool) {
	if in.Mnemonic != "ld" || len(in.Args) != 2 ||
		!in.HasMod("param") && !in.HasMod("param::entry") {
		return "", false
	}
	a, ok := in.Args[1].(*ptxast.Addr)
	if !ok {
		return "", false
	}
	sym, ok := a.Base.(*ptxast.Sym)
	if !ok {
		return "", false
	}
	return fmt.Sprintf("[%s+%d]", sym.Name, a.Offset+sym.Offset), true
}

// A predTerm is one operand of an or.pred or and.pred: the predicate
// written at pc, negated if neg.
type predTerm struct {
	pc  int
	neg bool
}

// join records the predicate that in, an or.pred or and.pred of two
// known predicates, writes.
func (s *zeroState) join(pc int, in *ptxast.Instr) {
	if in.Mnemonic != "or" && in.Mnemonic != "and" || !in.HasMod("pred") || len(in.Args) != 3 || in.Guard != nil {
		return
	}
	dst, ok := in.Args[0].(*ptxast.Reg)
	if !ok {
		return
	}
	var terms []predTerm
	for _, a := range in.Args[1:] {
		neg := false
		if n, ok := a.(*ptxast.Not); ok {
			neg, a = true, n.X
		}
		r, ok := a.(*ptxast.Reg)
		if !ok {
			return
		}
		at, ok := s.preds[r.Base()]
		if !ok {
			return
		}
		terms = append(terms, predTerm{at, neg})
	}
	if old, ok := s.joins[pc]; ok && !slices.Equal(old, terms) {
		terms = nil
	}
	s.joins[pc] = terms
	s.setPred(dst.Base(), pc)
}

// assumePred records what the predicate written at pc implies when it
// is cond: a setp's comparison, or every operand of an or.pred that is
// false or an and.pred that is true.
func (s *zeroState) assumePred(c *ptxCheck, pc int, cond bool, depth int) {
	in := c.ins[pc]
	switch {
	case in.Mnemonic == "setp":
		s.assume(in, cond)
	case depth > 0 && (in.Mnemonic == "or" && !cond || in.Mnemonic == "and" && cond):
		for _, t := range s.joins[pc] {
			s.assumePred(c, t.pc, cond != t.neg, depth-1)
		}
	}
}

// nonzeroSelp reports whether in is selp d, k, x, p (or selp d, x, k,
// !p) where p is x == 0 and k is a non-zero immediate: x == 0 ? k : x,
// the clamp that keeps a loaded divisor from being zero.
func (s *zeroState) nonzeroSelp(c *ptxCheck, in *ptxast.Instr) bool {
	if in.Mnemonic != "selp" || len(in.Args) != 4 {
		return false
	}
	neg := false
	arg := in.Args[3]
	if n, ok := arg.(*ptxast.Not); ok {
		neg, arg = true, n.X
	}
	p, ok := arg.(*ptxast.Reg)
	if !ok {
		return false
	}
	pc, ok := s.preds[p.Base()]
	if !ok {
		return false
	}
	setp := c.ins[pc]
	if setp.Mnemonic != "setp" || len(setp.Args) < 3 {
		return false
	}
	var eq bool
	switch {
	case setp.HasMod("eq"):
		eq = true
	case setp.HasMod("ne"):
	default:
		return false
	}
	if neg {
		eq = !eq
	}
	x, ok := setp.Args[1].(*ptxast.Reg)
	if !ok {
		return false
	}
	if z, ok := setp.Args[2].(*ptxast.Imm); !ok || !isZero(z) {
		return false
	}
	// When p is x == 0, the first operand is chosen for x == 0.
	k, other := in.Args[1], in.Args[2]
	if !eq {
		k, other = other, k
	}
	imm, ok := k.(*ptxast.Imm)
	if !ok {
		return false
	}
	n, ok := imm.Int()
	r, isReg := other.(*ptxast.Reg)
	return ok && n != 0 && isReg && r.Base() == x.Base()
}

func isZero(x *ptxast.Imm) bool {
	n, ok := x.Int()
	return ok && n == 0
}

// value computes the result of in, if it is tracked.
func (s *zeroState) value(pc int, in *ptxast.Instr) (zeroVal, bool) {
	args := in.Args[1:]
	switch in.Mnemonic {
	case "ld":
		if in.HasMod("v2") || in.HasMod("v4") || !zeroIntOp(in) {
			return zeroVal{}, false
		}
		if in.HasMod("param") || in.HasMod("param::entry") || in.HasMod("param::func") {
			if in.HasMod("u64") || in.HasMod("s64") || in.HasMod("b64") {
				return zeroVal{}, false // pointers, most often
			}
			return zeroVal{param: true}, true
		}
		if in.HasMod("global") || in.HasMod("shared") || in.HasMod("shared::cta") {
			return zeroVal{data: true}, true
		}
		// A generic load may read the parameter block a .func receives
		// by pointer: leave it untracked.
		return zeroVal{}, false
	case "atom":
		return zeroVal{data: true}, true
	case "cvt":
		if len(args) != 1 {
			return zeroVal{}, false
		}
		if slices.ContainsFunc(in.Mods, func(m string) bool { return m == "f32" || m == "f64" || m == "f16" || m == "bf16" }) {
			// Float to integer: the result is data; integer to float
			// leaves the integer world.
			if slices.ContainsFunc(in.Mods, func(m string) bool { return m == "rzi" || m == "rni" || m == "rmi" || m == "rpi" }) &&
				len(in.Mods) >= 2 && in.Mods[len(in.Mods)-1][0] == 'f' {
				return zeroVal{data: true}, true
			}
			return zeroVal{}, false
		}
		v, _, ok := s.operand(args[0])
		return v, ok && v.tracked() || ok && len(v.minus) != 0
	case "mov":
		if len(args) != 1 {
			return zeroVal{}, false
		}
		v, imm, ok := s.operand(args[0])
		if imm {
			return zeroVal{}, false
		}
		return v, ok
	}
	if !zeroIntOp(in) {
		return zeroVal{}, false
	}
	if in.Mnemonic == "selp" {
		if len(args) != 3 {
			return zeroVal{}, false
		}
		args = args[:2]
	}
	vals := make([]zeroVal, len(args))
	imms := make([]bool, len(args))
	tracked, all := false, true
	var minus []int
	for i, a := range args {
		v, imm, ok := s.operand(a)
		if !ok {
			all = false
			continue
		}
		vals[i], imms[i] = v, imm
		tracked = tracked || v.tracked()
		minus = addOrigins(minus, v.minus)
	}
	if len(args) >= 1 && vals[0].comp && (in.Mnemonic == "div" || in.Mnemonic == "rem" ||
		in.Mnemonic == "shr" || in.Mnemonic == "mul" && in.HasMod("hi")) {
		minus = nil // the quotient of a ceiling division
	}
	comp := false
	if in.Mnemonic == "add" && len(args) == 2 {
		for i := range 2 {
			_, isReg := args[1-i].(*ptxast.Reg)
			comp = comp || len(vals[i].minus) != 0 && isReg && len(vals[1-i].minus) == 0
		}
	}
	if !tracked && len(minus) == 0 {
		return zeroVal{}, false
	}
	out := zeroVal{minus: minus, comp: comp}
	for _, v := range vals {
		out.param = out.param || v.param
		out.data = out.data || v.data
	}
	if !all {
		// An untracked operand: keep the taint of n-1, nothing else.
		if len(minus) == 0 {
			return zeroVal{}, false
		}
		return zeroVal{minus: minus, comp: comp}, true
	}
	lo := func(i int) int64 { return vals[i].lo }
	switch in.Mnemonic {
	case "add", "sub":
		if len(args) != 2 {
			return zeroVal{}, false
		}
		k := lo(1)
		if in.Mnemonic == "sub" {
			if !imms[1] {
				out.lo = 0
				break
			}
			k = -k
		}
		if imms[1] && k == -1 && vals[0].param && lo(0) < 1 {
			// n-1: negative when n is zero.
			s.minusOf[pc] = in.Args[1].(*ptxast.Reg).Base()
			out.minus = addOrigins(out.minus, []int{pc})
			out.lo = 0
			out.param = false // a possibly negative value is no longer an extent
			return out, true
		}
		out.lo = max(lo(0)+k, 0)
	case "mul", "mad":
		if in.HasMod("hi") {
			out.lo = 0
			break
		}
		out.lo = lo(0) * lo(1)
		if in.Mnemonic == "mad" && len(args) == 3 {
			out.lo += lo(2)
		}
	case "shl":
		out.lo = 0
		if imms[1] && lo(1) >= 0 && lo(1) < 32 {
			out.lo = lo(0) << lo(1)
		}
	case "min":
		out.lo = min(lo(0), lo(1))
	case "max":
		out.lo = max(lo(0), lo(1))
	case "selp":
		out.lo = min(lo(0), lo(1))
	case "or":
		out.lo = max(lo(0), lo(1))
	case "shr", "div", "rem", "and", "bfe":
		out.lo = 0
	default:
		if len(minus) == 0 {
			return zeroVal{}, false
		}
		return zeroVal{minus: minus}, true
	}
	out.lo = max(out.lo, 0)
	out.roots = zeroRoots(in, vals, imms)
	return out, true
}

// zeroRoots returns the roots of the result of in.
func zeroRoots(in *ptxast.Instr, vals []zeroVal, imms []bool) []string {
	switch in.Mnemonic {
	case "mul":
		if imms[1] {
			return vals[0].roots
		}
		return union(vals[0].roots, vals[1].roots)
	case "shl", "shr", "div", "and", "bfe":
		return vals[0].roots
	case "add":
		switch {
		case imms[1] && vals[1].lo > 0:
			// (n+k)>>s is zero for n = 0 when k < 2^s, as in a
			// ceiling division. A guard on n+k itself is rare.
			return vals[0].roots
		case !imms[0] && !imms[1]:
			return intersect(vals[0].roots, vals[1].roots)
		}
	case "min":
		return union(vals[0].roots, vals[1].roots)
	case "selp":
		return intersect(vals[0].roots, vals[1].roots)
	}
	return nil
}

// assume records what the comparison setp implies when it is cond.
func (s *zeroState) assume(setp *ptxast.Instr, cond bool) {
	if len(setp.Args) < 3 {
		return
	}
	var cmp string
	for _, m := range setp.Mods {
		switch m {
		case "eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs":
			cmp = m
		}
	}
	if cmp == "" {
		return
	}
	a, b := setp.Args[1], setp.Args[2]
	// A comparison of n-1 itself checks it.
	for _, x := range []ptxast.Operand{a, b} {
		if r, ok := x.(*ptxast.Reg); ok {
			if v, ok := s.vals[r.Base()]; ok && len(v.minus) != 0 {
				v.minus = nil
				if v.tracked() {
					s.setVal(r.Base(), v)
				} else {
					s.delVal(r.Base())
				}
			}
		}
	}
	if !cond {
		cmp = negateCmp(cmp)
	}
	s.bound(a, cmp, b)
	s.bound(b, swapCmp(cmp), a)
}

// bound raises the lower bound of register a from a cmp b.
func (s *zeroState) bound(a ptxast.Operand, cmp string, b ptxast.Operand) {
	ra, ok := a.(*ptxast.Reg)
	if !ok {
		return
	}
	bv, imm, ok := s.operand(b)
	if _, reg := b.(*ptxast.Reg); !ok && reg {
		bv = zeroVal{} // untracked: assumed non-negative
	} else if !ok {
		return
	}
	var lo int64
	switch cmp {
	case "gt", "hi":
		lo = bv.lo + 1
	case "ge", "hs", "eq":
		lo = bv.lo
	case "ne":
		if !imm || bv.lo != 0 {
			return
		}
		lo = 1 // a is non-negative
	default:
		return
	}
	s.raise(ra.Base(), lo)
}

// raise records that r is at least lo, and drops n-1 sites of r when that
// makes them non-negative.
func (s *zeroState) raise(r string, lo int64) {
	v, ok := s.vals[r]
	if !ok || lo <= v.lo {
		return
	}
	v.lo = lo
	s.setVal(r, v)
	if lo < 1 {
		return
	}
	for _, root := range v.roots {
		if root != r {
			s.raise(root, 1)
		}
	}
	var cleared []int
	for pc, n := range s.minusOf {
		if n == r {
			cleared = append(cleared, pc)
		}
	}
	if len(cleared) == 0 {
		return
	}
	for name, v := range s.vals {
		if len(v.minus) == 0 {
			continue
		}
		kept := slices.DeleteFunc(slices.Clone(v.minus), func(pc int) bool { return slices.Contains(cleared, pc) })
		if len(kept) == len(v.minus) {
			continue
		}
		v.minus = kept
		if len(kept) == 0 && !v.tracked() {
			s.delVal(name)
			continue
		}
		s.setVal(name, v)
	}
}

func negateCmp(c string) string {
	return map[string]string{"eq": "ne", "ne": "eq", "lt": "ge", "ge": "lt", "le": "gt", "gt": "le",
		"lo": "hs", "hs": "lo", "ls": "hi", "hi": "ls"}[c]
}

func swapCmp(c string) string {
	return map[string]string{"eq": "eq", "ne": "ne", "lt": "gt", "gt": "lt", "le": "ge", "ge": "le",
		"lo": "hi", "hi": "lo", "ls": "hs", "hs": "ls"}[c]
}

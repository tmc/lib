package sass

import (
	"cmp"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
)

// This file checks asynchronous copies against the shared memory reads they
// can reach. A copy still in flight at a read is a race only if the two
// touch the same bytes, so each shared address is followed as a symbolic
// 32-bit value: a constant plus a sum of terms, each an integer multiple of
// an atom. The atoms are
//
//	tid		threadIdx.x, bounded by the kernel's thread limit
//	c[b][o]		a constant bank word, the same in every thread
//	sr:NAME		a special register the same in every thread (SR_CTAID.X)
//	phi@B:R		register R on entry to block B, where paths disagree
//	phi@B:L[A]	the local memory word at A on entry to block B
//	in:R		register R on entry to the function
//	and(X,M)	the bits of value X under the constant mask M
//
// Addition, shifts left, multiplication by a constant and LEA keep a value
// in this form. AND, OR and XOR with a constant become and(X,M) terms, by
// x&^m = x - x&m, x^m = x + m - 2(x&m) and x|m = x + m - x&m. Anything else
// gives an unknown value.
//
// A word of local memory written by STL at an address of this form, such as
// a spill slot [R1+0x10], keeps the value stored until a store that may
// touch it. Local memory is private to the thread, so only the thread's own
// stores count: STL, and the generic stores, atomics and calls, which may
// reach it through a generic pointer and so forget every word.
//
// The range of tid is narrowed along each path by the comparisons of tid
// with a constant (ISETP) that guard the branches, exits and instructions
// on it. A thread's tid never changes, so what a predicate says about it
// holds until the predicate is written again.
//
// A phi atom names a different value each time its block runs, so a copy
// still outstanding when control reaches the block again forgets an
// address that mentions it.

// A term is coef times one atom.
type term struct {
	key      string // the atom, as listed above
	coef     int64
	uniform  bool     // the atom has one value across the CTA
	mask     int64    // for and(X,M): M, as an unsigned 32-bit value
	deps     []string // for and(X,M): the atoms of X
	tidShift uint     // for tid>>N: N, always positive
	hasRange bool     // for bounded atoms: value lies in [rangeLo, rangeHi]
	rangeLo  int64
	rangeHi  int64
	shrSrc   string   // for shr(X,N): single atom key of X, if any
	shrShift uint     // for shr(X,N): N, always positive
	shrDeps  []string // for shr(X,N): the atoms of X
}

// A sym is a symbolic 32-bit value: c + Σ terms, or unknown.
type sym struct {
	unknown bool
	c       int64
	terms   []term // sorted by key, no zero coefficients
}

var symUnknown = sym{unknown: true}

func n32(v int64) int64 { return int64(int32(uint32(v))) }

func symConst(v int64) sym { return sym{c: n32(v)} }

func symAtom(key string, uniform bool) sym {
	return sym{terms: []term{{key: key, coef: 1, uniform: uniform}}}
}

func (s sym) isConst() bool { return !s.unknown && len(s.terms) == 0 }

func (s sym) String() string {
	if s.unknown {
		return "?"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "%#x", s.c)
	for _, t := range s.terms {
		fmt.Fprintf(&b, "%+d*%s", t.coef, t.key)
	}
	return b.String()
}

func (s sym) equal(t sym) bool {
	if s.unknown || t.unknown {
		return s.unknown == t.unknown
	}
	if s.c != t.c || len(s.terms) != len(t.terms) {
		return false
	}
	for i := range s.terms {
		if s.terms[i].key != t.terms[i].key || s.terms[i].coef != t.terms[i].coef || s.terms[i].uniform != t.terms[i].uniform {
			return false
		}
	}
	return true
}

// uniform reports whether s has one value across the CTA.
func (s sym) uniform() bool {
	if s.unknown {
		return false
	}
	for _, t := range s.terms {
		if !t.uniform {
			return false
		}
	}
	return true
}

// mentions reports whether s depends on an atom whose key begins with prefix.
func (s sym) mentions(prefix string) bool {
	for _, t := range s.terms {
		if strings.HasPrefix(t.key, prefix) {
			return true
		}
		for _, d := range t.deps {
			if strings.HasPrefix(d, prefix) {
				return true
			}
		}
		for _, d := range t.shrDeps {
			if strings.HasPrefix(d, prefix) {
				return true
			}
		}
	}
	return false
}

// atoms returns the atoms s depends on.
func (s sym) atoms() []string {
	var out []string
	for _, t := range s.terms {
		switch {
		case t.deps != nil:
			out = append(out, t.deps...)
		case t.shrDeps != nil:
			out = append(out, t.shrDeps...)
		default:
			out = append(out, t.key)
		}
	}
	return out
}

func symAdd(a, b sym) sym {
	if a.unknown || b.unknown {
		return symUnknown
	}
	out := sym{c: n32(a.c + b.c)}
	i, j := 0, 0
	for i < len(a.terms) || j < len(b.terms) {
		switch {
		case j == len(b.terms) || i < len(a.terms) && a.terms[i].key < b.terms[j].key:
			out.terms = append(out.terms, a.terms[i])
			i++
		case i == len(a.terms) || b.terms[j].key < a.terms[i].key:
			out.terms = append(out.terms, b.terms[j])
			j++
		default:
			t := a.terms[i]
			u := b.terms[j]
			if (t.hasRange || u.hasRange) && (t.hasRange != u.hasRange || t.rangeLo != u.rangeLo || t.rangeHi != u.rangeHi) {
				return symUnknown
			}
			t.coef = n32(t.coef + u.coef)
			if t.coef != 0 {
				out.terms = append(out.terms, t)
			}
			i++
			j++
		}
	}
	return out
}

func symScale(a sym, k int64) sym {
	if a.unknown {
		return symUnknown
	}
	out := sym{c: n32(a.c * k)}
	for _, t := range a.terms {
		t.coef = n32(t.coef * k)
		if t.coef != 0 {
			out.terms = append(out.terms, t)
		}
	}
	return out
}

// maxKey bounds the size of an and(X,M) atom, so nested masks cannot grow
// without limit.
const maxKey = 512

// symAnd returns x & m.
func symAnd(x sym, m uint32) sym {
	switch {
	case x.unknown:
		return symUnknown
	case m == 0:
		return symConst(0)
	case x.isConst():
		return symConst(int64(uint32(x.c) & m))
	case m == math.MaxUint32:
		return x
	}
	key := "and(" + x.String() + "," + strconv.FormatUint(uint64(m), 16) + ")"
	if len(key) > maxKey {
		return symUnknown
	}
	return sym{terms: []term{{key: key, coef: 1, uniform: x.uniform(), mask: int64(m), deps: x.atoms()}}}
}

// symBounded returns a symbolic atom known to lie in [lo, hi].
func symBounded(key string, lo, hi int64, uniform bool) sym {
	return sym{terms: []term{{key: key, coef: 1, uniform: uniform, hasRange: true, rangeLo: lo, rangeHi: hi}}}
}

// symShr returns the logical unsigned 32-bit right shift x >> sh.
func symShr(x sym, sh uint) sym {
	switch {
	case x.unknown:
		return symUnknown
	case sh == 0:
		return x
	case x.isConst():
		return symConst(int64(uint32(x.c) >> sh))
	case x.equal(tidAtom):
		return sym{terms: []term{{key: fmt.Sprintf("tid>>%d", sh), coef: 1, tidShift: sh}}}
	}
	key := fmt.Sprintf("shr(%s,%d)", x.String(), sh)
	if len(key) > maxKey {
		return symUnknown
	}
	t := term{
		key:      key,
		coef:     1,
		uniform:  x.uniform(),
		shrShift: sh,
		shrDeps:  x.atoms(),
	}
	if x.c == 0 && len(x.terms) == 1 && x.terms[0].coef == 1 {
		t.shrSrc = x.terms[0].key
		if x.terms[0].hasRange && x.terms[0].rangeLo >= 0 && x.terms[0].rangeHi <= math.MaxUint32 {
			t.hasRange = true
			t.rangeLo = x.terms[0].rangeLo >> sh
			t.rangeHi = x.terms[0].rangeHi >> sh
		}
	}
	return sym{terms: []term{t}}
}

// symLUT returns f(a, m, 0) for the three-input function lut, whose inputs
// are a=0xf0, b=0xcc, c=0xaa, with m a constant.
func symLUT(a sym, m uint32, lut uint8) sym {
	if a.isConst() {
		var r uint32
		x := uint32(a.c)
		for bit := range 32 {
			ai, bi := x>>bit&1, m>>bit&1
			r |= uint32(lut>>(ai<<2|bi<<1)&1) << bit
		}
		return symConst(int64(r))
	}
	// Bits under m follow f(a, 1, 0); bits under ^m follow f(a, 0, 0).
	am := symAnd(a, m)
	part := func(b uint32, n uint32, an sym) sym {
		f0, f1 := lut>>(b<<1)&1, lut>>(4|b<<1)&1 // f(0,b,0), f(1,b,0)
		switch {
		case f0 == 0 && f1 == 0:
			return symConst(0)
		case f0 == 1 && f1 == 1:
			return symConst(int64(n))
		case f1 == 1:
			return an
		}
		return symAdd(symConst(int64(n)), symScale(an, -1))
	}
	hi := part(1, m, am)
	lo := part(0, ^m, symAdd(a, symScale(am, -1)))
	return symAdd(hi, lo)
}

// selfWaited marks a copy its own thread has waited for (DEPBAR) but that
// no block-wide barrier has since ordered before other threads' reads:
// another thread's copy from the same instruction may still be in flight.
const selfWaited = barriered << 1

// A flight is an asynchronous copy still outstanding.
type flight struct {
	addr    sym // shared address of the copy, per thread
	width   int
	guarded bool     // a predicate decides whether a thread issues it
	tid     tidRange // the threads that may issue it
	bits    int      // uncommitted, committed, barriered, selfWaited
	newer   int      // minimum number of newer commits, saturated at 7
}

// A tidRange is the closed range [lo, hi] of threadIdx.x values. It is
// empty if lo > hi.
type tidRange struct{ lo, hi int64 }

var (
	anyTid  = tidRange{math.MinInt32, math.MaxUint32}
	noTid   = tidRange{1, 0}
	tidAtom = symAtom("tid", false)
)

func (a tidRange) empty() bool { return a.lo > a.hi }

func (a tidRange) meet(b tidRange) tidRange {
	return tidRange{max(a.lo, b.lo), min(a.hi, b.hi)}
}

func (a tidRange) join(b tidRange) tidRange {
	switch {
	case a.empty():
		return b
	case b.empty():
		return a
	}
	return tidRange{min(a.lo, b.lo), max(a.hi, b.hi)}
}

// A tidFact gives the range of tid in the threads where a predicate is
// true and in those where it is false.
type tidFact struct{ t, f tidRange }

// A regFact gives the unsigned 32-bit range of a compared register (and
// its immutable symbolic value at the ISETP, if known) when a predicate
// is true or false.
type regFact struct {
	reg  Register // compared register, or RZ once overwritten
	val  sym      // symbolic value of reg at the ISETP, or symUnknown
	t    tidRange
	f    tidRange
	sink bool // true only when produced by PT/UPT in regFactTok
}

// A callSummary records the registers and local memory an internal callee
// may overwrite. When clobbersAll is true, the call is treated as opaque.
type callSummary struct {
	clobbersAll   bool
	clobbersLocal bool
	regs          map[Register]bool
}

// An asyncState is the dataflow fact at one program point.
type asyncState struct {
	regs     map[Register]sym // absent: in:R, or unknown once clobbered
	flights  map[uint64]flight
	local    map[slot]sym // absent: unknown
	tid      tidRange     // the threads that may be on this path
	facts    map[Register]tidFact
	regFacts map[Register]regFact
	guarded  map[Register]guardedVal

	// uniform holds the predicates known to have one value across the
	// CTA. An absent predicate may differ between threads.
	uniform map[Register]bool

	// clobbered reports that an instruction may have written registers it
	// does not name, a CALL or one the operand tables do not know.
	clobbered bool

	// ntidXKey, when non-empty, is the constant-bank word for blockDim.x
	// (e.g. "c[0x0][0x360]" on sm_100+) and ntidXVal is its symbolic value.
	ntidXKey string
	ntidXVal sym

	// tidYMax and tidZMax, when positive, bound SR_TID.Y to [0, tidYMax-1]
	// and SR_TID.Z to [0, tidZMax-1].
	tidYMax int64
	tidZMax int64

	// callSummaries maps CALL instruction addresses to their internal
	// callee clobber summaries, when computed for the enclosing CFG.
	callSummaries map[uint64]callSummary
}

// A slot is the 4-byte word of local memory at base+off, where base is
// the String of an address with no constant part.
type slot struct {
	base string
	off  int64
}

func (k slot) String() string { return fmt.Sprintf("L[%s%+#x]", k.base, k.off) }

func (s asyncState) clone() asyncState {
	out := asyncState{
		regs:          make(map[Register]sym, len(s.regs)),
		flights:       make(map[uint64]flight, len(s.flights)),
		local:         maps.Clone(s.local),
		tid:           s.tid,
		facts:         maps.Clone(s.facts),
		regFacts:      maps.Clone(s.regFacts),
		guarded:       maps.Clone(s.guarded),
		uniform:       make(map[Register]bool, len(s.uniform)),
		clobbered:     s.clobbered,
		ntidXKey:      s.ntidXKey,
		ntidXVal:      s.ntidXVal,
		tidYMax:       s.tidYMax,
		tidZMax:       s.tidZMax,
		callSummaries: s.callSummaries,
	}
	for r := range s.uniform {
		out.uniform[r] = true
	}
	for r, v := range s.regs {
		out.regs[r] = v
	}
	for a, f := range s.flights {
		out.flights[a] = f
	}
	return out
}

func (s asyncState) get(r Register) sym {
	if r.Sink() {
		return symConst(0)
	}
	if v, ok := s.regs[r]; ok {
		return v
	}
	if s.clobbered {
		return symUnknown
	}
	return symAtom("in:"+r.String(), false)
}

func (s asyncState) set(r Register, v sym) {
	if !r.Sink() {
		s.regs[r] = v
	}
}

// A phis records the registers and local words that are phis on entry to
// a block.
type phis struct {
	regs  map[Register]bool
	local map[slot]bool
}

// merge returns the state on entry to block b, given the states at the
// end of its predecessors. A register on which they disagree becomes
// phi@b:R, and stays one in sticky, so the fixpoint ends; so does a local
// word, as phi@b:L[A], if every predecessor knows it. The phi is
// CTA-uniform only if every incoming value is and b is not reached by a
// branch that threads can take different ways (div): there, threads may
// arrive along different predecessors.
func merge(outs []asyncState, b int, sticky phis, div bool) asyncState {
	phi := fmt.Sprintf("phi@%d:", b)
	res := newAsyncState()
	res.ntidXKey = outs[0].ntidXKey
	res.ntidXVal = outs[0].ntidXVal
	res.tidYMax = outs[0].tidYMax
	res.tidZMax = outs[0].tidZMax
	res.callSummaries = outs[0].callSummaries
	res.tid = noTid
	for _, o := range outs {
		res.tid = res.tid.join(o.tid)
	}
	for r, first := range outs[0].facts {
		all := true
		for _, o := range outs[1:] {
			f, ok := o.facts[r]
			all = all && ok
			first = tidFact{first.t.join(f.t), first.f.join(f.f)}
		}
		if all {
			res.facts[r] = first
		}
	}
	for r, first := range outs[0].regFacts {
		all := true
		for _, o := range outs[1:] {
			f, ok := o.regFacts[r]
			if !ok || f.reg != first.reg || !f.val.equal(first.val) {
				all = false
				break
			}
			first.t = first.t.join(f.t)
			first.f = first.f.join(f.f)
		}
		if all && !first.val.mentions(phi) {
			res.regFacts[r] = first
		}
	}
	for r, first := range outs[0].guarded {
		if first.v.mentions(phi) {
			continue
		}
		all := true
		for _, o := range outs[1:] {
			gv, ok := o.guarded[r]
			if !ok || gv.guard != first.guard || !gv.v.equal(first.v) {
				all = false
				break
			}
		}
		if all {
			res.guarded[r] = first
		}
	}
	keys := make(map[Register]bool)
	for r := range sticky.regs {
		keys[r] = true
	}
	for _, o := range outs {
		res.clobbered = res.clobbered || o.clobbered
		for r := range o.regs {
			keys[r] = true
		}
	}
	for r := range keys {
		first := outs[0].get(r)
		same, known, uniform := true, true, !div
		for _, o := range outs {
			v := o.get(r)
			same = same && v.equal(first) && !v.mentions(phi)
			known = known && !v.unknown
			uniform = uniform && v.uniform()
		}
		switch {
		case !known:
			res.regs[r] = symUnknown
		case same && !sticky.regs[r]:
			res.regs[r] = first
		default:
			sticky.regs[r] = true
			res.regs[r] = symAtom(phi+r.String(), uniform)
		}
	}
	for k, first := range outs[0].local {
		same, known, uniform := true, true, !div
		for _, o := range outs {
			v, ok := o.local[k]
			same = same && v.equal(first) && !v.mentions(phi)
			known = known && ok && !v.unknown
			uniform = uniform && v.uniform()
		}
		switch {
		case !known:
		case same && !sticky.local[k]:
			res.local[k] = first
		default:
			sticky.local[k] = true
			res.local[k] = symAtom(phi+k.String(), uniform)
		}
	}
	if !div {
		for r := range outs[0].uniform {
			all := true
			for _, o := range outs[1:] {
				all = all && o.uniform[r]
			}
			if all {
				res.uniform[r] = true
			}
		}
	}
	for _, o := range outs {
		for a, f := range o.flights {
			if f.addr.mentions(phi) {
				f.addr = symUnknown
			}
			g, ok := res.flights[a]
			if !ok {
				res.flights[a] = f
				continue
			}
			g.newer = min(g.newer, f.newer)
			g.bits |= f.bits
			g.guarded = g.guarded || f.guarded
			g.tid = g.tid.join(f.tid)
			if !g.addr.equal(f.addr) {
				g.addr = symUnknown
			}
			res.flights[a] = g
		}
	}
	return res
}

func newAsyncState() asyncState {
	return asyncState{
		regs:     map[Register]sym{},
		flights:  map[uint64]flight{},
		local:    map[slot]sym{},
		tid:      anyTid,
		facts:    map[Register]tidFact{},
		regFacts: map[Register]regFact{},
		guarded:  map[Register]guardedVal{},
		uniform:  map[Register]bool{},
	}
}

func (s asyncState) equal(t asyncState) bool {
	if s.clobbered != t.clobbered || s.tid != t.tid || len(s.regs) != len(t.regs) || len(s.flights) != len(t.flights) || len(s.local) != len(t.local) || len(s.facts) != len(t.facts) || len(s.regFacts) != len(t.regFacts) || len(s.guarded) != len(t.guarded) || len(s.uniform) != len(t.uniform) {
		return false
	}
	for r, f := range s.facts {
		if g, ok := t.facts[r]; !ok || f != g {
			return false
		}
	}
	for r, f := range s.regFacts {
		if g, ok := t.regFacts[r]; !ok || f.reg != g.reg || f.t != g.t || f.f != g.f || !f.val.equal(g.val) {
			return false
		}
	}
	for r, gv := range s.guarded {
		if hw, ok := t.guarded[r]; !ok || gv.guard != hw.guard || !gv.v.equal(hw.v) {
			return false
		}
	}
	for k, v := range s.local {
		if w, ok := t.local[k]; !ok || !v.equal(w) {
			return false
		}
	}
	for r := range s.uniform {
		if !t.uniform[r] {
			return false
		}
	}
	for r, v := range s.regs {
		if w, ok := t.regs[r]; !ok || !v.equal(w) {
			return false
		}
	}
	for a, f := range s.flights {
		g, ok := t.flights[a]
		if !ok || f.bits != g.bits || f.newer != g.newer || f.guarded != g.guarded || f.tid != g.tid || f.width != g.width || !f.addr.equal(g.addr) {
			return false
		}
	}
	return true
}

// operand returns the value of a source operand: a register or an immediate.
func (s asyncState) operand(tok string) sym {
	tok = strings.TrimSpace(tok)
	neg := strings.HasPrefix(tok, "-")
	tok = strings.TrimPrefix(tok, "-")
	var v sym
	if n, ok := effectImmediate(tok); ok {
		v = symConst(n)
	} else if strings.HasPrefix(tok, "c[") && !strings.ContainsAny(tok[2:], "RU") {
		if s.ntidXKey != "" && tok == s.ntidXKey {
			v = s.ntidXVal
		} else {
			v = symAtom(tok, true)
		}
	} else if r, ok := parseRegister(tok); ok && (r.Class == GPR || r.Class == UGPR) && !strings.ContainsAny(tok, "|~") {
		if _, mod, _ := strings.Cut(tok, "."); mod != "" && mod != "reuse" {
			return symUnknown
		}
		v = s.get(r)
	} else {
		return symUnknown
	}
	if neg {
		v = symScale(v, -1)
	}
	return v
}

// sharedAddress returns the address a shared memory operand such as
// [R11+UR6+0x10] names.
func (s asyncState) sharedAddress(tok string) sym {
	tok = strings.TrimSpace(tok)
	if !strings.HasPrefix(tok, "[") || !strings.HasSuffix(tok, "]") {
		return symUnknown
	}
	v := symConst(0)
	for _, p := range strings.Split(tok[1:len(tok)-1], "+") {
		v = symAdd(v, s.operand(p))
	}
	return v
}

// uniformSR lists the special registers that hold one value across a CTA.
var uniformSR = map[string]bool{
	"SR_CTAID.X": true, "SR_CTAID.Y": true, "SR_CTAID.Z": true,
	"SR_CgaCtaId": true, "SR_SWINHI": true,
}

func isPredicateOperand(tok string) bool {
	r, ok := parseRegister(strings.TrimPrefix(strings.TrimSpace(tok), "!"))
	return ok && (r.Class == Pred || r.Class == UPred)
}

// value returns the 32-bit value inst writes to its first general-purpose
// destination, if this file models it. For 64-bit integer instructions
// (IADD.64, IMAD.WIDE / IMAD.WIDE.U32), it returns the low 32-bit word;
// step leaves the high word unknown.
func (s asyncState) value(inst Instruction) (sym, bool) {
	base, mods, _ := strings.Cut(inst.Opcode, ".")
	ops := splitOperands(inst.Operands)
	if len(ops) < 2 {
		return sym{}, false
	}
	wide64 := strings.Contains("."+mods+".", ".64.") || strings.Contains(mods, "WIDE")
	if wide64 && base != "IADD" && base != "IMAD" {
		return sym{}, false
	}
	src := ops[1:]
	switch base {
	case "MOV", "UMOV":
		return s.operand(src[0]), true
	case "S2R", "S2UR", "CS2R":
		sr := strings.TrimSpace(src[0])
		switch {
		case sr == "SRZ":
			return symConst(0), true
		case sr == "SR_TID.X":
			return symAtom("tid", false), true
		case sr == "SR_TID.Y" && base == "S2R" && mods == "" && s.tidYMax > 0 && s.tidYMax <= 1024:
			return symBounded("tid.y", 0, s.tidYMax-1, false), true
		case sr == "SR_TID.Z" && base == "S2R" && mods == "" && s.tidZMax > 0 && s.tidZMax <= 64:
			return symBounded("tid.z", 0, s.tidZMax-1, false), true
		case uniformSR[sr]:
			return symAtom("sr:"+sr, true), true
		}
		return sym{}, false
	case "LDC", "LDCU", "ULDC":
		// A narrow load may truncate or sign-extend the bank word.
		if mods != "" {
			return symUnknown, true
		}
		if c := strings.TrimSpace(src[0]); strings.HasPrefix(c, "c[") && !strings.ContainsAny(c[2:], "RU") {
			if s.ntidXKey != "" && c == s.ntidXKey {
				return s.ntidXVal, true
			}
			return symAtom(c, true), true
		}
		return sym{}, false
	case "IADD3", "UIADD3", "IADD", "VIADD", "UIADD":
		if mods == "X" || strings.Contains(mods, "X") {
			return sym{}, false
		}
		if wide64 && (base != "IADD" || mods != "64" || len(src) != 2) {
			return sym{}, false
		}
		v := symConst(0)
		for _, o := range src {
			if !isPredicateOperand(o) {
				v = symAdd(v, s.operand(o))
			}
		}
		return v, true
	case "IMAD", "UIMAD":
		if mods != "" && mods != "MOV" && mods != "MOV.U32" && mods != "U32" && mods != "SHL" && mods != "SHL.U32" && mods != "IADD" && mods != "WIDE" && mods != "WIDE.U32" {
			return sym{}, false
		}
		if len(src) != 3 {
			return sym{}, false
		}
		a, b, c := s.operand(src[0]), s.operand(src[1]), s.operand(src[2])
		switch {
		case b.isConst():
			return symAdd(symScale(a, b.c), c), true
		case a.isConst():
			return symAdd(symScale(b, a.c), c), true
		}
		return symUnknown, true
	case "LEA", "ULEA":
		if mods == "" && len(src) == 4 && isPredicateOperand(src[0]) {
			src = src[1:]
		}
		if mods == "" && len(src) == 3 {
			sh, ok := effectImmediate(strings.TrimSpace(src[2]))
			if !ok || sh < 0 || sh > 31 {
				return sym{}, false
			}
			return symAdd(symScale(s.operand(src[0]), 1<<sh), s.operand(src[1])), true
		}
		if mods == "HI" && len(src) == 4 {
			hi, ok := parseRegister(strings.TrimSpace(src[2]))
			if !ok || !hi.Sink() {
				return sym{}, false
			}
			sh, ok := effectImmediate(strings.TrimSpace(src[3]))
			if !ok || sh <= 0 || sh > 31 {
				return sym{}, false
			}
			return symAdd(symShr(s.operand(src[0]), uint(32-sh)), s.operand(src[1])), true
		}
		return sym{}, false
	case "VIMNMX":
		// VIMNMX.U32 Rd, Ra, Rb, PT computes min_u32(Ra, Rb).
		if mods != "U32" || len(src) != 3 || strings.TrimSpace(src[2]) != "PT" {
			return sym{}, false
		}
		a, b := s.operand(src[0]), s.operand(src[1])
		switch {
		case a.isConst() && b.isConst():
			return symConst(int64(min(uint32(a.c), uint32(b.c)))), true
		case b.isConst():
			k := int64(uint32(b.c))
			return symBounded(fmt.Sprintf("umin@%#x(%s,%#x)", inst.Address, strings.TrimSpace(src[0]), uint32(b.c)), 0, k, a.uniform()), true
		case a.isConst():
			k := int64(uint32(a.c))
			return symBounded(fmt.Sprintf("umin@%#x(%s,%#x)", inst.Address, strings.TrimSpace(src[1]), uint32(a.c)), 0, k, b.uniform()), true
		}
		return symUnknown, true
	case "SHF", "USHF":
		if len(src) != 3 {
			return sym{}, false
		}
		sh, ok := effectImmediate(strings.TrimSpace(src[1]))
		if !ok || sh < 0 || sh > 31 {
			return sym{}, false
		}
		switch {
		case strings.HasPrefix(mods, "L."):
			if hi, ok := parseRegister(strings.TrimSpace(src[2])); !ok || !hi.Sink() {
				return sym{}, false
			}
			return symScale(s.operand(src[0]), 1<<sh), true
		case (base == "SHF" || base == "USHF") && mods == "R.U32.HI":
			// With the low word zero, this is a logical right shift
			// of the high word.
			if lo, ok := parseRegister(strings.TrimSpace(src[0])); !ok || !lo.Sink() {
				return sym{}, false
			}
			hi := s.operand(src[2])
			if hi.unknown {
				return sym{}, false
			}
			return symShr(hi, uint(sh)), true
		}
	case "LOP3", "ULOP3":
		// LOP3.LUT [p,] d, a, imm, c, lut, !PT
		if isPredicateOperand(ops[0]) {
			if len(ops) != 7 {
				return sym{}, false
			}
			src = src[1:]
		}
		if mods != "LUT" || len(src) < 4 {
			return sym{}, false
		}
		lut, ok := effectImmediate(strings.TrimSpace(src[3]))
		if !ok || lut < 0 || lut > 0xff {
			return symUnknown, true
		}
		a, b := s.operand(src[0]), s.operand(src[1])
		if c, ok := parseRegister(strings.TrimSpace(src[2])); !ok || !c.Sink() {
			// Table 0xf8 computes a | (b & c). When a is a masked
			// term disjoint from b, the OR is also an addition.
			if ok && c.Class == GPR && c.String() == strings.TrimSuffix(src[2], ".reuse") &&
				base == "LOP3" && len(ops) == 6 && src[4] == "!PT" && lut == 0xf8 &&
				b.isConst() && a.c == 0 && len(a.terms) == 1 {
				t := a.terms[0]
				if t.coef == 1 && t.deps != nil && t.mask&b.c == 0 {
					return symAdd(a, symAnd(s.operand(src[2]), uint32(b.c))), true
				}
			}
			return symUnknown, true
		}
		if !b.isConst() {
			if !a.isConst() {
				return symUnknown, true
			}
			a, b = b, a
			lut = int64(swapAB(uint8(lut)))
		}
		return symLUT(a, uint32(b.c), uint8(lut)), true
	case "HFMA2":
		// HFMA2 d, -RZ, RZ, hi, lo materialises a 32-bit constant.
		if len(src) != 4 || strings.TrimPrefix(strings.TrimSpace(src[0]), "-") != "RZ" || strings.TrimSpace(src[1]) != "RZ" {
			return sym{}, false
		}
		hi, ok1 := half(strings.TrimSpace(src[2]))
		lo, ok2 := half(strings.TrimSpace(src[3]))
		if !ok1 || !ok2 {
			return symUnknown, true
		}
		return symConst(int64(hi<<16 | lo)), true
	}
	return sym{}, false
}

// swapAB returns the function lut computes with its a and b inputs swapped.
func swapAB(lut uint8) uint8 {
	var out uint8
	for i := range 8 {
		a, b, c := i>>2&1, i>>1&1, i&1
		out |= (lut >> (b<<2 | a<<1 | c) & 1) << i
	}
	return out
}

// underGuard returns the register state an instruction guarded by g sees.
func (s asyncState) underGuard(g string) asyncState {
	if always, never := guard(g); always || never {
		return s
	}
	g = strings.TrimSpace(g)
	predTok := strings.TrimPrefix(g, "@")
	rf, rfOK := s.regFactTok(predTok)
	hasRF := rfOK && !rf.reg.Sink() && !rf.t.empty() && rf.t.lo >= 0 && rf.t.hi < math.MaxUint32
	if len(s.guarded) == 0 && !hasRF {
		return s
	}
	st := s.clone()
	for r, gv := range s.guarded {
		if gv.guard == g {
			st.set(r, gv.v)
		}
	}
	if hasRF {
		cur := st.get(rf.reg)
		if cur.unknown || (cur.c == 0 && len(cur.terms) == 1 && cur.terms[0].coef == 1 && !cur.terms[0].hasRange && cur.terms[0].deps == nil && cur.terms[0].tidShift == 0 && cur.terms[0].key != "tid") {
			st.regs[rf.reg] = symBounded(fmt.Sprintf("guard:%s[%d..%d]", rf.reg, rf.t.lo, rf.t.hi), rf.t.lo, rf.t.hi, cur.uniform())
		}
	}
	return st
}

// step applies inst at address at to s.
func (s *asyncState) step(inst Instruction) {
	base, _, _ := strings.Cut(inst.Opcode, ".")
	if base == "CALL" {
		if sum, ok := s.callSummaries[inst.Address]; ok && !sum.clobbersAll {
			if sum.clobbersLocal {
				clear(s.local)
			}
			for r := range sum.regs {
				delete(s.facts, r)
				delete(s.regFacts, r)
				delete(s.uniform, r)
				if r.Class == Pred || r.Class == UPred {
					pName := r.String()
					for gr, val := range s.guarded {
						if strings.TrimPrefix(strings.TrimPrefix(val.guard, "@"), "!") == pName {
							delete(s.guarded, gr)
						}
					}
				} else if r.Class == GPR || r.Class == UGPR {
					s.set(r, symUnknown)
					delete(s.guarded, r)
					for p, rf := range s.regFacts {
						if rf.reg == r {
							if rf.val.unknown {
								delete(s.regFacts, p)
							} else {
								rf.reg = Register{Num: RZNum}
								s.regFacts[p] = rf
							}
						}
					}
				}
			}
			return
		}
		// The callee may write any register, and local memory.
		clear(s.regs)
		clear(s.local)
		clear(s.facts)
		clear(s.regFacts)
		clear(s.guarded)
		clear(s.uniform)
		s.clobbered = true
		return
	}
	defs, uses, ok := DefsUses(inst)
	if !ok {
		clear(s.uniform)
		clear(s.local)
		clear(s.facts)
		clear(s.regFacts)
		clear(s.guarded)
		// An opcode the operand tables do not know writes its first
		// operand, if that is a register, as the other analyses here
		// assume; the registers of a wide result go with it.
		ops := splitOperands(inst.Operands)
		if len(ops) == 0 {
			return
		}
		r, isReg := parseRegister(ops[0])
		if !isReg || r.Class != GPR && r.Class != UGPR || strings.HasPrefix(strings.TrimSpace(ops[0]), "[") {
			return
		}
		for i := range 4 {
			s.set(Register{r.Class, r.Num + i}, symUnknown)
		}
		return
	}
	always, _ := guard(inst.Predicate)
	g := strings.TrimSpace(inst.Predicate)
	var gv sym
	var gModelled bool
	if !always {
		gv, gModelled = s.underGuard(g).value(inst)
	}
	switch base {
	case "STL":
		s.store(inst, always)
	case "ST", "ATOM", "RED":
		// A generic address may point into local memory.
		clear(s.local)
	}
	// A predicate is CTA-uniform if every register it is computed from
	// is, under a guard that is.
	uniform := always || s.uniformGuard(inst.Predicate)
	for _, r := range uses {
		switch {
		case r.Sink():
		case r.Class == Pred || r.Class == UPred:
			uniform = uniform && s.uniform[r]
		default:
			uniform = uniform && s.get(r).uniform()
		}
	}
	var pc tidFact // what an ISETP's predicate operand says, before it is written
	var pcReg regFact
	var pcRegOK bool
	if ops := splitOperands(inst.Operands); base == "ISETP" && len(ops) == 5 {
		pc = s.fact(ops[4])
		pcReg, pcRegOK = s.regFactTok(ops[4])
	}
	for _, r := range defs {
		delete(s.facts, r)
		delete(s.regFacts, r)
		if r.Class == Pred || r.Class == UPred {
			pName := r.String()
			for gr, val := range s.guarded {
				if strings.TrimPrefix(strings.TrimPrefix(val.guard, "@"), "!") == pName {
					delete(s.guarded, gr)
				}
			}
		} else if r.Class == GPR || r.Class == UGPR {
			delete(s.guarded, r)
			for p, rf := range s.regFacts {
				if rf.reg == r {
					if rf.val.unknown {
						delete(s.regFacts, p)
					} else {
						rf.reg = Register{Num: RZNum}
						s.regFacts[p] = rf
					}
				}
			}
		}
	}
	if base == "ISETP" && always {
		s.compareTid(inst, pc)
		s.compareReg(inst, pcReg, pcRegOK)
	}
	var out []Register
	for _, r := range defs {
		switch {
		case r.Sink():
		case r.Class == GPR || r.Class == UGPR:
			out = append(out, r)
		case uniform:
			s.uniform[r] = true
		default:
			delete(s.uniform, r)
		}
	}
	if len(out) == 0 {
		return
	}
	if base == "LDL" {
		s.load(inst, out, always)
		return
	}
	v, modelled := s.value(inst)
	for i, r := range out {
		if always && modelled && (i == 0 || base == "CS2R") {
			s.regs[r] = v
		} else {
			s.regs[r] = symUnknown
			if !always && gModelled && !gv.unknown && (i == 0 || base == "CS2R") {
				s.guarded[r] = guardedVal{g, gv}
			}
		}
	}
}

// compareTid records what an ISETP Pd, Pq, a, b, Pc says about tid in
// Pd = (a cmp b) op Pc, from a comparison of tid with a constant and from
// c, what Pc said. Pq, a second destination other than PT, is not
// followed.
func (s asyncState) compareTid(inst Instruction, c tidFact) {
	_, mods, _ := strings.Cut(inst.Opcode, ".")
	ops := splitOperands(inst.Operands)
	if len(ops) != 5 {
		return
	}
	var cmp, op string
	unsigned := false
	for _, m := range strings.Split(mods, ".") {
		switch m {
		case "LT", "LE", "GT", "GE", "EQ", "NE":
			cmp = m
		case "AND", "OR":
			op = m
		case "U32":
			unsigned = true
		default:
			return // XOR, or an extended compare (EX)
		}
	}
	a, b := s.operand(ops[2]), s.operand(ops[3])
	if b.equal(tidAtom) {
		a, b = b, a
		cmp = map[string]string{"LT": "GT", "LE": "GE", "GT": "LT", "GE": "LE", "EQ": "EQ", "NE": "NE"}[cmp]
	}
	if cmp == "" || op == "" {
		return
	}
	k := b.c
	if unsigned {
		k = int64(uint32(k))
	}
	t, f := anyTid, anyTid // a comparison of anything else
	switch {
	case !a.equal(tidAtom) || !b.isConst():
	case cmp == "LT":
		t, f = tidRange{anyTid.lo, k - 1}, tidRange{k, anyTid.hi}
	case cmp == "LE":
		t, f = tidRange{anyTid.lo, k}, tidRange{k + 1, anyTid.hi}
	case cmp == "GT":
		t, f = tidRange{k + 1, anyTid.hi}, tidRange{anyTid.lo, k}
	case cmp == "GE":
		t, f = tidRange{k, anyTid.hi}, tidRange{anyTid.lo, k - 1}
	case cmp == "EQ":
		t, f = tidRange{k, k}, anyTid
	case cmp == "NE":
		t, f = anyTid, tidRange{k, k}
	}
	r, ok := parseRegister(ops[0])
	if !ok || r.Class != Pred || r.Sink() {
		return
	}
	if op == "AND" {
		s.facts[r] = tidFact{t.meet(c.t), f.join(c.f)}
	} else {
		s.facts[r] = tidFact{t.join(c.t), f.meet(c.f)}
	}
}

var u32Any = tidRange{0, math.MaxUint32}

// regFactTok returns what the predicate operand tok says about a compared
// register, inverting t/f when tok is negated.
func (s asyncState) regFactTok(tok string) (regFact, bool) {
	tok = strings.TrimSpace(tok)
	neg := strings.HasPrefix(tok, "!")
	r, ok := parseRegister(strings.TrimPrefix(tok, "!"))
	if !ok {
		return regFact{}, false
	}
	if r.Sink() {
		rf := regFact{t: u32Any, f: noTid, sink: true}
		if neg {
			rf.t, rf.f = rf.f, rf.t
		}
		return rf, true
	}
	rf, ok := s.regFacts[r]
	if !ok {
		return regFact{}, false
	}
	if neg {
		rf.t, rf.f = rf.f, rf.t
	}
	return rf, true
}

// compareReg records what an unsigned ISETP Pd, Pq, Rx, K, Pc says about
// the unsigned 32-bit range of register Rx.
func (s asyncState) compareReg(inst Instruction, pc regFact, pcOK bool) {
	_, mods, _ := strings.Cut(inst.Opcode, ".")
	ops := splitOperands(inst.Operands)
	if len(ops) != 5 {
		return
	}
	var cmp, op string
	unsigned := false
	for _, m := range strings.Split(mods, ".") {
		switch m {
		case "LT", "LE", "GT", "GE", "EQ", "NE":
			cmp = m
		case "AND", "OR":
			op = m
		case "U32":
			unsigned = true
		default:
			return
		}
	}
	if !unsigned || cmp == "" || op == "" {
		return
	}
	plainReg := func(tok string) (Register, bool) {
		tok = strings.TrimSpace(tok)
		if strings.HasPrefix(tok, "-") || strings.ContainsAny(tok, "|~") {
			return Register{}, false
		}
		if _, mod, _ := strings.Cut(tok, "."); mod != "" && mod != "reuse" {
			return Register{}, false
		}
		r, ok := parseRegister(tok)
		if !ok || (r.Class != GPR && r.Class != UGPR) || r.Sink() {
			return Register{}, false
		}
		return r, true
	}
	var reg Register
	var k int64
	if r, ok := plainReg(ops[2]); ok {
		b := s.operand(ops[3])
		if !b.isConst() {
			return
		}
		reg, k = r, int64(uint32(b.c))
	} else if r, ok := plainReg(ops[3]); ok {
		a := s.operand(ops[2])
		if !a.isConst() {
			return
		}
		reg, k = r, int64(uint32(a.c))
		cmp = map[string]string{"LT": "GT", "LE": "GE", "GT": "LT", "GE": "LE", "EQ": "EQ", "NE": "NE"}[cmp]
	} else {
		return
	}
	val := s.get(reg)
	if val.equal(tidAtom) {
		return
	}
	var t, f tidRange
	switch cmp {
	case "LT":
		t, f = tidRange{0, k - 1}, tidRange{k, math.MaxUint32}
	case "LE":
		t, f = tidRange{0, k}, tidRange{k + 1, math.MaxUint32}
	case "GT":
		t, f = tidRange{k + 1, math.MaxUint32}, tidRange{0, k}
	case "GE":
		t, f = tidRange{k, math.MaxUint32}, tidRange{0, k - 1}
	case "EQ":
		t, f = tidRange{k, k}, u32Any
	case "NE":
		t, f = u32Any, tidRange{k, k}
	}
	// Combine with Pc: PT has pc.sink == true (pc.t == u32Any, pc.f == noTid).
	// Another predicate for the same register/value combines via meet/join;
	// an unrelated predicate relaxes the non-implicated side to u32Any.
	ct, cf := u32Any, u32Any
	if pcOK && (pc.sink || pc.reg == reg && pc.val.equal(val)) {
		ct, cf = pc.t, pc.f
	}
	var rt, rf tidRange
	if op == "AND" {
		rt, rf = t.meet(ct), f.join(cf)
	} else {
		rt, rf = t.join(ct), f.meet(cf)
	}
	dst, ok := parseRegister(ops[0])
	if !ok || dst.Class != Pred || dst.Sink() {
		return
	}
	s.regFacts[dst] = regFact{reg: reg, val: val, t: rt, f: rf}
}

// fact returns what the predicate operand tok, such as P0, !P0 or PT,
// says about tid.
func (s asyncState) fact(tok string) tidFact {
	tok = strings.TrimSpace(tok)
	neg := strings.HasPrefix(tok, "!")
	f := tidFact{anyTid, anyTid}
	if r, ok := parseRegister(strings.TrimPrefix(tok, "!")); ok {
		if g, ok := s.facts[r]; ok {
			f = g
		} else if r.Sink() {
			f = tidFact{anyTid, noTid}
		}
	}
	if neg {
		f.t, f.f = f.f, f.t
	}
	return f
}

// guardTid returns the range of tid in the threads on this path that
// pass the guard pred.
func (s asyncState) guardTid(pred string) tidRange {
	if always, never := guard(pred); always || never {
		if never {
			return noTid
		}
		return s.tid
	}
	return s.tid.meet(s.fact(strings.TrimPrefix(strings.TrimSpace(pred), "@")).t)
}

// localAddress returns the slot of a local memory operand such as
// [R1+0x10], if its address is known.
func (s asyncState) localAddress(tok string) (slot, bool) {
	a := s.sharedAddress(tok)
	if a.unknown {
		return slot{}, false
	}
	off := a.c
	a.c = 0
	return slot{a.String(), off}, true
}

// store records the words an STL writes. It forgets every word the store
// may touch: all of them if its address is unknown, and otherwise the words
// at other bases, which may alias, and those it overlaps at its own.
func (s asyncState) store(inst Instruction, always bool) {
	_, mods, _ := strings.Cut(inst.Opcode, ".")
	ops := splitOperands(inst.Operands)
	k, ok := slot{}, false
	if len(ops) == 2 {
		k, ok = s.localAddress(ops[0])
	}
	if !ok {
		clear(s.local)
		return
	}
	w := int64(accessWidth("STL", mods))
	for j := range s.local {
		if j.base != k.base || j.off < k.off+w && k.off < j.off+4 {
			delete(s.local, j)
		}
	}
	r, isReg := parseRegister(ops[1])
	if !always || w%4 != 0 || !isReg || r.Class != GPR || strings.Contains(ops[1], ".") {
		return
	}
	for i := range w / 4 {
		v := symConst(0)
		if !r.Sink() {
			v = s.get(Register{GPR, r.Num + int(i)})
		}
		if !v.unknown {
			s.local[slot{k.base, k.off + 4*i}] = v
		}
	}
}

// load sets the registers out of an LDL from the words it reads.
func (s asyncState) load(inst Instruction, out []Register, always bool) {
	_, mods, _ := strings.Cut(inst.Opcode, ".")
	ops := splitOperands(inst.Operands)
	k, ok := slot{}, false
	if len(ops) == 2 && always && accessWidth("LDL", mods)%4 == 0 {
		k, ok = s.localAddress(ops[1])
	}
	for i, r := range out {
		v, known := s.local[slot{k.base, k.off + 4*int64(i)}]
		if !ok || !known {
			v = symUnknown
		}
		s.regs[r] = v
	}
}

// uniformGuard reports whether the guard pred, such as @!P0, has one value
// across the CTA.
func (s asyncState) uniformGuard(pred string) bool {
	if always, never := guard(pred); always || never {
		return true
	}
	r, ok := parseRegister(strings.TrimPrefix(strings.TrimSpace(pred), "@"))
	return ok && s.uniform[r]
}

// uniformBranch reports whether every thread of the CTA that reaches the
// branch inst goes the same way: its guard and any predicate operand are
// CTA-uniform, and its target is not taken from a register.
func (s asyncState) uniformBranch(inst Instruction) bool {
	op, _, _ := strings.Cut(inst.Opcode, ".")
	if op == "BRX" || op == "BRXU" || op == "JMX" || op == "JMXU" {
		return false
	}
	if !s.uniformGuard(inst.Predicate) {
		return false
	}
	for _, o := range splitOperands(inst.Operands) {
		o = strings.TrimSpace(o)
		r, ok := parseRegister(strings.TrimPrefix(o, "!"))
		if ok && (r.Class == Pred || r.Class == UPred) && !r.Sink() && !s.uniform[r] {
			return false
		}
	}
	return true
}

// accessWidth returns the bytes one thread's copy or shared read touches.
func accessWidth(op, mods string) int {
	if op == "LDSM" {
		return 16
	}
	for _, m := range strings.Split(mods, ".") {
		switch m {
		case "128":
			return 16
		case "64":
			return 8
		case "U8", "S8":
			return 1
		case "U16", "S16":
			return 2
		}
	}
	return 4
}

// A verdict says what is known about a read and a copy in flight at it.
type verdict int

const (
	apart    verdict = iota // no thread's read touches any thread's copy
	unproved                // neither apart nor overlapping can be shown
	overlap                 // some thread reads bytes its own copy writes
)

// compare decides whether a read of width wr at r, by threads whose tid
// is in rt, can touch a copy of width wq at q, by threads in qt.
//
// The read touches [r, r+wr) and the copy [q, q+wq), so they share a
// byte exactly when -wr < r - q < wq. The ranges are disjoint if, for
// every pair of threads t and u, r(t) - q(u) is at least wq or at most
// -wr. The CTA-uniform atoms are
// shared by the two threads and cancel; tid and per-thread masks
// contribute their ranges. Any other per-thread atom leaves the question
// open.
//
// They overlap if r and q differ by a constant inside the window in a
// thread that issues both unconditionally, one in both rt and qt: every
// atom then cancels.
//
// With others set, the reading thread's own copy is known complete, and
// only pairs of different threads count: no overlap is reported, and r
// and q that differ only by the same multiple of tid are apart when
// that multiple is at least the window.
func compare(r, q sym, wr, wq int, guarded bool, rt, qt tidRange, others bool) verdict {
	if rt.empty() || qt.empty() {
		return apart
	}
	if r.unknown || q.unknown {
		return unproved
	}
	d := symAdd(r, symScale(q, -1))
	if others {
		// The differences t-u of two different threads.
		lo, hi := rt.lo-qt.hi, rt.hi-qt.lo
		pos, neg := tidRange{max(lo, 1), hi}, tidRange{lo, min(hi, -1)}
		if pos.empty() && neg.empty() {
			return apart
		}
		if a := tidCoef(r); a != 0 && len(d.terms) == 0 && sameTid(r, q) {
			// d(t, u) = d.c + a(t-u) with t != u.
			ok := true
			for _, x := range []tidRange{pos, neg} {
				if !x.empty() {
					ok = ok && apartAll(d.c, nil, min(a*x.lo, a*x.hi), max(a*x.lo, a*x.hi), wr, wq)
				}
			}
			if ok {
				return apart
			}
		}
		guarded = true
	}
	if len(d.terms) == 0 && !guarded && !rt.meet(qt).empty() {
		if -int64(wr) < d.c && d.c < int64(wq) {
			return overlap
		}
	}
	// Every coefficient is a signed 32-bit value and every range below
	// 2^32, so each product fits; the sums are checked against limit.
	const limit = 1 << 40
	lo, hi := int64(0), int64(0)
	span := func(k int64, x tidRange) {
		lo = max(lo+min(k*x.lo, k*x.hi), -limit)
		hi = min(hi+max(k*x.lo, k*x.hi), limit)
	}
	// Per-thread terms, from each side separately.
	for _, side := range []struct {
		s    sym
		sign int64
		tid  tidRange
	}{{r, 1, rt}, {q, -1, qt}} {
		for _, t := range side.s.terms {
			if t.uniform {
				continue
			}
			k := t.coef * side.sign
			switch {
			case t.key == "tid":
				span(k, side.tid)
			case t.deps != nil:
				span(k, tidRange{0, t.mask})
			default:
				return unproved
			}
		}
	}
	// CTA-uniform terms left after cancellation.
	var bits []int64 // single-bit masks, enumerated exactly
	for _, t := range d.terms {
		if !t.uniform {
			continue
		}
		switch {
		case t.deps == nil:
			return unproved
		case t.mask&(t.mask-1) == 0 && len(bits) < 8:
			bits = append(bits, t.coef*t.mask)
		default:
			span(t.coef, tidRange{0, t.mask})
		}
	}
	if !apartAll(d.c, bits, lo, hi, wr, wq) {
		return unproved
	}
	return apart
}

// apartAll reports whether c plus any subset sum of bits plus any value
// in [lo, hi] lies outside the window (-wr, wq), where a read of wr bytes
// at r and a copy of wq bytes at q = r - v share a byte, and well inside
// 32 bits.
func apartAll(c int64, bits []int64, lo, hi int64, wr, wq int) bool {
	for set := 0; set < 1<<len(bits); set++ {
		v := c
		for i, b := range bits {
			if set>>i&1 != 0 {
				v += b
			}
		}
		l, h := v+lo, v+hi
		if l <= math.MinInt32 || h >= math.MaxInt32 || h > -int64(wr) && l < int64(wq) {
			return false
		}
	}
	return true
}

// tidCoef returns the coefficient of tid in s.
func tidCoef(s sym) int64 {
	for _, t := range s.terms {
		if t.key == "tid" {
			return t.coef
		}
	}
	return 0
}

// sameTid reports whether r and q depend on the thread only through the
// same multiple of tid.
func sameTid(r, q sym) bool {
	for _, s := range []sym{r, q} {
		for _, t := range s.terms {
			if !t.uniform && t.key != "tid" {
				return false
			}
		}
	}
	return tidCoef(r) == tidCoef(q)
}

// A MissingWaitError reports a shared memory read that an asynchronous copy
// reaches on some path with no wait for it in between, where the read
// touches bytes the copy writes. Extraction fails: the kernel has a race,
// not a contract.
type MissingWaitError struct {
	Function string
	Copy     uint64 // address of the copy
	Use      uint64 // address of the shared read
}

func (e *MissingWaitError) Error() string {
	return fmt.Sprintf("%s: shared read at %#x can run before the asynchronous copy at %#x completes", e.Function, e.Use, e.Copy)
}

// An UnprovedWaitError reports a shared memory read that an asynchronous
// copy reaches on some path with no wait for it in between, where the
// analysis can show neither that they touch different bytes nor that they
// touch the same ones. It is a gap in the analysis, not a race: the kernel
// may be correct. But [ClauseAsync] is not derived, so [Contract.Complete]
// reports false, as it does for a [*MissingWaitError]; only a proof that
// the addresses are disjoint, or a wait, clears it.
type UnprovedWaitError struct {
	Function string
	Copy     uint64 // address of the copy
	Use      uint64 // address of the shared read
}

func (e *UnprovedWaitError) Error() string {
	return fmt.Sprintf("%s: shared read at %#x can run before the asynchronous copy at %#x completes, and their addresses are not shown to be disjoint", e.Function, e.Use, e.Copy)
}

// checkAsync counts e's copies and waits, and fails if a shared read is
// reached with a copy outstanding that it may touch: with a
// [*MissingWaitError] if the two provably share bytes, and an
// [*UnprovedWaitError] otherwise. threads bounds threadIdx.x; zero means
// the hardware limit, 1024.
func checkAsync(g *CFG, e *Effects, threads int) error {
	if threads <= 0 || threads > 1024 {
		threads = 1024
	}
	succ := make([][]int, len(g.Blocks))
	for _, ed := range g.Edges {
		if !slices.Contains(succ[ed.From], ed.To) {
			succ[ed.From] = append(succ[ed.From], ed.To)
		}
	}
	calls := calleeCopies(g, succ)
	newState := func() asyncState {
		s := newAsyncState()
		s.tid = tidRange{0, int64(threads - 1)}
		return s
	}
	ipdom := postDominators(succ)
	div := make([]bool, len(g.Blocks)) // a divergent branch reaches the block before its post-dominator
	var divergent []int                // blocks ending in a divergent branch
	isDivergent := make([]bool, len(g.Blocks))
	in := make([]asyncState, len(g.Blocks))
	seen := make([]bool, len(g.Blocks))
	var missing *MissingWaitError
	var open *UnprovedWaitError
	blind := make([]uint64, len(g.Blocks)) // 1 + a copy another thread may run unseen, or 0
	var work *blockQueue
	run := func(b int, final bool) asyncState {
		st := in[b].clone()
		for _, inst := range g.Blocks[b].Instructions {
			if guardNever(inst.Predicate) {
				continue
			}
			op, mods, _ := strings.Cut(inst.Opcode, ".")
			always, _ := guard(inst.Predicate)
			switch {
			case op == "CALL":
				// The callee's copies are still outstanding on return,
				// in any state its own commits and waits leave them.
				if bits := calls[inst.Address]; bits != 0 {
					st.flights[inst.Address] = flight{addr: symUnknown, guarded: true, tid: st.guardTid(inst.Predicate), bits: bits}
				}
			case op == "LDGSTS":
				ops := splitOperands(inst.Operands)
				f := flight{addr: symUnknown, width: accessWidth(op, mods), guarded: !always, tid: st.guardTid(inst.Predicate), bits: uncommitted}
				if len(ops) > 0 {
					f.addr = st.sharedAddress(ops[0])
				}
				st.flights[inst.Address] = f
				if final {
					e.AsyncCopies++
				}
			case op == "UBLKCP" || op == "UTMALDG":
				st.flights[inst.Address] = flight{addr: symUnknown, guarded: true, tid: st.guardTid(inst.Predicate), bits: barriered}
				if final {
					e.AsyncCopies++
				}
			case op == "LDGDEPBAR" && always:
				for a, f := range st.flights {
					if f.bits&uncommitted != 0 {
						f.bits = f.bits&^uncommitted | committed
						f.newer = 0
						st.flights[a] = f
					} else if f.bits&committed != 0 {
						f.newer = min(f.newer+1, 7)
						st.flights[a] = f
					}
				}
			case op == "ARRIVES" && always && strings.Contains(mods, "LDGSTSBAR"):
				for a, f := range st.flights {
					if f.bits&uncommitted != 0 {
						f.bits = f.bits&^uncommitted | barriered
						st.flights[a] = f
					}
				}
			case op == "DEPBAR":
				// DEPBAR.LE SB0, n may leave the newest n groups
				// outstanding. Only retire a group old enough on
				// every path. An unknown or conditional wait cannot
				// establish completion.
				ops := splitOperands(inst.Operands)
				if always && mods == "LE" && len(ops) == 2 && ops[0] == "SB0" {
					if keep, ok := effectImmediate(ops[1]); ok && keep >= 0 && keep <= 7 {
						for a, f := range st.flights {
							if f.bits&committed != 0 && int64(f.newer) >= keep {
								f.bits = f.bits&^committed | selfWaited
								st.flights[a] = f
							}
						}
					}
				}
				if final {
					e.Waits++
				}
			case op == "BAR" && always && (strings.Contains(mods, "SYNC") || strings.Contains(mods, "RED")) && len(splitOperands(inst.Operands)) == 1:
				// A barrier of the whole CTA: every thread has passed its
				// own waits before any thread goes on.
				st.clear(selfWaited)
			case op == "SYNCS" && always && (strings.Contains(mods, "PHASECHK") || strings.Contains(mods, "TRYWAIT")):
				st.clear(barriered)
				if final {
					e.Waits++
				}
			case (op == "LDS" || op == "LDSM") && final:
				if blind[b] != 0 && open == nil {
					// Another thread may be on a different side of a
					// divergent branch, issuing a copy this path never
					// sees. The copies this path does see are still
					// compared below: one may be a proven race.
					open = &UnprovedWaitError{Function: g.Function, Copy: blind[b] - 1, Use: inst.Address}
				}
				ops := splitOperands(inst.Operands)
				r := symUnknown
				if len(ops) > 1 {
					r = st.sharedAddress(ops[1])
				}
				w := accessWidth(op, mods)
				rt := st.guardTid(inst.Predicate)
				for _, a := range slices.Sorted(maps.Keys(st.flights)) {
					f := st.flights[a]
					others := f.bits&^selfWaited == 0
					switch compare(r, f.addr, w, f.width, f.guarded || !always, rt, f.tid, others) {
					case overlap:
						if missing == nil {
							missing = &MissingWaitError{Function: g.Function, Copy: a, Use: inst.Address}
						}
					case unproved:
						if open == nil {
							open = &UnprovedWaitError{Function: g.Function, Copy: a, Use: inst.Address}
						}
					}
				}
			}
			st.step(inst)
		}
		if blk := g.Blocks[b].Instructions; !final && len(succ[b]) > 1 && len(blk) > 0 && !isDivergent[b] && !st.uniformBranch(blk[len(blk)-1]) {
			isDivergent[b] = true
			divergent = append(divergent, b)
			for _, x := range region(succ, b, ipdom[b]) {
				if !div[x] {
					div[x] = true
					work.add(x)
				}
			}
		}
		return st
	}
	// Visit blocks in reverse postorder, lowest first, so that a block
	// runs after every predecessor that is not a back edge. The entry
	// state of a block is recomputed from its predecessors when it runs.
	preds := make([][]int, len(g.Blocks))
	for b, ss := range succ {
		for _, t := range ss {
			preds[t] = append(preds[t], b)
		}
	}
	pos := reversePostorder(succ)
	work = &blockQueue{pos: pos, queued: make([]bool, len(g.Blocks))}
	outs := make([]asyncState, len(g.Blocks))
	done := make([]bool, len(g.Blocks)) // outs[b] is set
	sticky := make([]phis, len(g.Blocks))
	work.add(0)
	for steps := 0; work.Len() > 0; steps++ {
		if steps > 64*len(g.Blocks)+1024 {
			return fmt.Errorf("%s: asynchronous copy analysis did not converge", g.Function)
		}
		b := work.next()
		var from []asyncState
		if b == 0 {
			from = append(from, newState()) // the function entry
		}
		for _, p := range preds[b] {
			if done[p] {
				from = append(from, refine(g, outs[p], p, b))
			}
		}
		if sticky[b].regs == nil {
			sticky[b] = phis{make(map[Register]bool), make(map[slot]bool)}
		}
		in[b], seen[b] = merge(from, b, sticky[b], div[b]), true
		out := run(b, false)
		if done[b] && out.equal(outs[b]) {
			continue
		}
		outs[b], done[b] = out, true
		for _, s := range succ[b] {
			work.add(s)
		}
	}
	markBlind(g, succ, ipdom, divergent, blind, calls)
	for b := range g.Blocks {
		if !seen[b] {
			in[b] = newState() // unreachable; its copies and waits still count
		}
		run(b, true)
	}
	switch {
	case missing != nil:
		return missing
	case open != nil:
		return open
	}
	return nil
}

// calleeCopies returns, for each CALL in g whose callee may issue an
// asynchronous copy, the states that copy may be in when the callee
// returns. A call with no Call edge enters code outside g, which may do
// anything.
func calleeCopies(g *CFG, succ [][]int) map[uint64]int {
	const any = uncommitted | committed | barriered | selfWaited
	out := make(map[uint64]int)
	entry := make(map[int]int) // block of each CALL -> its callee's entry, or -1
	for b, blk := range g.Blocks {
		if n := len(blk.Instructions); n > 0 && BaseOpcode(blk.Instructions[n-1].Opcode) == "CALL" {
			entry[b] = -1
		}
	}
	for _, e := range g.Edges {
		if e.Kind == Call {
			entry[e.From] = e.To
		}
	}
	memo := make(map[int]int) // callee entry -> bits, or -1 for no copy
	for b, to := range entry {
		blk := g.Blocks[b].Instructions
		call := blk[len(blk)-1]
		if to < 0 {
			out[call.Address] = any
			continue
		}
		if bits, ok := memo[to]; ok {
			if bits >= 0 {
				out[call.Address] = bits
			}
			continue
		}
		bits, copies := 0, false
		seen := map[int]bool{to: true}
		for work := []int{to}; len(work) > 0; {
			x := work[0]
			work = work[1:]
			for _, inst := range g.Blocks[x].Instructions {
				op, mods, _ := strings.Cut(inst.Opcode, ".")
				switch {
				case op == "LDGSTS":
					copies = true
					bits |= uncommitted | committed
				case op == "UBLKCP" || op == "UTMALDG":
					copies = true
					bits |= barriered
				case op == "ARRIVES" && strings.Contains(mods, "LDGSTSBAR"):
					bits |= barriered
				case op == "DEPBAR":
					bits |= selfWaited
				case op == "CALL":
					if _, ok := entry[x]; ok && entry[x] < 0 {
						copies, bits = true, any
					}
				}
			}
			for _, y := range succ[x] {
				if !seen[y] {
					seen[y] = true
					work = append(work, y)
				}
			}
		}
		memo[to] = -1
		if copies {
			out[call.Address] = bits
			memo[to] = bits
		}
	}
	return out
}

// calleeClobbers summarizes the registers and local memory each internal
// CALL in g may write. Calls without an in-function target, or callees
// containing unknown instructions, indirect jumps, or external calls,
// fail closed with clobbersAll set.
func calleeClobbers(g *CFG) map[uint64]callSummary {
	out := make(map[uint64]callSummary)
	callTarget := make(map[int]int) // caller block -> callee entry block, or -1
	for b, blk := range g.Blocks {
		if n := len(blk.Instructions); n > 0 && BaseOpcode(blk.Instructions[n-1].Opcode) == "CALL" {
			callTarget[b] = -1
		}
	}
	if len(callTarget) == 0 {
		return out
	}
	succ := make([][]int, len(g.Blocks))
	for _, e := range g.Edges {
		if e.Kind == Call {
			callTarget[e.From] = e.To
		} else if !slices.Contains(succ[e.From], e.To) {
			succ[e.From] = append(succ[e.From], e.To)
		}
	}
	memo := make(map[int]callSummary)
	for b, to := range callTarget {
		blk := g.Blocks[b].Instructions
		call := blk[len(blk)-1]
		if to < 0 {
			out[call.Address] = callSummary{clobbersAll: true}
			continue
		}
		if sum, ok := memo[to]; ok {
			out[call.Address] = sum
			continue
		}
		sum := callSummary{regs: make(map[Register]bool)}
		seen := map[int]bool{to: true}
		for work := []int{to}; len(work) > 0 && !sum.clobbersAll; {
			x := work[0]
			work = work[1:]
			for _, inst := range g.Blocks[x].Instructions {
				if guardNever(inst.Predicate) {
					continue
				}
				op, _, _ := strings.Cut(inst.Opcode, ".")
				switch op {
				case "BRX", "BRXU", "JMX", "JMXU":
					sum.clobbersAll = true
				case "CALL":
					if nested, ok := callTarget[x]; !ok || nested < 0 {
						sum.clobbersAll = true
					} else if !seen[nested] {
						seen[nested] = true
						work = append(work, nested)
					}
					continue
				case "STL", "ST", "ATOM", "RED":
					sum.clobbersLocal = true
				}
				if sum.clobbersAll {
					break
				}
				defs, _, ok := DefsUses(inst)
				if !ok {
					sum.clobbersAll = true
					break
				}
				for _, r := range defs {
					if !r.Sink() {
						sum.regs[r] = true
					}
				}
			}
			if sum.clobbersAll {
				break
			}
			for _, y := range succ[x] {
				if !seen[y] {
					seen[y] = true
					work = append(work, y)
				}
			}
		}
		if sum.clobbersAll {
			sum.regs = nil
		}
		memo[to] = sum
		out[call.Address] = sum
	}
	return out
}

// refine returns the state o at the end of block p as it reaches block b:
// along the edge of a guarded branch or exit, only the threads whose guard
// sends them that way.
func refine(g *CFG, o asyncState, p, b int) asyncState {
	var kinds []FlowKind
	i, _ := slices.BinarySearchFunc(g.Edges, [2]int{p, b}, func(e FlowEdge, t [2]int) int {
		return cmp.Or(cmp.Compare(e.From, t[0]), cmp.Compare(e.To, t[1]))
	})
	for ; i < len(g.Edges) && g.Edges[i].From == p && g.Edges[i].To == b; i++ {
		kinds = append(kinds, g.Edges[i].Kind)
	}
	blk := g.Blocks[p].Instructions
	if len(kinds) != 1 || len(blk) == 0 {
		return o
	}
	last := blk[len(blk)-1]
	if always, never := guard(last.Predicate); always || never {
		return o
	}
	op, _, _ := strings.Cut(last.Opcode, ".")
	predTok := strings.TrimPrefix(strings.TrimSpace(last.Predicate), "@")
	fact := o.fact(predTok)
	rf, rfOK := o.regFactTok(predTok)
	var tid, regRng tidRange
	switch {
	case op == "BRA" && !slices.ContainsFunc(splitOperands(last.Operands), isPredicateOperand) && kinds[0] == Taken:
		tid = fact.t
		regRng = rf.t
	case (op == "BRA" && !slices.ContainsFunc(splitOperands(last.Operands), isPredicateOperand) || op == "EXIT") && kinds[0] == FallThrough:
		tid = fact.f
		regRng = rf.f
	default:
		return o
	}
	o = o.clone()
	o.tid = o.tid.meet(tid)
	if rfOK && !rf.reg.Sink() && !regRng.empty() && regRng.lo >= 0 && regRng.hi < math.MaxUint32 {
		cur := o.get(rf.reg)
		if !cur.isConst() && !cur.equal(tidAtom) {
			o.regs[rf.reg] = symBounded(fmt.Sprintf("reg@%d:%s[%d..%d]", b, rf.reg, regRng.lo, regRng.hi), regRng.lo, regRng.hi, cur.uniform())
		}
	}
	return o
}

// clear drops every flight whose only outstanding bits are in mask, and
// clears those bits from the rest.
func (s asyncState) clear(mask int) {
	for a, f := range s.flights {
		f.bits &^= mask
		if f.bits == 0 {
			delete(s.flights, a)
		} else {
			s.flights[a] = f
		}
	}
}

// reversePostorder returns each block's position in a reverse postorder
// of the graph from block 0. Blocks it does not reach come last.
func reversePostorder(succ [][]int) []int {
	n := len(succ)
	pos := make([]int, n)
	visited := make([]bool, n)
	var post []int
	type frame struct{ b, i int }
	stack := []frame{{0, 0}}
	visited[0] = true
	for len(stack) > 0 {
		f := &stack[len(stack)-1]
		if f.i < len(succ[f.b]) {
			s := succ[f.b][f.i]
			f.i++
			if !visited[s] {
				visited[s] = true
				stack = append(stack, frame{s, 0})
			}
			continue
		}
		post = append(post, f.b)
		stack = stack[:len(stack)-1]
	}
	for i, b := range post {
		pos[b] = len(post) - 1 - i
	}
	k := len(post)
	for b := range n {
		if !visited[b] {
			pos[b] = k
			k++
		}
	}
	return pos
}

// A blockQueue holds blocks to visit, lowest position first, each once.
type blockQueue struct {
	pos    []int
	queued []bool
	heap   []int
}

func (q *blockQueue) Len() int { return len(q.heap) }

func (q *blockQueue) add(b int) {
	if q.queued[b] {
		return
	}
	q.queued[b] = true
	q.heap = append(q.heap, b)
	for i := len(q.heap) - 1; i > 0; {
		p := (i - 1) / 2
		if q.pos[q.heap[p]] <= q.pos[q.heap[i]] {
			break
		}
		q.heap[p], q.heap[i] = q.heap[i], q.heap[p]
		i = p
	}
}

func (q *blockQueue) next() int {
	b := q.heap[0]
	q.queued[b] = false
	last := len(q.heap) - 1
	q.heap[0] = q.heap[last]
	q.heap = q.heap[:last]
	for i := 0; ; {
		l, r, m := 2*i+1, 2*i+2, i
		if l < last && q.pos[q.heap[l]] < q.pos[q.heap[m]] {
			m = l
		}
		if r < last && q.pos[q.heap[r]] < q.pos[q.heap[m]] {
			m = r
		}
		if m == i {
			break
		}
		q.heap[i], q.heap[m] = q.heap[m], q.heap[i]
		i = m
	}
	return b
}

// region returns the blocks control reaches from d's successors before
// its immediate post-dominator p, and p itself: where threads that a
// branch at d sent different ways may be, and where they meet again.
// A p of len(succ) is the function exit.
//
// With d < 0, the search starts from the blocks start instead.
func region(succ [][]int, d, p int, start ...int) []int {
	seen := make(map[int]bool)
	var out []int
	stack := slices.Clone(start)
	if d >= 0 {
		stack = append(stack, succ[d]...)
	}
	for len(stack) > 0 {
		x := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if seen[x] {
			continue
		}
		seen[x] = true
		out = append(out, x)
		if x == p {
			continue
		}
		stack = append(stack, succ[x]...)
	}
	return out
}

// markBlind sets blind[x] to 1 plus the address of a copy for every block
// x on one side of a divergent branch, before its post-dominator, when
// another side issues that copy and does not reach x. A thread at x
// cannot see the copy in its own path, but another thread may have it in
// flight.
func markBlind(g *CFG, succ [][]int, ipdom []int, divergent []int, blind []uint64, calls map[uint64]int) {
	copyAt := func(b int) (uint64, bool) {
		for _, inst := range g.Blocks[b].Instructions {
			op, _, _ := strings.Cut(inst.Opcode, ".")
			if (op == "LDGSTS" || op == "UBLKCP" || op == "UTMALDG" || op == "CALL" && calls[inst.Address] != 0) && !guardNever(inst.Predicate) {
				return inst.Address, true
			}
		}
		return 0, false
	}
	for _, d := range divergent {
		var arms []map[int]bool
		for _, s := range succ[d] {
			arm := make(map[int]bool)
			for _, x := range region(succ, -1, ipdom[d], s) {
				if x != ipdom[d] {
					arm[x] = true
				}
			}
			arms = append(arms, arm)
		}
		// The copy each arm names is the one in its lowest block, so
		// the report does not depend on map order.
		first := make([]uint64, len(arms)) // 1 + a copy, or 0
		for j, other := range arms {
			for _, y := range slices.Sorted(maps.Keys(other)) {
				if c, ok := copyAt(y); ok {
					first[j] = c + 1
					break
				}
			}
		}
		for i, a := range arms {
			for x := range a {
				for j, other := range arms {
					if i != j && !other[x] && blind[x] == 0 && first[j] != 0 {
						blind[x] = first[j]
					}
				}
			}
		}
	}
}

// postDominators returns each block's immediate post-dominator, with
// len(succ) standing for the function exit. A block that cannot reach an
// exit, as in an endless loop, is treated as one.
func postDominators(succ [][]int) []int {
	n := len(succ)
	exit := n
	pred := make([][]int, n)
	for b, ss := range succ {
		for _, s := range ss {
			pred[s] = append(pred[s], b)
		}
	}
	// Depth-first search of the reversed graph from exit.
	var roots []int // reversed-graph successors of exit
	for b := range n {
		if len(succ[b]) == 0 {
			roots = append(roots, b)
		}
	}
	visited := make([]bool, n+1)
	po := make([]int, n+1) // postorder number
	var order []int        // postorder
	var dfs func(v int)
	next := func(v int) []int {
		if v == exit {
			return roots
		}
		return pred[v]
	}
	dfs = func(v int) {
		type frame struct{ v, i int }
		stack := []frame{{v, 0}}
		visited[v] = true
		for len(stack) > 0 {
			f := &stack[len(stack)-1]
			if ns := next(f.v); f.i < len(ns) {
				w := ns[f.i]
				f.i++
				if !visited[w] {
					visited[w] = true
					stack = append(stack, frame{w, 0})
				}
				continue
			}
			po[f.v] = len(order)
			order = append(order, f.v)
			stack = stack[:len(stack)-1]
		}
	}
	dfs(exit)
	attached := make([]bool, n)
	for b := range n {
		if !visited[b] {
			// Not post-dominated by any exit: hang it from exit.
			attached[b] = true
			roots = append(roots, b)
			order = order[:len(order)-1] // exit gets renumbered
			visited[exit] = false
			dfs(exit)
		}
	}
	idom := make([]int, n+1)
	for i := range idom {
		idom[i] = -1
	}
	idom[exit] = exit
	intersect := func(a, b int) int {
		for a != b {
			for po[a] < po[b] {
				a = idom[a]
			}
			for po[b] < po[a] {
				b = idom[b]
			}
		}
		return a
	}
	for changed := true; changed; {
		changed = false
		for i := len(order) - 1; i >= 0; i-- {
			v := order[i]
			if v == exit {
				continue
			}
			ps := succ[v]
			if len(succ[v]) == 0 || attached[v] {
				ps = append(slices.Clone(ps), exit)
			}
			nd := -1
			for _, p := range ps {
				if idom[p] < 0 {
					continue
				}
				if nd < 0 {
					nd = p
				} else {
					nd = intersect(p, nd)
				}
			}
			if nd >= 0 && idom[v] != nd {
				idom[v] = nd
				changed = true
			}
		}
	}
	return idom[:n]
}

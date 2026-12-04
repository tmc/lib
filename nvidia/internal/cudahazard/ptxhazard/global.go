package ptxhazard

import (
	"maps"
	"math/bits"
	"slices"
	"strconv"
	"strings"

	isaptx "github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// thread facts a path has established about the executing thread.
type threadFact uint8

const (
	factTidX threadFact = 1 << iota // tid.x equals a CTA-uniform value
	factTidY
	factTidZ
	factWarp // one warp of a one-dimensional CTA
	factLane // one lane of each warp
)

// A guardFact says which thread facts hold when a predicate equals when.
type guardFact struct {
	facts threadFact
	when  bool
	// pins and pinV give the %ctaid coordinates, by bit, that equal
	// a constant when the predicate equals when.
	pins uint8
	pinV [3]int64
	// tidLt bounds %tid.x above, exclusive, or is 0.
	tidLt int64
	// konst is 1 for a predicate set to true and 2 for one set to
	// false, whatever the path.
	konst int8
}

// A zeroFact says what holds when a register is zero: thread facts, and
// %ctaid coordinates, by bit, that are then zero too.
type zeroFact struct {
	facts threadFact
	cta   uint8
}

// globalState is the per-path state of the global-memory checks.
type globalState struct {
	regs  map[string]poly // absent: unknown
	preds map[string]guardFact
	facts threadFact
	// loaded holds the CTA-uniform global addresses this thread has
	// loaded since its last full CTA barrier.
	loaded map[string]bool
	// zeroOnly maps a register holding an or of selectors and uniform
	// values, as in %ctaid.x | %tid.x, to the facts that hold when it
	// is zero.
	zeroOnly map[string]zeroFact
	// pins holds the %ctaid coordinates the path has fixed.
	pins [3]ctaPin
	// tidLt bounds %tid.x above on the path, exclusive, or is 0.
	tidLt int64
	// dead marks a path a constant predicate rules out.
	dead bool
}

func (s *globalState) clone() *globalState {
	return &globalState{maps.Clone(s.regs), maps.Clone(s.preds), s.facts, maps.Clone(s.loaded), maps.Clone(s.zeroOnly), s.pins, s.tidLt, s.dead}
}

// merge joins two paths. A register whose values differ becomes one
// unknown value per register, uniform when both inputs are, so a loop
// variable reaches a fixed point after one iteration.
func (s *globalState) merge(src *globalState) bool {
	switch {
	case src.dead:
		return false
	case s.dead:
		*s = *src.clone()
		return true
	}
	changed := false
	for r, v := range s.regs {
		w, ok := src.regs[r]
		switch {
		case !ok:
			delete(s.regs, r)
			changed = true
		case equalPoly(v, w):
		default:
			prefix := "u:"
			if !v.uniform() || !w.uniform() {
				prefix = "v:"
			}
			if phi := atomPoly(prefix + "phi:" + r); !equalPoly(v, phi) {
				s.regs[r] = phi
				changed = true
			}
		}
	}
	for p, f := range s.preds {
		g, ok := src.preds[p]
		switch {
		case ok && g == f:
		case ok && boundFlag(f) && boundFlag(g):
			// A flag set to true on some paths and false on others says
			// which paths ran, so it carries their %tid.x bound.
			h, keep := joinFlags(f, s.tidLt, g, src.tidLt)
			if keep {
				s.preds[p] = h
			} else {
				delete(s.preds, p)
			}
			changed = true
		default:
			delete(s.preds, p)
			changed = true
		}
	}
	for r, f := range s.zeroOnly {
		if g, ok := src.zeroOnly[r]; !ok || g != f {
			delete(s.zeroOnly, r)
			changed = true
		}
	}
	if f := s.facts & src.facts; f != s.facts {
		s.facts = f
		changed = true
	}
	for d, p := range s.pins {
		if p.set && p != src.pins[d] {
			s.pins[d] = ctaPin{}
			changed = true
		}
	}
	if s.tidLt != 0 && (src.tidLt == 0 || src.tidLt > s.tidLt) {
		s.tidLt = src.tidLt
		changed = true
	}
	for k := range src.loaded {
		if !s.loaded[k] {
			s.loaded[k] = true
			changed = true
		}
	}
	return changed
}

// boundFlag reports whether g is a constant predicate or a joined flag
// that says only that %tid.x is below a bound.
func boundFlag(g guardFact) bool {
	return g.konst != 0 || g.facts == 0 && g.pins == 0 && g.tidLt > 0
}

// joinFlags merges two flag predicates, from paths whose %tid.x bounds
// are tf and tg. Each side is read as two bounds: on %tid.x when the
// flag is true and when it is false, where -1 means the flag never has
// that value and 0 means no bound. A joined flag is read as its path's
// bound only.
func joinFlags(f guardFact, tf int64, g guardFact, tg int64) (guardFact, bool) {
	bounds := func(h guardFact, path int64) (onTrue, onFalse int64) {
		switch h.konst {
		case 1:
			return path, -1
		case 2:
			return -1, path
		}
		return path, path
	}
	join := func(a, b int64) int64 {
		switch {
		case a == -1:
			return b
		case b == -1:
			return a
		case a == 0 || b == 0:
			return 0
		}
		return max(a, b)
	}
	ft, ff := bounds(f, tf)
	gt, gf := bounds(g, tg)
	t, fl := join(ft, gt), join(ff, gf)
	switch {
	case t > 0:
		return guardFact{when: true, tidLt: t}, true
	case fl > 0:
		return guardFact{when: false, tidLt: fl}, true
	case t == -1:
		return guardFact{konst: 2}, true
	case fl == -1:
		return guardFact{konst: 1}, true
	}
	return guardFact{}, false
}

// blockShape describes what a kernel declares or uses of its CTA shape.
type blockShape struct {
	oneD    bool // no thread can have tid.y or tid.z other than 0
	threads int  // declared threads per CTA, or 0 if unknown
}

// shape reads .reqntid and .maxntid. Without them, a kernel that never
// reads %tid.y, %tid.z, %ntid.y or %ntid.z is taken to be launched with
// a one-dimensional CTA; this is the assumption behind a bare
// threadIdx.x == 0 guard.
func (c *ptxCheck) shape() blockShape {
	for _, d := range c.fn.Attrs {
		if d.Name != ".reqntid" && d.Name != ".maxntid" {
			continue
		}
		dims := []int{1, 1, 1}
		for i, f := range strings.Split(d.Args, ",") {
			if n, err := strconv.Atoi(strings.TrimSpace(f)); err == nil && i < 3 {
				dims[i] = n
			}
		}
		return blockShape{oneD: dims[1] == 1 && dims[2] == 1, threads: dims[0] * dims[1] * dims[2]}
	}
	for _, in := range c.ins {
		for _, arg := range in.Args {
			multi := false
			ptxast.Regs(arg, func(r *ptxast.Reg) {
				switch r.Name {
				case "%tid.y", "%tid.z", "%ntid.y", "%ntid.z":
					multi = true
				}
			})
			if multi {
				return blockShape{}
			}
		}
	}
	return blockShape{oneD: true}
}

// single reports whether facts select at most one thread of the CTA.
func (b blockShape) single(f threadFact) bool {
	switch {
	case f&(factTidX|factTidY|factTidZ) == factTidX|factTidY|factTidZ:
		return true
	case b.oneD && f&factTidX != 0:
		return true
	case b.oneD && f&(factWarp|factLane) == factWarp|factLane:
		return true
	case b.threads > 0 && b.threads <= 32 && f&(factLane|factTidX) != 0:
		return true
	}
	return false
}

// A globalAccess is one global load or store with the addresses its
// operand can take.
type globalAccess struct {
	pc    int
	store bool
	width int64
	forms map[string]accessForm
	// value names the launch-invariant value every execution of a
	// store writes, or is empty.
	value string
}

// pureOps compute a register from their register inputs alone, so a
// result is uniform when every input is.
var pureOps = map[string]bool{
	"add": true, "sub": true, "mul": true, "mad": true, "fma": true, "div": true, "rem": true,
	"min": true, "max": true, "abs": true, "neg": true, "mul24": true, "mad24": true, "sad": true,
	"and": true, "or": true, "xor": true, "not": true, "cnot": true, "lop3": true,
	"shl": true, "shr": true, "shf": true, "bfe": true, "bfi": true, "brev": true,
	"clz": true, "popc": true, "prmt": true, "bfind": true,
	"mov": true, "cvt": true, "cvta": true, "setp": true, "selp": true, "set": true, "slct": true,
	"rcp": true, "sqrt": true, "rsqrt": true, "ex2": true, "lg2": true, "sin": true, "cos": true,
	"tanh": true, "copysign": true, "testp": true,
}

// globalFlow runs the value analysis shared by the global-memory checks.
// visit sees each global access with the state before it executes.
func globalFlow(c *ptxCheck, visit func(s *globalState, pc int, in *ptxast.Instr, addr, val poly)) {
	block := newCrossModel(c).max
	params := make(map[string]bool)
	for _, v := range c.fn.Params {
		for _, d := range v.Declared {
			params[d.Name] = true
		}
	}
	value := func(s *globalState, x ptxast.Operand) poly {
		switch x := x.(type) {
		case *ptxast.Imm:
			if n, ok := x.Int(); ok {
				return constPoly(n)
			}
		case *ptxast.Reg:
			if _, declared := c.regType[x.Base()]; !declared && isaptx.IsSpecialRegister(x.Base()) {
				return atomPoly(x.Name)
			}
			return s.regs[x.Base()]
		case *ptxast.Sym:
			if params[x.Name] {
				return nil
			}
			return addPoly(atomPoly("sym:"+x.Name), constPoly(x.Offset), 1)
		}
		return nil
	}
	address := func(s *globalState, in *ptxast.Instr) poly {
		for _, arg := range in.Args {
			if a, ok := arg.(*ptxast.Addr); ok {
				return addPoly(value(s, a.Base), constPoly(a.Offset), 1)
			}
		}
		return nil
	}
	selector := func(p poly) threadFact {
		switch {
		case equalPoly(p, atomPoly("%tid.x")):
			return factTidX
		case equalPoly(p, atomPoly("%tid.y")):
			return factTidY
		case equalPoly(p, atomPoly("%tid.z")):
			return factTidZ
		case equalPoly(p, atomPoly(atomWarp)):
			return factWarp
		case equalPoly(p, atomPoly(atomLane)), equalPoly(p, atomPoly("%laneid")):
			return factLane
		}
		return 0
	}
	// compare derives the facts a true setp establishes, and whether
	// they hold when the predicate is true or false.
	compare := func(s *globalState, in *ptxast.Instr) (guardFact, bool) {
		if len(in.Args) != 3 || in.HasMod("f32") || in.HasMod("f64") {
			return guardFact{}, false
		}
		a, b := value(s, in.Args[1]), value(s, in.Args[2])
		op := ""
		for _, m := range []string{"eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs"} {
			if in.HasMod(m) {
				op = m
			}
		}
		if op == "eq" || op == "ne" {
			// (%ctaid.x | %tid.x) == 0 selects thread 0 of CTA 0.
			for i := 1; i <= 2; i++ {
				r, ok := in.Args[i].(*ptxast.Reg)
				if k, isConst := value(s, in.Args[3-i]).constant(); ok && isConst && k == 0 && s.zeroOnly[r.Base()] != (zeroFact{}) {
					z := s.zeroOnly[r.Base()]
					return guardFact{facts: z.facts, when: op == "eq", pins: z.cta}, true
				}
			}
		}
		if op == "eq" || op == "ne" {
			// %ctaid[d] == k fixes one coordinate of the CTA.
			for i := 1; i <= 2; i++ {
				x, y := value(s, in.Args[i]), value(s, in.Args[3-i])
				k, isConst := y.constant()
				if !isConst {
					continue
				}
				for d, at := range ctaidAtoms {
					if equalPoly(x, atomPoly(at)) {
						g := guardFact{when: op == "eq", pins: 1 << d}
						g.pinV[d] = k
						return g, true
					}
				}
			}
		}
		if selector(a) == 0 {
			a, b = b, a
			op = map[string]string{"lt": "gt", "le": "ge", "gt": "lt", "ge": "le",
				"lo": "hi", "ls": "hs", "hi": "lo", "hs": "ls", "eq": "eq", "ne": "ne"}[op]
		}
		f := selector(a)
		if f == 0 || !b.uniform() {
			return guardFact{}, false
		}
		switch op {
		case "eq", "ne":
			g := guardFact{facts: f, when: op == "eq"}
			if k, ok := b.constant(); ok && f == factTidX && k >= 0 {
				g.tidLt = k + 1
			}
			return g, true
		}
		// sel < k or sel <= k-1 with a constant k selects threads 0..k-1:
		// one thread when k is 1, one warp when k is at most 32.
		k, ok := b.constant()
		if !ok {
			return guardFact{}, false
		}
		when := true
		switch op {
		case "le", "ls":
			k++
		case "ge", "hs":
			when = false
		case "gt", "hi":
			k++
			when = false
		case "lt", "lo":
		default:
			return guardFact{}, false
		}
		var lt int64
		if f == factTidX && k > 0 {
			lt = k
		}
		switch {
		case k == 1:
			return guardFact{facts: f, when: when, tidLt: lt}, true
		case k <= 32 && f == factTidX:
			return guardFact{facts: factWarp, when: when, tidLt: lt}, true
		case lt > 0:
			return guardFact{when: when, tidLt: lt}, true
		}
		return guardFact{}, false
	}
	predOf := func(s *globalState, x ptxast.Operand) (guardFact, bool) {
		neg := false
		if n, ok := x.(*ptxast.Not); ok {
			x, neg = n.X, true
		}
		r, ok := x.(*ptxast.Reg)
		if !ok {
			return guardFact{}, false
		}
		g, ok := s.preds[r.Name]
		g.when = g.when != neg
		return g, ok
	}
	assume := func(s *globalState, g *ptxast.Guard, executed bool) {
		if f, ok := s.preds[g.Pred]; ok && f.konst != 0 && (f.konst == 1) != (executed != g.Neg) {
			s.dead = true
		}
		if f, ok := s.preds[g.Pred]; ok && f.when == (executed != g.Neg) {
			s.facts |= f.facts
			for d := range 3 {
				if f.pins&(1<<d) != 0 {
					s.pins[d] = ctaPin{true, f.pinV[d]}
				}
			}
			if f.tidLt > 0 && (s.tidLt == 0 || f.tidLt < s.tidLt) {
				s.tidLt = f.tidLt
			}
		}
	}
	step := func(s *globalState, pc int, in *ptxast.Instr) {
		if (in.Mnemonic == "ld" || in.Mnemonic == "st") && in.HasMod("global") && !s.dead {
			var val poly
			if in.Mnemonic == "st" && len(in.Args) == 2 {
				val = value(s, in.Args[1])
				if imm, ok := in.Args[1].(*ptxast.Imm); ok && val == nil {
					val = atomPoly("k:" + imm.Text)
				}
			}
			visit(s, pc, in, address(s, in), val)
		}
		if fullCTABarrier(in) {
			clear(s.loaded)
		}
		if len(in.Args) == 0 {
			return
		}

		// Predicates.
		var newPreds [][2]any
		setPred := func(x ptxast.Operand, g guardFact) {
			if r, ok := x.(*ptxast.Reg); ok {
				newPreds = append(newPreds, [2]any{r.Name, g})
			}
		}
		switch {
		case in.Mnemonic == "setp":
			if g, ok := compare(s, in); ok {
				if pair, ok := in.Args[0].(*ptxast.Pair); ok {
					setPred(pair.A, g)
					neg := g
					neg.when = !g.when
					setPred(pair.B, neg)
				} else {
					setPred(in.Args[0], g)
				}
			}
		case in.Mnemonic == "elect" && in.HasMod("sync"):
			if pair, ok := in.Args[0].(*ptxast.Pair); ok {
				setPred(pair.B, guardFact{facts: factLane, when: true})
			}
		case in.HasMod("pred") && len(in.Args) >= 2:
			a, okA := predOf(s, in.Args[1])
			if x, ok := in.Args[1].(*ptxast.Imm); ok && in.Mnemonic == "mov" && len(in.Args) == 2 {
				if v, ok := x.Int(); ok {
					k := int8(2)
					if v != 0 {
						k = 1
					}
					setPred(in.Args[0], guardFact{konst: k})
				}
			}
			switch {
			case (in.Mnemonic == "mov" || in.Mnemonic == "not") && okA:
				if in.Mnemonic == "not" {
					a.when = !a.when
					if a.konst != 0 {
						a.konst = 3 - a.konst
					}
				}
				setPred(in.Args[0], a)
			case (in.Mnemonic == "and" || in.Mnemonic == "or") && len(in.Args) == 3:
				// A true AND makes both inputs true; a false OR makes
				// both false. Either input's facts then hold.
				want := in.Mnemonic == "and"
				b, okB := predOf(s, in.Args[2])
				var f threadFact
				if okA && a.when == want {
					f |= a.facts
				}
				if okB && b.when == want {
					f |= b.facts
				}
				if f != 0 {
					setPred(in.Args[0], guardFact{facts: f, when: want})
				}
			}
		}

		// Register values.
		defs, _, _ := ptxpass.Access(in)
		var v poly
		switch in.Mnemonic {
		case "ld":
			if in.HasMod("param") && len(in.Args) == 2 {
				if a, ok := in.Args[1].(*ptxast.Addr); ok {
					if p, ok := a.Base.(*ptxast.Sym); ok && params[p.Name] {
						v = atomPoly("param:" + p.Name + "+" + strconv.FormatInt(a.Offset+p.Offset, 10))
					}
				}
			}
			if v == nil {
				prefix := "v:"
				if !in.HasMod("local") && address(s, in).uniform() {
					prefix = "u:"
				}
				v = atomPoly(prefix + "ld@" + strconv.Itoa(pc))
			}
		case "shfl":
			// A broadcast of a warp-uniform value returns that value.
			if in.HasMod("idx") && len(in.Args) >= 3 {
				if x := value(s, in.Args[1]); x.warpUniform() && value(s, in.Args[2]).uniform() {
					v = x
				}
			}
		case "mov":
			v = arith(in, func(x ptxast.Operand) poly { return value(s, x) })
			if imm, ok := in.Args[len(in.Args)-1].(*ptxast.Imm); ok && v == nil && len(in.Args) == 2 {
				v = atomPoly("k:" + imm.Text)
			}
		case "or":
			v = arith(in, func(x ptxast.Operand) poly { return value(s, x) })
			if v == nil && len(in.Args) == 3 && hasIntType(in) && !in.HasMod("pred") {
				v = disjointOr(value(s, in.Args[1]), value(s, in.Args[2]), block)
			}
		default:
			v = arith(in, func(x ptxast.Operand) poly { return value(s, x) })
		}
		if v == nil && len(defs) > 0 {
			prefix := "v:"
			if pureOps[in.Mnemonic] {
				uniform := true
				for _, arg := range in.Args[1:] {
					ptxast.Regs(arg, func(r *ptxast.Reg) { uniform = uniform && value(s, r).uniform() })
				}
				if uniform {
					prefix = "u:"
				}
			}
			v = atomPoly(prefix + strconv.Itoa(pc) + ":" + defs[0])
		}
		var zero zeroFact
		if in.Mnemonic == "or" && !in.HasMod("pred") && len(in.Args) == 3 && len(defs) == 1 {
			zero = orSelectors(s, in.Args[1:], value, selector)
		}
		for _, r := range defs {
			delete(s.zeroOnly, r)
			if zero != (zeroFact{}) {
				s.zeroOnly[r] = zero
			}
			delete(s.preds, r)
			if len(defs) == 1 {
				s.regs[r] = v
			} else {
				delete(s.regs, r)
			}
		}
		for _, p := range newPreds {
			s.preds[p[0].(string)] = p[1].(guardFact)
		}
	}
	initial := &globalState{regs: map[string]poly{}, preds: map[string]guardFact{}, loaded: map[string]bool{}, zeroOnly: map[string]zeroFact{}}
	flow(c, initial, (*globalState).clone, (*globalState).merge, assume, step, nil)
}

// orSelectors returns what holds when the or of args is zero: each
// operand is then zero. Thread facts need every operand that is not a
// selector to be uniform, or an or of selectors itself; a %ctaid operand
// is zero whatever the others are.
func orSelectors(s *globalState, args []ptxast.Operand, value func(*globalState, ptxast.Operand) poly, selector func(poly) threadFact) zeroFact {
	var z zeroFact
	thread := true
	for _, a := range args {
		if r, ok := a.(*ptxast.Reg); ok && s.zeroOnly[r.Base()] != (zeroFact{}) {
			o := s.zeroOnly[r.Base()]
			z.facts |= o.facts
			z.cta |= o.cta
			thread = thread && o.facts != 0
			continue
		}
		v := value(s, a)
		for d, at := range ctaidAtoms {
			if equalPoly(v, atomPoly(at)) {
				z.cta |= 1 << d
			}
		}
		switch g := selector(v); {
		case g != 0:
			z.facts |= g
		case v.uniform():
		default:
			thread = false
		}
	}
	if !thread {
		z.facts = 0
	}
	return z
}

// disjointOr returns x|y as x+y when their set bits cannot overlap: one
// is a multiple of 2^k and the other lies in [0, 2^k). %tid bounds come
// from block, the declared maximum block size. It returns nil otherwise.
func disjointOr(x, y poly, block [3]int64) poly {
	if x == nil || y == nil {
		return nil
	}
	// zeros returns the low bits that are zero in every value of p.
	zeros := func(p poly) int {
		z := 63
		for _, k := range p {
			z = min(z, bits.TrailingZeros64(uint64(k)))
		}
		return z
	}
	// below reports whether every value of p is in [0, 2^k).
	below := func(p poly, k int) bool {
		var hi int64
		for m, c := range p {
			if c < 0 {
				return false
			}
			switch e := slices.Index(tidAtoms, m); {
			case m == "":
				hi += c
			case e >= 0 && block[e] > 0:
				hi += c * (block[e] - 1)
			default:
				return false
			}
		}
		return k < 63 && hi < 1<<k
	}
	if below(y, zeros(x)) || below(x, zeros(y)) {
		return addPoly(x, y, 1)
	}
	return nil
}

// arith returns the value of an integer arithmetic instruction, or nil.
// Integer widths are ignored: an index that wraps is index-overflow's
// concern, not this one's.
func arith(in *ptxast.Instr, value func(ptxast.Operand) poly) poly {
	if len(in.Args) < 2 || !hasIntType(in) {
		return nil
	}
	arg := func(i int) poly {
		if i >= len(in.Args) {
			return nil
		}
		return value(in.Args[i])
	}
	switch in.Mnemonic {
	case "mov", "cvt", "cvta":
		if len(in.Args) == 2 {
			return arg(1)
		}
	case "add":
		return addPoly(arg(1), arg(2), 1)
	case "sub":
		return addPoly(arg(1), arg(2), -1)
	case "neg":
		return scalePoly(arg(1), -1)
	case "mul":
		if in.HasMod("lo") || in.HasMod("wide") {
			return mulPoly(arg(1), arg(2))
		}
	case "mad":
		if in.HasMod("lo") || in.HasMod("wide") {
			return addPoly(mulPoly(arg(1), arg(2)), arg(3), 1)
		}
	case "shl":
		if k, ok := arg(2).constant(); ok && k >= 0 && k < 62 {
			return scalePoly(arg(1), 1<<k)
		}
	case "shr", "div":
		k, ok := arg(2).constant()
		x := arg(1)
		if ok && equalPoly(x, atomPoly("%tid.x")) && (in.Mnemonic == "shr" && k == 5 || in.Mnemonic == "div" && k == 32) {
			return atomPoly(atomWarp)
		}
	case "and":
		if k, ok := arg(2).constant(); ok && k == 31 && equalPoly(arg(1), atomPoly("%tid.x")) {
			return atomPoly(atomLane)
		}
	}
	return nil
}

// hasIntType reports whether in carries an integer type modifier.
func hasIntType(in *ptxast.Instr) bool {
	for _, m := range in.Mods {
		if len(m) >= 2 && (m[0] == 's' || m[0] == 'u' || m[0] == 'b') && m[1] >= '0' && m[1] <= '9' {
			return true
		}
	}
	return false
}

// accessWidth returns the bytes a load or store transfers.
func accessWidth(in *ptxast.Instr) int64 {
	n, vec := int64(0), int64(1)
	for _, m := range in.Mods {
		switch {
		case m == "v2" || m == "v4" || m == "v8":
			vec = int64(m[1] - '0')
		case len(m) >= 2 && strings.ContainsRune("subf", rune(m[0])):
			if bits, err := strconv.Atoi(m[1:]); err == nil {
				n = int64(bits) / 8
			}
		}
	}
	if n == 0 {
		n = 1
	}
	return n * vec
}

// fullCTABarrier reports whether in waits for every thread of the CTA.
func fullCTABarrier(in *ptxast.Instr) bool {
	switch in.Mnemonic {
	case "bar", "barrier":
		if in.HasMod("arrive") || in.HasMod("red") || in.HasMod("cluster") || in.HasMod("warp") {
			return false
		}
		// A thread count makes the barrier partial.
		return len(in.Args) <= 1
	}
	return false
}

// checkGlobal runs the two global-memory checks over one value analysis.
//
// uniform-rmw reports a non-atomic global store to a CTA-uniform address
// that the same thread loaded earlier, unless the path proves a single
// executing thread or a full CTA barrier separates the two. Every thread
// then reads and writes one location, and a thread that loads after
// another's store applies the update twice. An elected or lane-0 thread
// is one per warp, which is not enough when the CTA has more than one
// warp.
//
// cross-cta reports a non-atomic global store that can write bytes that
// a load or a store in another CTA of the same launch touches, with no
// grid synchronization between them. CTAs of one grid are unordered, so
// the load can observe the store or not, and of two stores either can
// land last. Both addresses must be polynomials in %ctaid, %tid and
// launch-invariant values (parameters, %ntid, %nctaid); a guard such as
// %ctaid.x == 0 fixes a coordinate. The search varies each %ctaid
// coordinate the kernel reads, so an address that omits one, as in a
// split-K output written by every K slice, overlaps itself. %tid ranges
// over the block that .reqntid or .maxntid declares, or over sampled
// block sizes when the address uses %ntid; with neither, both CTAs use
// the same %tid. A coordinate with a symbolic stride is solved exactly,
// for every value of the stride, as when the offsets differ by a
// multiple of it; other symbolic differences are not reported. Two
// stores of one launch-invariant value are not reported.
//
// Grid synchronization is any gpu- or system-scope fence, membar, or
// acquire, release or volatile access, together with the full CTA
// barriers around it; accesses on either side of it are not paired.
// Accesses through loop variables or loaded values are not reported,
// nor are atom and red. Distinct parameters are assumed not to alias.
func checkGlobal(c *ptxCheck) PairStats {
	if !slices.ContainsFunc(c.ins, isGlobalStore) {
		return PairStats{}
	}
	b := c.shape()
	accesses := map[int]*globalAccess{}
	globalFlow(c, func(s *globalState, pc int, in *ptxast.Instr, addr, val poly) {
		if addr == nil {
			return
		}
		a := accesses[pc]
		if a == nil {
			a = &globalAccess{pc: pc, store: in.Mnemonic == "st", width: accessWidth(in), forms: map[string]accessForm{}}
			if a.store && val != nil && invariantPoly(val) {
				a.value = val.key()
			}
			accesses[pc] = a
		}
		if a.value != "" && (val == nil || val.key() != a.value) {
			a.value = ""
		}
		f := accessForm{addr, s.pins, s.tidLt}
		a.forms[f.key()] = f

		if !addr.uniform() {
			return
		}
		k := addr.key()
		if in.Mnemonic == "ld" {
			s.loaded[k] = true
			return
		}
		if s.loaded[k] && !b.single(s.facts) {
			c.report(pc, ruleRMW, "every thread can load and store this CTA-uniform global address; guard the update to one thread")
		}
	})
	return reportCrossCTA(c, accesses)
}

// invariantPoly reports whether p has one value in every thread of a
// launch.
func invariantPoly(p poly) bool {
	if p == nil {
		return false
	}
	for m := range p {
		for _, a := range monomialAtoms(m) {
			if !launchInvariant(a) {
				return false
			}
		}
	}
	return true
}

func isGlobalStore(in *ptxast.Instr) bool {
	return in.Mnemonic == "st" && in.HasMod("global")
}

// ctaidAtoms are the per-CTA atoms the cross-CTA search varies.
var ctaidAtoms = []string{"%ctaid.x", "%ctaid.y", "%ctaid.z"}

func polyConst(p poly) (int64, bool) {
	if len(p) == 0 {
		return 0, true
	}
	return p.constant()
}

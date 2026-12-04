package ptxhazard

import (
	"fmt"
	"maps"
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
	zeroOnly map[string]threadFact
}

func (s *globalState) clone() *globalState {
	return &globalState{maps.Clone(s.regs), maps.Clone(s.preds), s.facts, maps.Clone(s.loaded), maps.Clone(s.zeroOnly)}
}

// merge joins two paths. A register whose values differ becomes one
// unknown value per register, uniform when both inputs are, so a loop
// variable reaches a fixed point after one iteration.
func (s *globalState) merge(src *globalState) bool {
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
		if g, ok := src.preds[p]; !ok || g != f {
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
	for k := range src.loaded {
		if !s.loaded[k] {
			s.loaded[k] = true
			changed = true
		}
	}
	return changed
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
	addrs map[string]poly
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
func globalFlow(c *ptxCheck, visit func(s *globalState, pc int, in *ptxast.Instr, addr poly)) {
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
				if k, isConst := value(s, in.Args[3-i]).constant(); ok && isConst && k == 0 && s.zeroOnly[r.Base()] != 0 {
					return guardFact{s.zeroOnly[r.Base()], op == "eq"}, true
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
		case "eq":
			return guardFact{f, true}, true
		case "ne":
			return guardFact{f, false}, true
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
		switch {
		case k == 1:
			return guardFact{f, when}, true
		case k <= 32 && f == factTidX:
			return guardFact{factWarp, when}, true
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
		if f, ok := s.preds[g.Pred]; ok && f.when == (executed != g.Neg) {
			s.facts |= f.facts
		}
	}
	step := func(s *globalState, pc int, in *ptxast.Instr) {
		if (in.Mnemonic == "ld" || in.Mnemonic == "st") && in.HasMod("global") {
			visit(s, pc, in, address(s, in))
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
					setPred(pair.B, guardFact{g.facts, !g.when})
				} else {
					setPred(in.Args[0], g)
				}
			}
		case in.Mnemonic == "elect" && in.HasMod("sync"):
			if pair, ok := in.Args[0].(*ptxast.Pair); ok {
				setPred(pair.B, guardFact{factLane, true})
			}
		case in.HasMod("pred") && len(in.Args) >= 2:
			a, okA := predOf(s, in.Args[1])
			switch {
			case (in.Mnemonic == "mov" || in.Mnemonic == "not") && okA:
				if in.Mnemonic == "not" {
					a.when = !a.when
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
					setPred(in.Args[0], guardFact{f, want})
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
		var zero threadFact
		if in.Mnemonic == "or" && !in.HasMod("pred") && len(in.Args) == 3 && len(defs) == 1 {
			zero = orSelectors(s, in.Args[1:], value, selector)
		}
		for _, r := range defs {
			delete(s.zeroOnly, r)
			if zero != 0 {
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
	initial := &globalState{regs: map[string]poly{}, preds: map[string]guardFact{}, loaded: map[string]bool{}, zeroOnly: map[string]threadFact{}}
	flow(c, initial, (*globalState).clone, (*globalState).merge, assume, step, nil)
}

// orSelectors returns the facts that hold when the or of args is zero:
// each selector operand is then zero. Every other operand must be
// uniform, or an or of selectors itself.
func orSelectors(s *globalState, args []ptxast.Operand, value func(*globalState, ptxast.Operand) poly, selector func(poly) threadFact) threadFact {
	var f threadFact
	for _, a := range args {
		if r, ok := a.(*ptxast.Reg); ok && s.zeroOnly[r.Base()] != 0 {
			f |= s.zeroOnly[r.Base()]
			continue
		}
		v := value(s, a)
		switch g := selector(v); {
		case g != 0:
			f |= g
		case v.uniform():
		default:
			return 0
		}
	}
	return f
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
// cross-cta reports a non-atomic global store that can write bytes a
// load in another CTA of the same launch reads. CTAs of one grid are
// unordered unless the kernel synchronizes the grid, so the load can
// observe the store or not. Both addresses must be polynomials in
// %ctaid, %tid and launch-invariant values (parameters, %ntid,
// %nctaid). The check chooses the same %tid and parameters in both CTAs
// and searches for two distinct CTAs whose accesses overlap: by
// enumeration when the %ctaid coefficients are constants, and by an
// exact multiple when they are a shared symbolic stride. Accesses
// through loop variables or loaded values, and kernels with any
// grid-scope synchronization, are not reported. Two parameters that
// alias one buffer are not modeled.
func checkGlobal(c *ptxCheck) {
	if !slices.ContainsFunc(c.ins, isGlobalStore) {
		return
	}
	b := c.shape()
	accesses := map[int]*globalAccess{}
	globalFlow(c, func(s *globalState, pc int, in *ptxast.Instr, addr poly) {
		if addr == nil {
			return
		}
		a := accesses[pc]
		if a == nil {
			a = &globalAccess{pc: pc, store: in.Mnemonic == "st", width: accessWidth(in), addrs: map[string]poly{}}
			accesses[pc] = a
		}
		a.addrs[addr.key()] = addr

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
	if !gridSynchronized(c) {
		reportCrossCTA(c, accesses)
	}
}

func isGlobalStore(in *ptxast.Instr) bool {
	return in.Mnemonic == "st" && in.HasMod("global")
}

func reportCrossCTA(c *ptxCheck, accesses map[int]*globalAccess) {
	var stores, loads []*globalAccess
	for _, pc := range slices.Sorted(maps.Keys(accesses)) {
		if a := accesses[pc]; a.store {
			stores = append(stores, a)
		} else {
			loads = append(loads, a)
		}
	}
	for _, st := range stores {
	search:
		for _, ld := range loads {
			for _, sk := range slices.Sorted(maps.Keys(st.addrs)) {
				for _, lk := range slices.Sorted(maps.Keys(ld.addrs)) {
					if d, ok := crossCTA(st.addrs[sk], st.width, ld.addrs[lk], ld.width); ok {
						c.report(st.pc, ruleCrossCTA, fmt.Sprintf("global store can overlap the load at line %d by the CTA at %s, with no grid synchronization", c.ins[ld.pc].Line, d))
						break search
					}
				}
			}
		}
	}
}

// gridSynchronized reports whether c contains an operation that can
// order memory between CTAs: a gpu- or system-scope fence or membar, or
// a strong or volatile access used for flags and semaphores.
func gridSynchronized(c *ptxCheck) bool {
	for _, in := range c.ins {
		switch in.Mnemonic {
		case "membar":
			if in.HasMod("gl") || in.HasMod("sys") {
				return true
			}
		case "fence":
			if !slices.ContainsFunc(in.Mods, func(m string) bool { return strings.HasPrefix(m, "proxy") }) &&
				(in.HasMod("gpu") || in.HasMod("sys")) {
				return true
			}
		case "ld", "st", "atom", "red":
			if in.HasMod("acquire") || in.HasMod("release") || in.HasMod("acq_rel") || in.HasMod("volatile") {
				return true
			}
		}
	}
	return false
}

// ctaidAtoms are the per-CTA atoms the cross-CTA search varies.
var ctaidAtoms = []string{"%ctaid.x", "%ctaid.y", "%ctaid.z"}

// splitCTA writes p as sum(coef[d] * ctaid[d]) + rest. It fails when a
// monomial has more than one %ctaid factor or an atom that can differ
// between two CTAs other than %ctaid and %tid.
func splitCTA(p poly) (coef [3]poly, rest poly, ok bool) {
	if p == nil {
		return coef, nil, false
	}
	rest = poly{}
	for m, k := range p {
		d, other := -1, []string{}
		for _, a := range monomialAtoms(m) {
			if i := slices.Index(ctaidAtoms, a); i >= 0 {
				if d >= 0 {
					return coef, nil, false
				}
				d = i
				continue
			}
			if !launchInvariant(a) && !strings.HasPrefix(a, "%tid.") {
				return coef, nil, false
			}
			other = append(other, a)
		}
		if d < 0 {
			rest[m] = k
			continue
		}
		if coef[d] == nil {
			coef[d] = poly{}
		}
		coef[d][strings.Join(other, "*")] = k
	}
	for _, c := range coef {
		for m := range c {
			if strings.Contains(m, "%tid.") {
				return coef, nil, false
			}
		}
	}
	return coef, rest, true
}

// crossWindow bounds the %ctaid values the search enumerates.
const crossWindow = 64

// crossCTA looks for two distinct CTAs, a storing one and a loading
// one, whose accesses S and L overlap when both use the same %tid. It
// returns the loading CTA's offset from the storing CTA.
func crossCTA(s poly, ws int64, l poly, wl int64) (string, bool) {
	cs, rs, ok := splitCTA(s)
	if !ok {
		return "", false
	}
	cl, rl, ok := splitCTA(l)
	if !ok {
		return "", false
	}
	// D = S - L = sum(cs[d]*b[d] - cl[d]*b'[d]) + k, with k free of %ctaid.
	k := addPoly(rs, rl, -1)
	var dims []int
	for d := range 3 {
		if len(cs[d]) != 0 || len(cl[d]) != 0 {
			dims = append(dims, d)
		}
	}
	if len(dims) == 0 {
		return "", false
	}
	overlap := func(d int64) bool { return -ws < d && d < wl }

	// A dimension with constant coefficients is searched. One whose
	// coefficients are the same symbolic stride contributes nothing
	// when both CTAs share that coordinate.
	var konst, shared []int
	sc, lc := make([]int64, 3), make([]int64, 3)
	for _, d := range dims {
		a, okA := polyConst(cs[d])
		b, okB := polyConst(cl[d])
		switch {
		case okA && okB:
			konst = append(konst, d)
			sc[d], lc[d] = a, b
		case equalPoly(cs[d], cl[d]):
			shared = append(shared, d)
		default:
			return "", false
		}
	}

	if kc, ok := k.constant(); ok {
		if len(konst) == 0 {
			return "", false
		}
		equal := true
		for _, d := range konst {
			equal = equal && sc[d] == lc[d]
		}
		if equal {
			// D = sum(c[d] * n[d]) + k with n = b - b' nonzero.
			w := int64(crossWindow)
			if len(konst) > 1 {
				w = 16
			}
			n := make([]int64, len(konst))
			var rec func(i int, sum int64, nonzero bool) bool
			rec = func(i int, sum int64, nonzero bool) bool {
				if i == len(konst) {
					return nonzero && overlap(sum+kc)
				}
				for v := -w; v <= w; v++ {
					n[i] = v
					if rec(i+1, sum+sc[konst[i]]*v, nonzero || v != 0) {
						return true
					}
				}
				return false
			}
			if rec(0, 0, false) {
				return ctaOffset(konst, func(i int) int64 { return -n[i] }), true
			}
			return "", false
		}
		if len(konst) != 1 {
			return "", false
		}
		d := konst[0]
		for b := int64(0); b <= crossWindow; b++ {
			for b2 := int64(0); b2 <= crossWindow; b2++ {
				if b != b2 && overlap(sc[d]*b-lc[d]*b2+kc) {
					return ctaOffset(konst, func(int) int64 { return b2 - b }), true
				}
			}
		}
		return "", false
	}

	// A shared symbolic stride C: D = C*(b - b') + k vanishes at
	// b' = b + m when k = m*C. Every other coordinate is shared.
	for _, d := range shared {
		c := cs[d]
		for mono, ck := range c {
			kk := k[mono]
			if kk%ck == 0 && equalPoly(k, scalePoly(c, kk/ck)) {
				return ctaOffset([]int{d}, func(int) int64 { return kk / ck }), true
			}
			break
		}
	}
	return "", false
}

func polyConst(p poly) (int64, bool) {
	if len(p) == 0 {
		return 0, true
	}
	return p.constant()
}

func ctaOffset(dims []int, n func(i int) int64) string {
	var parts []string
	for i, d := range dims {
		parts = append(parts, fmt.Sprintf("%s%+d", ctaidAtoms[d], n(i)))
	}
	return strings.Join(parts, ", ")
}

package ptxhazard

import (
	"cmp"
	"fmt"
	"maps"
	"math"
	"math/bits"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// A Verdict classifies a 32-bit product that reaches a 64-bit address.
type Verdict int

const (
	// ProvedSafe means the product's exact value stays within the bound
	// for every input the contract allows.
	ProvedSafe Verdict = iota
	// OverflowWitness means the contract allows an input whose exact
	// product exceeds the bound.
	OverflowWitness
	// Unranged means the pass has no contract range for the product:
	// an input, such as a value loaded from global memory, is outside
	// the contract, or the bound comes from an operation the pass does
	// not model or from widening a loop, or the function used up the
	// pass's work budget.
	Unranged
)

func (v Verdict) String() string {
	switch v {
	case ProvedSafe:
		return "proved-safe"
	case OverflowWitness:
		return "overflow-witness"
	case Unranged:
		return "unranged"
	}
	return "Verdict(" + strconv.Itoa(int(v)) + ")"
}

// A Site is a 32-bit mul.lo or mad.lo whose result reaches a 64-bit
// address in a kernel entry.
type Site struct {
	Function string
	Line     int
	Verdict  Verdict
	// Range is the product's exact value range under the contract,
	// before any 32-bit wrap. It and Pre are zero for an Unranged site.
	Range Interval
	// Bound is the largest safe value: 2^31-1 if a signed widening
	// carries the product to the address, otherwise 2^32-1.
	Bound int64
	// Pre is the weakest precondition this pass derives for the site,
	// over the contract's symbols, as in "p3*p4 <= 4294967295".
	// The host must establish it for the site to be safe.
	Pre string
	// Reason says why a site is Unranged: "no contract range",
	// "unmodeled operation", "loop widening" or "work budget exhausted".
	Reason string
	// Uppers are the product's upper bounds as polynomials over the
	// contract's symbols: for every input the contract allows, the
	// product's exact value is at most each of them. Pre states the
	// tightest. They are nil for an Unranged site.
	Uppers []Poly
	// Vars holds the contract interval of each symbol in Uppers.
	Vars map[string]Interval
}

// A Poly is a sum of monomials.
type Poly []Monomial

// A Monomial is Coef times the product of Syms. Syms is sorted and may
// repeat a symbol; it is empty for a constant.
type Monomial struct {
	Coef int64
	Syms []string
}

func (p Poly) String() string {
	r := rangePoly{}
	for _, m := range p {
		r = r.add(rangePoly{strings.Join(m.Syms, "*"): m.Coef})
	}
	return r.String()
}

// A FuncRanges is the range pass's result for one kernel entry.
type FuncRanges struct {
	Function string
	Sites    []Site // in source order
	// Exhausted reports that the pass used up its work budget: every
	// site it reached is Unranged, and the sites it had not reached
	// are missing from Sites.
	Exhausted bool
}

const (
	lossOp     = "unmodeled operation"
	lossLoop   = "loop widening"
	lossBudget = "work budget exhausted"
)

// vrWork is the range pass's work budget per instruction of a function,
// counted in instructions run and register values joined. Widening
// bounds the pass, but nested loops can still take time cubic in their
// size. The kernels we have measured need at most about 150.
const vrWork = 1024

// CheckRanges bounds every 32-bit mul.lo and mad.lo in the kernel entries
// of src whose result reaches a 64-bit address, under contract k. A nil k
// means DefaultContract. Sites are in source order.
//
// Each register holds the exact value its instructions compute, as if
// no 32-bit operation wrapped. A setp that decides a branch narrows its
// operands on each outcome. Loops that grow a value without such a guard
// widen it to an unbounded value. A function that uses up the pass's work
// budget, a fixed multiple of its length, has every site it reached
// Unranged, and the sites it had not reached are missing.
func CheckRanges(src []byte, k *Contract) ([]Site, error) {
	fs, err := CheckRangesContract(src, func(string) *Contract { return k })
	if err != nil {
		return nil, err
	}
	var out []Site
	for _, f := range fs {
		out = append(out, f.Sites...)
	}
	slices.SortFunc(out, func(a, b Site) int {
		return cmp.Or(cmp.Compare(a.Line, b.Line), cmp.Compare(a.Function, b.Function))
	})
	return out, nil
}

// CheckRangesContract is like CheckRanges, but holds each kernel entry
// to contract(entry) and returns one result per entry with a body, in
// source order, including entries with no sites. A nil result means
// DefaultContract.
func CheckRangesContract(src []byte, contract func(entry string) *Contract) ([]FuncRanges, error) {
	m, err := ptxast.Parse(src)
	if err != nil {
		return nil, err
	}
	var out []FuncRanges
	for _, f := range m.Funcs() {
		if f.Body == nil || !f.Entry {
			continue
		}
		out = append(out, funcRanges(m, f, contract(f.Name)))
	}
	return out, nil
}

// funcRanges runs the range pass on f under k; nil k means
// DefaultContract.
func funcRanges(m *ptxast.Module, f *ptxast.Func, k *Contract) FuncRanges {
	if k == nil {
		k = DefaultContract()
	}
	p := runRanges(newPTXCheck(m, f), k)
	sites := p.sites()
	slices.SortFunc(sites, func(a, b Site) int { return cmp.Compare(a.Line, b.Line) })
	return FuncRanges{Function: f.Name, Sites: sites, Exhausted: p.exhausted}
}

// CheckRangesEntry is like CheckRangesContract for the one kernel entry
// named entry, held to contract k. A nil k means DefaultContract.
func CheckRangesEntry(src []byte, entry string, k *Contract) (FuncRanges, error) {
	m, err := ptxast.Parse(src)
	if err != nil {
		return FuncRanges{}, err
	}
	for _, f := range m.Funcs() {
		if f.Body != nil && f.Entry && f.Name == entry {
			return funcRanges(m, f, k), nil
		}
	}
	return FuncRanges{}, fmt.Errorf("no kernel entry %s", entry)
}

// val is the abstract value of a register.
type val struct {
	known  bool        // false: an input has no range
	lo, hi int64       // exact value
	ups    []rangePoly // symbolic upper bounds
	param  string      // a register holding a parameter's address: its symbol
	off    int64       // and the byte offset into it
	rel    string      // "q x y" for x/y, "m x y" for (x/y)*y, over operand names
	// loss, if set, says why lo and hi come from the pass rather than
	// the contract: an operation it does not model, or a widened loop.
	loss string

	reach []int // low products the value derives from
	wrapS []int // of those, products that may exceed int32
	wrapU []int // ... that may exceed uint32; 64-bit values use wrapS only
}

func constVal(x int64) val { x = sat(x); return val{known: true, lo: x, hi: x} }

func rangeVal(lo, hi int64, ups ...rangePoly) val {
	return val{known: true, lo: lo, hi: hi, ups: ups}
}

// typeVal is any value of a w-bit register, read as signed or unsigned.
func typeVal(w int) val {
	v := rangeVal(-vrCap, vrCap)
	if w < 63 {
		v = rangeVal(-1<<(w-1), 1<<w-1)
	}
	v.loss = lossOp
	return v
}

// bounds returns v's upper bounds: its polys and its numeric maximum.
// The numeric maximum is included only when it is less than half of
// every poly, so that preconditions stay in contract symbols where they
// can: the polys round x < y up to x <= y and %ctaid.x up to %nctaid.x.
func (p *vrPass) bounds(v val) []rangePoly {
	if !p.tight(v) {
		return v.ups
	}
	return append(slices.Clip(v.ups), rangeConst(v.hi))
}

// tight reports whether v's numeric maximum is a bound of its own: less
// than half of every poly.
func (p *vrPass) tight(v val) bool {
	for _, u := range v.ups {
		if x, ok := u.eval(p.k, p.width, true); ok && x/2 <= v.hi {
			return false
		}
	}
	return true
}

// bounded reports whether u bounds v: whether it dominates one of v's
// bounds.
func (p *vrPass) bounded(u rangePoly, v val) bool {
	for _, q := range v.ups {
		if u.dominates(q, p.k, p.width) {
			return true
		}
	}
	return p.tight(v) && u.dominates(rangeConst(v.hi), p.k, p.width)
}

func (v val) equal(w val) bool {
	if v.known != w.known || v.lo != w.lo || v.hi != w.hi || v.param != w.param || v.off != w.off || v.rel != w.rel || v.loss != w.loss ||
		len(v.reach) != len(w.reach) || len(v.wrapS) != len(w.wrapS) || len(v.wrapU) != len(w.wrapU) ||
		len(v.ups) != len(w.ups) {
		return false
	}
	for _, u := range v.ups {
		if !slices.ContainsFunc(w.ups, u.equal) {
			return false
		}
	}
	return true
}

// withOrigins returns v carrying the origins of every operand in from.
func (v val) withOrigins(from ...val) val {
	for _, f := range from {
		v.reach = addOrigins(v.reach, f.reach)
		v.wrapS = addOrigins(v.wrapS, f.wrapS)
		v.wrapU = addOrigins(v.wrapU, f.wrapU)
		if v.loss == "" {
			v.loss = f.loss
		}
	}
	return v
}

type cmpRec struct {
	in   *ptxast.Instr
	uses []string // registers the setp reads
	neg  bool     // the predicate is the setp's second destination
}

// vrChunk is the number of registers in one chunk of a vrState.
const vrChunk = 64

// A vrState maps registers, by their index in vrPass.index, to values.
// Values are never modified, so states share them. States also share
// chunks of registers and the compare map until one of them writes to
// it: a clone copies only the chunk table.
type vrState struct {
	regs    [][]*val // chunks of vrChunk registers
	own     []bool   // chunks this state may write
	cmps    map[string]cmpRec
	ownCmps bool
	last    int // the instruction that last ran
}

func (s *vrState) clone() *vrState {
	clear(s.own)
	s.ownCmps = false
	return &vrState{regs: slices.Clone(s.regs), own: make([]bool, len(s.regs)), cmps: s.cmps, last: s.last}
}

func (s *vrState) get(i int) *val {
	if c := i / vrChunk; c < len(s.regs) && s.regs[c] != nil {
		return s.regs[c][i%vrChunk]
	}
	return nil
}

func (s *vrState) set(i int, v *val) {
	c := i / vrChunk
	if n := c + 1 - len(s.regs); n > 0 {
		s.regs = append(s.regs, make([][]*val, n)...)
		s.own = append(s.own, make([]bool, n)...)
	}
	if !s.own[c] {
		chunk := make([]*val, vrChunk)
		copy(chunk, s.regs[c])
		s.regs[c], s.own[c] = chunk, true
	}
	s.regs[c][i%vrChunk] = v
}

// writeCmps makes s.cmps safe to modify.
func (s *vrState) writeCmps() {
	if !s.ownCmps {
		s.cmps, s.ownCmps = maps.Clone(s.cmps), true
	}
}

// reg returns the value of register r in s, or nil.
func (p *vrPass) reg(s *vrState, r string) *val {
	if i, ok := p.index[r]; ok {
		return s.get(i)
	}
	return nil
}

// setReg sets the value of register r in s; a nil v forgets it.
func (p *vrPass) setReg(s *vrState, r string, v *val) {
	i, ok := p.index[r]
	if !ok {
		i = len(p.index)
		p.index[r] = i
	}
	s.set(i, v)
}

type vrPass struct {
	c      *ptxCheck
	k      *Contract
	width  map[string]int // contract symbol to parameter width in bits
	params map[string]int // parameter name to index
	index  map[string]int // register name to its slot in vrState.regs
	defs   [][]string     // registers each instruction writes
	uses   [][]string     // and reads

	site     map[int]val  // each low product's joined value
	reached  map[int]bool // low products that reach a 64-bit address
	reported map[int]bool // those whose wrap reaches it
	// kind names the rule of a site that is not a low product: a shl
	// of a parameter by an immediate, or an add of two parameters. Those sites also count as reached and
	// reported when their wrap reaches a setp.
	kind   map[int]string
	signed map[int]bool // those carried by a signed widening
	pcOf   map[int]int  // line to pc

	// Widening applies at loop headers: stored states that a backward
	// jump reached, once they have grown five times.
	backward map[int]bool // jumps with a target at or before them
	loop     map[*vrState]bool
	grown    map[*vrState]int

	// work counts instructions run and values joined, up to budget.
	work, budget int
	exhausted    bool
}

func runRanges(c *ptxCheck, k *Contract) *vrPass {
	p := &vrPass{
		c: c, k: k.ForFunc(c.fn), width: map[string]int{}, params: map[string]int{}, index: map[string]int{},
		site: map[int]val{}, reached: map[int]bool{}, reported: map[int]bool{}, kind: map[int]string{},
		signed: map[int]bool{}, pcOf: map[int]int{},
		backward: map[int]bool{}, loop: map[*vrState]bool{}, grown: map[*vrState]int{},
		budget: vrWork * len(c.ins),
	}
	i := 0
	for _, v := range c.fn.Params {
		for _, d := range v.Declared {
			p.params[d.Name] = i
			i++
		}
	}
	for pc, in := range c.ins {
		p.pcOf[in.Line] = pc
		defs, uses, _ := ptxpass.Access(in)
		p.defs = append(p.defs, defs)
		p.uses = append(p.uses, uses)
		for _, r := range defs {
			if _, ok := p.index[r]; !ok {
				p.index[r] = len(p.index)
			}
		}
		for _, t := range c.jumps[pc] {
			if t >= 0 && t <= pc {
				p.backward[pc] = true
			}
		}
	}
	flow(c, &vrState{cmps: map[string]cmpRec{}, ownCmps: true},
		(*vrState).clone, p.merge, p.assume, p.step, nil)
	return p
}

func (p *vrPass) sites() []Site {
	var out []Site
	for pc := range p.reached {
		if p.kind[pc] != "" {
			continue
		}
		v := p.site[pc]
		s := Site{Function: p.c.fn.Name, Line: p.c.ins[pc].Line, Bound: math.MaxUint32}
		if p.signed[pc] {
			s.Bound = math.MaxInt32
		}
		switch {
		case p.exhausted:
			s.Verdict, s.Reason = Unranged, lossBudget
		case !v.known:
			s.Verdict, s.Reason = Unranged, "no contract range"
		case v.loss != "":
			s.Verdict, s.Reason = Unranged, v.loss
		default:
			s.Range = Interval{v.lo, v.hi}
			s.Pre = p.precondition(v, s.Bound)
			s.Uppers, s.Vars = p.uppers(v)
			if p.reported[pc] {
				s.Verdict = OverflowWitness
			}
		}
		out = append(out, s)
	}
	return out
}

// precondition returns the condition, in contract symbols, that bounds v
// by bound: its tightest symbolic upper bound, and its lower bound when
// that can be negative. Among equally tight bounds it takes the one with
// the fewest terms, then the least key, so the text does not depend on
// the order of v's bounds.
func (p *vrPass) precondition(v val, bound int64) string {
	var best rangePoly
	bestV := int64(math.MaxInt64)
	for _, u := range p.bounds(v) {
		x, ok := u.eval(p.k, p.width, true)
		if !ok {
			continue
		}
		if c := cmp.Or(cmp.Compare(x, bestV), cmp.Compare(len(u), len(best))); c < 0 || c == 0 && u.key() < best.key() {
			best, bestV = u, x
		}
	}
	var pre string
	pre = fmt.Sprintf("%s <= %d", best, bound)
	if lo := int64(0); bound == math.MaxInt32 {
		lo = math.MinInt32
		if v.lo < lo {
			pre += fmt.Sprintf(" and value >= %d", lo)
		}
	} else if v.lo < 0 {
		pre += " and value >= 0"
	}
	return pre
}

// uppers returns v's upper bounds that the contract can evaluate, and
// the contract interval of each of their symbols.
func (p *vrPass) uppers(v val) ([]Poly, map[string]Interval) {
	var out []Poly
	vars := map[string]Interval{}
	for _, u := range p.bounds(v) {
		if _, ok := u.eval(p.k, p.width, true); !ok {
			continue
		}
		var q Poly
		for _, m := range slices.Sorted(maps.Keys(u)) {
			var syms []string
			if m != "" {
				syms = strings.Split(m, "*")
			}
			for _, s := range syms {
				iv, _ := p.k.Bounds(s, p.width[s])
				vars[s] = iv
			}
			q = append(q, Monomial{Coef: u[m], Syms: syms})
		}
		out = append(out, q)
	}
	return out, vars
}

// spend counts n units of work and reports whether the budget allows
// more.
func (p *vrPass) spend(n int) bool {
	p.work += n
	if p.work > p.budget {
		p.exhausted = true
	}
	return !p.exhausted
}

func (p *vrPass) merge(dst, src *vrState) bool {
	if p.exhausted {
		return false // end the fixed point
	}
	changed := false
	if p.backward[src.last] {
		p.loop[dst] = true
	}
	widen := p.loop[dst] && p.grown[dst] > 4
	for c, chunk := range src.regs {
		if chunk == nil || c < len(dst.regs) && dst.regs[c] != nil && &dst.regs[c][0] == &chunk[0] {
			continue // a shared chunk
		}
		for k, sv := range chunk {
			if p.mergeReg(dst, c*vrChunk+k, sv, widen) {
				changed = true
			}
		}
		if p.exhausted {
			return false
		}
	}
	var stale []string
	for pred, rec := range dst.cmps {
		if o, ok := src.cmps[pred]; !ok || o.in != rec.in || o.neg != rec.neg {
			stale = append(stale, pred)
		}
	}
	if len(stale) != 0 {
		dst.writeCmps()
		for _, pred := range stale {
			delete(dst.cmps, pred)
		}
	}
	if changed {
		p.grown[dst]++
	}
	return changed
}

// mergeReg joins sv into register i of dst and reports whether dst grew.
func (p *vrPass) mergeReg(dst *vrState, i int, sv *val, widen bool) bool {
	dp := dst.get(i)
	switch {
	case sv == nil || dp == sv:
		return false
	case dp == nil:
		dst.set(i, sv)
		return true
	}
	dv := *dp
	if !p.spend(1) {
		return false
	}
	j := p.join(dv, *sv)
	if j.equal(dv) {
		return false
	}
	if widen && j.known {
		if j.hi > dv.hi {
			j.hi = vrCap
		}
		if j.lo < dv.lo {
			j.lo = -vrCap
		}
		if j.loss == "" && (j.lo == -vrCap || j.hi == vrCap) {
			j.loss = lossLoop
		}
		// Past the widening point, bounds may only be lost.
		j.ups = slices.DeleteFunc(slices.Clone(j.ups), func(u rangePoly) bool {
			return !slices.ContainsFunc(dv.ups, u.equal)
		})
		if j.equal(dv) {
			return false
		}
	}
	if j.equal(*sv) {
		// Share src's value, so that later merges see one pointer.
		dst.set(i, sv)
		return true
	}
	// Copy j to the heap only when it is kept.
	nj := new(val)
	*nj = j
	dst.set(i, nj)
	return true
}

func (p *vrPass) join(a, b val) val {
	out := val{}.withOrigins(a, b)
	if a.param != "" && a.param == b.param && a.off == b.off {
		out.param, out.off = a.param, a.off
	}
	if a.rel == b.rel {
		out.rel = a.rel
	}
	if !a.known || !b.known {
		return out
	}
	// A value narrowed to nothing lies on an infeasible path.
	switch {
	case a.lo > a.hi:
		return b.withOrigins(a)
	case b.lo > b.hi:
		return a.withOrigins(b)
	}
	out.known, out.lo, out.hi = true, min(a.lo, b.lo), max(a.hi, b.hi)
	// An upper bound of one side survives if it also bounds the other.
	var ups []rangePoly
	for _, side := range [][2]val{{a, b}, {b, a}} {
		if len(side[0].ups) == 0 {
			continue
		}
		for _, u := range side[0].ups {
			if p.bounded(u, side[1]) {
				ups = append(ups, u)
			}
		}
	}
	out.ups = p.best(ups)
	return out
}

// best keeps the three tightest distinct non-constant bounds.
func (p *vrPass) best(ups []rangePoly) []rangePoly {
	type scored struct {
		u rangePoly
		v int64
		k string
	}
	var s []scored
	for _, u := range ups {
		if len(u) == 0 || len(u) == 1 && u[""] != 0 {
			continue
		}
		v, ok := u.eval(p.k, p.width, true)
		if !ok {
			continue
		}
		if !slices.ContainsFunc(s, func(x scored) bool { return x.u.equal(u) }) {
			s = append(s, scored{u: u, v: v})
		}
	}
	if len(s) > 1 {
		for i := range s {
			s[i].k = s[i].u.key()
		}
	}
	slices.SortFunc(s, func(a, b scored) int { return cmp.Or(cmp.Compare(a.v, b.v), cmp.Compare(a.k, b.k)) })
	var out []rangePoly
	for i := 0; i < len(s) && i < 3; i++ {
		out = append(out, s[i].u)
	}
	return out
}

// value returns the abstract value of an operand.
func (p *vrPass) value(s *vrState, a ptxast.Operand) val {
	switch a := a.(type) {
	case *ptxast.Imm:
		if x, ok := a.Int(); ok && !strings.HasPrefix(a.Text, "0f") && !strings.HasPrefix(a.Text, "0d") {
			return constVal(x)
		}
	case *ptxast.Reg:
		if v, ok := p.special(a.Name); ok {
			return v
		}
		if v := p.reg(s, a.Base()); v != nil {
			return *v
		}
	case *ptxast.Sym:
		if i, ok := p.params[a.Name]; ok {
			return val{param: "p" + strconv.Itoa(i), off: a.Offset}
		}
	}
	return val{}
}

// special returns the range of a special register.
func (p *vrPass) special(name string) (val, bool) {
	base, d, _ := strings.Cut(name, ".")
	switch base {
	case "%tid":
		b := p.k.Block[dim(d)]
		return rangeVal(0, b.Hi-1, symPoly("ntid."+d)), true
	case "%ntid":
		b := p.k.Block[dim(d)]
		return rangeVal(b.Lo, b.Hi, symPoly("ntid."+d)), true
	case "%ctaid":
		g := p.k.Grid[dim(d)]
		return rangeVal(0, g.Hi-1, symPoly("nctaid."+d)), true
	case "%nctaid":
		g := p.k.Grid[dim(d)]
		return rangeVal(g.Lo, g.Hi, symPoly("nctaid."+d)), true
	case "%laneid":
		return rangeVal(0, 31), true
	case "%warpid":
		return rangeVal(0, 1023), true
	}
	return val{}, false
}

// rangeIntType returns the width and signedness of an instruction's i-th
// integer type modifier.
func rangeIntType(in *ptxast.Instr, i int) (w int, signed, ok bool) {
	for _, m := range in.Mods {
		if len(m) < 2 {
			continue
		}
		switch m[0] {
		case 's', 'u', 'b':
		default:
			continue
		}
		n, err := strconv.Atoi(m[1:])
		if err != nil || (n != 8 && n != 16 && n != 32 && n != 64) {
			continue
		}
		if i == 0 {
			return n, m[0] == 's', true
		}
		i--
	}
	return 0, false, false
}

func rangeFloat(in *ptxast.Instr) bool {
	for _, m := range in.Mods {
		switch m {
		case "f16", "f16x2", "bf16", "bf16x2", "f32", "f64", "tf32":
			return true
		}
	}
	return false
}

func (p *vrPass) step(s *vrState, pc int, in *ptxast.Instr) {
	if !p.spend(1) {
		return
	}
	s.last = pc
	for _, arg := range in.Args {
		a, ok := arg.(*ptxast.Addr)
		if !ok {
			continue
		}
		r, ok := a.Base.(*ptxast.Reg)
		if !ok {
			continue
		}
		switch p.c.regType[r.Base()] {
		case "b64", "s64", "u64":
			v := p.value(s, r)
			for _, o := range v.reach {
				p.reached[o] = true
			}
			for _, o := range v.wrapS {
				p.reported[o] = true
			}
		}
	}

	defs := p.defs[pc]
	if len(defs) == 0 {
		return
	}
	var stale []string
	for pred, rec := range s.cmps {
		if slices.ContainsFunc(defs, func(d string) bool { return d == pred || slices.Contains(rec.uses, d) }) {
			stale = append(stale, pred)
		}
	}
	if len(stale) != 0 {
		s.writeCmps()
		for _, pred := range stale {
			delete(s.cmps, pred)
		}
	}
	if in.Mnemonic == "setp" && len(in.Args) >= 3 {
		p.compared(s, in)
	}
	if in.Mnemonic == "setp" && len(in.Args) == 3 && !in.HasMod("and") && !in.HasMod("or") && !in.HasMod("xor") {
		s.writeCmps()
		uses := p.uses[pc]
		switch d := in.Args[0].(type) {
		case *ptxast.Reg:
			s.cmps[d.Name] = cmpRec{in: in, uses: uses}
		case *ptxast.Pair:
			if r, ok := d.A.(*ptxast.Reg); ok {
				s.cmps[r.Name] = cmpRec{in: in, uses: uses}
			}
			if r, ok := d.B.(*ptxast.Reg); ok {
				s.cmps[r.Name] = cmpRec{in: in, uses: uses, neg: true}
			}
		}
	}

	if in.Mnemonic == "ld" && (in.HasMod("param") || in.HasMod("param::entry")) && len(in.Args) == 2 {
		if p.loadParam(s, in) {
			return
		}
	}
	v := p.tighten(p.transfer(s, pc, in))
	for _, r := range defs {
		switch p.c.regType[r] {
		case "pred", "f16", "f16x2", "bf16", "bf16x2", "f32", "f64":
			p.setReg(s, r, nil)
		default:
			p.setReg(s, r, &v)
		}
	}
}

// loadParam gives the registers loaded from a parameter their contract
// ranges. It reports false if the address is not a known parameter.
func (p *vrPass) loadParam(s *vrState, in *ptxast.Instr) bool {
	a, ok := in.Args[1].(*ptxast.Addr)
	if !ok {
		return false
	}
	base := p.value(s, a.Base)
	if base.param == "" {
		return false
	}
	w, _, ok := rangeIntType(in, 0)
	if !ok || rangeFloat(in) {
		return false
	}
	var dst []ptxast.Operand
	switch d := in.Args[0].(type) {
	case *ptxast.Vec:
		dst = d.Elems
	default:
		dst = []ptxast.Operand{d}
	}
	for i, d := range dst {
		r, ok := d.(*ptxast.Reg)
		if !ok {
			continue
		}
		sym := base.param
		if off := base.off + a.Offset + int64(i*w/8); off != 0 || len(dst) > 1 || a.Offset != 0 {
			sym += "@" + strconv.FormatInt(off, 10)
		}
		p.width[sym] = w
		iv, ok := p.k.Bounds(sym, w)
		if !ok {
			p.setReg(s, r.Base(), &val{})
			continue
		}
		v := rangeVal(iv.Lo, iv.Hi)
		if w >= 32 {
			v.ups = []rangePoly{symPoly(sym)}
		}
		p.setReg(s, r.Base(), &v)
	}
	return true
}

// transfer returns the value an instruction writes.
func (p *vrPass) transfer(s *vrState, pc int, in *ptxast.Instr) val {
	arg := func(i int) val {
		if i < len(in.Args) {
			return p.value(s, in.Args[i])
		}
		return val{}
	}
	if rangeFloat(in) && in.Mnemonic != "cvt" {
		return val{}
	}
	w, signed, _ := rangeIntType(in, 0)
	if w == 0 {
		w = 32
	}
	var v val
	switch in.Mnemonic {
	case "mov", "cvta":
		if len(in.Args) != 2 {
			return val{}
		}
		return arg(1)
	case "add", "sub":
		a, b := arg(1), arg(2)
		if a.param != "" && in.Mnemonic == "add" && b.known && b.lo == b.hi {
			return val{param: a.param, off: a.off + b.lo}.withOrigins(a, b)
		}
		switch {
		case in.Mnemonic == "add":
			v = p.add(a, b)
		case strings.HasPrefix(b.rel, "m "+operandName(in.Args[1])+" "):
			// x - (x/y)*y is x rem y.
			y := p.value(s, nameOperand(strings.Fields(b.rel)[2]))
			v = p.divRem(false, a, y, w)
		default:
			v = p.sub(a, b)
		}
		v = v.withOrigins(a, b)
		if in.Mnemonic == "add" && w == 32 && p.c.paramReg(in.Args[1]) && p.c.paramReg(in.Args[2]) {
			p.wrapSite(pc, &v, ruleAdd)
		}
	case "mul", "mad":
		a, b := arg(1), arg(2)
		v = p.mul(a, b)
		if in.Mnemonic == "mad" {
			v = p.add(v, arg(3))
		}
		switch {
		case in.HasMod("hi"):
			v = p.hi(a, b, w)
			v = v.withOrigins(a, b)
		case in.HasMod("wide"):
			v = p.widen(v, signed, a, b)
			if in.Mnemonic == "mad" {
				v = v.withOrigins(val{wrapS: arg(3).wrapS, reach: arg(3).reach})
			}
		default:
			v = v.withOrigins(a, b)
			for _, q := range [][2]int{{1, 2}, {2, 1}} {
				f := strings.Fields(arg(q[0]).rel)
				if in.Mnemonic == "mul" && len(f) == 3 && f[0] == "q" && f[2] == operandName(in.Args[q[1]]) {
					v.rel = "m " + f[1] + " " + f[2]
				}
			}
			if in.Mnemonic == "mad" {
				v = v.withOrigins(arg(3))
			}
			if lowProduct(in) {
				p.product(pc, &v)
			}
		}
	case "shl":
		a, b := arg(1), arg(2)
		if b.known && b.lo == b.hi && b.lo >= 0 && b.lo < 62 {
			v = p.mul(a, constVal(1<<b.lo))
		} else {
			v = typeVal(w)
		}
		v = v.withOrigins(a, b)
		if w == 32 && isConst(b) && p.c.paramReg(in.Args[1]) {
			p.wrapSite(pc, &v, ruleShl)
		}
	case "shr":
		a, b := arg(1), arg(2)
		v = typeVal(w)
		if a.known && b.known && b.lo == b.hi && b.lo >= 0 && b.lo < 63 {
			k := b.lo
			switch {
			case a.lo >= 0:
				v = rangeVal(a.lo>>k, a.hi>>k, divUps(a.ups, 1<<k)...)
			case signed:
				v = rangeVal(a.lo>>k, a.hi>>k)
			default:
				v = rangeVal(0, (1<<w-1)>>k)
			}
		}
		if !a.known {
			v = val{}
		}
		v = v.withOrigins(a, b)
	case "and":
		a, b := arg(1), arg(2)
		v = p.and(a, b, w).withOrigins(a, b)
		if isConst(a) && a.lo >= 0 || isConst(b) && b.lo >= 0 {
			v.loss = "" // the mask bounds it
		}
	case "or", "xor":
		a, b := arg(1), arg(2)
		switch {
		case !a.known || !b.known:
		case a.lo >= 0 && b.lo >= 0:
			v = p.add(a, b)
			v.lo = 0
			if n := max(a.hi, b.hi); n < vrCap {
				v.hi = min(v.hi, 1<<bitLen(n)-1)
			}
		default:
			v = typeVal(w)
		}
		v = v.withOrigins(a, b)
	case "min", "max":
		a, b := arg(1), arg(2)
		v = p.minMax(in.Mnemonic == "min", a, b, w, signed || in.HasMod("s32") || in.HasMod("s64"))
		v = v.withOrigins(a, b)
		if in.Mnemonic == "min" && v.known && !typeLossy(v, a, b) {
			v.loss = "" // the min is at most a modeled operand
		}
	case "selp":
		v = p.join(arg(1), arg(2))
	case "neg":
		a := arg(1)
		if a.known {
			v = rangeVal(-a.hi, -a.lo)
		}
		v = v.withOrigins(a)
	case "div", "rem":
		v = p.divRem(in.Mnemonic == "div", arg(1), arg(2), w).withOrigins(arg(1), arg(2))
		x, y := operandName(in.Args[1]), operandName(in.Args[2])
		if in.Mnemonic == "div" && x != "" && y != "" {
			v.rel = "q " + x + " " + y
		}
	case "cvt":
		v = p.cvt(in, arg(1))
	case "not", "bfe", "bfi", "lop3", "shf", "prmt", "abs", "popc", "clz", "brev", "bfind":
		var from []val
		known := true
		for _, a := range in.Args[1:] {
			x := p.value(s, a)
			known = known && (x.known || isImm(a))
			from = append(from, x)
		}
		if known {
			v = typeVal(w)
		}
		v = v.withOrigins(from...)
	}
	return v
}

// operandName names a register or immediate operand, or returns "".
func operandName(a ptxast.Operand) string {
	switch a := a.(type) {
	case *ptxast.Reg:
		return a.Name
	case *ptxast.Imm:
		return a.Text
	}
	return ""
}

func nameOperand(name string) ptxast.Operand {
	if strings.HasPrefix(name, "%") {
		return &ptxast.Reg{Name: name}
	}
	return &ptxast.Imm{Text: name}
}

func isConst(v val) bool { return v.known && v.loss == "" && v.lo == v.hi }

// typeLossy reports whether min(a, b) = v is bounded only by a lossy
// operand.
func typeLossy(v, a, b val) bool {
	for _, x := range []val{a, b} {
		if x.known && x.loss == "" && x.hi >= v.hi {
			return false
		}
	}
	return true
}

func isImm(a ptxast.Operand) bool {
	_, ok := a.(*ptxast.Imm)
	return ok
}

func bitLen(n int64) int {
	k := 0
	for n > 0 {
		k++
		n >>= 1
	}
	return k
}

func divUps(ups []rangePoly, d int64) []rangePoly {
	var out []rangePoly
	for _, u := range ups {
		out = append(out, u.div(d))
	}
	return out
}

// tighten lowers v's maximum to its tightest symbolic bound, which can
// be below the interval bound when the contract bounds a product.
func (p *vrPass) tighten(v val) val {
	if !v.known {
		return v
	}
	for _, u := range v.ups {
		if x, ok := u.eval(p.k, p.width, true); ok && x < v.hi && x >= v.lo {
			v.hi = x
		}
	}
	return v
}

// product records a low product's value and marks the bounds it may
// exceed.
func (p *vrPass) product(pc int, v *val) {
	*v = p.tighten(*v)
	v.reach = addOrigins(v.reach, []int{pc})
	if old, ok := p.site[pc]; ok {
		p.site[pc] = p.join(old, *v)
	} else {
		p.site[pc] = *v
	}
	if !v.known {
		return
	}
	if v.lo < math.MinInt32 || v.hi > math.MaxInt32 {
		v.wrapS = addOrigins(v.wrapS, []int{pc})
	}
	if v.lo < 0 || v.hi > math.MaxUint32 {
		v.wrapU = addOrigins(v.wrapU, []int{pc})
	}
}

// wrapSite records a 32-bit shl or add of parameters as a site of rule
// kind, as product does for a low product.
func (p *vrPass) wrapSite(pc int, v *val, kind string) {
	p.kind[pc] = kind
	p.product(pc, v)
}

// compared marks the shl and add sites whose wrap reaches an integer
// setp: a signed or 64-bit compare sees a value past 2^31-1 wrap, and an
// unsigned 32-bit compare one past 2^32-1.
func (p *vrPass) compared(s *vrState, in *ptxast.Instr) {
	w, signed, ok := rangeIntType(in, 0)
	if !ok || rangeFloat(in) {
		return
	}
	for _, a := range in.Args[1:3] {
		v := p.value(s, a)
		wrap := v.wrapS
		if w == 32 && !signed {
			wrap = v.wrapU
		}
		for _, o := range v.reach {
			if p.kind[o] != "" {
				p.reached[o] = true
			}
		}
		for _, o := range wrap {
			if p.kind[o] != "" {
				p.reported[o] = true
			}
		}
	}
}

// widen carries 32-bit operands into a 64-bit value. A signed widening
// exposes products that may exceed int32; an unsigned one, uint32.
func (p *vrPass) widen(v val, signed bool, from ...val) val {
	out := v
	out.reach, out.wrapS, out.wrapU = nil, nil, nil
	for _, f := range from {
		out.reach = addOrigins(out.reach, f.reach)
		if signed {
			out.wrapS = addOrigins(out.wrapS, f.wrapS)
			for _, o := range f.reach {
				p.signed[o] = true
			}
		} else {
			out.wrapS = addOrigins(out.wrapS, f.wrapU)
		}
	}
	return out
}

func (p *vrPass) cvt(in *ptxast.Instr, a val) val {
	dw, _, ok1 := rangeIntType(in, 0)
	sw, ss, ok2 := rangeIntType(in, 1)
	if !ok1 || !ok2 || rangeFloat(in) {
		return val{}
	}
	switch {
	case dw > sw && sw <= 32 && dw == 64:
		return p.widen(a, ss, a)
	case dw >= sw:
		return a
	}
	// Narrowing keeps a value that fits, either signed or unsigned.
	v := a
	if a.known && (a.lo < -1<<(dw-1) || a.hi > 1<<dw-1) {
		v = typeVal(dw).withOrigins(a)
	}
	v.param, v.off = "", 0
	return v
}

func (p *vrPass) add(a, b val) val {
	if !a.known || !b.known {
		return val{}
	}
	var ups []rangePoly
	for _, x := range p.bounds(a) {
		for _, y := range p.bounds(b) {
			ups = append(ups, x.add(y))
		}
	}
	return rangeVal(satAdd(a.lo, b.lo), satAdd(a.hi, b.hi), p.best(ups)...)
}

func (p *vrPass) sub(a, b val) val {
	if !a.known || !b.known {
		return val{}
	}
	var ups []rangePoly
	for _, x := range a.ups {
		ups = append(ups, x.addConst(-b.lo))
	}
	return rangeVal(satAdd(a.lo, -b.hi), satAdd(a.hi, -b.lo), p.best(ups)...)
}

func (p *vrPass) mul(a, b val) val {
	if !a.known || !b.known {
		return val{}
	}
	c := []int64{satMul(a.lo, b.lo), satMul(a.lo, b.hi), satMul(a.hi, b.lo), satMul(a.hi, b.hi)}
	v := rangeVal(slices.Min(c), slices.Max(c))
	if a.lo >= 0 && b.lo >= 0 {
		var ups []rangePoly
		for _, x := range p.bounds(a) {
			for _, y := range p.bounds(b) {
				ups = append(ups, x.mul(y))
			}
		}
		v.ups = p.best(ups)
	}
	return v
}

// hi returns the high half of a full product. A product of
// non-negative operands is computed exactly, so that a division by a
// constant, which compilers emit as mul.hi by a reciprocal and a shift,
// keeps the range of its quotient.
func (p *vrPass) hi(a, b val, w int) val {
	if !a.known || !b.known {
		return val{}
	}
	if a.lo >= 0 && b.lo >= 0 && w < 64 {
		high := func(x, y int64) int64 {
			h, l := bits.Mul64(uint64(x), uint64(y))
			if h>>w != 0 {
				return vrCap
			}
			return int64(min(h<<(64-w)|l>>w, vrCap))
		}
		return rangeVal(high(a.lo, b.lo), high(a.hi, b.hi))
	}
	m := p.mul(a, b)
	if m.known && m.lo >= 0 && m.hi < vrCap {
		return rangeVal(m.lo>>w, m.hi>>w)
	}
	return typeVal(w)
}

func (p *vrPass) and(a, b val, w int) val {
	if b.known && b.lo == b.hi && !(a.known && a.lo == a.hi) {
		a, b = b, a
	}
	// a is the mask if either operand is a constant.
	switch {
	case a.known && a.lo == a.hi && a.lo >= 0:
		if b.known && b.lo >= 0 {
			return rangeVal(0, min(a.lo, b.hi), b.ups...)
		}
		return rangeVal(0, a.lo)
	case a.known && a.lo == a.hi:
		if b.known && b.lo >= 0 {
			return rangeVal(0, b.hi, b.ups...)
		}
	case a.known && b.known && a.lo >= 0 && b.lo >= 0:
		return rangeVal(0, min(a.hi, b.hi), p.best(append(slices.Clip(a.ups), b.ups...))...)
	}
	if !a.known || !b.known {
		return val{}
	}
	return typeVal(w)
}

func (p *vrPass) minMax(isMin bool, a, b val, w int, signed bool) val {
	if !a.known || !b.known {
		if isMin && !signed {
			// An unsigned min is at most a known non-negative operand.
			for _, x := range []val{a, b} {
				if x.known && x.lo >= 0 {
					return rangeVal(0, x.hi, x.ups...)
				}
			}
		}
		return val{}
	}
	if !signed && (a.lo < 0 || b.lo < 0) {
		if isMin {
			for _, x := range []val{a, b} {
				if x.lo >= 0 {
					return rangeVal(0, x.hi, x.ups...)
				}
			}
		}
		return typeVal(w)
	}
	if isMin {
		return rangeVal(min(a.lo, b.lo), min(a.hi, b.hi), p.best(append(slices.Clip(a.ups), b.ups...))...)
	}
	return p.join(a, b).withOrigins()
}

func (p *vrPass) divRem(isDiv bool, a, b val, w int) val {
	if !a.known || !b.known {
		return val{}
	}
	if b.lo < 1 && b.hi >= 1 && a.lo >= 0 {
		// A zero divisor is VR-div's concern; bound the defined quotients.
		b.lo = 1
	}
	if b.lo < 1 || a.lo < 0 {
		if b.lo == b.hi && b.lo > 0 && isDiv {
			return rangeVal(a.lo/b.lo, a.hi/b.lo)
		}
		return typeVal(w)
	}
	if isDiv {
		if b.lo == b.hi {
			return rangeVal(a.lo/b.lo, a.hi/b.lo, divUps(a.ups, b.lo)...)
		}
		return rangeVal(0, a.hi/b.lo, divUps(a.ups, b.lo)...)
	}
	ups := slices.Clip(a.ups)
	for _, u := range b.ups {
		ups = append(ups, u.addConst(-1))
	}
	return rangeVal(0, min(a.hi, b.hi-1), p.best(ups)...)
}

// assume narrows the operands of the setp that defined g's predicate.
func (p *vrPass) assume(s *vrState, g *ptxast.Guard, taken bool) {
	rec, ok := s.cmps[g.Pred]
	if !ok {
		return
	}
	in := rec.in
	holds := taken != g.Neg
	if rec.neg {
		holds = !holds
	}
	op := ""
	for _, m := range in.Mods {
		switch m {
		case "eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs":
			op = m
		}
	}
	w, signed, ok := rangeIntType(in, 0)
	if op == "" || !ok || rangeFloat(in) {
		return
	}
	if !holds {
		op = map[string]string{"eq": "ne", "ne": "eq", "lt": "ge", "ge": "lt", "le": "gt", "gt": "le",
			"lo": "hs", "hs": "lo", "ls": "hi", "hi": "ls"}[op]
	}
	switch op {
	case "lo", "ls", "hi", "hs":
		signed = false
		op = map[string]string{"lo": "lt", "ls": "le", "hi": "gt", "hs": "ge"}[op]
	}
	x, y := in.Args[1], in.Args[2]
	switch op {
	case "lt":
		p.refine(s, x, y, -1, w, signed)
	case "le":
		p.refine(s, x, y, 0, w, signed)
	case "gt":
		p.refine(s, y, x, -1, w, signed)
	case "ge":
		p.refine(s, y, x, 0, w, signed)
	case "eq":
		p.refine(s, x, y, 0, w, signed)
		p.refine(s, y, x, 0, w, signed)
	}
}

// refine narrows x and y given x <= y + d as w-bit integers.
func (p *vrPass) refine(s *vrState, x, y ptxast.Operand, d int64, w int, signed bool) {
	vx, vy := p.value(s, x), p.value(s, y)
	if !vx.known || !vy.known {
		return
	}
	if signed {
		lo, hi := int64(-1)<<(w-1), int64(1)<<(w-1)-1
		if vx.lo < lo || vx.hi > hi || vy.lo < lo || vy.hi > hi {
			return
		}
	} else {
		if vy.lo < 0 || vy.hi > 1<<w-1 || vx.hi > 1<<w-1 {
			return
		}
		if vx.lo < 0 {
			if vy.hi+d >= vx.lo+1<<w {
				return
			}
			vx.lo = 0
		}
	}
	if vx.lo > satAdd(vy.hi, d) || vx.lo > vx.hi || vy.lo > vy.hi {
		// The outcome is impossible; leave the path's values alone.
		return
	}
	if r, ok := x.(*ptxast.Reg); ok {
		if _, special := p.special(r.Name); !special {
			nx := vx
			if vy.hi+d < vx.hi {
				nx.loss = vy.loss
			}
			nx.hi = min(vx.hi, vy.hi+d)
			// x <= y keeps preconditions free of the -1 of x < y.
			nx.ups = p.best(append(slices.Clip(vx.ups), vy.ups...))
			p.setReg(s, r.Base(), &nx)
		}
	}
	if r, ok := y.(*ptxast.Reg); ok {
		if _, special := p.special(r.Name); !special {
			ny := vy
			ny.lo = max(vy.lo, vx.lo-d)
			p.setReg(s, r.Base(), &ny)
		}
	}
}

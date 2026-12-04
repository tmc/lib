package ptxhazard

import (
	"fmt"
	"maps"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// This file holds the cross-cta search: two global accesses in distinct
// CTAs of one launch, at least one a plain store, that can touch the same
// bytes with no grid synchronization between them.

// A ctaPin records that a path has fixed one %ctaid coordinate to a
// constant, as under if (blockIdx.x == 0).
type ctaPin struct {
	set bool
	v   int64
}

// An accessForm is one address a global access can take, with the
// %ctaid coordinates its path fixes.
type accessForm struct {
	addr  poly
	pins  [3]ctaPin
	tidLt int64 // a guard bounds %tid.x above, exclusive, or 0
}

func (f accessForm) key() string {
	var b strings.Builder
	b.WriteString(f.addr.key())
	for d, p := range f.pins {
		if p.set {
			fmt.Fprintf(&b, " |%s=%d", ctaidAtoms[d], p.v)
		}
	}
	if f.tidLt > 0 {
		fmt.Fprintf(&b, " |%%tid.x<%d", f.tidLt)
	}
	return b.String()
}

// PairStats counts the access pairs the cross-cta search considered in a
// module. A pair is a store and a load, or two stores, of one function.
type PairStats struct {
	Accesses  int // global ld and st instructions the flow reached
	Pairs     int // pairs whose addresses the analysis modeled
	Synced    int // pairs a grid synchronization separates
	Bases     int // pairs through different base values, not compared
	Disjoint  int // pairs proved not to overlap between distinct CTAs
	Overlap   int // pairs reported
	Undecided int // pairs with a symbolic difference the search could not solve
	Nonaffine int // pairs with an address through a loop variable or loaded value
	Benign    int // store pairs that write one launch-invariant value
}

func (s *PairStats) add(t PairStats) {
	s.Accesses += t.Accesses
	s.Pairs += t.Pairs
	s.Synced += t.Synced
	s.Bases += t.Bases
	s.Disjoint += t.Disjoint
	s.Overlap += t.Overlap
	s.Undecided += t.Undecided
	s.Nonaffine += t.Nonaffine
	s.Benign += t.Benign
}

// CheckPairs runs the cross-cta search over the functions of src and
// returns how it classified their access pairs.
func CheckPairs(src []byte) (PairStats, error) {
	m, err := ptxast.Parse(src)
	if err != nil {
		return PairStats{}, err
	}
	var total PairStats
	for _, f := range m.Funcs() {
		if f.Body == nil {
			continue
		}
		c := newPTXCheck(m, f)
		total.add(checkGlobal(c))
	}
	return total, nil
}

// syncOp reports whether in can order memory between CTAs: a gpu- or
// system-scope fence or membar, or an access with acquire, release or
// volatile semantics, as used for flags, semaphores and grid barriers.
func syncOp(in *ptxast.Instr) bool {
	switch in.Mnemonic {
	case "membar":
		return in.HasMod("gl") || in.HasMod("sys")
	case "fence":
		return !slices.ContainsFunc(in.Mods, func(m string) bool { return strings.HasPrefix(m, "proxy") }) &&
			(in.HasMod("gpu") || in.HasMod("sys"))
	case "ld", "st", "atom", "red":
		return in.HasMod("acquire") || in.HasMod("release") || in.HasMod("acq_rel") || in.HasMod("volatile")
	}
	return false
}

// succs returns the instructions that can follow pc.
func (c *ptxCheck) succs(pc int) []int {
	var out []int
	targets, jumps := c.jumps[pc]
	for _, t := range targets {
		if t >= 0 {
			out = append(out, t)
		}
	}
	if (!jumps || c.ins[pc].Guard != nil) && pc+1 < len(c.ins) {
		out = append(out, pc+1)
	}
	return out
}

// syncEpochs labels each instruction with the grid epoch region it lies
// in. Two accesses in different regions are separated by grid
// synchronization on every path between them.
//
// A region is a connected part of the control-flow graph once the
// synchronizing instructions are removed. Those are every syncOp, and
// every stretch between full CTA barriers that contains one, with its
// barriers: a cooperative grid.sync() is bar.sync; one thread's
// release-add and acquire spin; bar.sync, and the threads that skip the
// spin are ordered by the second barrier. Removed instructions get -1.
func syncEpochs(c *ptxCheck) []int {
	n := len(c.ins)
	removed := make([]bool, n)
	for pc, in := range c.ins {
		if syncOp(in) {
			removed[pc] = true
		}
	}
	for pc, in := range c.ins {
		if !fullCTABarrier(in) {
			continue
		}
		seen := map[int]bool{}
		var ends []int
		hasSync := false
		work := c.succs(pc)
		for len(work) > 0 {
			q := work[len(work)-1]
			work = work[:len(work)-1]
			if seen[q] {
				continue
			}
			seen[q] = true
			if fullCTABarrier(c.ins[q]) {
				ends = append(ends, q)
				continue
			}
			hasSync = hasSync || syncOp(c.ins[q])
			work = append(work, c.succs(q)...)
		}
		if !hasSync {
			continue
		}
		removed[pc] = true
		for q := range seen {
			removed[q] = true
		}
		for _, q := range ends {
			removed[q] = true
		}
	}
	parent := make([]int, n)
	for i := range parent {
		parent[i] = i
	}
	var find func(int) int
	find = func(i int) int {
		for parent[i] != i {
			parent[i] = parent[parent[i]]
			i = parent[i]
		}
		return i
	}
	for pc := range c.ins {
		if removed[pc] {
			continue
		}
		for _, q := range c.succs(pc) {
			if !removed[q] {
				parent[find(pc)] = find(q)
			}
		}
	}
	out := make([]int, n)
	for pc := range out {
		out[pc] = -1
		if !removed[pc] {
			out[pc] = find(pc)
		}
	}
	return out
}

// An affine form writes an address as
// sum(cta[d]*%ctaid[d]) + sum(tid[e]*%tid[e]) + rest, where the
// coefficients and rest are polynomials over launch-invariant atoms.
type affine struct {
	cta, tid [3]poly
	rest     poly
}

var tidAtoms = []string{"%tid.x", "%tid.y", "%tid.z"}

func splitAffine(p poly) (affine, bool) {
	var a affine
	if p == nil {
		return a, false
	}
	a.rest = poly{}
	for m, k := range p {
		cd, td := -1, -1
		var other []string
		for _, at := range monomialAtoms(m) {
			if i := slices.Index(ctaidAtoms, at); i >= 0 && cd < 0 {
				cd = i
				continue
			}
			if i := slices.Index(tidAtoms, at); i >= 0 && td < 0 {
				td = i
				continue
			}
			if !launchInvariant(at) {
				return a, false
			}
			other = append(other, at)
		}
		om := strings.Join(other, "*")
		switch {
		case cd >= 0 && td >= 0:
			return a, false
		case cd >= 0:
			if a.cta[cd] == nil {
				a.cta[cd] = poly{}
			}
			a.cta[cd][om] = k
		case td >= 0:
			if a.tid[td] == nil {
				a.tid[td] = poly{}
			}
			a.tid[td][om] = k
		default:
			a.rest[om] = k
		}
	}
	return a, true
}

// substNtid replaces the %ntid atoms whose value n gives.
func substNtid(p poly, n [3]int64) poly {
	if p == nil {
		return nil
	}
	out := poly{}
	for m, k := range p {
		var keep []string
		for _, at := range monomialAtoms(m) {
			if e := ntidDim(at); e >= 0 && n[e] > 0 {
				k *= n[e]
				continue
			}
			keep = append(keep, at)
		}
		km := strings.Join(keep, "*")
		if v := out[km] + k; v == 0 {
			delete(out, km)
		} else {
			out[km] = v
		}
	}
	return out
}

func ntidDim(atom string) int {
	switch atom {
	case "%ntid.x":
		return 0
	case "%ntid.y":
		return 1
	case "%ntid.z":
		return 2
	}
	return -1
}

func hasNtid(p poly, e int) bool {
	for m := range p {
		for _, at := range monomialAtoms(m) {
			if ntidDim(at) == e {
				return true
			}
		}
	}
	return false
}

// A crossModel holds what the search knows of the launch.
type crossModel struct {
	live [3]bool  // %ctaid of this dimension can differ between CTAs
	req  [3]int64 // .reqntid, or 0
	max  [3]int64 // .maxntid or .reqntid, or 0
}

func newCrossModel(c *ptxCheck) crossModel {
	var m crossModel
	for _, d := range c.fn.Attrs {
		if d.Name != ".reqntid" && d.Name != ".maxntid" {
			continue
		}
		dims := [3]int64{1, 1, 1}
		for i, f := range strings.Split(d.Args, ",") {
			var n int64
			if _, err := fmt.Sscan(strings.TrimSpace(f), &n); err == nil && i < 3 {
				dims[i] = n
			}
		}
		m.max = dims
		if d.Name == ".reqntid" {
			m.req = dims
		}
	}
	return m
}

// markLive sets m.live for each %ctaid coordinate that an access address
// uses, a path fixes, or an instruction outside grid synchronization
// reads. A coordinate read only inside it, as grid.sync() reads all
// three, is taken to have extent 1.
func (m *crossModel) markLive(c *ptxCheck, epochs []int, accesses map[int]*globalAccess) {
	for pc, in := range c.ins {
		if epochs[pc] < 0 {
			continue
		}
		for _, arg := range in.Args {
			ptxast.Regs(arg, func(r *ptxast.Reg) {
				if i := slices.Index(ctaidAtoms, r.Name); i >= 0 {
					m.live[i] = true
				}
			})
		}
	}
	for _, a := range accesses {
		for _, f := range a.forms {
			for d, at := range ctaidAtoms {
				if f.pins[d].set {
					m.live[d] = true
				}
				for mono := range f.addr {
					if slices.Contains(monomialAtoms(mono), at) {
						m.live[d] = true
					}
				}
			}
		}
	}
}

// ntidLimit is the CUDA limit on each block dimension.
var ntidLimit = [3]int64{1024, 1024, 64}

// ntidSamples are the block sizes tried for a dimension whose %ntid an
// address uses and whose launch bounds do not fix it.
var ntidSamples = []int64{32, 64, 128, 256, 512, 1024}

type verdict int

const (
	undecided verdict = iota // a symbolic difference the search cannot solve
	nonaffine                // an address through a loop variable or loaded value
	disjoint
	overlaps
)

// overlap searches for two distinct CTAs, s's in the first and l's in
// the second, whose accesses of ws and wl bytes overlap. It returns the
// second CTA's offset from the first.
func (m crossModel) overlap(s accessForm, ws int64, l accessForm, wl int64) (string, verdict) {
	as, ok := splitAffine(s.addr)
	if !ok {
		return "", nonaffine
	}
	al, ok := splitAffine(l.addr)
	if !ok {
		return "", nonaffine
	}
	// Choose the block sizes to try.
	var sampled []int
	var fixed [3]int64
	for e := range 3 {
		used := hasNtid(as.rest, e) || hasNtid(al.rest, e)
		for d := range 3 {
			used = used || hasNtid(as.cta[d], e) || hasNtid(al.cta[d], e) || hasNtid(as.tid[d], e) || hasNtid(al.tid[d], e)
		}
		switch {
		case m.req[e] > 0:
			fixed[e] = m.req[e]
		case used:
			sampled = append(sampled, e)
		}
	}
	if len(sampled) > 1 {
		return "", undecided
	}
	choices := [][3]int64{fixed}
	if len(sampled) == 1 {
		e := sampled[0]
		limit := m.max[e]
		if limit == 0 {
			limit = ntidLimit[e]
		}
		choices = nil
		for _, n := range append(slices.Clone(ntidSamples), limit) {
			if n <= limit && (len(choices) == 0 || choices[len(choices)-1][e] != n) {
				ch := fixed
				ch[e] = n
				choices = append(choices, ch)
			}
		}
	}
	result := disjoint
	for _, n := range choices {
		w, v := m.overlapAt(as, s.pins, s.tidLt, ws, al, l.pins, l.tidLt, wl, n)
		switch v {
		case overlaps:
			return w, overlaps
		case undecided, nonaffine:
			if result == disjoint || v == undecided {
				result = v
			}
		}
	}
	return "", result
}

// A ctaCand is one value a dimension's %ctaid terms contribute to S-L.
type ctaCand struct {
	value   int64
	differs bool  // the two CTAs differ in this coordinate
	off     int64 // second CTA's coordinate minus the first's
}

const (
	crossWindow   = 64 // %ctaid offsets searched in one dimension
	crossWindowMD = 16 // ... per dimension when several vary
	maxTidSet     = 1 << 14
)

func (m crossModel) overlapAt(as affine, ps [3]ctaPin, ts int64, ws int64, al affine, pl [3]ctaPin, tl int64, wl int64, n [3]int64) (string, verdict) {
	sub := func(a affine) affine {
		var b affine
		for d := range 3 {
			b.cta[d] = substNtid(a.cta[d], n)
			b.tid[d] = substNtid(a.tid[d], n)
		}
		b.rest = substNtid(a.rest, n)
		return b
	}
	as, al = sub(as), sub(al)

	// Fold pinned coordinates into the constant part.
	for d := range 3 {
		if ps[d].set && as.cta[d] != nil {
			as.rest = addPoly(as.rest, scalePoly(as.cta[d], ps[d].v), 1)
			as.cta[d] = nil
		}
		if pl[d].set && al.cta[d] != nil {
			al.rest = addPoly(al.rest, scalePoly(al.cta[d], pl[d].v), 1)
			al.cta[d] = nil
		}
	}
	k := addPoly(as.rest, al.rest, -1)

	// The %tid terms of S-L, each a constant coefficient over [0, N).
	type term struct{ c, n int64 }
	var terms []term
	for e := range 3 {
		cs, okS := polyConst(as.tid[e])
		cl, okL := polyConst(al.tid[e])
		if !okS || !okL {
			return "", undecided
		}
		if cs == 0 && cl == 0 {
			continue
		}
		size := n[e]
		if size == 0 {
			size = m.max[e]
		}
		if size == 0 && e == 0 && ts > 0 && tl > 0 {
			size = max(ts, tl)
		}
		if size == 0 {
			// No bound on %tid: assume the same thread in both CTAs.
			if cs != cl {
				return "", undecided
			}
			continue
		}
		sizeS, sizeL := size, size
		if e == 0 && ts > 0 {
			sizeS = min(sizeS, ts)
		}
		if e == 0 && tl > 0 {
			sizeL = min(sizeL, tl)
		}
		if cs != 0 {
			terms = append(terms, term{cs, sizeS})
		}
		if cl != 0 {
			terms = append(terms, term{-cl, sizeL})
		}
	}
	tids, ok := tidSet(func(yield func(c, n int64) bool) {
		for _, t := range terms {
			if !yield(t.c, t.n) {
				return
			}
		}
	})
	if !ok {
		return "", undecided
	}

	// Per-dimension candidates.
	var dims []int
	var cands [][]ctaCand
	window := int64(crossWindow)
	nvary := 0
	for d := range 3 {
		if m.live[d] || as.cta[d] != nil || al.cta[d] != nil {
			nvary++
		}
	}
	if nvary > 1 {
		window = crossWindowMD
	}
	for d := range 3 {
		if !m.live[d] && as.cta[d] == nil && al.cta[d] == nil {
			continue
		}
		cs, okS := polyConst(as.cta[d])
		cl, okL := polyConst(al.cta[d])
		var list []ctaCand
		switch {
		case ps[d].set && pl[d].set:
			list = []ctaCand{{0, ps[d].v != pl[d].v, pl[d].v - ps[d].v}}
		case ps[d].set:
			if !okL {
				return "", undecided
			}
			for b := range window + 1 {
				list = append(list, ctaCand{-cl * b, b != ps[d].v, b - ps[d].v})
			}
		case pl[d].set:
			if !okS {
				return "", undecided
			}
			for b := range window + 1 {
				list = append(list, ctaCand{cs * b, b != pl[d].v, pl[d].v - b})
			}
		case okS && okL && cs == 0 && cl == 0:
			list = []ctaCand{{0, false, 0}, {0, true, 1}}
		case okS && okL && cs == cl:
			lo, hi := -window, window
			if nvary == 1 && cs != 0 {
				// Solve for the offsets that can reach the overlap window.
				x := tids.lo + mustConst(k)
				y := tids.hi + mustConst(k)
				if _, isConst := k.constant(); isConst || len(k) == 0 {
					a, b := floorDiv(-ws-y, cs), floorDiv(wl-x, cs)+1
					if cs < 0 {
						a, b = floorDiv(wl-x, cs)-1, floorDiv(-ws-y, cs)+1
					}
					lo, hi = max(min(a, b), -4096), min(max(a, b), 4096)
				}
			}
			if span := rowSpan(as, al, d, cs); span > 0 {
				lo, hi = max(lo, -span), min(hi, span)
			}
			for v := range orderedOffsets(lo, hi) {
				list = append(list, ctaCand{cs * v, v != 0, -v})
			}
		case okS && okL:
			for b := range window + 1 {
				for b2 := range window + 1 {
					list = append(list, ctaCand{cs*b - cl*b2, b != b2, b2 - b})
				}
			}
		case equalPoly(as.cta[d], al.cta[d]):
			// A shared symbolic stride P: S-L = P*(b-b') + k vanishes in
			// P when k = j*P + c, at b' = b + j, for every value of P.
			p := as.cta[d]
			j, c, ok := multipleOf(k, p)
			if !ok {
				return "", undecided
			}
			k = c
			list = []ctaCand{{0, j != 0, j}}
		default:
			return "", undecided
		}
		dims = append(dims, d)
		cands = append(cands, list)
	}
	kc, ok := k.constant()
	if !ok && len(k) != 0 {
		return "", undecided
	}
	if len(dims) == 0 {
		return "", disjoint
	}
	// Search the combinations with at least one differing coordinate.
	pick := make([]ctaCand, len(dims))
	var rec func(i int, sum int64, differs bool) bool
	rec = func(i int, sum int64, differs bool) bool {
		if i == len(dims) {
			return differs && tids.hits(-ws-sum-kc+1, wl-sum-kc-1)
		}
		for _, cd := range cands[i] {
			pick[i] = cd
			if rec(i+1, sum+cd.value, differs || cd.differs) {
				return true
			}
		}
		return false
	}
	if !rec(0, 0, false) {
		return "", disjoint
	}
	var parts []string
	for i, d := range dims {
		if pick[i].differs || pick[i].off != 0 {
			parts = append(parts, fmt.Sprintf("%s%+d", ctaidAtoms[d], pick[i].off))
		}
	}
	return strings.Join(parts, ", "), overlaps
}

// rowSpan bounds the %ctaid offsets of dimension d, whose coefficient in
// both addresses is c, by the layout: a grid is taken to cover one row,
// so the coordinate's terms stay below the next larger constant stride of
// either address. In out[(128*%ctaid.y + %tid.x)*192 + 64*%ctaid.x + k],
// %ctaid.x is below 3, and CTA x+3 is not the next row's CTA x. It
// returns 0 when no larger stride bounds d.
func rowSpan(as, al affine, d int, c int64) int64 {
	c = abs(c)
	next := int64(0)
	for _, a := range []affine{as, al} {
		for i := range 3 {
			terms := []poly{a.tid[i]}
			if i != d {
				terms = append(terms, a.cta[i])
			}
			for _, k := range terms {
				if v, ok := polyConst(k); ok && abs(v) > c && (next == 0 || abs(v) < next) {
					next = abs(v)
				}
			}
		}
	}
	if next == 0 {
		return 0
	}
	return max(next/c-1, 1)
}

// mustConst returns the constant value of p, or 0.
func mustConst(p poly) int64 {
	v, _ := p.constant()
	return v
}

// orderedOffsets yields lo..hi with the smallest magnitudes first, so a
// witness names the nearest CTA.
func orderedOffsets(lo, hi int64) func(func(int64) bool) {
	return func(yield func(int64) bool) {
		if lo <= 0 && 0 <= hi && !yield(0) {
			return
		}
		for r := int64(1); r <= max(-lo, hi); r++ {
			if -r >= lo && -r <= hi && !yield(-r) {
				return
			}
			if r >= lo && r <= hi && !yield(r) {
				return
			}
		}
	}
}

func floorDiv(a, b int64) int64 {
	q := a / b
	if (a%b != 0) && ((a < 0) != (b < 0)) {
		q--
	}
	return q
}

// multipleOf writes k as j*p + c with a constant c.
func multipleOf(k, p poly) (j int64, c poly, ok bool) {
	for mono, pk := range p {
		if mono == "" {
			continue
		}
		kk := k[mono]
		if kk%pk != 0 {
			return 0, nil, false
		}
		j = kk / pk
		c = addPoly(k, scalePoly(p, j), -1)
		if _, isConst := c.constant(); isConst || len(c) == 0 {
			return j, c, true
		}
		return 0, nil, false
	}
	return 0, nil, false
}

// A valueSet is the set of values a sum of %tid terms takes: an
// arithmetic progression lo, lo+step, ..., hi, or the sorted values.
type valueSet struct {
	lo, hi, step int64
	values       []int64 // nil for a progression
}

// hits reports whether the set has a value in [a, b].
func (s valueSet) hits(a, b int64) bool {
	a, b = max(a, s.lo), min(b, s.hi)
	if a > b {
		return false
	}
	if s.values != nil {
		i := sort.Search(len(s.values), func(i int) bool { return s.values[i] >= a })
		return i < len(s.values) && s.values[i] <= b
	}
	if s.step == 0 {
		return true // lo == hi, inside [a, b]
	}
	// The first progression value at or above a.
	first := s.lo + (a-s.lo+s.step-1)/s.step*s.step
	return first <= b
}

// tidSet returns the values of sum(c*t) for t in [0, n) of each term.
// The set is a progression when, with the coefficients sorted by
// magnitude, each is at most their gcd beyond the span of the smaller
// ones; otherwise its values are enumerated, if there are few.
func tidSet(terms func(yield func(c, n int64) bool)) (valueSet, bool) {
	type term struct{ c, n int64 }
	var ts []term
	var base int64
	for c, n := range terms {
		if c < 0 {
			base += c * (n - 1)
			c = -c
		}
		ts = append(ts, term{c, n})
	}
	if len(ts) == 0 {
		return valueSet{lo: base, hi: base}, true
	}
	slices.SortFunc(ts, func(a, b term) int { return int(a.c - b.c) })
	g := int64(0)
	for _, t := range ts {
		g = gcd(g, t.c)
	}
	var span int64
	contiguous := true
	for _, t := range ts {
		if t.c > span+g {
			contiguous = false
		}
		span += t.c * (t.n - 1)
	}
	if contiguous {
		return valueSet{lo: base, hi: base + span, step: g}, true
	}
	vals := []int64{0}
	for _, t := range ts {
		if int64(len(vals))*t.n > maxTidSet {
			return valueSet{}, false
		}
		var next []int64
		for _, v := range vals {
			for i := range t.n {
				next = append(next, v+t.c*i)
			}
		}
		vals = next
	}
	for i := range vals {
		vals[i] += base
	}
	slices.Sort(vals)
	vals = slices.Compact(vals)
	return valueSet{lo: vals[0], hi: vals[len(vals)-1], values: vals}, true
}

func gcd(a, b int64) int64 {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// reportCrossCTA pairs each store with each load and each store at or
// after it, and reports the pairs whose CTAs can touch the same bytes in
// one grid epoch.
func reportCrossCTA(c *ptxCheck, accesses map[int]*globalAccess) PairStats {
	var st PairStats
	st.Accesses = len(accesses)
	pcs := slices.Sorted(maps.Keys(accesses))
	epochs := syncEpochs(c)
	m := newCrossModel(c)
	m.markLive(c, epochs, accesses)
	reported := map[int]bool{}
	for i, spc := range pcs {
		s := accesses[spc]
		if !s.store {
			continue
		}
		for j, opc := range pcs {
			o := accesses[opc]
			if o.store && j < i {
				continue
			}
			st.Pairs++
			if epochs[spc] < 0 || epochs[spc] != epochs[opc] {
				st.Synced++
				continue
			}
			if o.store && s.value != "" && s.value == o.value {
				st.Benign++
				continue
			}
			v, w := pairVerdict(m, s, o)
			switch v {
			case overlaps:
				st.Overlap++
				if reported[spc] {
					continue
				}
				reported[spc] = true
				what := fmt.Sprintf("the load at line %d", c.ins[opc].Line)
				switch {
				case opc == spc:
					what = "its own writes"
				case o.store:
					what = fmt.Sprintf("the store at line %d", c.ins[opc].Line)
				}
				c.report(spc, ruleCrossCTA, fmt.Sprintf("global store can overlap %s by the CTA at %s, with no grid synchronization", what, w))
			case disjoint:
				st.Disjoint++
			default:
				switch {
				case !sameBase(s, o):
					st.Bases++
				case v == nonaffine:
					st.Nonaffine++
				default:
					st.Undecided++
				}
			}
		}
	}
	return st
}

// pairVerdict searches every pair of address forms of s and o.
func pairVerdict(m crossModel, s, o *globalAccess) (verdict, string) {
	result := disjoint
	for _, sk := range slices.Sorted(maps.Keys(s.forms)) {
		for _, ok := range slices.Sorted(maps.Keys(o.forms)) {
			w, v := m.overlap(s.forms[sk], s.width, o.forms[ok], o.width)
			switch v {
			case overlaps:
				return overlaps, w
			case undecided, nonaffine:
				if result == disjoint || v == undecided {
					result = v
				}
			}
		}
	}
	return result, ""
}

// sameBase reports whether some forms of s and o have the same
// parameter, symbol and loaded atoms, so their difference could be
// modeled.
func sameBase(s, o *globalAccess) bool {
	bases := func(p poly) string {
		var out []string
		for m := range p {
			for _, at := range monomialAtoms(m) {
				if strings.HasPrefix(at, "param:") || strings.HasPrefix(at, "sym:") {
					out = append(out, at)
				}
			}
		}
		slices.Sort(out)
		return strings.Join(slices.Compact(out), ",")
	}
	for _, f := range s.forms {
		for _, g := range o.forms {
			if f.addr != nil && g.addr != nil && bases(f.addr) == bases(g.addr) {
				return true
			}
		}
	}
	return false
}

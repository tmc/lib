package ptxdrf

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// A waitCheck finds the instructions a consumer thread can reach while
// every poll it executes reads the semaphore's initial value: on such
// a path the thread has observed no signal (PTX 8.9.4, 8.9.5: a release
// synchronizes with an acquire only when the acquire reads the value
// the release wrote or a later one).
type waitCheck struct {
	ic    *instCFG
	e     *laneEval
	polls []bool
	init  uint64

	// bars holds the results of bar.red.and/or.pred decided for the
	// thread being followed; edges, the edges reachFrom last took.
	bars  map[int]bool
	edges map[[2]int]bool
}

func newWaitCheck(ic *instCFG, polls []bool, init uint64) *waitCheck {
	return &waitCheck{ic: ic, e: newLaneEval(ic), polls: polls, init: init, bars: map[int]bool{}}
}

// reachFrom returns the instructions reachable from starts, not
// entering one in stop, along paths on which every poll read the
// initial value, taking arm[b] at each
// lane branch b in arm. A branch or guard whose predicate is a setp of
// a poll's value against a constant is decided by that value; any other
// branch may go either way, and any other guard may hold.
func (w *waitCheck) reachFrom(starts []int, arm map[int]int, stop []bool) []bool {
	ic := w.ic
	vis := make([]bool, len(ic.ins))
	w.edges = map[[2]int]bool{}
	queue := slices.Clone(starts)
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		if vis[u] || stop != nil && stop[u] {
			continue
		}
		vis[u] = true
		in := ic.ins[u]
		succs := ic.succs[u]
		if a, ok := arm[u]; ok {
			succs = []int{a}
		} else if in.Mnemonic == "bra" && in.Guard != nil && len(succs) == 2 {
			if v, ok := w.initPred(u, in.Guard.Pred); ok {
				if v != in.Guard.Neg {
					succs = []int{ic.taken(u)}
				} else {
					succs = []int{u + 1}
				}
			}
		}
		for _, v := range succs {
			w.edges[[2]int{u, v}] = true
		}
		queue = append(queue, succs...)
	}
	return vis
}

// A follow is a thread to follow: arm gives its lane branches, and t is
// its index in the CTA, or -1 when not known.
type follow struct {
	arm map[int]int
	t   int
}

// reachThread is reachFrom the entry for f, deciding each bar.red.and
// or bar.red.or that f reaches from f's own input to it, until no more
// are decided. With all set, every thread follows f's paths.
func (w *waitCheck) reachThread(f follow, all bool, stop []bool) []bool {
	w.bars = map[int]bool{}
	for {
		r := w.reachFrom([]int{0}, f.arm, stop)
		changed := false
		for b := range r {
			if _, done := w.bars[b]; done || !r[b] {
				continue
			}
			if v, ok := w.barRed(b, f.t, all); ok {
				w.bars[b] = v
				changed = true
			}
		}
		if !changed {
			return r
		}
	}
}

// barRed returns the result of bar.red.and.pred or bar.red.or.pred at
// instruction b, over all threads of the CTA (PTX 9.7.13.1: the c
// predicates of all participating threads are combined, and the result
// is written in every thread waiting at the barrier). Only a full-CTA,
// unguarded bar.red is decided, from the value its input has on every
// path reachFrom last took to b, in thread t, or in every thread when
// t is -1. That input settles .or when true and .and when false; with
// all set, every thread has it, which settles both.
func (w *waitCheck) barRed(b, t int, all bool) (bool, bool) {
	ic := w.ic
	in := ic.ins[b]
	if !in.HasMod("red") || !in.HasMod("pred") || !isFullCTABarrier(in, ic.cta) || len(in.Args) < 3 {
		return false, false
	}
	or := in.HasMod("or")
	if !or && !in.HasMod("and") {
		return false, false
	}
	if d, ok := in.Args[0].(*ptxast.Reg); !ok || d.Name == "" {
		return false, false
	}
	c := in.Args[len(in.Args)-1]
	neg := false
	if x, ok := c.(*ptxast.Not); ok {
		c, neg = x.X, true
	}
	cr, ok := c.(*ptxast.Reg)
	if !ok {
		return false, false
	}
	v, ok := w.pathValue(b, cr.Name, t)
	if !ok {
		return false, false
	}
	v = v != neg
	switch {
	case all:
		return v, true
	case or && v:
		return true, true
	case !or && !v:
		return false, true
	}
	return false, false
}

// pathValue returns the value predicate r has at instruction i in
// thread t (every thread when t is -1) on every path reachFrom last
// took: each definition of r met walking those edges back from i must
// be unguarded and evaluate exactly to the same value.
func (w *waitCheck) pathValue(i int, r string, t int) (bool, bool) {
	ic := w.ic
	vis := make([]bool, len(ic.ins))
	queue := []int{i}
	got := int8(-1)
	for len(queue) > 0 {
		v := queue[0]
		queue = queue[1:]
		if len(ic.preds[v]) == 0 {
			return false, false
		}
		for _, u := range ic.preds[v] {
			if !w.edges[[2]int{u, v}] || vis[u] {
				continue
			}
			vis[u] = true
			defs, _, _ := ptxpass.Access(ic.ins[u])
			if !slices.Contains(defs, r) {
				queue = append(queue, u)
				continue
			}
			if ic.ins[u].Guard != nil {
				return false, false
			}
			g, ok := w.e.def(u)
			if !ok {
				return false, false
			}
			pv := g.preds[r]
			if pv == nil || pv.cond != "" {
				return false, false
			}
			bit := int8(-1)
			for k, x := range pv.bits {
				if t >= 0 && k != t {
					continue
				}
				if x < 0 || bit >= 0 && x != bit {
					return false, false
				}
				bit = x
			}
			if bit < 0 || got >= 0 && bit != got {
				return false, false
			}
			got = bit
		}
	}
	return got == 1, got >= 0
}

// executes reports whether instruction i may execute on a path reach
// found: unless its guard is decided false by the initial value.
func (w *waitCheck) executes(i int) bool {
	g := w.ic.ins[i].Guard
	if g == nil {
		return true
	}
	v, ok := w.initPred(i, g.Pred)
	return !ok || v != g.Neg
}

// initPred returns the value of predicate r at instruction i when every
// poll reads the initial value, if r is set by an unguarded setp that
// compares the value one poll read, with no other definition between,
// against an immediate or a register that is constant across the CTA
// and not redefined after that poll.
func (w *waitCheck) initPred(i int, r string) (bool, bool) {
	ic := w.ic
	s, ok := ic.reachingDef(i, r)
	if !ok {
		return false, false
	}
	if v, ok := w.bars[s]; ok {
		if d, ok := ic.ins[s].Args[0].(*ptxast.Reg); ok && d.Name == r {
			return v, true
		}
		return false, false
	}
	in := ic.ins[s]
	if in.Mnemonic != "setp" || in.Guard != nil || len(in.Args) != 3 || floatType(in) {
		return false, false
	}
	neg := false
	switch d := in.Args[0].(type) {
	case *ptxast.Reg:
		if d.Name != r {
			return false, false
		}
	case *ptxast.Pair:
		a, _ := d.A.(*ptxast.Reg)
		b, _ := d.B.(*ptxast.Reg)
		switch {
		case a != nil && a.Name == r:
		case b != nil && b.Name == r:
			neg = true
		default:
			return false, false
		}
	default:
		return false, false
	}
	var op string
	for _, m := range in.Mods {
		switch m {
		case "eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs":
			op = m
		}
	}
	if op == "" {
		return false, false
	}
	_, oka := w.pollValue(s, in.Args[1])
	_, okb := w.pollValue(s, in.Args[2])
	var k int64
	var swap bool
	other := in.Args[2]
	switch {
	case oka && !okb:
	case okb && !oka:
		other, swap = in.Args[1], true
	default:
		return false, false
	}
	bits, signed := width(in)
	if op == "lo" || op == "ls" || op == "hi" || op == "hs" {
		signed = false
	}
	k, ok = w.constant(s, other)
	if !ok {
		if w.init != 0 || signed || !w.nonzero(s, other, bits) {
			return false, false
		}
		// The comparand is not 0, the initial value: each unsigned
		// comparison of 0 with it has one outcome.
		c, ok := cmpZeroNonzero(op, swap)
		if !ok {
			return false, false
		}
		return c != neg, true
	}
	x, y := wrap(int64(w.init), bits, signed), wrap(k, bits, signed)
	if swap {
		x, y = y, x
	}
	var c bool
	if signed {
		c = cmpInt(op, x, y)
	} else {
		c = cmpUint(op, uint64(x)&mask(bits), uint64(y)&mask(bits))
	}
	return c != neg, true
}

// pollValue reports whether op at instruction i is the register an
// unguarded or lane-guarded poll wrote, with no other definition
// between, and returns that poll.
func (w *waitCheck) pollValue(i int, op ptxast.Operand) (int, bool) {
	r, ok := op.(*ptxast.Reg)
	if !ok {
		return 0, false
	}
	d, ok := w.ic.reachingDef(i, r.Name)
	if !ok || !w.polls[d] {
		return 0, false
	}
	in := w.ic.ins[d]
	if in.Guard != nil && !w.ic.laneGuard[d] {
		return 0, false
	}
	if x, ok := in.Args[0].(*ptxast.Reg); !ok || x.Name != r.Name {
		return 0, false
	}
	return d, true
}

// constant returns the value of op at instruction i: an immediate, or a
// register that the lane evaluator computes to one value across the
// CTA from a single reaching definition of each register it reads, so
// that every execution of i, in any iteration, reads the same value.
func (w *waitCheck) constant(i int, op ptxast.Operand) (int64, bool) {
	if k, ok := immInt(op); ok {
		return k, true
	}
	r, ok := op.(*ptxast.Reg)
	if !ok {
		return 0, false
	}
	v, _, ok := w.e.at(i, r.Name)
	if !ok || v == nil || len(v.sym) > 0 {
		return 0, false
	}
	k, ok := v.uniformOver(w.e.all)
	return k, ok
}

// noWait returns the tile loads that some thread can reach before any
// poll it executes reads a value other than the initial one, and the
// CTA barriers past which another thread can then reach a tile load.
//
// In a single-lane consumer each thread that polls is followed along
// its own lane arms. A load is reported when any of those threads
// reaches it. A barrier is passed only when every one of them reaches
// it: a thread that waits holds the barrier until it reads a signal. A
// thread that may exit is not taken to hold any barrier.
func (ic *instCFG) noWait(polls []int, pollSet []bool, loads []int, singleLane bool, init uint64) []int {
	w := newWaitCheck(ic, pollSet, init)
	arms := []follow{{t: -1}}
	if singleLane {
		arms = arms[:0]
		seen := map[string]bool{}
		addArm := func(arm map[int]int, t int) {
			f := follow{arm, t}
			if key := fmt.Sprint(f); !seen[key] {
				seen[key] = true
				arms = append(arms, f)
			}
		}
		for _, p := range polls {
			if !ic.singleLane[p] {
				continue
			}
			e, sel, ok := ic.waiters(p)
			if !ok || sel == nil {
				arm := map[int]int{}
				for _, c := range ic.laneConds(p) {
					if c.at == p {
						continue
					}
					if c.want {
						arm[c.at] = ic.taken(c.at)
					} else {
						arm[c.at] = c.at + 1
					}
				}
				addArm(arm, -1)
				continue
			}
			for t, s := range sel {
				if s == 1 {
					addArm(ic.laneArms(e, t), t)
				}
			}
		}
	}
	if len(arms) == 0 {
		return nil
	}

	// Block the barriers that some polling thread does not reach,
	// until no more are blocked.
	n := len(ic.ins)
	blocks := make([]bool, n)
	var any, all []bool
	// bars holds the bar.red results every followed thread agrees on.
	var bars map[int]bool
	for {
		any, all = make([]bool, n), make([]bool, n)
		bars = nil
		for k, f := range arms {
			r := w.reachThread(f, !singleLane, blocks)
			if k == 0 {
				bars = w.bars
			}
			for b, v := range bars {
				if x, ok := w.bars[b]; !ok || x != v {
					delete(bars, b)
				}
			}
			// A thread that may exit is not taken to hold a
			// barrier up: count it as reaching every barrier.
			exits := false
			for i := range r {
				if r[i] && len(ic.succs[i]) == 0 {
					exits = true
				}
			}
			for i := range r {
				held := r[i] || exits && isFullCTABarrier(ic.ins[i], ic.cta)
				any[i] = any[i] || r[i]
				all[i] = k == 0 && held || all[i] && held
			}
		}
		changed := false
		for i, in := range ic.ins {
			if singleLane && !all[i] && !blocks[i] && isFullCTABarrier(in, ic.cta) {
				blocks[i] = true
				changed = true
			}
		}
		if !changed {
			break
		}
	}

	w.bars = bars
	var out []int
	for _, ld := range loads {
		if any[ld] && w.executes(ld) {
			out = append(out, ld)
		}
	}
	if singleLane {
		for i, in := range ic.ins {
			if !all[i] || !isFullCTABarrier(in, ic.cta) {
				continue
			}
			after := w.reachFrom(ic.succs[i], nil, blocks)
			if slices.ContainsFunc(loads, func(ld int) bool { return after[ld] && !any[ld] && w.executes(ld) }) {
				out = append(out, i)
			}
		}
	}
	return out
}

// A semKey names a semaphore location: the parameter or .global symbol
// its address comes from and, when known, a constant byte offset.
type semKey struct {
	name   string
	hasOff bool
	off    int64
}

// covers reports whether an access at k may be an access to the
// semaphore at s: the same base and, unless an offset is unknown, the
// same offset.
func (s semKey) covers(k semKey) bool {
	return s.name == k.name && (!s.hasOff || !k.hasOff || s.off == k.off)
}

// memAddrArg returns the index of the address operand of a global
// ld, st, atom or red, or -1.
func memAddrArg(in *ptxast.Instr) int {
	switch in.Mnemonic {
	case "ld", "atom":
		if len(in.Args) >= 2 {
			return 1
		}
	case "st", "red":
		if len(in.Args) >= 1 {
			return 0
		}
	}
	return -1
}

// semKeys returns the semaphore locations the instructions in sem
// access.
func (ic *instCFG) semKeys(sem []int) []semKey {
	var keys []semKey
	for _, s := range sem {
		a := memAddrArg(ic.ins[s])
		if a < 0 {
			continue
		}
		name, hasOff, off := ic.addrOrigin(s, ic.ins[s].Args[a])
		if name == "" {
			continue
		}
		k := semKey{name, hasOff, off}
		if !slices.Contains(keys, k) {
			keys = append(keys, k)
		}
	}
	return keys
}

// semSymbol returns the module .global symbol that every instruction in
// sem addresses, or "" when one is a parameter or not known.
func (ic *instCFG) semSymbol(sem []int) string {
	keys := ic.semKeys(sem)
	if len(keys) == 0 {
		return ""
	}
	name := keys[0].name
	for _, k := range keys {
		if k.name != name {
			return ""
		}
	}
	for _, p := range ic.f.Params {
		for _, d := range p.Declared {
			if d.Name == name {
				return ""
			}
		}
	}
	return name
}

// semaphoreRaces returns a finding for each global access, other than
// the signals or polls in sem, that may access the semaphore the
// instructions in keyed address and is not morally strong with the other CTA's semaphore
// accesses (PTX 8.7.1: both strong, each scope including the other
// thread): a weak ld or st, or one whose scope is narrower than min.
// An atom or red with no .sem is relaxed; ld.volatile and st.volatile
// are treated as relaxed .sys.
func (ic *instCFG) semaphoreRaces(side string, sem, keyed []int, min MemScope) []HandoffFinding {
	keys := ic.semKeys(keyed)
	if len(keys) == 0 {
		return nil
	}
	var out []HandoffFinding
	for i, in := range ic.ins {
		if slices.Contains(sem, i) {
			continue
		}
		a := memAddrArg(in)
		if a < 0 || !ic.isGlobalMemOp(i, in, a) {
			continue
		}
		name, hasOff, off := ic.addrOrigin(i, in.Args[a])
		k := semKey{name, hasOff, off}
		if name == "" || !slices.ContainsFunc(keys, func(s semKey) bool { return s.covers(k) }) {
			continue
		}
		_, ms, scope := parseMemOp(in)
		atomic := in.Mnemonic == "atom" || in.Mnemonic == "red"
		if ms == SemVolatile {
			scope = ScopeSys
		}
		var why string
		switch {
		case ms == SemWeak && !atomic:
			why = "a weak access"
		case scope < min:
			why = fmt.Sprintf("its scope is narrower than %v", min)
		default:
			continue
		}
		out = append(out, HandoffFinding{
			Side:   side,
			Kind:   FindingSemaphoreRace,
			Line:   in.Line,
			Reason: fmt.Sprintf("%s at line %d accesses semaphore %s and races with the other CTA's semaphore accesses: %s", in.Opcode(), in.Line, name, why),
		})
	}
	return out
}

// memBytes returns the bytes a memory access reads or writes, or 0 when
// its type is not known.
func memBytes(in *ptxast.Instr) int64 {
	n, vec := int64(0), int64(1)
	for _, m := range in.Mods {
		switch m {
		case "v2":
			vec = 2
		case "v4":
			vec = 4
		case "v8":
			vec = 8
		}
		if len(m) >= 2 && strings.ContainsRune("usbf", rune(m[0])) {
			if b, err := strconv.Atoi(m[1:]); err == nil && b%8 == 0 {
				n = int64(b / 8)
			}
		}
	}
	return n * vec
}

// overlap reports whether byte ranges [a, a+an) and [b, b+bn) may
// overlap. A zero length is unknown: then only equal offsets overlap.
func overlap(a, an, b, bn int64) bool {
	if an == 0 || bn == 0 {
		return a == b
	}
	return a < b+bn && b < a+an
}

// waitPolls returns the polls whose value a setp compares, or all of
// polls when there are none. A consumer with no SemParam takes every
// global atom for a poll; one whose result nothing tests does not name
// the semaphore.
func (ic *instCFG) waitPolls(polls []int, pollSet []bool) []int {
	w := newWaitCheck(ic, pollSet, 0)
	var out []int
	for s, in := range ic.ins {
		if in.Mnemonic != "setp" {
			continue
		}
		for _, a := range in.Args[1:] {
			if p, ok := w.pollValue(s, a); ok && !slices.Contains(out, p) {
				out = append(out, p)
			}
		}
	}
	if len(out) == 0 {
		return polls
	}
	return out
}

// nonzero reports whether the low bits of op at instruction i are not
// all zero: op is a register whose one reaching definition, unguarded,
// ORs in an immediate with one of those bits set.
func (w *waitCheck) nonzero(i int, op ptxast.Operand, bits int) bool {
	r, ok := op.(*ptxast.Reg)
	if !ok {
		return false
	}
	d, ok := w.ic.reachingDef(i, r.Name)
	if !ok {
		return false
	}
	in := w.ic.ins[d]
	if in.Mnemonic != "or" || in.Guard != nil || len(in.Args) != 3 {
		return false
	}
	if x, ok := in.Args[0].(*ptxast.Reg); !ok || x.Name != r.Name {
		return false
	}
	for _, a := range in.Args[1:] {
		if k, ok := immInt(a); ok && uint64(k)&mask(bits) != 0 {
			return true
		}
	}
	return false
}

// cmpZeroNonzero returns the outcome of the unsigned comparison
// 0 op k, or k op 0 when swap is set, for every k other than 0.
func cmpZeroNonzero(op string, swap bool) (bool, bool) {
	if swap {
		switch op {
		case "lt", "lo":
			op = "gt"
		case "le", "ls":
			op = "ge"
		case "gt", "hi":
			op = "lt"
		case "ge", "hs":
			op = "le"
		}
	}
	switch op {
	case "eq", "ge", "hs", "gt", "hi":
		return false, true
	case "ne", "lt", "lo", "le", "ls":
		return true, true
	}
	return false, false
}

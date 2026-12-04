package ptxhazard

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

const ruleParityOrder = "mbarrier-parity-order"

// checkParityOrder reports a parity wait whose phase a lagging lane of its
// own warp can miss.
//
// A parity wait names a phase by its parity alone, so it cannot tell one
// completed phase from three. Threads of a warp, including lanes that
// diverged at an elect.sync, make progress independently unless a warp
// collective orders them. The hazard is a parity wait W on a barrier B
// that every lane of a warp runs, followed, before any warp collective,
// by work only the elected lane does (a TMA, an arrive) that completes
// another barrier X, where some thread that waits on X goes on to arrive
// on B. That chain can complete B's next phase before a lagging lane runs
// W, and the lagging lane then waits for the phase after that.
//
// The check reasons about one iteration and identifies a barrier by its
// address with the stage index removed: a constant offset from a symbol.
// It approximates "the chain does not need the lagging lane" as follows.
// The chain from X to B must not wait on a barrier that the warp of W
// completes after W other than in the elected lane's actions above, must
// not join a named barrier that the warp of W uses after W, and, when it
// runs in the warp of W itself, must not cross a warp collective. The
// lane must not arrive on B itself. A named barrier is assumed to pair
// one use per iteration on each side, as tile schedulers use them. The
// check does not prove that a lagging lane
// deadlocks; that also needs the elected lane to block on it later, as at
// the next iteration's elect.sync.
func checkParityOrder(c *ptxCheck) {
	var waits []int
	for pc, in := range c.ins {
		if isParityWait(in) {
			waits = append(waits, pc)
		}
	}
	if len(waits) == 0 {
		return
	}
	c.singleDefs()
	l := &phaseOrder{c: c, fam: make(map[int]string), at: make(map[*ptxast.Instr]int)}
	for pc, in := range c.ins {
		l.at[in] = pc
	}
	l.trackElect()
	var leader, other map[int]bool
	leader, l.before[laneLeader] = l.role(0, nil, laneLeader, nil)
	other, l.before[laneOther] = l.role(0, nil, laneOther, nil)
	for _, w := range waits {
		if !other[w] || !leader[w] {
			continue // one lane, or no elected lane to run ahead
		}
		if msg, ok := l.check(w); ok {
			c.report(w, ruleParityOrder, msg)
		}
	}
}

// Lane roles: the elect.sync leader of a warp, or any other lane.
const (
	laneLeader = 1
	laneOther  = 2
)

type phaseOrder struct {
	c   *ptxCheck
	fam map[int]string // barrier family of the instruction at pc, by family()
	at  map[*ptxast.Instr]int

	// track holds the registers whose value can depend on which lane
	// elect.sync chose. before[lane] holds, for each instruction, what a
	// lane in that role knows about them on every path from the entry.
	track  map[string]bool
	before [3]map[int]facts
}

// facts maps a tracked register to the value it holds in one lane role.
// A predicate holds 0 or 1.
type facts map[string]int64

func (l *phaseOrder) check(w int) (string, bool) {
	c := l.c
	b := l.family(w)
	if b == "" {
		return "", false
	}
	stopAtW := func(pc int) bool { return pc == w }
	// region: everything any lane of W's warp runs after W, up to W again.
	region := l.walk(w+1, stopAtW)
	// The leader runs ahead until a warp collective; the other lanes
	// trail it from W.
	leader, _ := l.role(w+1, l.before[laneLeader][w], laneLeader, func(pc int) bool { return pc == w || l.converges(pc) })
	other, _ := l.role(w+1, l.before[laneOther][w], laneOther, stopAtW)
	// The named barriers W's warp uses after W, by number and by thread
	// count; anyID and anyCount record an unknown number or count, or a
	// barrier of the whole CTA.
	ids := make(map[int64]bool)
	counts := make(map[int64]bool)
	anyID, anyCount := false, false
	// made: the barriers W's warp completes after W. ahead: those the
	// leader alone completes before it converges, with the first site.
	made := make(map[string]bool)
	ahead := make(map[string]int)
	for pc := range region {
		if id, n, ok := namedBarrier(c.ins[pc]); ok {
			v, ok := l.value(pc, id)
			ids[v], anyID = true, anyID || !ok
			v, ok = l.value(pc, n)
			counts[v], anyCount = true, anyCount || !ok
		}
		f := l.produces(pc)
		if f == "" {
			continue
		}
		made[f] = true
		if leader[pc] && !other[pc] {
			if old, ok := ahead[f]; !ok || pc < old {
				ahead[f] = pc
			}
		}
	}
	// A lagging lane that arrives on B itself holds B's next phase.
	for pc := range other {
		if l.produces(pc) == b {
			return "", false
		}
	}
	blocked := func(f string) bool {
		_, free := ahead[f]
		return made[f] && !free
	}
	xs := make([]string, 0, len(ahead))
	for f := range ahead {
		xs = append(xs, f)
	}
	slices.Sort(xs)
	for _, x := range xs {
		for wx, in := range c.ins {
			if !isWait(in) || l.family(wx) != x {
				continue
			}
			inWarp := region[wx]
			stop := func(pc int) bool {
				in := c.ins[pc]
				switch {
				case pc == w:
					return true
				case inWarp && l.converges(pc):
					return true
				case isWait(in) && blocked(l.family(pc)):
					return true
				}
				if id, n, ok := namedBarrier(in); ok && namedWait(in) {
					// All threads that use one barrier instance pass the
					// same count, so a barrier of unknown number whose
					// count W's warp never uses does not involve it.
					if v, ok := l.value(pc, id); ok {
						return ids[v] || anyID
					}
					v, ok := l.value(pc, n)
					return !ok || counts[v] || anyCount
				}
				return false
			}
			for pc := range l.walkUntil(wx+1, stop, func(pc int) bool { return l.produces(pc) == b }) {
				if l.produces(pc) != b {
					continue
				}
				return fmt.Sprintf("parity wait on %s can miss its phase: the elected lane completes %s at line %d before any warp collective, and a thread waiting on that at line %d then arrives on %s at line %d, possibly before every lane of the warp has run this wait",
					b, x, c.ins[ahead[x]].Line, in.Line, b, c.ins[pc].Line), true
			}
		}
	}
	return "", false
}

// walk returns the instructions that any thread can execute starting at
// pc, without executing an instruction where stop holds.
func (l *phaseOrder) walk(pc int, stop func(int) bool) map[int]bool {
	return l.walkUntil(pc, stop, nil)
}

// walkUntil is walk that also stops after executing an instruction
// where final holds.
func (l *phaseOrder) walkUntil(start int, stop, final func(int) bool) map[int]bool {
	c := l.c
	seen := make(map[int]bool)
	ran := make(map[int]bool)
	work := []int{start}
	for len(work) > 0 {
		pc := work[len(work)-1]
		work = work[:len(work)-1]
		if pc < 0 || pc >= len(c.ins) || seen[pc] {
			continue
		}
		seen[pc] = true
		in := c.ins[pc]
		if stop != nil && stop(pc) {
			if in.Guard != nil {
				work = append(work, pc+1)
			}
			continue
		}
		ran[pc] = true
		if final != nil && final(pc) {
			continue
		}
		if in.Guard != nil {
			work = append(work, pc+1)
		}
		if targets, ok := c.jumps[pc]; ok {
			work = append(work, targets...)
			continue
		}
		work = append(work, pc+1)
	}
	return ran
}

// role runs one lane of a warp from start, given what it knows there,
// and returns the instructions it can execute without executing one
// where stop holds, and what it knows before each of them. The leader
// is the lane that every full-warp elect.sync elects (PTX ISA 9.5
// §9.7.15.15); other is any other lane.
func (l *phaseOrder) role(start int, init facts, lane int, stop func(int) bool) (map[int]bool, map[int]facts) {
	c := l.c
	in := make(map[int]facts)
	ran := make(map[int]bool)
	queued := make(map[int]bool)
	var work []int
	push := func(pc int, f facts) {
		if pc < 0 || pc >= len(c.ins) {
			return
		}
		old, ok := in[pc]
		switch {
		case !ok:
			in[pc] = facts{}
			maps.Copy(in[pc], f)
		case !meet(old, f):
			return
		}
		if !queued[pc] {
			queued[pc] = true
			work = append(work, pc)
		}
	}
	push(start, init)
	for len(work) > 0 {
		pc := work[len(work)-1]
		work = work[:len(work)-1]
		queued[pc] = false
		f := facts{}
		maps.Copy(f, in[pc])
		ins := c.ins[pc]
		runs, skips := true, false
		if g := ins.Guard; g != nil {
			runs, skips = true, true
			if v, ok := l.predicate(f, g.Pred, lane); ok {
				holds := v != g.Neg
				runs, skips = holds, !holds
			}
		}
		if runs && stop != nil && stop(pc) {
			if !skips {
				continue
			}
			runs = false
		}
		if skips {
			push(pc+1, f)
		}
		if !runs {
			continue
		}
		ran[pc] = true
		out := facts{}
		maps.Copy(out, f)
		l.transfer(out, pc, lane)
		if skips {
			// The instruction may not run: keep only facts true either way.
			meet(out, f)
		}
		if targets, ok := c.jumps[pc]; ok {
			for _, t := range targets {
				push(t, out)
			}
			continue
		}
		push(pc+1, out)
	}
	return ran, in
}

// predicate returns the value of a guard predicate in the lane role,
// from the path facts or from the predicates that ptxCheck.elect finds
// to depend on the elect.sync outcome alone.
func (l *phaseOrder) predicate(f facts, name string, lane int) (bool, bool) {
	if v, ok := f[name]; ok {
		return v != 0, true
	}
	if v, ok := l.c.elect[name]; ok {
		return v == (lane == laneLeader), true
	}
	return false, false
}

// meet keeps in dst only the facts src agrees with, and reports change.
func meet(dst, src facts) bool {
	changed := false
	for k, v := range dst {
		if w, ok := src[k]; !ok || w != v {
			delete(dst, k)
			changed = true
		}
	}
	return changed
}

// trackElect finds the registers whose value can depend on the
// elect.sync outcome: its destinations, and anything computed from them
// or written under a guard computed from them.
func (l *phaseOrder) trackElect() {
	l.track = make(map[string]bool)
	for changed := true; changed; {
		changed = false
		for _, in := range l.c.ins {
			defs, uses, _ := ptxpass.Access(in)
			hit := in.Mnemonic == "elect" || in.Guard != nil && l.track[in.Guard.Pred]
			for _, u := range uses {
				hit = hit || l.track[u]
			}
			if !hit {
				continue
			}
			for _, d := range defs {
				if !l.track[d] {
					l.track[d], changed = true, true
				}
			}
		}
	}
}

// transfer updates f for one execution of in by a lane in the role.
// Only tracked registers are recorded; an instruction the transfer does
// not model forgets its destinations.
func (l *phaseOrder) transfer(f facts, pc, lane int) {
	in := l.c.ins[pc]
	defs, _, _ := ptxpass.Access(in)
	tracked := false
	for _, d := range defs {
		if l.track[d] {
			tracked = true
			delete(f, d)
		}
	}
	if !tracked {
		return
	}
	val := func(x ptxast.Operand) (int64, bool) {
		if v, ok := immValue(x); ok {
			return v, true
		}
		v, ok := f[operandText(x)]
		return v, ok
	}
	set := func(x ptxast.Operand, v int64) {
		if r, ok := x.(*ptxast.Reg); ok && l.track[r.Name] {
			f[r.Name] = v
		}
	}
	b2i := func(b bool) int64 {
		if b {
			return 1
		}
		return 0
	}
	a := in.Args
	switch {
	case in.Mnemonic == "elect" && len(a) == 2:
		if p, ok := a[0].(*ptxast.Pair); ok && l.fullMask(pc, a[1], f) {
			set(p.B, b2i(lane == laneLeader))
		}
	case in.Mnemonic == "mov" && len(a) == 2:
		if v, ok := val(a[1]); ok {
			set(a[0], v)
		}
	case in.Mnemonic == "selp" && len(a) == 4:
		if p, ok := val(a[3]); ok {
			if v, ok := val(a[2-b2i(p != 0)]); ok {
				set(a[0], v)
			}
		}
	case in.Mnemonic == "setp" && len(a) >= 3:
		x, ok1 := val(a[1])
		y, ok2 := val(a[2])
		if !ok1 || !ok2 || len(a) > 3 {
			break
		}
		var r bool
		switch {
		case in.HasMod("eq"):
			r = x == y
		case in.HasMod("ne"):
			r = x != y
		default:
			return
		}
		if p, ok := a[0].(*ptxast.Pair); ok {
			set(p.A, b2i(r))
			set(p.B, b2i(!r))
		} else {
			set(a[0], b2i(r))
		}
	case in.Mnemonic == "not" && in.HasMod("pred") && len(a) == 2:
		if v, ok := val(a[1]); ok {
			set(a[0], 1-v)
		}
	case (in.Mnemonic == "and" || in.Mnemonic == "or") && in.HasMod("pred") && len(a) == 3:
		x, ok1 := val(a[1])
		y, ok2 := val(a[2])
		// false && y and true || y are known without y.
		absorb := b2i(in.Mnemonic == "or")
		switch {
		case ok1 && x == absorb, ok2 && y == absorb:
			set(a[0], absorb)
		case ok1 && ok2:
			set(a[0], 1-absorb)
		}
	}
}

// converges reports whether the instruction at pc orders every lane of
// the executing warp: no lane passes it before all have reached it.
func (l *phaseOrder) converges(pc int) bool {
	in := l.c.ins[pc]
	if in.HasMod("aligned") {
		return true
	}
	switch in.Mnemonic {
	case "bar":
		if in.HasMod("warp") {
			return len(in.Args) > 0 && l.fullMask(pc, in.Args[0], nil)
		}
		return true // bar.sync, bar.arrive and bar.red are .aligned
	case "barrier":
		return in.HasMod("sync") || in.HasMod("red") || in.HasMod("wait")
	case "elect", "shfl", "vote", "match", "redux":
		if !in.HasMod("sync") || len(in.Args) == 0 {
			return false
		}
		return l.fullMask(pc, in.Args[len(in.Args)-1], nil)
	}
	return false
}

// fullMask reports whether the membermask x names every lane. With nil
// facts, a mask the check cannot evaluate counts as full: a collective
// then orders more, which can only hide a finding.
func (l *phaseOrder) fullMask(pc int, x ptxast.Operand, f facts) bool {
	v, ok := l.value(pc, x)
	if w, known := f[operandText(x)]; known {
		v, ok = w, true
	}
	if !ok {
		return f == nil
	}
	return uint32(v) == 0xffffffff
}

// value returns the constant x holds at pc.
func (l *phaseOrder) value(pc int, x ptxast.Operand) (int64, bool) {
	for depth := 0; depth < 8; depth++ {
		switch v := x.(type) {
		case *ptxast.Imm:
			return v.Int()
		case *ptxast.Reg:
			in, at := l.def(pc, v.Name)
			if in == nil || in.Mnemonic != "mov" || len(in.Args) != 2 {
				return 0, false
			}
			x, pc = in.Args[1], at
		default:
			return 0, false
		}
	}
	return 0, false
}

// def returns the instruction that defines reg for a use at pc: the last
// unguarded write earlier in the same block, else the function's only
// write. Inline assembly reuses scoped names such as remAddr32, which
// the first case resolves.
func (l *phaseOrder) def(pc int, reg string) (*ptxast.Instr, int) {
	c := l.c
	for q := pc - 1; q >= 0; q-- {
		in := c.ins[q]
		if writesPredicate(in, reg) {
			if in.Guard != nil {
				break
			}
			return in, q
		}
		if c.header[q] {
			break
		}
	}
	if in := c.def[reg]; in != nil && in.Guard == nil {
		return in, l.at[in]
	}
	return nil, -1
}

// family names the barrier an mbarrier operation at pc acts on, as its
// symbolic roots plus a constant offset, ignoring scaled or loop-carried
// terms such as a pipeline stage index. It looks through mapa, which
// names the same barrier in another CTA of the cluster.
func (l *phaseOrder) family(pc int) string {
	if f, ok := l.fam[pc]; ok {
		return f
	}
	var addr ptxast.Operand
	in := l.c.ins[pc]
	if a, _ := barrierCompletion(in); a != nil {
		addr = a
	} else {
		for _, x := range in.Args {
			if _, ok := x.(*ptxast.Addr); ok {
				addr = x
				break
			}
		}
	}
	f := ""
	if a, ok := addr.(*ptxast.Addr); ok {
		var terms []string
		off := a.Offset
		var expand func(at int, x ptxast.Operand, depth int)
		expand = func(at int, x ptxast.Operand, depth int) {
			switch v := x.(type) {
			case *ptxast.Imm:
				n, _ := v.Int()
				off += n
				return
			case *ptxast.Sym:
				terms = append(terms, v.Name)
				off += v.Offset
				return
			case *ptxast.Reg:
				d, dpc := l.def(at, v.Name)
				if d == nil || depth > 16 {
					terms = append(terms, v.Name)
					return
				}
				switch {
				case d.Mnemonic == "mov" && len(d.Args) == 2:
					expand(dpc, d.Args[1], depth+1)
				case d.Mnemonic == "add" && len(d.Args) == 3 && !d.HasMod("cc"):
					expand(dpc, d.Args[1], depth+1)
					expand(dpc, d.Args[2], depth+1)
				case (d.Mnemonic == "mapa" || d.Mnemonic == "cvta") && len(d.Args) >= 2:
					expand(dpc, d.Args[1], depth+1)
				case d.Mnemonic == "shl" || d.Mnemonic == "mul" || d.Mnemonic == "mad":
					// A scaled index: a stage or a CTA, not a different barrier.
				default:
					terms = append(terms, v.Name)
				}
			}
		}
		expand(pc, a.Base, 0)
		slices.Sort(terms)
		f = fmt.Sprintf("[%s%+d]", strings.Join(terms, "+"), off)
	}
	l.fam[pc] = f
	return f
}

// produces returns the family of the barrier whose phase the instruction
// at pc can advance, or "".
func (l *phaseOrder) produces(pc int) string {
	in := l.c.ins[pc]
	switch {
	case in.Mnemonic == "mbarrier" && (in.HasMod("arrive") || in.HasMod("arrive_drop") || in.HasMod("complete_tx")):
	case in.Mnemonic == "cp" && in.HasMod("mbarrier") && in.HasMod("arrive"):
	case in.Mnemonic == "tcgen05" && in.HasMod("commit"):
	default:
		if a, _ := barrierCompletion(in); a == nil {
			return ""
		}
	}
	return l.family(pc)
}

func isParityWait(in *ptxast.Instr) bool {
	return isWait(in) && in.HasMod("parity")
}

// namedBarrier returns the barrier-number and thread-count operands of a
// CTA named barrier operation: bar or barrier with sync, arrive or red,
// but not the warp or cluster forms. The count is nil when absent.
func namedBarrier(in *ptxast.Instr) (id, count ptxast.Operand, ok bool) {
	if in.Mnemonic != "bar" && in.Mnemonic != "barrier" || in.HasMod("warp") || in.HasMod("cluster") {
		return nil, nil, false
	}
	args := in.Args
	switch {
	case in.HasMod("red"):
		// bar.red.op.type d, a{, b}, {!}c: drop d and c.
		if len(args) < 3 {
			return nil, nil, false
		}
		args = args[1 : len(args)-1]
	case in.HasMod("sync"), in.HasMod("arrive"):
	default:
		return nil, nil, false
	}
	if len(args) == 0 {
		return nil, nil, false
	}
	if len(args) > 1 {
		count = args[1]
	}
	return args[0], count, true
}

// namedWait reports whether a named barrier operation blocks its thread.
func namedWait(in *ptxast.Instr) bool {
	return in.HasMod("sync") || in.HasMod("red")
}

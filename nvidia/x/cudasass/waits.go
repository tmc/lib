package cudasass

import (
	"cmp"
	"fmt"
	"slices"
	"strings"
)

// A WaitClass says whether a device-side wait can end without the write it
// waits for.
type WaitClass int

const (
	// WaitUnclassified means the analysis could not decide. It is never
	// counted as bounded.
	WaitUnclassified WaitClass = iota

	// WaitUnbounded is a loop that leaves only when memory it reads
	// changes: if the writer dies, the loop never ends.
	WaitUnbounded

	// WaitBoundedNoCause is a wait with a deadline exit whose path stores
	// nothing, so the host cannot tell a timeout from a normal exit.
	WaitBoundedNoCause

	// WaitBounded is a wait with a deadline exit whose path stores a cause
	// code.
	WaitBounded

	// WaitCounted is a wait without a deadline exit but with an exit that
	// depends on a value the loop carries from one iteration to the next
	// without reading memory, such as a spin count. It ends, but after a
	// number of iterations, not a time.
	WaitCounted

	// WaitLocal is a hardware barrier inside one CTA, such as BAR.SYNC or
	// DEPBAR, which cannot wait on a peer.
	WaitLocal
)

func (c WaitClass) String() string {
	switch c {
	case WaitUnbounded:
		return "unbounded"
	case WaitBoundedNoCause:
		return "bounded-no-cause"
	case WaitBounded:
		return "bounded"
	case WaitCounted:
		return "counted"
	case WaitLocal:
		return "local"
	}
	return "unclassified"
}

// A Wait is one device-side wait in a function: a wait loop, or a hardware
// barrier instruction.
type Wait struct {
	Function string
	Address  uint64 // the loop header's first instruction, or the barrier
	Class    WaitClass
	Reason   string // why the wait has its class, for a reader to check

	Loads  []uint64 // in-loop loads an exit condition depends on
	Timers []uint64 // in-loop %globaltimer reads a deadline exit depends on
	Causes []uint64 // stores on a deadline exit's path, before it leaves
}

// Waits returns the device-side waits of g, ordered by address.
//
// A wait loop is a natural loop ([CFG.Loops]) with an exit whose condition
// depends on a load inside the loop from an address the loop does not also
// store to (compared as operand text), or on an mbarrier try-wait. The
// dependence is followed through the registers each instruction defines and
// uses, from the exit's predicate back to definitions inside the loop. A
// definition outside the loop is loop-invariant and ends the search.
//
// A wait loop is bounded when some exit's condition also depends on a read
// of %globaltimer inside the loop (CS2R, S2R or S2UR of SR_GLOBALTIMERLO or
// SR_GLOBALTIMERHI), and has a cause code when a path from that exit stores
// to memory before it leaves the function. An exit through a predicated
// EXIT, RET or KILL inside the loop leaves at once, so it stores nothing.
// Without a deadline, a wait loop with an exit that reads no memory and
// depends on a definition inside the loop that depends on itself across
// iterations, such as a spin counter, is [WaitCounted].
//
// The analysis refuses to guess. A dependence through an opcode outside
// the covered subset ([Classify]), an mbarrier try-wait without a deadline
// (whose producer may be in the same CTA or not), a call inside an
// unbounded loop, or a loop in a function whose graph is degenerate or
// irreducible is unclassified. A loop that reads no memory and calls
// nothing is not a wait and is not reported.
//
// BAR (other than BAR.ARV and BAR.RED, which do not wait) and DEPBAR are
// reported as [WaitLocal], one per instruction.
func (g *CFG) Waits() []Wait {
	var waits []Wait
	for _, b := range g.Blocks {
		for _, inst := range b.Instructions {
			if localBarrier(inst.Opcode) {
				waits = append(waits, Wait{Function: g.Function, Address: inst.Address, Class: WaitLocal, Reason: inst.Opcode})
			}
		}
	}
	loops := g.Loops()
	if g.IsDegenerate || !g.Reducible() {
		reason := "graph is irreducible"
		if g.IsDegenerate {
			reason = "graph is degenerate: it has an indirect branch"
		}
		for _, l := range loops {
			if loopReads(g, l) {
				waits = append(waits, Wait{Function: g.Function, Address: g.Blocks[l.Header].Start, Reason: reason})
			}
		}
		if len(loops) == 0 {
			waits = append(waits, Wait{Function: g.Function, Address: g.Blocks[0].Start, Reason: reason})
		}
	} else {
		for _, l := range loops {
			if w, ok := g.waitLoop(l); ok {
				waits = append(waits, w)
			}
		}
	}
	slices.SortFunc(waits, func(a, b Wait) int { return cmp.Compare(a.Address, b.Address) })
	return waits
}

// localBarrier reports whether opcode waits on other threads of its own CTA
// or on its own outstanding operations.
func localBarrier(opcode string) bool {
	switch op := strings.ToUpper(opcode); BaseOpcode(op) {
	case "BAR":
		return !strings.HasPrefix(op, "BAR.ARV") && !strings.HasPrefix(op, "BAR.RED")
	case "DEPBAR":
		return true
	}
	return false
}

// loopReads reports whether loop l reads memory, waits on an mbarrier or
// calls a subroutine.
func loopReads(g *CFG, l Loop) bool {
	for _, b := range l.Blocks {
		for _, inst := range g.Blocks[b].Instructions {
			base := BaseOpcode(inst.Opcode)
			if c, ok := Classify(inst.Opcode); ok && c.Loads && base != "LDC" && base != "LDCU" || base == "CALL" || base == "SYNCS" {
				return true
			}
		}
	}
	return false
}

// A site is one instruction of a CFG: block and index.
type site struct{ block, index int }

// exitSources is what one loop exit's condition depends on.
type exitSources struct {
	loads, timers, mbarriers []site
	carried                  bool   // some definition depends on itself across iterations
	unknown                  string // first opcode the search could not see through
	leaves                   bool   // the exit leaves the function at once
	to                       int    // the block the exit enters, if it does not leave
}

func (g *CFG) waitLoop(l Loop) (Wait, bool) {
	if !loopReads(g, l) {
		return Wait{}, false
	}
	w := Wait{Function: g.Function, Address: g.Blocks[l.Header].Start}
	in := make(map[int]bool, len(l.Blocks))
	for _, b := range l.Blocks {
		in[b] = true
	}
	stored := make(map[string]bool)
	calls := false
	for _, b := range l.Blocks {
		for _, inst := range g.Blocks[b].Instructions {
			c, _ := Classify(inst.Opcode)
			if c.Stores {
				if tok, ok := memoryOperand(inst); ok {
					stored[tok] = true
				}
			}
			calls = calls || BaseOpcode(inst.Opcode) == "CALL"
		}
	}
	var exits []exitSources
	for _, b := range l.Blocks {
		blk := g.Blocks[b]
		last := len(blk.Instructions) - 1
		inst := blk.Instructions[last]
		base := BaseOpcode(inst.Opcode)
		always, never := guard(inst.Predicate)
		var targets []int
		leaves := false
		switch {
		case (base == "EXIT" || base == "RET" || base == "KILL") && !always && !never:
			leaves = true
		default:
			for _, s := range g.Successors(b) {
				if !in[s] {
					targets = append(targets, s)
				}
			}
		}
		if !leaves && len(targets) == 0 {
			continue
		}
		var preds []Register
		if p, ok := parseRegister(strings.TrimPrefix(strings.TrimSpace(inst.Predicate), "@")); ok && !p.Sink() {
			preds = append(preds, p)
		}
		if base == "BRA" || base == "JMP" {
			if ops := splitOperands(inst.Operands); len(ops) > 1 {
				if p, ok := parseRegister(ops[0]); ok && !p.Sink() {
					preds = append(preds, p)
				}
			}
		}
		src := g.sources(in, site{b, last}, preds, stored)
		src.leaves = leaves
		if leaves {
			exits = append(exits, src)
		}
		for _, t := range targets {
			src.to = t
			exits = append(exits, src)
		}
	}
	var unknown string
	isWait, mbarrier, counted := false, false, false
	for _, e := range exits {
		counted = counted || e.carried && len(e.loads)+len(e.timers)+len(e.mbarriers) == 0 && e.unknown == ""
		isWait = isWait || len(e.loads) > 0
		mbarrier = mbarrier || len(e.mbarriers) > 0
		if unknown == "" {
			unknown = e.unknown
		}
		for _, s := range e.loads {
			w.Loads = append(w.Loads, g.Blocks[s.block].Instructions[s.index].Address)
		}
	}
	if !isWait && !mbarrier {
		if unknown == "" && !calls {
			return Wait{}, false
		}
		if unknown != "" {
			w.Reason = fmt.Sprintf("an exit condition depends on %s, outside the covered subset", unknown)
		} else {
			w.Reason = "the loop calls a subroutine"
		}
		return w, true
	}
	for _, e := range exits {
		if len(e.timers) == 0 {
			continue
		}
		for _, s := range e.timers {
			w.Timers = append(w.Timers, g.Blocks[s.block].Instructions[s.index].Address)
		}
		if !e.leaves {
			w.Causes = append(w.Causes, g.exitStores(in, e.to)...)
		}
	}
	w.Loads, w.Timers, w.Causes = sortedUnique(w.Loads), sortedUnique(w.Timers), sortedUnique(w.Causes)
	switch {
	case len(w.Timers) > 0 && len(w.Causes) > 0:
		w.Class, w.Reason = WaitBounded, "a deadline exit stores before it leaves"
	case len(w.Timers) > 0:
		w.Class, w.Reason = WaitBoundedNoCause, "no deadline exit stores before it leaves"
	case counted:
		w.Class, w.Reason = WaitCounted, "no deadline found, but an exit depends on a value the loop carries, such as a spin count"
	case unknown != "":
		w.Reason = fmt.Sprintf("no deadline found, and an exit condition depends on %s, outside the covered subset", unknown)
	case calls:
		w.Reason = "no deadline found, and the loop calls a subroutine"
	case !isWait:
		w.Reason = "mbarrier try-wait without a deadline; its producer is not visible in SASS"
	default:
		w.Class, w.Reason = WaitUnbounded, "no exit condition depends on a %globaltimer read inside the loop"
	}
	return w, true
}

// sources follows the registers regs, used by the instruction at at, back
// through their definitions inside the loop in, and returns the loads,
// timer reads and mbarrier waits they depend on, and whether some
// definition depends on itself, as a counter does through the back edge.
func (g *CFG) sources(in map[int]bool, at site, regs []Register, stored map[string]bool) exitSources {
	var src exitSources
	type item struct {
		at  site
		reg Register
	}
	seen := make(map[item]bool)
	defSeen := make(map[site]bool)
	deps := make(map[site][]site) // each definition to those of its uses
	work := make([]item, 0, len(regs))
	for _, r := range regs {
		work = append(work, item{at, r})
	}
	for len(work) > 0 {
		it := work[len(work)-1]
		work = work[:len(work)-1]
		if seen[it] {
			continue
		}
		seen[it] = true
		defs, unknown := g.reachingDefs(in, it.at, it.reg)
		if unknown != "" && src.unknown == "" {
			src.unknown = unknown
		}
		deps[it.at] = append(deps[it.at], defs...)
		for _, d := range defs {
			if defSeen[d] {
				continue
			}
			defSeen[d] = true
			inst := g.Blocks[d.block].Instructions[d.index]
			base := BaseOpcode(inst.Opcode)
			switch {
			case globalTimerRead(inst):
				src.timers = append(src.timers, d)
				continue
			case base == "SYNCS":
				src.mbarriers = append(src.mbarriers, d)
				continue
			}
			c, ok := Classify(inst.Opcode)
			if c.Loads && base != "LDC" && base != "LDCU" {
				if tok, ok := memoryOperand(inst); !ok || !stored[tok] {
					src.loads = append(src.loads, d)
				}
				continue
			}
			_, uses, ok := DefsUses(inst)
			if !ok {
				if src.unknown == "" {
					src.unknown = inst.Opcode
				}
				continue
			}
			for _, u := range uses {
				work = append(work, item{d, u})
			}
		}
	}
	src.carried = cyclic(deps)
	return src
}

// cyclic reports whether the graph deps has a cycle.
func cyclic(deps map[site][]site) bool {
	const (
		unseen = iota
		active
		done
	)
	state := make(map[site]int)
	var visit func(site) bool
	visit = func(s site) bool {
		state[s] = active
		for _, t := range deps[s] {
			switch state[t] {
			case active:
				return true
			case unseen:
				if visit(t) {
					return true
				}
			}
		}
		state[s] = done
		return false
	}
	for s := range deps {
		if state[s] == unseen && visit(s) {
			return true
		}
	}
	return false
}

// reachingDefs returns the definitions of r inside the loop in that reach
// the instruction at at without passing through another definition. A
// predicated definition does not stop the search. It also returns the
// first opcode on the way whose definitions it cannot see.
func (g *CFG) reachingDefs(in map[int]bool, at site, r Register) ([]site, string) {
	var defs []site
	var unknown string
	visited := make(map[int]bool)
	var walk func(b, from int)
	walk = func(b, from int) {
		insts := g.Blocks[b].Instructions
		for i := from - 1; i >= 0; i-- {
			d, known := defines(insts[i], r)
			if !known {
				if unknown == "" {
					unknown = insts[i].Opcode
				}
				return
			}
			if d {
				defs = append(defs, site{b, i})
				if always, _ := guard(insts[i].Predicate); always {
					return
				}
			}
		}
		for _, e := range g.Edges {
			if e.To != b || !in[e.From] || visited[e.From] {
				continue
			}
			visited[e.From] = true
			walk(e.From, len(g.Blocks[e.From].Instructions))
		}
	}
	walk(at.block, at.index)
	return defs, unknown
}

// defines reports whether inst writes r, and false for known if inst's
// opcode is outside the covered subset. A 64-bit destination, such as that
// of CS2R or LDG.E.64, also writes the register after it, and a 128-bit one
// the three after it.
func defines(inst Instruction, r Register) (d, known bool) {
	if globalTimerRead(inst) {
		ops := splitOperands(inst.Operands)
		if len(ops) == 0 {
			return false, false
		}
		dst, ok := parseRegister(ops[0])
		if !ok {
			return false, false
		}
		n := 1
		if BaseOpcode(inst.Opcode) == "CS2R" && !strings.Contains(inst.Opcode, ".32") {
			n = 2
		}
		return dst.Class == r.Class && r.Num >= dst.Num && r.Num < dst.Num+n, true
	}
	if BaseOpcode(inst.Opcode) == "SYNCS" {
		ops := splitOperands(inst.Operands)
		if len(ops) > 0 {
			if dst, ok := parseRegister(ops[0]); ok {
				return dst == r, true
			}
		}
		return false, false
	}
	defs, _, ok := DefsUses(inst)
	if !ok {
		return false, false
	}
	n := 1
	switch {
	case strings.Contains(inst.Opcode, ".128"):
		n = 4
	case strings.Contains(inst.Opcode, ".64"):
		n = 2
	}
	for _, def := range defs {
		w := 1
		if def.Class == GPR || def.Class == UGPR {
			w = n
		}
		if def.Class == r.Class && r.Num >= def.Num && r.Num < def.Num+w {
			return true, true
		}
	}
	return false, true
}

// globalTimerRead reports whether inst reads %globaltimer.
func globalTimerRead(inst Instruction) bool {
	switch BaseOpcode(inst.Opcode) {
	case "CS2R", "S2R", "S2UR":
		return strings.Contains(inst.Operands, "SR_GLOBALTIMER")
	}
	return false
}

// memoryOperand returns inst's bracketed memory operand, as text.
func memoryOperand(inst Instruction) (string, bool) {
	for _, tok := range splitOperands(inst.Operands) {
		if i := strings.IndexByte(tok, '['); i >= 0 {
			return tok[i:], true
		}
	}
	return "", false
}

// exitStores returns the stores on the paths from block b that stay
// outside the loop in, which end at an EXIT, RET or KILL or on reentering
// the loop.
func (g *CFG) exitStores(in map[int]bool, b int) []uint64 {
	var out []uint64
	seen := make(map[int]bool)
	work := []int{b}
	for len(work) > 0 {
		b := work[len(work)-1]
		work = work[:len(work)-1]
		if seen[b] || in[b] {
			continue
		}
		seen[b] = true
		for _, inst := range g.Blocks[b].Instructions {
			if c, ok := Classify(inst.Opcode); ok && c.Stores {
				out = append(out, inst.Address)
			}
		}
		work = append(work, g.Successors(b)...)
	}
	return out
}

func sortedUnique(s []uint64) []uint64 {
	slices.Sort(s)
	return slices.Compact(s)
}

// A WaitError lists the unbounded and unclassified waits [CheckWaits]
// found.
type WaitError struct {
	Waits []Wait
}

func (e *WaitError) Error() string {
	var b strings.Builder
	fmt.Fprintf(&b, "%d unbounded or unclassified waits", len(e.Waits))
	for i, w := range e.Waits {
		if i == 3 {
			fmt.Fprintf(&b, "; and %d more", len(e.Waits)-i)
			break
		}
		fmt.Fprintf(&b, "; %s %#x %s: %s", w.Function, w.Address, w.Class, w.Reason)
	}
	return b.String()
}

// CheckWaits returns a [*WaitError] if any function of d has an unbounded
// or unclassified wait, or a control flow graph that cannot be built, so
// that a loader can refuse a module whose kernels could hang on a dead
// peer.
func CheckWaits(d *Disassembly) error {
	var bad []Wait
	for _, fn := range d.Functions {
		g, err := NewCFG(fn)
		if err != nil {
			bad = append(bad, Wait{Function: fn.Name, Reason: err.Error()})
			continue
		}
		for _, w := range g.Waits() {
			if w.Class == WaitUnbounded || w.Class == WaitUnclassified {
				bad = append(bad, w)
			}
		}
	}
	if len(bad) > 0 {
		return &WaitError{bad}
	}
	return nil
}

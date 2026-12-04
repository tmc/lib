package ptxhazard

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// PTX ISA 9.5 §§9.7.15.16.12 (mbarrier.init), 9.7.15.15 (elect.sync).
// Lane zero and an elected lane identify one thread per participating warp.
// Treating these guards as sufficient assumes one warp initializes each object.
// Likewise, tid.x == 0 assumes a one-dimensional block.
func checkInit(c *ptxCheck) {
	if !slices.ContainsFunc(c.ins, isBarrierInit) {
		return
	}
	// A leader fact says that a register holds value in exactly one
	// thread. If binary is set, every other thread holds other. A
	// predicate is binary: value 1 if true selects the thread, 0 if false does.
	type leader struct {
		value, other int64
		binary       bool
	}
	pred := func(v int64) leader { return leader{v, 1 - v, true} }
	type facts struct {
		single bool
		leader map[string]leader
		known  map[string]int64 // registers holding one value in every thread
	}
	clone := func(s *facts) *facts { return &facts{s.single, maps.Clone(s.leader), maps.Clone(s.known)} }
	merge := func(d, s *facts) bool {
		changed := d.single && !s.single
		d.single = d.single && s.single
		for k, v := range d.leader {
			if w, ok := s.leader[k]; !ok || w != v {
				delete(d.leader, k)
				changed = true
			}
		}
		for k, v := range d.known {
			if w, ok := s.known[k]; !ok || w != v {
				delete(d.known, k)
				changed = true
			}
		}
		return changed
	}
	// selects reports whether a guard holds in exactly the leader (1),
	// in every other thread (0), or is unknown (-1).
	selects := func(s *facts, g *ptxast.Guard) int {
		l, ok := s.leader[g.Pred]
		if !ok {
			return -1
		}
		if (l.value == 1) != g.Neg {
			return 1
		}
		return 0
	}
	// A guarded mov of an immediate over a known value records whether
	// the guard held. cute::elect_one_sync lowers to "@p mov.s32 r, 1"
	// over r = 0, and the caller then tests r. Both outcomes of the guard
	// produce the same fact, so it survives the join.
	flag := func(s *facts, in *ptxast.Instr) (string, leader, bool) {
		if in.Guard == nil || in.Mnemonic != "mov" || len(in.Args) != 2 {
			return "", leader{}, false
		}
		reg, ok := in.Args[0].(*ptxast.Reg)
		if !ok {
			return "", leader{}, false
		}
		before, ok := s.known[reg.Name]
		after, isImm := immValue(in.Args[1])
		if !ok || !isImm || before == after {
			return "", leader{}, false
		}
		switch selects(s, in.Guard) {
		case 1:
			return reg.Name, leader{after, before, true}, true
		case 0:
			return reg.Name, leader{before, after, true}, true
		}
		return "", leader{}, false
	}
	guarded := map[*ptxast.Guard]*ptxast.Instr{}
	for _, in := range c.ins {
		if in.Guard != nil {
			guarded[in.Guard] = in
		}
	}
	assume := func(s *facts, g *ptxast.Guard, executed bool) {
		if l, ok := s.leader[g.Pred]; ok && (l.value == 1) == (executed != g.Neg) {
			s.single = true
		}
		if executed {
			return
		}
		if name, l, ok := flag(s, guarded[g]); ok {
			delete(s.known, name)
			s.leader[name] = l
		}
	}
	step := func(s *facts, pc int, in *ptxast.Instr) {
		if isBarrierInit(in) && !s.single {
			c.report(pc, ruleInit, "mbarrier.init can execute without a recognized single-thread guard")
		}
		if len(in.Args) == 0 {
			return
		}
		source := func(x ptxast.Operand) (leader, bool) {
			key := ptxast.FormatOperand(x)
			if key == "%laneid" || key == "%tid.x" {
				return leader{}, true
			}
			l, ok := s.leader[key]
			return l, ok
		}
		isPred := func(x ptxast.Operand, v int64) bool {
			l, ok := source(x)
			return ok && l.binary && l == pred(v)
		}
		var out leader
		found := false
		known, isKnown := int64(0), false
		_, l, isFlag := flag(s, in)
		switch {
		case isFlag:
			out, found = l, true
		case in.Mnemonic == "mov" && len(in.Args) == 2 && in.Guard == nil:
			out, found = source(in.Args[1])
			if known, isKnown = immValue(in.Args[1]); !isKnown {
				known, isKnown = s.known[ptxast.FormatOperand(in.Args[1])]
			}
		case in.Mnemonic == "not" && in.HasMod("pred") && len(in.Args) == 2:
			if l, ok := source(in.Args[1]); ok && l.binary {
				out, found = pred(1-l.value), true
			}
		case in.Mnemonic == "or" && in.HasMod("pred") && len(in.Args) == 3:
			// If either false input identifies a leader, a false OR does too.
			if isPred(in.Args[1], 0) || isPred(in.Args[2], 0) {
				out, found = pred(0), true
			}
		case in.Mnemonic == "and" && in.HasMod("pred") && len(in.Args) == 3:
			if isPred(in.Args[1], 1) || isPred(in.Args[2], 1) {
				out, found = pred(1), true
			}
		case in.Mnemonic == "and" && len(in.Args) == 3 && in.HasMod("b32"):
			// tid.x & 31 is a lane index for a 1-D CTA.
			if l, ok := source(in.Args[1]); ok && l == (leader{}) && barrierImm(in.Args[2], 31) {
				out, found = leader{}, true
			}
		case in.Mnemonic == "setp" && len(in.Args) == 3 && (in.HasMod("eq") || in.HasMod("ne")) && (in.HasMod("b32") || in.HasMod("s32") || in.HasMod("u32")):
			for _, ops := range [][2]ptxast.Operand{{in.Args[1], in.Args[2]}, {in.Args[2], in.Args[1]}} {
				l, ok := source(ops[0])
				k, isImm := immValue(ops[1])
				if !ok || !isImm {
					continue
				}
				// eq selects the leader if k is its value, and every
				// other thread if k is the value they all hold.
				eq := int64(-1)
				switch {
				case k == l.value:
					eq = 1
				case l.binary && k == l.other:
					eq = 0
				}
				if eq < 0 {
					continue
				}
				if in.HasMod("ne") {
					eq = 1 - eq
				}
				out, found = pred(eq), true
				break
			}
		case in.Mnemonic == "selp" && len(in.Args) == 4:
			a, okA := immValue(in.Args[1])
			b, okB := immValue(in.Args[2])
			if p, ok := source(in.Args[3]); ok && p.binary && okA && okB && a != b {
				if p.value == 1 {
					out, found = leader{a, b, true}, true
				} else {
					out, found = leader{b, a, true}, true
				}
			}
		}
		barrierDefs(in, func(name string) {
			delete(s.leader, name)
			delete(s.known, name)
		})
		dst := in.Args[0]
		if pair, ok := dst.(*ptxast.Pair); ok {
			if in.Mnemonic == "elect" && in.HasMod("sync") {
				s.leader[ptxast.FormatOperand(pair.B)] = pred(1)
			} else if in.Mnemonic == "setp" && found {
				s.leader[ptxast.FormatOperand(pair.B)] = pred(1 - out.value)
			}
			dst = pair.A
		}
		if reg, ok := dst.(*ptxast.Reg); ok {
			if found {
				s.leader[reg.Name] = out
			}
			if isKnown {
				s.known[reg.Name] = known
			}
		}
	}
	flow(c, &facts{leader: map[string]leader{}, known: map[string]int64{}}, clone, merge, assume, step, nil)
}

func isBarrierInit(in *ptxast.Instr) bool {
	return in.Mnemonic == "mbarrier" && in.HasMod("init")
}

func barrierImm(x ptxast.Operand, want int64) bool {
	n, ok := immValue(x)
	return ok && n == want
}

func immValue(x ptxast.Operand) (int64, bool) {
	lit, ok := x.(*ptxast.Imm)
	if !ok {
		return 0, false
	}
	return lit.Int()
}

// barrierDefs visits possible register destinations of instructions that can
// change a tracked address or predicate. Memory destinations are never defs.
func barrierDefs(in *ptxast.Instr, visit func(string)) {
	if len(in.Args) == 0 {
		return
	}
	switch in.Mnemonic {
	case "st", "red", "bra", "brx", "ret", "exit", "barrier", "fence", "membar", "nanosleep", "prefetch", "prefetchu":
		return
	}
	switch x := in.Args[0].(type) {
	case *ptxast.Reg, *ptxast.Pair, *ptxast.Vec, *ptxast.List:
		ptxast.Regs(x, func(r *ptxast.Reg) { visit(r.Name) })
	}
}

// PTX ISA 9.5 §§9.7.15.16.6–8, 9.7.15.16.15–16 and 9.7.15.16.19.
// Track each expect site separately. A path can debit the same barrier
// explicitly or through a bulk copy. A wait proves completion only on the
// edge where its result is true. The epoch token must match when present.
// A parity wait uses the statically known phase if available. Dynamic parity, multicast
// participation and contributions from other threads are outside the model.
func checkExpect(c *ptxCheck) {
	c.singleDefs()
	for pc, in := range c.ins {
		if in.Mnemonic != "mbarrier" || !in.HasMod("arrive") || !in.HasMod("expect_tx") || len(in.Args) < 3 {
			continue
		}
		addr, ok := in.Args[1].(*ptxast.Addr)
		if !ok || barrierImm(in.Args[2], 0) {
			continue
		}
		checkExpectSite(c, pc, addr)
	}
}

func checkExpectSite(c *ptxCheck, site int, addr *ptxast.Addr) {
	expect := c.ins[site]
	key, roots := c.barrierKey(addr)
	token := ptxast.FormatOperand(expect.Args[0])
	bytes := ""
	if r, ok := expect.Args[2].(*ptxast.Reg); ok {
		bytes = r.Name
	}
	// With unknown byte counts, a matching transaction is evidence of
	// completion. For known counts, sum literal contributions up to the
	// expectation. Several expect sites can share a completion; the pass
	// does not reconcile total bytes across sites or loop iterations.
	count := int64(1)
	lit, knownCount := expect.Args[2].(*ptxast.Imm)
	if knownCount {
		if n, ok := lit.Int(); ok && n > 0 && n < 1<<20 {
			count = n
		}
	}
	type state struct {
		credit, debt        int64 // earlier completion, or outstanding expectation
		owed                bool  // another expectation on the barrier awaits a completion
		noBytes             bool  // the byte count register holds zero on this path
		addrLost, tokenLost bool
		wait                string // predicate whose true edge observes this phase
		phase, expectPhase  int    // 1 for even, 2 for odd, 0 for unknown
	}
	clone := func(s *state) *state { v := *s; return &v }
	merge := func(d, s *state) bool {
		old := *d
		d.credit = min(d.credit, s.credit)
		d.owed = d.owed || s.owed
		d.noBytes = d.noBytes && s.noBytes
		if d.phase != s.phase {
			d.phase = 0
		}
		if s.debt != 0 {
			if d.debt == 0 {
				d.addrLost, d.tokenLost, d.wait, d.expectPhase = s.addrLost, s.tokenLost, s.wait, s.expectPhase
			} else {
				if d.expectPhase != s.expectPhase {
					d.expectPhase = 0
				}
				d.addrLost = d.addrLost || s.addrLost
				d.tokenLost = d.tokenLost || s.tokenLost
				if d.wait != s.wait {
					d.wait = ""
				}
			}
			d.debt = max(d.debt, s.debt)
		}
		return *d != old
	}
	assume := func(s *state, g *ptxast.Guard, executed bool) {
		if s.wait == g.Pred && executed != g.Neg {
			s.debt, s.wait = 0, ""
			if s.expectPhase != 0 {
				s.phase = 3 - s.expectPhase
			}
		}
	}
	step := func(s *state, pc int, in *ptxast.Instr) {
		barrierDefs(in, func(name string) {
			if slices.Contains(roots, name) {
				s.credit, s.phase, s.addrLost = 0, 0, true
			}
			if name == token {
				s.tokenLost = true
			}
			if name == s.wait {
				s.wait = ""
			}
			if name == bytes {
				// DeepGEMM sets the count to zero on the path that
				// issues no copy; that arrive expects nothing.
				n, ok := immValue(in.Args[len(in.Args)-1])
				s.noBytes = in.Mnemonic == "mov" && ok && n == 0
			}
		})
		if pc == site && s.noBytes {
			s.credit, s.owed, s.phase = 0, false, 0
			return
		}
		if pc == site {
			s.expectPhase, s.phase = s.phase, 0
			s.debt = max(s.debt, count-s.credit)
			s.credit, s.addrLost, s.tokenLost, s.wait, s.owed = 0, false, false, "", false
			return
		}
		if x, n := barrierCompletion(in); x != nil && c.sameBarrier(x, key) {
			q := count
			if n != nil {
				if v, ok := n.(*ptxast.Imm); ok {
					if size, ok := v.Int(); ok && (knownCount || size == 0) {
						q = max(0, min(size, count))
					}
				}
			}
			// A completion first pays an earlier expectation that
			// is still owed: it belongs to that phase, not a later one.
			switch {
			case s.debt > 0 && !s.addrLost:
				s.debt = max(0, s.debt-q)
			case s.owed:
				s.owed = false
			default:
				s.credit = min(count, s.credit+q)
			}
			return
		}
		if in.Mnemonic != "mbarrier" {
			return
		}
		for j, x := range in.Args {
			if _, ok := x.(*ptxast.Addr); !ok || !c.sameBarrier(x, key) {
				continue
			}
			// Another expectation is paid by completions issued
			// before it, as when a TMA precedes its arrive.expect_tx.
			s.owed = in.HasMod("expect_tx") && s.credit == 0
			s.credit = 0 // no carry through another operation on this phase
			switch {
			case in.HasMod("init"):
				s.phase = 1
			case in.HasMod("arrive"), in.HasMod("arrive_drop"), in.HasMod("inval"):
				s.phase = 0
			case s.debt != 0 && !s.addrLost && j+1 < len(in.Args) && (in.HasMod("try_wait") || in.HasMod("test_wait")):
				stateArg := in.Args[j+1]
				if in.HasMod("parity") {
					if s.expectPhase != 0 && barrierImm(stateArg, int64(2-s.expectPhase)) {
						break
					}
				} else if s.tokenLost || token == "_" || ptxast.FormatOperand(stateArg) != token {
					break
				}
				dst := in.Args[0]
				if p, ok := dst.(*ptxast.Pair); ok {
					dst = p.A
				}
				s.wait = ptxast.FormatOperand(dst)
			}
			break
		}
	}
	end := func(s *state, pc int) {
		if s.debt > 0 {
			c.report(site, ruleExpect, "mbarrier.arrive.expect_tx can reach exit without a matching transaction completion or successful phase wait")
		}
	}
	flow(c, new(state), clone, merge, assume, step, end)
}

// singleDefs records the defining instruction of each register written
// exactly once in the function.
func (c *ptxCheck) singleDefs() {
	if c.def != nil {
		return
	}
	c.def = make(map[string]*ptxast.Instr)
	seen := make(map[string]int)
	for _, in := range c.ins {
		barrierDefs(in, func(name string) {
			seen[name]++
			c.def[name] = in
		})
	}
	for name, n := range seen {
		if n != 1 {
			delete(c.def, name)
		}
	}
}

// barrierKey spells a barrier address as a sorted sum of root operands
// plus a byte offset. It expands registers written once by a mov or an
// add: CuTe computes the expect_tx operand as [%r16+16] and the TMA
// operand as [%r17] with %r17 = %r16 + 16, and nvcc may compute the same
// sum twice in different registers. A redefinition of any root register
// invalidates the key.
func (c *ptxCheck) barrierKey(addr *ptxast.Addr) (key string, roots []string) {
	off := addr.Offset
	var terms []string
	var expand func(x ptxast.Operand, depth int)
	expand = func(x ptxast.Operand, depth int) {
		if n, ok := immValue(x); ok {
			off += n
			return
		}
		r, ok := x.(*ptxast.Reg)
		var in *ptxast.Instr
		if ok && depth < 16 {
			in = c.def[r.Name]
		}
		switch {
		case in == nil || in.Guard != nil:
		case in.Mnemonic == "mov" && len(in.Args) == 2:
			if _, ok := in.Args[1].(*ptxast.Reg); ok {
				expand(in.Args[1], depth+1)
				return
			}
		case in.Mnemonic == "add" && len(in.Args) == 3 && !in.HasMod("cc") && !in.HasMod("sat"):
			expand(in.Args[1], depth+1)
			expand(in.Args[2], depth+1)
			return
		}
		terms = append(terms, ptxast.FormatOperand(x))
		if ok {
			roots = append(roots, r.Name)
		}
	}
	expand(addr.Base, 0)
	slices.Sort(terms)
	return fmt.Sprintf("[%s%+d]", strings.Join(terms, "+"), off), roots
}

func (c *ptxCheck) sameBarrier(x ptxast.Operand, key string) bool {
	addr, ok := x.(*ptxast.Addr)
	if !ok {
		return false
	}
	k, _ := c.barrierKey(addr)
	return k == key
}

// bulk copy, tensor copy and bulk reduction have different mbar operands.
// PTX ISA 9.5 §§9.7.10.28.4.1–2 and 9.7.10.28.5.3.
func barrierCompletion(in *ptxast.Instr) (addr, count ptxast.Operand) {
	if in.Mnemonic == "mbarrier" && in.HasMod("complete_tx") && len(in.Args) >= 2 {
		return in.Args[0], in.Args[1]
	}
	if in.Mnemonic != "cp" || !in.HasMod("bulk") || !in.HasMod("mbarrier::complete_tx::bytes") {
		return nil, nil
	}
	if in.HasMod("tensor") && len(in.Args) >= 3 {
		return in.Args[2], nil
	}
	j := 3
	if in.HasMod("ignore_oob") {
		j = 5
	}
	if len(in.Args) > j {
		return in.Args[j], in.Args[2]
	}
	return nil, nil
}

// PTX ISA 9.5 §9.7.15.3. Track the outstanding arrive site, or -1 when
// no arrive is pending. At a join, either predecessor can reach the wait.
func checkCluster(c *ptxCheck) {
	cluster := func(in *ptxast.Instr) bool { return in.Mnemonic == "barrier" && in.HasMod("cluster") }
	if !slices.ContainsFunc(c.ins, cluster) {
		return
	}
	type sites map[int]bool
	merge := func(d, s sites) bool {
		n := len(d)
		maps.Copy(d, s)
		return len(d) != n
	}
	step := func(s sites, pc int, in *ptxast.Instr) {
		if !cluster(in) {
			return
		}
		switch {
		case in.HasMod("arrive"):
			if len(s) > 1 || !s[-1] {
				c.report(pc, ruleCluster, "barrier.cluster.arrive can follow an arrival without an intervening wait")
			}
			clear(s)
			s[pc] = true
		case in.HasMod("wait"):
			if s[-1] {
				c.report(pc, ruleCluster, "barrier.cluster.wait can execute without a matching arrival")
			}
			clear(s)
			s[-1] = true
		}
	}
	end := func(s sites, pc int) {
		for origin := range s {
			if origin >= 0 {
				c.report(origin, ruleCluster, "barrier.cluster.arrive can reach exit without a matching wait")
			}
		}
	}
	flow(c, sites{-1: true}, maps.Clone[sites], merge, nil, step, end)
}

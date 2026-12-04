package ptxhazard

import (
	"maps"
	"slices"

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
	type facts struct {
		single bool
		// The value selecting one thread: zero for a thread/lane index,
		// one for a positive leader predicate, zero for its complement.
		leader map[string]int
	}
	clone := func(s *facts) *facts { return &facts{s.single, maps.Clone(s.leader)} }
	merge := func(d, s *facts) bool {
		changed := d.single && !s.single
		d.single = d.single && s.single
		for k, v := range d.leader {
			if w, ok := s.leader[k]; !ok || w != v {
				delete(d.leader, k)
				changed = true
			}
		}
		return changed
	}
	assume := func(s *facts, g *ptxast.Guard, executed bool) {
		if value, ok := s.leader[g.Pred]; ok && (value == 1) == (executed != g.Neg) {
			s.single = true
		}
	}
	step := func(s *facts, pc int, in *ptxast.Instr) {
		if isBarrierInit(in) && !s.single {
			c.report(pc, ruleInit, "mbarrier.init can execute without a recognized single-thread guard")
		}
		if len(in.Args) == 0 {
			return
		}
		value := -1
		source := func(x ptxast.Operand) int {
			key := ptxast.FormatOperand(x)
			if key == "%laneid" || key == "%tid.x" {
				return 0
			}
			if v, ok := s.leader[key]; ok {
				return v
			}
			return -1
		}
		switch {
		case in.Mnemonic == "mov" && len(in.Args) == 2:
			value = source(in.Args[1])
		case in.Mnemonic == "not" && in.HasMod("pred") && len(in.Args) == 2:
			if v := source(in.Args[1]); v >= 0 {
				value = 1 - v
			}
		case in.Mnemonic == "or" && in.HasMod("pred") && len(in.Args) == 3:
			// If either false input identifies a leader, a false OR does too.
			if source(in.Args[1]) == 0 || source(in.Args[2]) == 0 {
				value = 0
			}
		case in.Mnemonic == "and" && in.HasMod("pred") && len(in.Args) == 3:
			if source(in.Args[1]) == 1 || source(in.Args[2]) == 1 {
				value = 1
			}
		case in.Mnemonic == "and" && len(in.Args) == 3 && in.HasMod("b32"):
			// tid.x & 31 is a lane index for a 1-D CTA.
			if source(in.Args[1]) == 0 && barrierImm(in.Args[2], 31) {
				value = 0
			}
		case in.Mnemonic == "setp" && len(in.Args) == 3 && (in.HasMod("eq") || in.HasMod("ne")) && (in.HasMod("b32") || in.HasMod("s32") || in.HasMod("u32")):
			if source(in.Args[1]) == 0 && barrierImm(in.Args[2], 0) || source(in.Args[2]) == 0 && barrierImm(in.Args[1], 0) {
				value = 0
				if in.HasMod("eq") {
					value = 1
				}
			}
		}
		barrierDefs(in, func(name string) { delete(s.leader, name) })
		dst := in.Args[0]
		if pair, ok := dst.(*ptxast.Pair); ok {
			if in.Mnemonic == "elect" && in.HasMod("sync") {
				s.leader[ptxast.FormatOperand(pair.B)] = 1
			} else if in.Mnemonic == "setp" && value >= 0 {
				s.leader[ptxast.FormatOperand(pair.B)] = 1 - value
			}
			dst = pair.A
		}
		if reg, ok := dst.(*ptxast.Reg); ok && value >= 0 {
			s.leader[reg.Name] = value
		}
	}
	flow(c, &facts{leader: map[string]int{}}, clone, merge, assume, step, nil)
}

func isBarrierInit(in *ptxast.Instr) bool {
	return in.Mnemonic == "mbarrier" && in.HasMod("init")
}

func barrierImm(x ptxast.Operand, want int64) bool {
	lit, ok := x.(*ptxast.Imm)
	if !ok {
		return false
	}
	n, ok := lit.Int()
	return ok && n == want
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
	key := ptxast.FormatOperand(addr)
	base := ptxast.FormatOperand(addr.Base)
	token := ptxast.FormatOperand(expect.Args[0])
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
		addrLost, tokenLost bool
		wait                string // predicate whose true edge observes this phase
		phase, expectPhase  int    // 1 for even, 2 for odd, 0 for unknown
	}
	clone := func(s *state) *state { v := *s; return &v }
	merge := func(d, s *state) bool {
		old := *d
		d.credit = min(d.credit, s.credit)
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
			if name == base {
				s.credit, s.phase, s.addrLost = 0, 0, true
			}
			if name == token {
				s.tokenLost = true
			}
			if name == s.wait {
				s.wait = ""
			}
		})
		if pc == site {
			s.expectPhase, s.phase = s.phase, 0
			s.debt = max(s.debt, count-s.credit)
			s.credit, s.addrLost, s.tokenLost, s.wait = 0, false, false, ""
			return
		}
		if x, n := barrierCompletion(in); x != nil && ptxast.FormatOperand(x) == key {
			q := count
			if n != nil {
				if v, ok := n.(*ptxast.Imm); ok {
					if size, ok := v.Int(); ok && (knownCount || size == 0) {
						q = max(0, min(size, count))
					}
				}
			}
			if s.debt > 0 && !s.addrLost {
				s.debt = max(0, s.debt-q)
			} else {
				s.credit = min(count, s.credit+q)
			}
			return
		}
		if in.Mnemonic != "mbarrier" {
			return
		}
		for j, x := range in.Args {
			if _, ok := x.(*ptxast.Addr); !ok || ptxast.FormatOperand(x) != key {
				continue
			}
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

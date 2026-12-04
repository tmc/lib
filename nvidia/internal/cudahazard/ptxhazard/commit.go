package ptxhazard

import (
	"cmp"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

const ruleCommit = "tcgen05-commit"

// maxRoles bounds the thread classes checkCommit analyzes separately.
const maxRoles = 64

// checkCommit reports a tcgen05.cp that one role of threads hands to
// another without a tcgen05.commit, when the receiving role has a path
// from its wait to a release with no commit. A tcgen05.commit tracks
// MMA, copy and shift operations (PTX ISA 9.5 §9.7.18.6.2.1.1).
// Warp-specialized kernels such as DeepGEMM's sm100 MQA logits copy
// scale factors into tensor memory in one warp and signal the MMA warp
// with a plain mbarrier.arrive, so only the MMA warp's later commit
// orders the copy. If the MMA warp skips every commit, for example when
// a loop runs zero times, it can release the copy's shared source, or
// let tensor memory be deallocated, while the copy is in flight
// (DeepGEMM issue 528).
//
// Roles are classes of threads that take the same direction at every
// guard whose predicate the shared-memory evaluator decides per thread:
// comparisons of %tid.x, %laneid, or a warp index read through
// shfl.sync.idx, with constants. The block size must come from .reqntid
// or .maxntid. A guard the evaluator cannot decide splits no role.
// With more than maxRoles classes, roles split by warp only. Within a
// role, the full-warp elect.sync leader is told apart from the other
// lanes as in the other rules, but only to decide which of them commit.
//
// A thread hands off a copy when it reaches a plain mbarrier.arrive
// with a tcgen05.cp it issued and did not commit. A thread receives the
// copy when it waits on that barrier and its role never hands off on
// it. From then on it owes a commit, and the rule reports the copy when
// the thread, still owing one, arrives on an mbarrier, executes
// tcgen05.dealloc, or exits a function that deallocates. It reports
// only for a class of threads that commits on some path, which leaves
// out threads that take no part in MMA.
//
// What it cannot see:
//   - Barriers are matched by shared symbol and constant byte offset.
//     An index term such as a pipeline stage is dropped, so one stage
//     of an array matches every stage, and an index that leaves its
//     array goes unnoticed. A barrier address that is loaded,
//     loop-carried or remote (mapa) matches nothing, and its handoff
//     is not checked.
//   - Roles split by data, by calls, by elect.sync, or by predicates
//     the evaluator cannot decide are one role, and a copy handed off
//     within one role is not checked.
//   - The deallocation is not linked to the role that executes it: an
//     exit of the receiving thread counts only because the function
//     deallocates somewhere.
//   - A commit by the receiving thread is taken to order the copy. The
//     rule does not check that the receiver's MMA reads the copied
//     columns, or that the commit follows it.
//   - Scheduler invariants are unknown: a path that runs a loop zero
//     times is reported even if the host never schedules such work.
func checkCommit(c *ptxCheck) {
	if !tcgen05Target(c.module.Target()) {
		return
	}
	var copies, commits bool
	for _, in := range c.ins {
		copies = copies || isTcgen05(in, "cp")
		commits = commits || isTcgen05(in, "commit")
	}
	if !copies || !commits {
		return
	}
	n, dims := blockThreads(c.fn)
	if n == 0 {
		return
	}
	c.singleDefs()
	roles := c.roles(newSmemEval(c, n, dims), n)

	type handoff struct{ cp, arrive, role int }
	handoffs := make(map[barrierArray][]handoff)
	for r, role := range roles {
		step := func(s *commitState, pc int, in *ptxast.Instr) {
			switch {
			case s.dead:
			case isTcgen05(in, "cp"):
				s.pending[pc] = true
			case isTcgen05(in, "commit"):
				clear(s.pending)
			case isArrive(in) && len(s.pending) != 0:
				if b, ok := c.barrierArray(in); ok {
					for _, cp := range slices.Sorted(maps.Keys(s.pending)) {
						h := handoff{cp, pc, r}
						if !slices.Contains(handoffs[b], h) {
							handoffs[b] = append(handoffs[b], h)
						}
					}
				}
				clear(s.pending)
			}
		}
		flow(c, newCommitState(), cloneCommitState, mergeCommitState, role.assume, step, nil)
	}
	if len(handoffs) == 0 {
		return
	}
	deallocates := slices.ContainsFunc(c.ins, func(in *ptxast.Instr) bool { return isTcgen05(in, "dealloc") })

	type miss struct {
		pc   int // the release, deallocation or exit
		rank int
		what string
		wait map[barrierArray]int
		lane int8
	}
	// Report each copy once, preferring a release to a deallocation
	// and a deallocation to an exit.
	type finding struct {
		rank, line int
		msg        string
	}
	reported := make(map[int]finding)
	for r, role := range roles {
		var misses []miss
		var committed [3]bool // by lane class
		record := func(s *commitState, pc, rank int, what string) {
			if len(s.owed) != 0 {
				misses = append(misses, miss{pc, rank, what, maps.Clone(s.owed), s.lane})
			}
		}
		step := func(s *commitState, pc int, in *ptxast.Instr) {
			switch {
			case s.dead:
			case isWait(in):
				// The receiving role must be told apart from every
				// role that hands off on the barrier.
				b, ok := c.barrierArray(in)
				if !ok || len(handoffs[b]) == 0 || slices.ContainsFunc(handoffs[b], func(h handoff) bool { return h.role == r }) {
					break
				}
				if old, ok := s.owed[b]; !ok || pc < old {
					s.owed[b] = pc
				}
			case isTcgen05(in, "commit"):
				committed[s.lane] = true
				clear(s.owed)
			case isArrive(in):
				record(s, pc, 0, "an mbarrier.arrive")
			case isTcgen05(in, "dealloc"):
				record(s, pc, 1, "tcgen05.dealloc")
			}
		}
		end := func(s *commitState, pc int) {
			if !s.dead && deallocates {
				record(s, pc, 2, "an exit")
			}
		}
		flow(c, newCommitState(), cloneCommitState, mergeCommitState, role.assume, step, end)
		for _, m := range misses {
			// An unknown lane class may be any thread of the role.
			if !committed[m.lane] && !committed[0] && (m.lane != 0 || !committed[1] && !committed[2]) {
				continue
			}
			for b, wait := range m.wait {
				for _, h := range handoffs[b] {
					f := finding{m.rank, c.ins[m.pc].Line, fmt.Sprintf(
						"tcgen05.cp may be uncommitted at its release: the signal at line %d (%s) has no tcgen05.commit before it, and after the wait at line %d (%s) a path reaches %s at line %d with no tcgen05.commit",
						c.ins[h.arrive].Line, roles[h.role].name, c.ins[wait].Line, role.name, m.what, c.ins[m.pc].Line)}
					if old, ok := reported[h.cp]; !ok || cmp.Or(cmp.Compare(f.rank, old.rank), cmp.Compare(f.line, old.line), strings.Compare(f.msg, old.msg)) < 0 {
						reported[h.cp] = f
					}
				}
			}
		}
	}
	for pc, f := range reported {
		c.report(pc, ruleCommit, f.msg)
	}
}

// A barrierArray names an mbarrier, or an array of them, by its shared
// symbol and constant byte offset.
type barrierArray struct {
	object string
	offset int64
}

// barrierArray returns the barrier array the first address operand of
// in names. It expands registers written once by mov, cvt, cvta, add and
// sub. Any other term is an index and is dropped; the address must have
// exactly one symbol.
func (c *ptxCheck) barrierArray(in *ptxast.Instr) (barrierArray, bool) {
	i := slices.IndexFunc(in.Args, func(x ptxast.Operand) bool {
		_, ok := x.(*ptxast.Addr)
		return ok
	})
	if i < 0 {
		return barrierArray{}, false
	}
	var b barrierArray
	symbols := 0
	var expand func(x ptxast.Operand, sign int64, depth int)
	expand = func(x ptxast.Operand, sign int64, depth int) {
		if n, ok := immValue(x); ok {
			b.offset += sign * n
			return
		}
		switch x := x.(type) {
		case *ptxast.Addr:
			b.offset += sign * x.Offset
			expand(x.Base, sign, depth+1)
			return
		case *ptxast.Sym:
			// A subtracted address makes the sum an offset, not an address.
			b.object = x.Name
			b.offset += sign * x.Offset
			symbols++
			if sign < 0 {
				symbols++
			}
			return
		case *ptxast.Reg:
			d := c.def[x.Name]
			if d == nil || d.Guard != nil || depth > 16 || len(d.Args) < 2 {
				return
			}
			switch d.Mnemonic {
			case "mov", "cvt", "cvta":
				if len(d.Args) == 2 && !d.HasMod("pred") {
					expand(d.Args[1], sign, depth+1)
				}
			case "add":
				if len(d.Args) == 3 && !d.HasMod("cc") && !d.HasMod("sat") {
					expand(d.Args[1], sign, depth+1)
					expand(d.Args[2], sign, depth+1)
				}
			case "sub":
				if len(d.Args) == 3 && !d.HasMod("cc") && !d.HasMod("sat") {
					expand(d.Args[1], sign, depth+1)
					expand(d.Args[2], -sign, depth+1)
				}
			}
		}
	}
	expand(in.Args[i], 1, 0)
	return b, symbols == 1
}

// A role is a class of threads that agree on every decided guard.
type role struct {
	name    string
	threads []int
	// outcome maps a guarded instruction to 1 if its predicate holds in
	// every thread of the role and 2 if it holds in none.
	outcome map[*ptxast.Guard]int8
	elect   map[string]bool
}

// assume narrows a path to the role and records elect.sync decisions.
func (r *role) assume(s *commitState, g *ptxast.Guard, executed bool) {
	switch r.outcome[g] {
	case 1:
		s.dead = s.dead || executed == g.Neg
	case 2:
		s.dead = s.dead || executed != g.Neg
	}
	if leader, ok := r.elect[g.Pred]; ok {
		s.lane = 2
		if (executed != g.Neg) == leader {
			s.lane = 1
		}
	}
}

// roles partitions the n threads of the block by the guards e decides.
func (c *ptxCheck) roles(e *smemEval, n int) []*role {
	type site struct {
		g    *ptxast.Guard
		vals []bool
	}
	var sites []site
	for pc, in := range c.ins {
		if in.Guard == nil {
			continue
		}
		e.use = pc
		if v := e.predicate(in.Guard.Pred); v != nil {
			sites = append(sites, site{in.Guard, v})
		}
	}
	partition := func(key func(t int, s site) byte) []*role {
		byKey := make(map[string]*role)
		var out []*role
		sig := make([]byte, len(sites))
		for t := range n {
			for i, s := range sites {
				sig[i] = key(t, s)
			}
			r := byKey[string(sig)]
			if r == nil {
				r = &role{outcome: make(map[*ptxast.Guard]int8), elect: c.elect}
				for i, s := range sites {
					if sig[i] != 0 {
						r.outcome[s.g] = int8(sig[i])
					}
				}
				byKey[string(sig)] = r
				out = append(out, r)
			}
			r.threads = append(r.threads, t)
		}
		return out
	}
	value := func(b bool) byte {
		if b {
			return 1
		}
		return 2
	}
	out := partition(func(t int, s site) byte { return value(s.vals[t]) })
	if len(out) > maxRoles {
		out = partition(func(t int, s site) byte {
			w := t &^ 31
			v := s.vals[w]
			for u := w; u < min(w+32, n); u++ {
				if s.vals[u] != v {
					return 0
				}
			}
			return value(v)
		})
	}
	for _, r := range out {
		r.name = threadRange(r.threads)
	}
	return out
}

// threadRange describes a sorted set of thread indices.
func threadRange(ts []int) string {
	w := ts[0] / 32
	if ts[len(ts)-1]/32 == w && len(ts) == 32 {
		return fmt.Sprintf("warp %d", w)
	}
	var parts []string
	for i := 0; i < len(ts); {
		j := i
		for j+1 < len(ts) && ts[j+1] == ts[j]+1 {
			j++
		}
		if i == j {
			parts = append(parts, fmt.Sprint(ts[i]))
		} else {
			parts = append(parts, fmt.Sprintf("%d-%d", ts[i], ts[j]))
		}
		i = j + 1
	}
	name := "threads " + strings.Join(parts, ",")
	if len(ts) == 1 {
		name = "thread " + parts[0]
	}
	if ts[len(ts)-1]/32 == w {
		name += fmt.Sprintf(" of warp %d", w)
	}
	return name
}

// commitState is one path's view for checkCommit.
type commitState struct {
	dead    bool                 // the path leaves the role
	lane    int8                 // 1 elect.sync leader, 2 other lane, 0 unknown
	pending map[int]bool         // copies issued and neither committed nor handed off
	owed    map[barrierArray]int // received handoffs, by the pc of the first wait
}

func newCommitState() *commitState {
	return &commitState{pending: make(map[int]bool), owed: make(map[barrierArray]int)}
}

func cloneCommitState(s *commitState) *commitState {
	return &commitState{s.dead, s.lane, maps.Clone(s.pending), maps.Clone(s.owed)}
}

func mergeCommitState(dst, src *commitState) bool {
	if src.dead {
		return false
	}
	if dst.dead {
		*dst = *cloneCommitState(src)
		return true
	}
	changed := false
	if dst.lane != src.lane && dst.lane != 0 {
		dst.lane, changed = 0, true
	}
	for pc := range src.pending {
		if !dst.pending[pc] {
			dst.pending[pc], changed = true, true
		}
	}
	for b, pc := range src.owed {
		if old, ok := dst.owed[b]; !ok || pc < old {
			dst.owed[b], changed = pc, true
		}
	}
	return changed
}

func isTcgen05(in *ptxast.Instr, op string) bool {
	return in.Mnemonic == "tcgen05" && len(in.Mods) != 0 && in.Mods[0] == op
}

// isArrive reports a thread arrival on an mbarrier, not one by a
// tcgen05.commit or a transaction.
func isArrive(in *ptxast.Instr) bool {
	return in.Mnemonic == "mbarrier" && len(in.Mods) != 0 && (in.Mods[0] == "arrive" || in.Mods[0] == "arrive_drop")
}

func isWait(in *ptxast.Instr) bool {
	return in.Mnemonic == "mbarrier" && len(in.Mods) != 0 && (in.Mods[0] == "try_wait" || in.Mods[0] == "test_wait")
}

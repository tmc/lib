package sass

import "strings"

// assume returns v simplified for an instruction that runs only when
// guard holds: a value selected by guard, or by its negation, is the
// selected operand. ptxas allocates registers that a predicated
// instruction writes without regard to what they hold when the
// predicate is false, so the value read under the same predicate is
// otherwise a different merge at every register limit.
func (x *blockExec) assume(v, guard int) int {
	if x.fx.assumed == nil {
		x.fx.assumed = map[uint64]int{}
	}
	r := x.assumeDepth(v, guard, 8)
	g := x.fx.g
	if isPhi(g, r) && x.fx.merges(r) || g.nodes[r].label == "sel" || g.nodes[r].label == "vec" {
		// Resolved once the phis it depends on are.
		r = x.add("assume", 0, r, guard)
	}
	return r
}

func (x *blockExec) assumeDepth(v, guard, depth int) int {
	if depth == 0 {
		return v
	}
	g := x.fx.g
	n := &g.nodes[v]
	if len(n.args) == 0 || isPhi(g, v) || memArg(g, v) >= 0 || strings.HasPrefix(n.label, "part:") {
		// Leaves, merges and memory operations stay as they are: a
		// load under the guard read memory under it already.
		return v
	}
	key := uint64(v)<<32 | uint64(uint32(guard))
	if r, ok := x.fx.assumed[key]; ok {
		return r
	}
	r := v
	switch {
	case n.label == "sel" && implies(g, guard, n.args[0]):
		r = x.assumeDepth(n.args[1], guard, depth-1)
	case n.label == "sel" && implies(g, guard, x.not(n.args[0])):
		r = x.assumeDepth(n.args[2], guard, depth-1)
	case n.label == "lin":
		var buf [8]int
		var assumedArgs []int
		if n.comm <= len(buf) {
			assumedArgs = buf[:n.comm]
		} else {
			assumedArgs = make([]int, n.comm)
		}
		changed := false
		for i, t := range n.args[:n.comm] {
			term := g.nodes[t]
			a := x.assumeDepth(term.args[1], guard, depth-1)
			assumedArgs[i] = a
			changed = changed || a != term.args[1]
		}
		if changed {
			l := linear{k: x.immVal(n.args[len(n.args)-1])}
			for i, t := range n.args[:n.comm] {
				term := g.nodes[t]
				l = l.plus(x.lin(assumedArgs[i]).scale(x.immVal(term.args[0])))
			}
			r = x.node(l)
		}
	default:
		var buf [8]int
		var args []int
		if len(n.args) <= len(buf) {
			args = buf[:len(n.args)]
		} else {
			args = make([]int, len(n.args))
		}
		changed := false
		for i, a := range n.args {
			args[i] = x.assumeDepth(a, guard, depth-1)
			changed = changed || args[i] != a
		}
		if changed {
			r = x.add(n.label, n.comm, args...)
		}
	}
	x.fx.assumed[key] = r
	return r
}

// implies reports whether guard holding means c holds.
func implies(g *graph, guard, c int) bool {
	guard, c = g.resolve(guard), g.resolve(c)
	if guard == c {
		return true
	}
	// A predicate set under c and left at its other value otherwise, as
	// @c PLOP3 leaves it: sel(c, x, false) holds only where c does, and
	// sel(c, x, true) fails only where c holds.
	n := g.nodes[guard]
	if n.label == "sel" && g.resolve(n.args[0]) == c && g.nodes[g.resolve(n.args[2])].label == "false" {
		return true
	}
	if n.label == "not" {
		m := g.nodes[g.resolve(n.args[0])]
		return m.label == "sel" && g.resolve(m.args[0]) == c && g.nodes[g.resolve(m.args[2])].label == "true"
	}
	return false
}

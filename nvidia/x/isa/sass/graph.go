package sass

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// A node is one value in a value graph: an operation, a leaf (a constant,
// a special register, a parameter word) or a phi at a block entry. The
// graph of both functions under comparison shares one node table.
type node struct {
	label string
	args  []int
	comm  int       // the first comm args commute
	alias int       // for a phi with one incoming value, that value, or -1
	pc    [2]uint64 // an instruction that produced it, per side
	has   [2]bool
}

type graph struct {
	nodes      []node
	argArena   []int
	intern     map[uint64]int
	nextIntern []int
	// edges holds, for each phi, the condition under which control
	// arrives with each argument, or -1 for an unconditional edge.
	edges     map[int][]int
	invariant map[int]bool
	// low holds, for a multi-register value whose register 0 is
	// computed apart from it, that register.
	low map[int]int
}

func newGraph() *graph {
	return newGraphCap(0)
}

func newGraphCap(capHint int) *graph {
	return &graph{
		nodes:      make([]node, 0, capHint),
		argArena:   make([]int, 0, capHint*2),
		nextIntern: make([]int, 0, capHint),
		intern:     make(map[uint64]int, capHint),
		edges:      map[int][]int{},
		invariant:  map[int]bool{},
		low:        map[int]int{},
	}
}

// once reports whether a value is computed at most once per run of the
// function: it depends on no value that depends on itself, as a value
// carried around a loop does, so it is the same wherever it is read.
func (g *graph) once(id int) bool {
	if r, ok := g.invariant[id]; ok {
		return r
	}
	g.invariant[id] = false // cut cycles
	r := true
	for _, a := range g.nodes[id].args {
		if !r {
			break
		}
		r = g.once(a)
	}
	g.invariant[id] = r
	return r
}

// negation returns not(c) if the graph holds it, or -1.
func (g *graph) negation(c int) int {
	if n := g.nodes[c]; n.label == "not" {
		return g.resolve(n.args[0])
	}
	var arg [1]int
	arg[0] = c
	if _, id, ok := g.lookup("not", 0, arg[:]); ok {
		return g.resolve(id)
	}
	return -1
}

// contradicts reports whether conditions a and b cannot both hold.
func (g *graph) contradicts(a, b int) bool {
	na, nb := g.nodes[a], g.nodes[b]
	return na.label == "not" && g.resolve(na.args[0]) == b || nb.label == "not" && g.resolve(nb.args[0]) == a
}

// gate resolves assume(v, guard), the value v holds where guard holds:
// a phi whose other incoming edges contradict guard is the value along
// the remaining edge. It reports whether it aliased the node.
func (g *graph) gate(i int) bool {
	n := &g.nodes[i]
	v, guard := g.resolve(n.args[0]), g.resolve(n.args[1])
	side := 0
	if !n.has[0] {
		side = 1
	}
	if s := g.nodes[v]; s.label == "vec" {
		// Each register of a tuple holds where the tuple does.
		args := make([]int, len(s.args))
		for k, a := range s.args {
			args[k] = g.add(side, n.pc[side], "assume", 0, a, guard)
		}
		return g.setAlias(i, g.add(side, n.pc[side], "vec", 0, args...))
	}
	if s := g.nodes[v]; s.label == "sel" {
		c := g.resolve(s.args[0])
		switch {
		case implies(g, guard, c):
			return g.setAlias(i, g.add(side, n.pc[side], "assume", 0, s.args[1], guard))
		case g.contradicts(guard, c) || g.negation(c) >= 0 && implies(g, guard, g.negation(c)):
			return g.setAlias(i, g.add(side, n.pc[side], "assume", 0, s.args[2], guard))
		}
		return false
	}
	if !strings.HasPrefix(g.nodes[v].label, "phi:") {
		return g.setAlias(i, v)
	}
	if !g.once(guard) {
		return false
	}
	conds := g.edges[v]
	only := -1
	for j, a := range g.nodes[v].args {
		a = g.strip(a)
		if j < len(conds) && conds[j] >= 0 && g.contradicts(conds[j], guard) || a == v || a == only {
			continue
		}
		if only >= 0 {
			return false
		}
		only = a
	}
	if only < 0 {
		return false
	}
	return g.setAlias(i, g.add(side, n.pc[side], "assume", 0, only, guard))
}

// setAlias aliases node i to t unless t already resolves to i, and
// reports whether it did.
func (g *graph) setAlias(i, t int) bool {
	if g.resolve(t) == i {
		return false
	}
	g.nodes[i].alias = t
	return true
}

func hashNode(label string, comm int, args []int) uint64 {
	h := uint64(14695981039346656037)
	for i := 0; i < len(label); i++ {
		h ^= uint64(label[i])
		h *= 1099511628211
	}
	h ^= uint64(comm)
	h *= 1099511628211
	for _, a := range args {
		h ^= uint64(a)
		h *= 1099511628211
	}
	return h
}

func (g *graph) lookup(label string, comm int, args []int) (uint64, int, bool) {
	h := hashNode(label, comm, args)
	if head, ok := g.intern[h]; ok {
		for id := head; id >= 0; id = g.nextIntern[id] {
			n := &g.nodes[id]
			if n.label == label && n.comm == comm && slices.Equal(n.args, args) {
				return h, id, true
			}
		}
	}
	return h, -1, false
}

// add returns the node for label applied to args, creating it once.
func (g *graph) add(side int, pc uint64, label string, comm int, args ...int) int {
	h, id, ok := g.lookup(label, comm, args)
	if ok {
		g.mark(id, side, pc)
		return id
	}
	id = len(g.nodes)
	var cloned []int
	if len(args) > 0 {
		start := len(g.argArena)
		g.argArena = append(g.argArena, args...)
		cloned = g.argArena[start : start+len(args) : start+len(args)]
	}
	g.nodes = append(g.nodes, node{label: label, args: cloned, comm: comm, alias: -1})
	g.mark(id, side, pc)
	head, has := g.intern[h]
	if !has {
		head = -1
	}
	g.nextIntern = append(g.nextIntern, head)
	g.intern[h] = id
	return id
}

// fresh returns a new node that is never shared, for a phi whose
// arguments are set later.
func (g *graph) fresh(side int, pc uint64, label string) int {
	id := len(g.nodes)
	g.nodes = append(g.nodes, node{label: label, alias: -1})
	g.nextIntern = append(g.nextIntern, -1)
	g.mark(id, side, pc)
	return id
}

func (g *graph) mark(id, side int, pc uint64) {
	if n := &g.nodes[id]; !n.has[side] {
		n.pc[side], n.has[side] = pc, true
	}
}

// classes partitions the nodes by bisimulation: two nodes share a class
// when their labels match and their arguments, in order (or as a
// multiset, for commuting ones), share classes, in the greatest such
// partition. On acyclic graphs that is equality of expression trees; at
// loop-header phis it identifies loops that compute the same recurrence.
func (g *graph) classes() []int {
	for {
		class := g.refine()
		if !g.joinParts(class) {
			return class
		}
	}
}

// joinParts aliases each vec(part:0(a), part:1(b), ...) whose parts all
// come from one class to a, and reports whether it aliased any. Register
// 0 may instead be the value low records for a. Building
// the graph joins parts of one node; this catches parts of nodes that
// become equal only once trivial phis are removed.
func (g *graph) joinParts(class []int) bool {
	changed := false
	for i := range g.nodes {
		n := &g.nodes[i]
		if n.alias >= 0 || n.label != "vec" || len(n.args) < 2 {
			continue
		}
		last := g.nodes[g.resolve(n.args[len(n.args)-1])]
		if last.label != fmt.Sprintf("part:%d", len(n.args)-1) {
			continue
		}
		whole := last.args[0]
		for k, p := range n.args {
			p = g.resolve(p)
			pn := g.nodes[p]
			low, ok := g.low[whole]
			switch {
			case pn.label == fmt.Sprintf("part:%d", k) && class[pn.args[0]] == class[whole]:
			case k == 0 && ok && class[low] == class[p]:
			default:
				whole = -1
			}
			if whole < 0 {
				break
			}
		}
		if whole >= 0 {
			changed = g.setAlias(i, whole) || changed
		}
	}
	return changed
}

// refine returns the greatest bisimulation's classes after removing
// trivial phis.
func (g *graph) refine() []int {
	g.removeTrivialPhis()
	n := len(g.nodes)
	class := make([]int, n)
	if n == 0 {
		return class
	}
	type initKey struct {
		label string
		nargs int
		comm  int
	}
	ids := make(map[initKey]int, n)
	size := make([]int, 0, n/2+1)
	userHead := make([]int, n)
	for i := range userHead {
		userHead[i] = -1
	}
	type userEdge struct {
		node int
		next int
	}
	userEdges := make([]userEdge, 0, n*2)
	for i := range g.nodes {
		nd := &g.nodes[i]
		if nd.alias >= 0 {
			continue
		}
		k := initKey{nd.label, len(nd.args), nd.comm}
		c, ok := ids[k]
		if !ok {
			c = len(size)
			ids[k] = c
			size = append(size, 0)
		}
		class[i] = c
		size[c]++
		for _, a := range nd.args {
			if h := userHead[a]; h < 0 || userEdges[h].node != i {
				userHead[a] = len(userEdges)
				userEdges = append(userEdges, userEdge{node: i, next: h})
			}
		}
	}

	worklist := make([]int, 0, n)
	for i := range g.nodes {
		nd := &g.nodes[i]
		if nd.alias < 0 && len(nd.args) > 0 && size[class[i]] > 1 {
			worklist = append(worklist, i)
		}
	}

	nextWork := make([]int, 0, n)
	queued := make([]int, n)
	round := 0
	enqueueUsers := func(u int) {
		for e := userHead[u]; e >= 0; e = userEdges[e].next {
			p := userEdges[e].node
			if size[class[p]] > 1 && queued[p] != round {
				queued[p] = round
				nextWork = append(nextWork, p)
			}
		}
	}

	classHead := make([]int, n)
	for i := range classHead {
		classHead[i] = -1
	}
	classNext := make([]int, n)
	touched := make([]int, 0, 64)
	bucket := make([]int, 0, 64)
	sigBuf := make([]int, 0, 256)

	type sigGroup struct {
		off   int
		head  int
		count int
	}
	var groups []sigGroup
	var groupNext []int

	for len(worklist) > 0 {
		round++
		touched = touched[:0]
		for _, u := range worklist {
			if size[class[u]] <= 1 {
				continue
			}
			c := class[u]
			if classHead[c] == -1 {
				touched = append(touched, c)
			}
			classNext[u] = classHead[c]
			classHead[c] = u
		}

		for _, c := range touched {
			bucket = bucket[:0]
			for u := classHead[c]; u != -1; u = classNext[u] {
				bucket = append(bucket, u)
			}
			classHead[c] = -1
			k := len(bucket)
			if size[c] <= 1 {
				continue
			}
			if k == 1 && size[c] > 1 {
				u := bucket[0]
				size[c]--
				newC := len(size)
				size = append(size, 1)
				class[u] = newC
				enqueueUsers(u)
				continue
			}

			nargs := len(g.nodes[bucket[0]].args)
			comm := g.nodes[bucket[0]].comm
			need := k * nargs
			if cap(sigBuf) < need {
				sigBuf = make([]int, need)
			} else {
				sigBuf = sigBuf[:need]
			}
			if cap(groupNext) < k {
				groupNext = make([]int, k)
			} else {
				groupNext = groupNext[:k]
			}

			groups = groups[:0]
			var hashTab map[uint64][]int
			if k > 16 {
				hashTab = make(map[uint64][]int, k)
			}
			for idx, u := range bucket {
				off := idx * nargs
				sig := sigBuf[off : off+nargs]
				for j, a := range g.nodes[u].args {
					sig[j] = class[a]
				}
				if comm > 1 {
					slices.Sort(sig[:comm])
				}
				placed := false
				if hashTab == nil {
					for gIdx := range groups {
						if slices.Equal(sigBuf[groups[gIdx].off:groups[gIdx].off+nargs], sig) {
							groupNext[idx] = groups[gIdx].head
							groups[gIdx].head = idx
							groups[gIdx].count++
							placed = true
							break
						}
					}
				} else {
					h := hashInts(sig)
					for _, gIdx := range hashTab[h] {
						if slices.Equal(sigBuf[groups[gIdx].off:groups[gIdx].off+nargs], sig) {
							groupNext[idx] = groups[gIdx].head
							groups[gIdx].head = idx
							groups[gIdx].count++
							placed = true
							break
						}
					}
					if !placed {
						hashTab[h] = append(hashTab[h], len(groups))
					}
				}
				if !placed {
					groupNext[idx] = -1
					groups = append(groups, sigGroup{off: off, head: idx, count: 1})
				}
			}

			if len(groups) == 1 && k == size[c] {
				continue
			}
			if k < size[c] {
				size[c] -= k
				for gIdx := range groups {
					newC := len(size)
					size = append(size, groups[gIdx].count)
					for idx := groups[gIdx].head; idx >= 0; idx = groupNext[idx] {
						u := bucket[idx]
						class[u] = newC
						enqueueUsers(u)
					}
				}
				continue
			}

			best := 0
			for gIdx := 1; gIdx < len(groups); gIdx++ {
				if groups[gIdx].count > groups[best].count {
					best = gIdx
				}
			}
			size[c] = groups[best].count
			for gIdx := range groups {
				if gIdx == best {
					continue
				}
				newC := len(size)
				size = append(size, groups[gIdx].count)
				for idx := groups[gIdx].head; idx >= 0; idx = groupNext[idx] {
					u := bucket[idx]
					class[u] = newC
					enqueueUsers(u)
				}
			}
		}

		worklist, nextWork = nextWork, worklist[:0]
	}

	for i := range g.nodes {
		if g.nodes[i].alias >= 0 {
			class[i] = class[g.resolve(i)]
		}
	}
	return class
}

func hashInts(s []int) uint64 {
	h := uint64(14695981039346656037)
	for _, v := range s {
		h ^= uint64(v)
		h *= 1099511628211
	}
	return h
}

// expr renders node id to a bounded depth, for reports.
func (g *graph) expr(id, depth int) string {
	n := g.nodes[id]
	if len(n.args) == 0 {
		return n.label
	}
	if depth == 0 {
		return n.label + "(...)"
	}
	var b strings.Builder
	b.WriteString(n.label)
	b.WriteByte('(')
	for i, a := range n.args {
		if i > 0 {
			b.WriteString(", ")
		}
		if strings.HasPrefix(g.nodes[a].label, "phi:") || strings.HasPrefix(g.nodes[a].label, "mem") {
			b.WriteString(g.nodes[a].label)
			continue
		}
		b.WriteString(g.expr(a, depth-1))
	}
	b.WriteByte(')')
	return b.String()
}

func (g *graph) resolve(id int) int {
	for g.nodes[id].alias >= 0 {
		id = g.nodes[id].alias
	}
	return id
}

// removeTrivialPhis replaces each phi whose incoming values, other than
// itself, are all one value with that value, until none is left: a value
// that is the same on every path into a block, such as a thread index
// kept in a register around a loop instead of read again inside it.
func (g *graph) removeTrivialPhis() {
	for {
		g.simplify()
		// An assume no edge resolves is the identity.
		again := false
		for i := range g.nodes {
			if n := g.nodes[i]; n.label == "assume" && n.alias < 0 {
				again = g.setAlias(i, n.args[0]) || again
			}
		}
		if !again {
			break
		}
	}
	for i := range g.nodes {
		for j, a := range g.nodes[i].args {
			g.nodes[i].args[j] = g.resolve(a)
		}
	}
}

// simplify aliases trivial phis, selections of one value and resolvable
// assumes until none remain.
func (g *graph) simplify() {
	seen := make(map[uint64]int, len(g.nodes))
	var nextSame []int
	isSimplifiable := func(n *node) bool {
		return n.alias < 0 && (n.label == "assume" || n.label == "lin" || (n.label == "sel" && len(n.args) == 3) || strings.HasPrefix(n.label, "phi:"))
	}
	work := make([]int, 0, len(g.nodes)/4+8)
	for i := range g.nodes {
		if isSimplifiable(&g.nodes[i]) {
			work = append(work, i)
		}
	}
	scanned := len(g.nodes)
	for {
		innerChanged := true
		for innerChanged {
			innerChanged = false
			for ; scanned < len(g.nodes); scanned++ {
				if isSimplifiable(&g.nodes[scanned]) {
					work = append(work, scanned)
				}
			}
			w := 0
			for j := 0; j < len(work); j++ {
				i := work[j]
				n := &g.nodes[i]
				if n.alias >= 0 {
					continue
				}
				work[w] = i
				w++
				switch {
				case strings.HasPrefix(n.label, "phi:"):
					// A phi of one value and itself is that value.
					only := -1
					trivial := true
					for _, a := range n.args {
						a = g.strip(a)
						if a == i || a == only {
							continue
						}
						if only >= 0 {
							trivial = false
							break
						}
						only = a
					}
					if trivial && only >= 0 {
						innerChanged = g.setAlias(i, only) || innerChanged
					}
				case n.label == "assume":
					innerChanged = g.gate(i) || innerChanged
				case n.label == "lin":
					innerChanged = g.flatten(i) || innerChanged
				case n.label == "sel" && len(n.args) == 3:
					if g.resolve(n.args[1]) == g.resolve(n.args[2]) {
						innerChanged = g.setAlias(i, g.resolve(n.args[1])) || innerChanged
					}
				}
			}
			work = work[:w]
		}
		if len(nextSame) < len(g.nodes) {
			nextSame = make([]int, len(g.nodes))
		}
		rehashed := g.rehash(seen, nextSame)
		clear(seen)
		if !rehashed {
			return
		}
	}
}

// rehash aliases each node to an earlier one with its label and resolved
// arguments, as add would have had the arguments been known, and reports
// whether it aliased any. Phis are never shared.
func (g *graph) rehash(seen map[uint64]int, nextSame []int) bool {
	changed := false
	for i := range g.nodes {
		n := &g.nodes[i]
		if n.alias >= 0 || strings.HasPrefix(n.label, "phi:") {
			continue
		}
		for idx, a := range n.args {
			n.args[idx] = g.resolve(a)
		}
		h := hashNode(n.label, n.comm, n.args)
		head, ok := seen[h]
		if !ok {
			nextSame[i] = -1
			seen[h] = i
			continue
		}
		matched := false
		for j := head; j >= 0; j = nextSame[j] {
			nj := &g.nodes[j]
			if nj.label == n.label && nj.comm == n.comm && slices.Equal(nj.args, n.args) {
				if g.setAlias(i, j) {
					changed = true
				}
				matched = true
				break
			}
		}
		if !matched {
			nextSame[i] = head
			seen[h] = i
		}
	}
	return changed
}

// flatten re-normalizes lin node i when a term's atom has become a lin
// or an immediate, as resolving a phi or assume can make it, and reports
// whether it aliased the node.
func (g *graph) flatten(i int) bool {
	n := g.nodes[i]
	need := false
	for _, t := range n.args[:n.comm] {
		a := g.resolve(g.nodes[g.resolve(t)].args[1])
		need = need || g.nodes[a].label == "lin" || isImm(g, a)
	}
	if !need {
		return false
	}
	terms := map[int]uint32{}
	k := uint32(0)
	var add func(lin int, c uint32)
	add = func(lin int, c uint32) {
		ln := g.nodes[lin]
		k += c * g.immVal(ln.args[len(ln.args)-1])
		for _, t := range ln.args[:ln.comm] {
			tn := g.nodes[g.resolve(t)]
			a, tc := g.resolve(tn.args[1]), c*g.immVal(tn.args[0])
			switch {
			case isImm(g, a):
				k += tc * g.immVal(a)
			case g.nodes[a].label == "lin":
				add(a, tc)
			default:
				terms[a] += tc
			}
		}
	}
	add(i, 1)
	side := 0
	if !n.has[0] {
		side = 1
	}
	pc := n.pc[side]
	imm := func(v uint32) int { return g.add(side, pc, fmt.Sprintf("imm:%#x", v), 0) }
	var atoms []int
	for a, c := range terms {
		if c != 0 {
			atoms = append(atoms, a)
		}
	}
	slices.Sort(atoms)
	switch {
	case len(atoms) == 0:
		return g.setAlias(i, imm(k))
	case len(atoms) == 1 && k == 0 && terms[atoms[0]] == 1:
		return g.setAlias(i, atoms[0])
	}
	var args []int
	for _, a := range atoms {
		args = append(args, g.add(side, pc, "term", 0, imm(terms[a]), a))
	}
	return g.setAlias(i, g.add(side, pc, "lin", len(args), append(args, imm(k))...))
}

func (g *graph) immVal(v int) uint32 {
	u, _ := strconv.ParseUint(strings.TrimPrefix(g.nodes[g.resolve(v)].label, "imm:0x"), 16, 64)
	return uint32(u)
}

// strip returns the value a stands for, seeing through assumes: assume(v,
// guard) is v wherever its value is used.
func (g *graph) strip(a int) int {
	a = g.resolve(a)
	for g.nodes[a].label == "assume" {
		a = g.resolve(g.nodes[a].args[0])
	}
	return a
}

// undefined reports whether a node is a register or stack slot read
// before the function writes it.
func (g *graph) undefined(id int) bool {
	return strings.HasPrefix(g.nodes[id].label, "undef")
}

// mergesUndefined reports whether a node is undefined or selects or
// merges an undefined value with others.
func (g *graph) mergesUndefined(id int) bool {
	n := g.nodes[id]
	if n.label != "sel" && !strings.HasPrefix(n.label, "phi:") {
		return g.undefined(id)
	}
	for _, a := range n.args {
		if g.undefined(g.strip(a)) {
			return true
		}
	}
	return false
}

// sharedUndefined returns the registers whose undefined value is
// reachable from the roots of both sides. An undefined value is one
// symbol for both, so equal roots may rest on it. Every condition a phi
// merges under is a branch or exit condition, itself a root.
func (g *graph) sharedUndefined(a, b map[string]int) []string {
	reach := func(roots map[string]int) map[int]bool {
		seen := map[int]bool{}
		var walk func(int)
		walk = func(v int) {
			if seen[v] {
				return
			}
			seen[v] = true
			for _, w := range g.nodes[v].args {
				walk(w)
			}
		}
		for _, r := range roots {
			walk(r)
		}
		return seen
	}
	ra, rb := reach(a), reach(b)
	var regs []string
	for v := range ra {
		if rb[v] && g.undefined(v) {
			regs = append(regs, strings.TrimPrefix(g.nodes[v].label, "undef:"))
		}
	}
	slices.SortFunc(regs, func(x, y string) int { return cmpRegister(x, y) })
	return regs
}

// cmpRegister orders register names by file, then number: R2 before R10.
func cmpRegister(x, y string) int {
	split := func(s string) (string, int) {
		i := strings.IndexFunc(s, func(r rune) bool { return r >= '0' && r <= '9' })
		if i < 0 {
			return s, -1
		}
		n, _ := strconv.Atoi(s[i:])
		return s[:i], n
	}
	fx, nx := split(x)
	fy, ny := split(y)
	if c := strings.Compare(fx, fy); c != 0 {
		return c
	}
	return nx - ny
}

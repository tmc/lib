package sass

import (
	"fmt"
	"math/bits"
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
	low         map[int]int
	andMemo     map[uint64]int
	phiAndMemo  map[uint64]int
	predMemo    map[uint64]int
	phiPredMemo map[uint64]int
	nzMemo      map[int]uint32
}

func newGraph() *graph {
	return newGraphCap(0)
}

func newGraphCap(capHint int) *graph {
	return &graph{
		nodes:       make([]node, 0, capHint),
		argArena:    make([]int, 0, capHint*2),
		nextIntern:  make([]int, 0, capHint),
		intern:      make(map[uint64]int, capHint),
		edges:       map[int][]int{},
		invariant:   map[int]bool{},
		low:         map[int]int{},
		andMemo:     map[uint64]int{},
		phiAndMemo:  map[uint64]int{},
		predMemo:    map[uint64]int{},
		phiPredMemo: map[uint64]int{},
		nzMemo:      map[int]uint32{},
	}
}

// once reports whether a value is computed at most once per run of the
// function: it depends on no value that depends on itself, as a value
// carried around a loop does, so it is the same wherever it is read.
func (g *graph) once(id int) bool {
	id = g.resolve(id)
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
	c = g.resolve(c)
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
	a, b = g.resolve(a), g.resolve(b)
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
	pc := n.pc[side]
	var guardsBuf [8]int
	guards := append(guardsBuf[:0], guard)
	sv := v
	for g.nodes[sv].label == "assume" {
		ag := g.resolve(g.nodes[sv].args[1])
		if !slices.Contains(guards, ag) && len(guards) < 4 {
			guards = append(guards, ag)
		}
		sv = g.resolve(g.nodes[sv].args[0])
	}
	wrap := func(u int) int {
		u = g.resolve(u)
		for k := len(guards) - 1; k >= 0; k-- {
			u = g.add(side, pc, "assume", 0, u, guards[k])
		}
		return u
	}
	if s := g.nodes[sv]; s.label == "vec" {
		// Each register of a tuple holds where the tuple does.
		args := make([]int, len(s.args))
		for k, a := range s.args {
			args[k] = wrap(a)
		}
		return g.setAlias(i, g.add(side, pc, "vec", 0, args...))
	}
	if s := g.nodes[sv]; s.label == "sel" {
		c := g.resolve(s.args[0])
		for _, gd := range guards {
			switch {
			case implies(g, gd, c):
				return g.setAlias(i, wrap(s.args[1]))
			case g.contradicts(gd, c) || g.negation(c) >= 0 && implies(g, gd, g.negation(c)):
				return g.setAlias(i, wrap(s.args[2]))
			}
		}
		return false
	}
	if !strings.HasPrefix(g.nodes[sv].label, "phi:") {
		return g.setAlias(i, sv)
	}
	conds := g.edges[sv]
	only := -1
	for j, a := range g.nodes[sv].args {
		s := g.strip(a)
		contradicted := false
		if j < len(conds) && conds[j] >= 0 {
			for _, gd := range guards {
				if g.once(gd) && g.contradicts(conds[j], gd) {
					contradicted = true
					break
				}
			}
		}
		if contradicted || s == sv || s == only {
			continue
		}
		if only >= 0 {
			return false
		}
		only = s
	}
	if only < 0 {
		return false
	}
	return g.setAlias(i, wrap(only))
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
	for k, a := range args {
		args[k] = g.resolve(a)
	}
	h, id, ok := g.lookup(label, comm, args)
	if ok {
		id = g.resolve(id)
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
				again = g.setAlias(i, g.strip(n.args[0])) || again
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

// simplify aliases trivial phis, selections of one value, bit-packed
// predicate spills and resolvable assumes until none remain.
func (g *graph) simplify() {
	seen := make(map[uint64]int, len(g.nodes))
	var nextSame []int
	isSimplifiable := func(n *node) bool {
		if n.alias >= 0 {
			return false
		}
		switch n.label {
		case "assume", "lin", "not", "ISETP.NE.AND", "ISETP.EQ.AND":
			return true
		case "sel", "shlAdd64", "PRMT":
			return len(n.args) == 3
		case "LOP3.LUT":
			return len(n.args) == 5
		case "shr.u32", "shr.s32", "or", "vec":
			return len(n.args) == 2
		case "addx":
			return len(n.args) >= 1
		case "add64":
			return len(n.args) >= 2
		}
		return strings.HasPrefix(n.label, "phi:") || strings.HasPrefix(n.label, "part:")
	}
	work := make([]int, 0, len(g.nodes)/4+8)
	for i := range g.nodes {
		if isSimplifiable(&g.nodes[i]) {
			work = append(work, i)
		}
	}
	scanned := len(g.nodes)
	for {
		clear(g.andMemo)
		clear(g.predMemo)
		clear(g.nzMemo)
		clear(g.invariant)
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
					if only, ok := g.trivialPhi(i, n.args); ok {
						innerChanged = g.setAlias(i, only) || innerChanged
					}
				case n.label == "assume":
					innerChanged = g.gate(i) || innerChanged
				case n.label == "lin":
					innerChanged = g.flatten(i) || innerChanged
				case n.label == "sel" && len(n.args) == 3:
					c, t, f := g.resolve(n.args[0]), g.resolve(n.args[1]), g.resolve(n.args[2])
					switch {
					case t == f || g.nodes[c].label == "true":
						innerChanged = g.setAlias(i, t) || innerChanged
					case g.nodes[c].label == "false":
						innerChanged = g.setAlias(i, f) || innerChanged
					}
				case n.label == "not" && len(n.args) == 1:
					a := g.resolve(n.args[0])
					side, pc := g.nodeOrigin(i)
					switch g.nodes[a].label {
					case "true":
						innerChanged = g.setAlias(i, g.add(side, pc, "false", 0)) || innerChanged
					case "false":
						innerChanged = g.setAlias(i, g.add(side, pc, "true", 0)) || innerChanged
					case "not":
						innerChanged = g.setAlias(i, g.resolve(g.nodes[a].args[0])) || innerChanged
					}
				case n.label == "ISETP.NE.AND" || n.label == "ISETP.EQ.AND":
					innerChanged = g.simplifyZeroCmp(i) || innerChanged
				case n.label == "LOP3.LUT" && len(n.args) == 5:
					innerChanged = g.simplifyLOP3(i) || innerChanged
				case n.label == "shr.u32" && len(n.args) == 2:
					innerChanged = g.simplifyShr(i) || innerChanged
				case n.label == "shr.s32" && len(n.args) == 2:
					innerChanged = g.simplifyShrS32(i) || innerChanged
				case n.label == "or" && len(n.args) == 2:
					innerChanged = g.simplifyOr(i) || innerChanged
				case n.label == "vec" && len(n.args) == 2:
					innerChanged = g.simplifyVec(i) || innerChanged
				case n.label == "shlAdd64" && len(n.args) == 3:
					innerChanged = g.simplifyShlAdd64(i) || innerChanged
				case n.label == "PRMT" && len(n.args) == 3:
					innerChanged = g.simplifyPRMT(i) || innerChanged
				case n.label == "addx" && len(n.args) >= 1:
					innerChanged = g.simplifyAddx(i) || innerChanged
				case n.label == "add64" && len(n.args) >= 2:
					innerChanged = g.simplifyAdd64(i) || innerChanged
				case strings.HasPrefix(n.label, "part:") && len(n.args) == 1:
					innerChanged = g.simplifyPart(i) || innerChanged
				}
			}
			work = work[:w]
		}
		if len(nextSame) < len(g.nodes) {
			nextSame = make([]int, len(g.nodes))
		}
		rehashed := g.rehash(seen, nextSame)
		clear(seen)
		clear(g.andMemo)
		clear(g.predMemo)
		clear(g.nzMemo)
		clear(g.invariant)
		if !rehashed {
			return
		}
	}
}

func (g *graph) nodeOrigin(id int) (int, uint64) {
	n := g.nodes[id]
	if n.has[0] {
		return 0, n.pc[0]
	}
	return 1, n.pc[1]
}

func (g *graph) notNode(side int, pc uint64, v int) int {
	v = g.resolve(v)
	switch g.nodes[v].label {
	case "true":
		return g.add(side, pc, "false", 0)
	case "false":
		return g.add(side, pc, "true", 0)
	case "not":
		return g.resolve(g.nodes[v].args[0])
	}
	return g.add(side, pc, "not", 0, v)
}

// nonZeroBits returns an upper-bound bitmask of bits that can be 1 in v.
func (g *graph) nonZeroBits(v, depth int) uint32 {
	v = g.resolve(v)
	if depth >= 16 {
		if m, ok := g.nzMemo[v]; ok {
			return m
		}
	}
	if depth <= 0 {
		return ^uint32(0)
	}
	res := g.nonZeroBitsUncached(v, depth)
	if depth >= 16 {
		g.nzMemo[v] = res
	}
	return res
}

func (g *graph) nonZeroBitsUncached(v, depth int) uint32 {
	n := g.nodes[v]
	switch {
	case isImm(g, v):
		return g.immVal(v)
	case n.label != "" && loads[strings.Split(n.label, ".")[0]] && slices.Contains(strings.Split(n.label, "."), "U8"):
		return 0xff
	case n.label != "" && loads[strings.Split(n.label, ".")[0]] && slices.Contains(strings.Split(n.label, "."), "U16"):
		return 0xffff
	case n.label == "LOP3.LUT" && len(n.args) == 5 && g.nodes[g.resolve(n.args[2])].label == "imm:0x0" &&
		isImm(g, g.resolve(n.args[1])) && isImm(g, g.resolve(n.args[3])) && g.immVal(n.args[3]) == 0xc0:
		return g.nonZeroBits(n.args[0], depth-1) & g.immVal(n.args[1])
	case n.label == "or" && len(n.args) == 2:
		return g.nonZeroBits(n.args[0], depth-1) | g.nonZeroBits(n.args[1], depth-1)
	case n.label == "shr.u32" && len(n.args) == 2 && isImm(g, g.resolve(n.args[1])):
		s := g.immVal(n.args[1])
		if s >= 32 {
			return 0
		}
		return g.nonZeroBits(n.args[0], depth-1) >> s
	case n.label == "PRMT" && len(n.args) == 3 && isImm(g, g.resolve(n.args[1])):
		if m, ok := g.evalByteNonZero(v); ok {
			return m
		}
		sel := g.immVal(n.args[1])
		ab := g.nonZeroBits(n.args[0], depth-1)
		bb := g.nonZeroBits(n.args[2], depth-1)
		var out uint32
		for k := range 4 {
			nib := (sel >> (4 * k)) & 0xf
			var sb uint32
			if nib&7 < 4 {
				sb = (ab >> (8 * (nib & 3))) & 0xff
			} else {
				sb = (bb >> (8 * ((nib & 7) - 4))) & 0xff
			}
			if nib&8 != 0 {
				if sb&0x80 != 0 {
					sb = 0xff
				} else {
					sb = 0
				}
			}
			out |= sb << (8 * k)
		}
		return out
	case n.label == "PRMT.low8":
		return 0xff
	case n.label == "PRMT.low16":
		return 0xffff
	case n.label == "P2R" && len(n.args) == 9 && isImm(g, g.resolve(n.args[1])):
		m := g.immVal(n.args[1]) & 0x7f
		return (g.nonZeroBits(n.args[0], depth-1) &^ m) | m
	case n.label == "assume" && len(n.args) >= 1:
		return g.nonZeroBits(n.args[0], depth)
	case n.label == "sel" && len(n.args) == 3:
		return g.nonZeroBits(n.args[1], depth-1) | g.nonZeroBits(n.args[2], depth-1)
	case n.label == "lin" && len(n.args) >= 2:
		if m, ok := g.evalByteNonZero(v); ok {
			return m
		}
		acc := g.immVal(n.args[len(n.args)-1])
		for _, t := range n.args[:n.comm] {
			tn := g.nodes[g.resolve(t)]
			coef := g.immVal(tn.args[0])
			ab := g.nonZeroBits(tn.args[1], depth-1)
			if coef == 0 || ab == 0 {
				continue
			}
			var tb uint32
			if coef&(coef-1) == 0 {
				tb = ab << bits.TrailingZeros32(coef)
			} else {
				tz := bits.TrailingZeros32(coef) + bits.TrailingZeros32(ab)
				if tz < 32 {
					tb = ^uint32(0) << tz
				}
			}
			acc = (acc + tb) | acc | tb
		}
		return acc
	}
	return ^uint32(0)
}

// evalByteNonZero computes the exact bitwise union of all values node root
// can take when root is a pure integer expression of a single masked input
// with at most 8 variable bits (at most 256 possible input values).
func (g *graph) evalByteNonZero(root int) (uint32, bool) {
	root = g.resolve(root)
	leafID := -1
	var leafMask uint32
	var check func(u, d int) bool
	check = func(u, d int) bool {
		u = g.resolve(u)
		if d <= 0 {
			return false
		}
		if isImm(g, u) {
			return true
		}
		n := g.nodes[u]
		if u != root && n.label == "LOP3.LUT" && len(n.args) == 5 &&
			g.nodes[g.resolve(n.args[2])].label == "imm:0x0" &&
			isImm(g, g.resolve(n.args[1])) && isImm(g, g.resolve(n.args[3])) &&
			g.immVal(n.args[3]) == 0xc0 && g.nodes[g.resolve(n.args[4])].label == "false" {
			m := g.immVal(n.args[1])
			if m != 0 && bits.OnesCount32(m) <= 8 {
				if leafID < 0 {
					leafID = u
					leafMask = m
					return true
				}
				return leafID == u
			}
		}
		switch {
		case n.label == "lin" && len(n.args) >= 2:
			for _, t := range n.args[:n.comm] {
				tn := g.nodes[g.resolve(t)]
				if !check(tn.args[1], d-1) {
					return false
				}
			}
			return true
		case (n.label == "shr.u32" || n.label == "shr.s32") && len(n.args) == 2 && isImm(g, g.resolve(n.args[1])):
			return check(n.args[0], d-1)
		case n.label == "or" && len(n.args) == 2:
			return check(n.args[0], d-1) && check(n.args[1], d-1)
		case n.label == "PRMT" && len(n.args) == 3 && isImm(g, g.resolve(n.args[1])):
			return check(n.args[0], d-1) && check(n.args[2], d-1)
		case n.label == "LOP3.LUT" && len(n.args) == 5 && isImm(g, g.resolve(n.args[3])) && g.nodes[g.resolve(n.args[4])].label == "false":
			return check(n.args[0], d-1) && check(n.args[1], d-1) && check(n.args[2], d-1)
		}
		return false
	}
	if !check(root, 12) || leafID < 0 {
		return 0, false
	}
	var bitPos [8]uint
	nb := 0
	for m := leafMask; m != 0; m &= m - 1 {
		bitPos[nb] = uint(bits.TrailingZeros32(m))
		nb++
	}
	var eval func(u int, lv uint32) uint32
	eval = func(u int, lv uint32) uint32 {
		u = g.resolve(u)
		if u == leafID {
			return lv
		}
		if isImm(g, u) {
			return g.immVal(u)
		}
		n := g.nodes[u]
		switch n.label {
		case "lin":
			acc := g.immVal(n.args[len(n.args)-1])
			for _, t := range n.args[:n.comm] {
				tn := g.nodes[g.resolve(t)]
				acc += g.immVal(tn.args[0]) * eval(tn.args[1], lv)
			}
			return acc
		case "shr.u32":
			s := g.immVal(n.args[1])
			if s >= 32 {
				return 0
			}
			return eval(n.args[0], lv) >> s
		case "shr.s32":
			s := min(uint32(31), g.immVal(n.args[1]))
			return uint32(int32(eval(n.args[0], lv)) >> s)
		case "or":
			return eval(n.args[0], lv) | eval(n.args[1], lv)
		case "PRMT":
			return evalPRMT(eval(n.args[0], lv), g.immVal(n.args[1]), eval(n.args[2], lv))
		case "LOP3.LUT":
			return evalLOP3(eval(n.args[0], lv), eval(n.args[1], lv), eval(n.args[2], lv), g.immVal(n.args[3]))
		}
		return 0
	}
	var orBits uint32
	for c := 0; c < (1 << nb); c++ {
		var lv uint32
		for b := 0; b < nb; b++ {
			if c>>b&1 != 0 {
				lv |= 1 << bitPos[b]
			}
		}
		orBits |= eval(root, lv)
	}
	return orBits, true
}

func (g *graph) hasUndef(id, depth int) bool {
	id = g.resolve(id)
	if strings.HasPrefix(g.nodes[id].label, "undef") {
		return true
	}
	if depth <= 0 {
		return false
	}
	for _, a := range g.nodes[id].args {
		if g.hasUndef(a, depth-1) {
			return true
		}
	}
	return false
}

// nonzeroPred returns a predicate expression equivalent to (r != 0) when r
// is a predicate or predicate-tree packed into a GPR.
func (g *graph) nonzeroPred(r int) (int, bool) {
	r = g.resolve(r)
	rootKey := uint64(uint32(r))<<6 | 32
	if p, seen := g.predMemo[rootKey]; seen {
		return p, p >= 0
	}
	// Do not rewrite an already-canonical single-bit test (u & 1) != 0.
	if n := g.nodes[r]; n.label == "LOP3.LUT" && len(n.args) == 5 &&
		g.nodes[g.resolve(n.args[2])].label == "imm:0x0" &&
		isImm(g, g.resolve(n.args[1])) && g.immVal(n.args[1]) == 1 &&
		isImm(g, g.resolve(n.args[3])) && g.immVal(n.args[3]) == 0xc0 &&
		g.nodes[g.resolve(n.args[4])].label == "false" {
		g.predMemo[rootKey] = -1
		return 0, false
	}
	seen := map[uint64]bool{}
	if !g.canPred(r, 32, seen) || len(seen) > 512 {
		g.predMemo[rootKey] = -1
		return 0, false
	}
	return g.buildPred(r, 32), true
}

// canPred reports whether every value along bit b (or != 0 when b == 32) of v
// reduces to boolean predicates without reading unmodeled or undefined bits.
func (g *graph) canPred(v int, b uint32, seen map[uint64]bool) bool {
	v = g.resolve(v)
	key := uint64(uint32(v))<<6 | uint64(b)
	if p, ok := g.predMemo[key]; ok {
		return p >= 0
	}
	if seen[key] {
		return true
	}
	seen[key] = true
	if len(seen) > 512 {
		return false
	}
	n := g.nodes[v]
	if isImm(g, v) {
		return true
	}
	if n.label == "assume" && len(n.args) == 2 {
		return g.canPred(n.args[0], b, seen)
	}
	if strings.HasPrefix(n.label, "phi:") && len(n.args) >= 2 && len(n.args) <= 8 {
		for _, a := range n.args {
			if !g.canPred(a, b, seen) {
				return false
			}
		}
		return true
	}
	if n.label == "sel" && len(n.args) == 3 {
		return g.canPred(n.args[1], b, seen) && g.canPred(n.args[2], b, seen)
	}
	if n.label == "or" && len(n.args) == 2 {
		return g.canPred(n.args[0], b, seen) && g.canPred(n.args[1], b, seen)
	}
	if b == 32 {
		switch {
		case n.label == "P2R" && len(n.args) == 9 && g.nodes[g.resolve(n.args[0])].label == "imm:0x0" && isImm(g, g.resolve(n.args[1])):
			m := g.immVal(n.args[1]) & 0x7f
			return m != 0 && m&(m-1) == 0
		case n.label == "lin" && n.comm == 1 && len(n.args) == 2 && g.nodes[g.resolve(n.args[1])].label == "imm:0x0":
			tn := g.nodes[g.resolve(n.args[0])]
			coef := g.immVal(tn.args[0])
			atom := g.resolve(tn.args[1])
			return coef != 0 && bits.TrailingZeros32(coef)+bits.Len32(g.nonZeroBits(atom, 24)) <= 32 && g.canPred(atom, 32, seen)
		case n.label == "LOP3.LUT" && len(n.args) == 5 &&
			g.nodes[g.resolve(n.args[2])].label == "imm:0x0" &&
			isImm(g, g.resolve(n.args[1])) &&
			isImm(g, g.resolve(n.args[3])) && g.immVal(n.args[3]) == 0xc0 &&
			g.nodes[g.resolve(n.args[4])].label == "false":
			m := g.immVal(n.args[1])
			if m == 1 {
				return true
			}
			return m != 0 && m&(m-1) == 0 && g.canPred(n.args[0], uint32(bits.TrailingZeros32(m)), seen)
		}
		return false
	}
	switch {
	case n.label == "P2R" && len(n.args) == 9 && isImm(g, g.resolve(n.args[1])):
		m := g.immVal(n.args[1]) & 0x7f
		if b < 7 && (m>>b)&1 != 0 {
			return true
		}
		return g.canPred(n.args[0], b, seen)
	case n.label == "shr.u32" && len(n.args) == 2 && isImm(g, g.resolve(n.args[1])):
		s := g.immVal(n.args[1])
		if s >= 32 || b+s >= 32 {
			return true
		}
		return g.canPred(n.args[0], b+s, seen)
	case n.label == "shr.s32" && len(n.args) == 2 && isImm(g, g.resolve(n.args[1])):
		s := g.immVal(n.args[1])
		nb := b + s
		if s >= 31 || nb >= 31 {
			nb = 31
		}
		return g.canPred(n.args[0], nb, seen)
	case n.label == "LOP3.LUT" && len(n.args) == 5 &&
		g.nodes[g.resolve(n.args[2])].label == "imm:0x0" &&
		isImm(g, g.resolve(n.args[1])) &&
		isImm(g, g.resolve(n.args[3])) && g.immVal(n.args[3]) == 0xc0 &&
		g.nodes[g.resolve(n.args[4])].label == "false":
		m := g.immVal(n.args[1])
		if (m>>b)&1 == 0 || (b == 0 && m == 1) {
			return true
		}
		return g.canPred(n.args[0], b, seen)
	case n.label == "lin" && len(n.args) >= 2:
		k := g.immVal(n.args[len(n.args)-1])
		used := k
		hitAtom := -1
		var hitCoef uint32
		for _, t := range n.args[:n.comm] {
			tn := g.nodes[g.resolve(t)]
			coef := g.immVal(tn.args[0])
			atom := g.resolve(tn.args[1])
			ab := g.nonZeroBits(atom, 24)
			if coef == 0 || ab == 0 {
				continue
			}
			var tb uint32
			if coef&(coef-1) == 0 {
				tb = ab << bits.TrailingZeros32(coef)
			} else {
				tz := bits.TrailingZeros32(coef) + bits.TrailingZeros32(ab)
				if tz < 32 {
					tb = ^uint32(0) << tz
				}
			}
			if used&tb != 0 {
				return false
			}
			used |= tb
			if (tb>>b)&1 != 0 {
				hitAtom = atom
				hitCoef = coef
			}
		}
		if (k>>b)&1 != 0 || hitAtom < 0 {
			return true
		}
		if hitCoef&(hitCoef-1) == 0 {
			s := uint32(bits.TrailingZeros32(hitCoef))
			return b >= s && g.canPred(hitAtom, b-s, seen)
		}
	}
	return false
}

// buildPred constructs the predicate node verified by canPred.
func (g *graph) buildPred(v int, b uint32) int {
	v = g.resolve(v)
	key := uint64(uint32(v))<<6 | uint64(b)
	if p, ok := g.predMemo[key]; ok && p >= 0 {
		return p
	}
	n := g.nodes[v]
	side, pc := g.nodeOrigin(v)
	save := func(res int) int {
		g.predMemo[key] = res
		return res
	}
	if isImm(g, v) {
		val := g.immVal(v)
		cond := val != 0
		if b < 32 {
			cond = (val>>b)&1 != 0
		}
		if !cond {
			return save(g.add(side, pc, "false", 0))
		}
		return save(g.add(side, pc, "true", 0))
	}
	if n.label == "assume" && len(n.args) == 2 {
		return save(g.add(side, pc, "assume", 0, g.buildPred(n.args[0], b), g.resolve(n.args[1])))
	}
	if strings.HasPrefix(n.label, "phi:") {
		if p, ok := g.phiPredMemo[key]; ok {
			return save(g.resolve(p))
		}
		p := g.fresh(side, pc, n.label)
		g.phiPredMemo[key] = p
		g.predMemo[key] = p
		preds := make([]int, len(n.args))
		for j, a := range n.args {
			aj := g.resolve(a)
			if aj == v {
				preds[j] = p
				continue
			}
			preds[j] = g.buildPred(aj, b)
		}
		if only, ok := g.trivialPhi(p, preds); ok {
			g.setAlias(p, only)
			return save(only)
		}
		g.nodes[p].args = preds
		g.edges[p] = g.edges[v]
		return p
	}
	if n.label == "sel" && len(n.args) == 3 {
		c := g.resolve(n.args[0])
		pt := g.buildPred(n.args[1], b)
		pf := g.buildPred(n.args[2], b)
		switch {
		case pt == pf:
			return save(pt)
		case g.nodes[pt].label == "true" && g.nodes[pf].label == "false":
			return save(c)
		case g.nodes[pt].label == "false" && g.nodes[pf].label == "true":
			return save(g.notNode(side, pc, c))
		default:
			return save(g.add(side, pc, "sel", 0, c, pt, pf))
		}
	}
	if n.label == "or" && len(n.args) == 2 {
		pa := g.buildPred(n.args[0], b)
		pb := g.buildPred(n.args[1], b)
		if g.nodes[pa].label == "false" {
			return save(pb)
		}
		if g.nodes[pb].label == "false" || pa == pb {
			return save(pa)
		}
		return save(g.add(side, pc, "sel", 0, pa, g.add(side, pc, "true", 0), pb))
	}
	if b == 32 {
		switch {
		case n.label == "P2R":
			m := g.immVal(n.args[1]) & 0x7f
			return save(g.resolve(n.args[2+bits.TrailingZeros32(m)]))
		case n.label == "lin":
			tn := g.nodes[g.resolve(n.args[0])]
			return save(g.buildPred(tn.args[1], 32))
		case n.label == "LOP3.LUT":
			m := g.immVal(n.args[1])
			if m == 1 {
				return save(g.add(side, pc, "ISETP.NE.AND", 2, v, g.add(side, pc, "imm:0x0", 0), g.add(side, pc, "true", 0)))
			}
			return save(g.buildPred(n.args[0], uint32(bits.TrailingZeros32(m))))
		}
	}
	switch {
	case n.label == "P2R":
		m := g.immVal(n.args[1]) & 0x7f
		if b < 7 && (m>>b)&1 != 0 {
			return save(g.resolve(n.args[2+b]))
		}
		return save(g.buildPred(n.args[0], b))
	case n.label == "shr.u32":
		s := g.immVal(n.args[1])
		if s >= 32 || b+s >= 32 {
			return save(g.add(side, pc, "false", 0))
		}
		return save(g.buildPred(n.args[0], b+s))
	case n.label == "shr.s32":
		s := g.immVal(n.args[1])
		nb := b + s
		if s >= 31 || nb >= 31 {
			nb = 31
		}
		return save(g.buildPred(n.args[0], nb))
	case n.label == "LOP3.LUT":
		m := g.immVal(n.args[1])
		if (m>>b)&1 == 0 {
			return save(g.add(side, pc, "false", 0))
		}
		if b == 0 && m == 1 {
			return save(g.add(side, pc, "ISETP.NE.AND", 2, v, g.add(side, pc, "imm:0x0", 0), g.add(side, pc, "true", 0)))
		}
		return save(g.buildPred(n.args[0], b))
	case n.label == "lin":
		k := g.immVal(n.args[len(n.args)-1])
		if (k>>b)&1 != 0 {
			return save(g.add(side, pc, "true", 0))
		}
		for _, t := range n.args[:n.comm] {
			tn := g.nodes[g.resolve(t)]
			coef := g.immVal(tn.args[0])
			atom := g.resolve(tn.args[1])
			ab := g.nonZeroBits(atom, 24)
			if coef == 0 || ab == 0 {
				continue
			}
			tb := ab << bits.TrailingZeros32(coef)
			if (tb>>b)&1 != 0 {
				return save(g.buildPred(atom, b-uint32(bits.TrailingZeros32(coef))))
			}
		}
		return save(g.add(side, pc, "false", 0))
	}
	return g.add(side, pc, "false", 0)
}

func (g *graph) simplifyZeroCmp(i int) bool {
	n := g.nodes[i]
	if len(n.args) != 3 || g.nodes[g.resolve(n.args[2])].label != "true" {
		return false
	}
	a0, a1 := g.resolve(n.args[0]), g.resolve(n.args[1])
	r := a0
	if g.nodes[r].label == "imm:0x0" {
		r = a1
	} else if g.nodes[a1].label != "imm:0x0" {
		return false
	}
	p, ok := g.nonzeroPred(r)
	if !ok {
		return false
	}
	if n.label == "ISETP.EQ.AND" {
		side, pc := g.nodeOrigin(i)
		p = g.notNode(side, pc, p)
	}
	return g.setAlias(i, p)
}

func (g *graph) simplifyLOP3(i int) bool {
	n := g.nodes[i]
	args := [5]int{
		g.resolve(n.args[0]),
		g.resolve(n.args[1]),
		g.resolve(n.args[2]),
		g.resolve(n.args[3]),
		g.resolve(n.args[4]),
	}
	side, pc := g.nodeOrigin(i)
	x := &blockExec{fx: &fn{g: g, side: side}, pc: pc, guard: -1}
	v, ok := x.integer("LOP3.LUT", args[:])
	if !ok {
		return false
	}
	v = g.resolve(v)
	if v == i {
		return false
	}
	if vn := g.nodes[v]; vn.label == "LOP3.LUT" && len(vn.args) == 5 &&
		g.resolve(vn.args[0]) == args[0] && g.resolve(vn.args[1]) == args[1] &&
		g.resolve(vn.args[2]) == args[2] && g.resolve(vn.args[3]) == args[3] &&
		g.resolve(vn.args[4]) == args[4] {
		return false
	}
	return g.setAlias(i, v)
}

func (g *graph) simplifyShr(i int) bool {
	n := g.nodes[i]
	a0, a1 := g.resolve(n.args[0]), g.resolve(n.args[1])
	if !isImm(g, a1) {
		return false
	}
	s := g.immVal(a1)
	side, pc := g.nodeOrigin(i)
	x := &blockExec{fx: &fn{g: g, side: side}, pc: pc, guard: -1}
	v := g.resolve(x.shr(a0, s))
	if v == i {
		return false
	}
	if vn := g.nodes[v]; vn.label == "shr.u32" && len(vn.args) == 2 &&
		g.resolve(vn.args[0]) == a0 && isImm(g, g.resolve(vn.args[1])) && g.immVal(vn.args[1]) == s {
		return false
	}
	return g.setAlias(i, v)
}

func (g *graph) simplifyShrS32(i int) bool {
	n := g.nodes[i]
	a0, a1 := g.resolve(n.args[0]), g.resolve(n.args[1])
	if !isImm(g, a1) {
		return false
	}
	s := g.immVal(a1)
	side, pc := g.nodeOrigin(i)
	x := &blockExec{fx: &fn{g: g, side: side}, pc: pc, guard: -1}
	v := g.resolve(x.shrS32(a0, s))
	if v == i {
		return false
	}
	if vn := g.nodes[v]; vn.label == "shr.s32" && len(vn.args) == 2 &&
		g.resolve(vn.args[0]) == a0 && isImm(g, g.resolve(vn.args[1])) && g.immVal(vn.args[1]) == s {
		return false
	}
	return g.setAlias(i, v)
}

func (g *graph) simplifyOr(i int) bool {
	n := g.nodes[i]
	a0, a1 := g.resolve(n.args[0]), g.resolve(n.args[1])
	side, pc := g.nodeOrigin(i)
	switch {
	case g.nodes[a0].label == "imm:0x0":
		return g.setAlias(i, a1)
	case g.nodes[a1].label == "imm:0x0" || a0 == a1:
		return g.setAlias(i, a0)
	case isImm(g, a0) && isImm(g, a1):
		return g.setAlias(i, g.add(side, pc, fmt.Sprintf("imm:%#x", g.immVal(a0)|g.immVal(a1)), 0))
	case g.nonZeroBits(a0, 24)&g.nonZeroBits(a1, 24) == 0:
		x := &blockExec{fx: &fn{g: g, side: side}, pc: pc, guard: -1}
		return g.setAlias(i, x.node(x.lin(a0).plus(x.lin(a1))))
	}
	return false
}

func (g *graph) simplifyPRMT(i int) bool {
	n := g.nodes[i]
	args := [3]int{g.resolve(n.args[0]), g.resolve(n.args[1]), g.resolve(n.args[2])}
	side, pc := g.nodeOrigin(i)
	x := &blockExec{fx: &fn{g: g, side: side}, pc: pc, guard: -1}
	v, ok := x.integer("PRMT", args[:])
	if !ok {
		return false
	}
	v = g.resolve(v)
	if v == i {
		return false
	}
	if vn := g.nodes[v]; vn.label == "PRMT" && len(vn.args) == 3 &&
		g.resolve(vn.args[0]) == args[0] && g.resolve(vn.args[1]) == args[1] && g.resolve(vn.args[2]) == args[2] {
		return false
	}
	return g.setAlias(i, v)
}

func (g *graph) simplifyVec(i int) bool {
	n := g.nodes[i]
	a0, a1 := g.resolve(n.args[0]), g.resolve(n.args[1])
	side, pc := g.nodeOrigin(i)
	x := &blockExec{fx: &fn{g: g, side: side}, pc: pc, guard: -1}
	v, ok := x.lea64(a0, a1)
	if !ok {
		return false
	}
	return g.setAlias(i, v)
}

func (g *graph) simplifyShlAdd64(i int) bool {
	n := g.nodes[i]
	v0, sNode, base := g.resolve(n.args[0]), g.resolve(n.args[1]), g.resolve(n.args[2])
	if g.nodes[v0].label != "vec" || len(g.nodes[v0].args) != 2 || !isImm(g, sNode) {
		return false
	}
	a, h := g.resolve(g.nodes[v0].args[0]), g.resolve(g.nodes[v0].args[1])
	s := g.immVal(sNode)
	side, pc := g.nodeOrigin(i)
	x := &blockExec{fx: &fn{g: g, side: side}, pc: pc, guard: -1}
	var label string
	switch {
	case g.nodes[h].label == "imm:0x0":
		label = "mad64.u32"
	case g.nodes[h].label == "shr.s32" && len(g.nodes[h].args) == 2 &&
		g.resolve(g.nodes[h].args[0]) == a && isImm(g, g.resolve(g.nodes[h].args[1])) && g.immVal(g.nodes[h].args[1]) == 31:
		label = "mad64.s32"
	default:
		if hl := x.lin(h); len(hl.terms) > 1 || hl.k != 0 {
			for _, t := range hl.terms {
				if t.coef != 1 {
					continue
				}
				p1 := g.nodes[g.resolve(t.atom)]
				if p1.label != "part:1" {
					continue
				}
				wholeM := g.resolve(p1.args[0])
				if g.resolve(x.part(wholeM, 0)) == a {
					extra := hl.addTerm(t.atom, ^uint32(0))
					bhi2 := x.node(x.lin(x.part(base, 1)).plus(extra.scale(1 << s)))
					whole := x.add("shlAdd64", 0, wholeM, x.imm(uint64(s)), x.vec([]int{x.part(base, 0), bhi2}))
					x.part(whole, 0)
					return g.setAlias(i, whole)
				}
			}
		}
		return false
	}
	whole := x.add(label, 2, a, x.imm(1<<s), base)
	x.part(whole, 0)
	return g.setAlias(i, whole)
}

func (g *graph) simplifyAddx(i int) bool {
	n := g.nodes[i]
	side, pc := g.nodeOrigin(i)
	x := &blockExec{fx: &fn{g: g, side: side}, pc: pc, guard: -1}
	v := g.resolve(x.addx(n.args[:n.comm], n.args[len(n.args)-1]))
	if v == i || g.nodes[v].label == "addx" {
		return false
	}
	return g.setAlias(i, v)
}

func (g *graph) simplifyAdd64(i int) bool {
	n := g.nodes[i]
	side, pc := g.nodeOrigin(i)
	x := &blockExec{fx: &fn{g: g, side: side}, pc: pc, guard: -1}
	zVec := g.resolve(x.vec([]int{x.imm(0), x.imm(0)}))
	need := false
	for idx, a := range n.args {
		r := g.resolve(a)
		if r != a || r == zVec || (idx > 0 && r < g.resolve(n.args[idx-1])) {
			need = true
			break
		}
		rn := g.nodes[r]
		if rn.label == "add64" || ((rn.label == "mad64.u32" || rn.label == "mad64.s32" || rn.label == "shlAdd64") && len(rn.args) == 3 && g.resolve(rn.args[2]) != zVec) {
			need = true
			break
		}
	}
	if !need {
		return false
	}
	v := g.resolve(x.add64Words(n.args))
	if v == i {
		return false
	}
	return g.setAlias(i, v)
}

func (g *graph) simplifyPart(i int) bool {
	n := g.nodes[i]
	k, err := strconv.Atoi(strings.TrimPrefix(n.label, "part:"))
	if err != nil {
		return false
	}
	side, pc := g.nodeOrigin(i)
	x := &blockExec{fx: &fn{g: g, side: side}, pc: pc, guard: -1}
	arg := g.resolve(n.args[0])
	an := g.nodes[arg]
	switch {
	case k == 1000 && len(an.args) == 3:
		if x.zeroCarry(an.label, []int{g.resolve(an.args[0]), g.resolve(an.args[1]), g.resolve(an.args[2])}) {
			return g.setAlias(i, x.leaf("false"))
		}
	case an.label == "vec" && k >= 0 && k < len(an.args):
		return g.setAlias(i, g.resolve(an.args[k]))
	case k == 0 && (an.label == "mad64.u32" || an.label == "mad64.s32" || an.label == "shlAdd64" || an.label == "add64") && len(an.args) >= 2:
		return g.setAlias(i, x.part(arg, 0))
	}
	return false
}

// rehash aliases each node to an earlier one with its label and resolved
// arguments, as add would have had the arguments been known, and reports
// whether it aliased any. Phis are never shared.
func (g *graph) rehash(seen map[uint64]int, nextSame []int) bool {
	_ = seen
	_ = nextSame
	clear(g.intern)
	changed := false
	for i := range g.nodes {
		n := &g.nodes[i]
		if n.label == "nop" || strings.HasPrefix(n.label, "phi:") {
			g.nextIntern[i] = -1
			continue
		}
		for idx, a := range n.args {
			n.args[idx] = g.resolve(a)
		}
		h := hashNode(n.label, n.comm, n.args)
		head, ok := g.intern[h]
		if !ok {
			g.nextIntern[i] = -1
			g.intern[h] = i
			continue
		}
		matched := false
		for j := head; j >= 0; j = g.nextIntern[j] {
			nj := &g.nodes[j]
			if nj.label == n.label && nj.comm == n.comm && slices.Equal(nj.args, n.args) {
				if n.alias < 0 && g.setAlias(i, g.resolve(j)) {
					changed = true
				}
				g.nextIntern[i] = -1
				matched = true
				break
			}
		}
		if !matched {
			g.nextIntern[i] = head
			g.intern[h] = i
		}
	}
	return changed
}

// flatten re-normalizes lin node i when a term's atom has become a lin
// or an immediate, as resolving a phi or assume can make it, and reports
// whether it aliased the node.
func (g *graph) flatten(i int) bool {
	n := g.nodes[i]
	side, pc := g.nodeOrigin(i)
	x := &blockExec{fx: &fn{g: g, side: side}, pc: pc, guard: -1}
	need := false
	prev := -1
	var seenBuf [8]int
	seen := seenBuf[:0]
	for _, t := range n.args[:n.comm] {
		tn := g.nodes[g.resolve(t)]
		coef := g.immVal(tn.args[0])
		a := g.resolve(tn.args[1])
		if slices.Contains(seen, a) || a < prev {
			need = true
			break
		}
		seen = append(seen, a)
		prev = a
		if g.nodes[a].label == "lin" || isImm(g, a) {
			need = true
			break
		}
		if tz := bits.TrailingZeros32(coef); tz > 0 && g.resolve(x.demand(a, 32-tz)) != a {
			need = true
			break
		}
		if nd := g.nodes[a]; nd.label == "LOP3.LUT" && len(nd.args) == 5 &&
			g.nodes[g.resolve(nd.args[2])].label == "imm:0x0" &&
			isImm(g, g.resolve(nd.args[1])) &&
			isImm(g, g.resolve(nd.args[3])) && g.immVal(nd.args[3]) == 0xc0 {
			if m := g.immVal(nd.args[1]); m != 0 && bits.TrailingZeros32(m) > 0 {
				need = true
				break
			}
		}
	}
	if !need {
		return false
	}
	var l linear
	l.k = g.immVal(n.args[len(n.args)-1])
	for _, t := range n.args[:n.comm] {
		tn := g.nodes[g.resolve(t)]
		l = l.plus(x.lin(tn.args[1]).scale(g.immVal(tn.args[0])))
	}
	v := g.resolve(x.node(l))
	if v == i {
		return false
	}
	return g.setAlias(i, v)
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

// trivialPhi reports whether every incoming value of phi i, other than i
// itself, strips to one node, and returns the outermost assume wrapper shared
// by all those incoming edges so dominating path conditions survive diamonds.
func (g *graph) trivialPhi(i int, args []int) (int, bool) {
	base := -1
	first := -1
	for _, a := range args {
		s := g.strip(a)
		if s == i {
			continue
		}
		if base < 0 {
			base = s
			first = g.resolve(a)
			continue
		}
		if s != base {
			return 0, false
		}
	}
	if base < 0 {
		return 0, false
	}
	for cand := first; ; {
		allHave := true
		for _, a := range args {
			if g.strip(a) == i {
				continue
			}
			found := false
			for cur := g.resolve(a); ; {
				if cur == cand {
					found = true
					break
				}
				if g.nodes[cur].label != "assume" {
					break
				}
				cur = g.resolve(g.nodes[cur].args[0])
			}
			if !found {
				allHave = false
				break
			}
		}
		if allHave {
			return cand, true
		}
		if g.nodes[cand].label != "assume" {
			return base, true
		}
		cand = g.resolve(g.nodes[cand].args[0])
	}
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

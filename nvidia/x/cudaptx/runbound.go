package cudaptx

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// ErrUnboundedRun reports a kernel in which some path can run without end
// between two stop points: a loop with no stop point in it whose trip count
// the analysis cannot prove.
var ErrUnboundedRun = errors.New("cudaptx: run between stop points is not bounded")

// A RunBound bounds how long one thread of a kernel runs between stop
// points, the instructions at which it reads a flag that can end its work.
type RunBound struct {
	// Stops are the indices into Kernel.Instructions of the stop points,
	// ascending.
	Stops []int

	// MaxRun is the most PTX instructions one thread executes on any path
	// from the kernel's entry, or from just after a stop point, to the next
	// stop point or the end of the kernel, that stop point included.
	MaxRun int64
}

// maxTrips bounds the trip counts StopRuns proves; a counted loop with more
// iterations is refused rather than simulated.
const maxTrips = 1 << 24

// maxRun bounds MaxRun, so that products of trip counts cannot overflow.
const maxRun = 1 << 50

// StopRuns returns the stop points of k, the instructions for which stop
// reports true, and the longest run between them.
//
// A loop bounds a run only if every cycle through it passes a stop point,
// or it is a counted loop: its one back edge is a branch on a setp that
// compares a register with an immediate, the register's only definition in
// the loop is an add or sub of an immediate in the same straight-line code
// as that setp and branch, and its only definition outside the loop is a
// mov of an immediate that every entry to the loop passes. The trip count
// is found by running the induction; a count above 2^24 is refused. A loop
// bounded only by a clock or a deadline, such as a bounded wait that
// polls %globaltimer, bounds the run's time but not its instructions, and
// is refused like an unbounded one, with [ErrUnboundedRun].
//
// A counted loop's cost is its trip count times the longest path through
// its body, so MaxRun is an upper bound, not an exact count.
func StopRuns(k *Kernel, stop func(i int) bool) (RunBound, error) {
	if k == nil || !k.Body || len(k.Instructions) == 0 {
		return RunBound{}, fmt.Errorf("cudaptx: stop runs: no kernel body")
	}
	g, err := newInstGraph(k)
	if err != nil {
		return RunBound{}, fmt.Errorf("cudaptx: stop runs of %s: %w", k.Name, err)
	}
	var rb RunBound
	isStop := make([]bool, len(k.Instructions))
	for i := range k.Instructions {
		if stop(i) {
			isStop[i] = true
			rb.Stops = append(rb.Stops, i)
		}
	}
	reach := g.reachable()
	// A run ends at a stop: in the run graph a stop has no successors, and
	// the instructions after it start runs of their own.
	all := make(map[int]bool)
	starts := map[int]bool{0: true}
	for i := range k.Instructions {
		if !reach[i] {
			continue
		}
		all[i] = true
		if isStop[i] {
			for _, s := range g.succ[i] {
				starts[s] = true
			}
		}
	}
	edges := func(i int) []int {
		if isStop[i] {
			return nil
		}
		return g.succ[i]
	}
	a := runAnalysis{k: k, g: g}
	rb.MaxRun, err = a.longest(all, edges, starts)
	if err != nil {
		return RunBound{}, fmt.Errorf("cudaptx: stop runs of %s: %w", k.Name, err)
	}
	return rb, nil
}

// An instGraph is a kernel's control flow at instruction granularity.
type instGraph struct {
	succ, pred [][]int
}

func newInstGraph(k *Kernel) (*instGraph, error) {
	blocks, bsucc, err := flowGraph(k)
	if err != nil {
		return nil, err
	}
	n := len(k.Instructions)
	g := &instGraph{succ: make([][]int, n), pred: make([][]int, n)}
	add := func(a, b int) {
		g.succ[a] = append(g.succ[a], b)
		g.pred[b] = append(g.pred[b], a)
	}
	for b, blk := range blocks {
		for i := blk.start; i+1 < blk.end; i++ {
			add(i, i+1)
		}
		for _, s := range bsucc[b] {
			add(blk.end-1, blocks[s].start)
		}
	}
	return g, nil
}

func (g *instGraph) reachable() []bool {
	seen := make([]bool, len(g.succ))
	stack := []int{0}
	seen[0] = true
	for len(stack) > 0 {
		i := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for _, s := range g.succ[i] {
			if !seen[s] {
				seen[s] = true
				stack = append(stack, s)
			}
		}
	}
	return seen
}

type runAnalysis struct {
	k *Kernel
	g *instGraph
}

// longest returns the most instructions on any path in the subgraph of
// nodes and edges that starts at one of starts. Each cycle must be a
// counted loop, which costs its trip count times its body.
func (a *runAnalysis) longest(nodes map[int]bool, edges func(int) []int, starts map[int]bool) (int64, error) {
	succ := func(i int) []int {
		var out []int
		for _, s := range edges(i) {
			if nodes[s] {
				out = append(out, s)
			}
		}
		return out
	}
	comps, comp := sccs(nodes, succ)
	weight := make([]int64, len(comps))
	for c, members := range comps {
		cyclic := len(members) > 1
		if !cyclic {
			for _, s := range succ(members[0]) {
				cyclic = cyclic || s == members[0]
			}
		}
		if !cyclic {
			weight[c] = 1
			continue
		}
		w, err := a.loopCost(members, comp, c, succ, starts)
		if err != nil {
			return 0, err
		}
		weight[c] = w
	}
	// sccs returns components in reverse topological order: every edge
	// between components goes to one already seen.
	dp := make([]int64, len(comps))
	var best int64
	for c, members := range comps {
		var tail int64
		for _, m := range members {
			for _, s := range succ(m) {
				if comp[s] != c {
					tail = max(tail, dp[comp[s]])
				}
			}
		}
		dp[c] = weight[c] + tail
		if dp[c] > maxRun {
			return 0, fmt.Errorf("%w: run longer than %d instructions", ErrUnboundedRun, int64(maxRun))
		}
	}
	for s := range starts {
		if nodes[s] {
			best = max(best, dp[comp[s]])
		}
	}
	return best, nil
}

// loopCost returns the cost of the cyclic component members: its trip
// count, proved by provedTrips, times the longest path through it from its
// header with the back edge removed.
func (a *runAnalysis) loopCost(members []int, comp []int, c int, succ func(int) []int, starts map[int]bool) (int64, error) {
	in := make(map[int]bool, len(members))
	for _, m := range members {
		in[m] = true
	}
	// The header is the one member entered from outside the component, by
	// an edge or as the start of a run.
	headers := map[int]bool{}
	for _, m := range members {
		if starts[m] {
			headers[m] = true
		}
		for _, p := range a.g.pred[m] {
			if !in[p] {
				headers[m] = true
			}
		}
	}
	first := members[0]
	for _, m := range members {
		first = min(first, m)
	}
	where := fmt.Sprintf("loop at line %d", a.k.Instructions[first].Line)
	if len(headers) != 1 {
		return 0, fmt.Errorf("%w: %s has %d entries", ErrUnboundedRun, where, len(headers))
	}
	var h int
	for m := range headers {
		h = m
	}
	where = fmt.Sprintf("loop at line %d", a.k.Instructions[h].Line)
	var latches []int
	for _, m := range members {
		for _, s := range succ(m) {
			if s == h {
				latches = append(latches, m)
			}
		}
	}
	if len(latches) != 1 {
		return 0, fmt.Errorf("%w: %s has no stop point and %d back edges", ErrUnboundedRun, where, len(latches))
	}
	trips, err := a.provedTrips(in, h, latches[0])
	if err != nil {
		return 0, fmt.Errorf("%w: %s has no stop point and no proven trip count: %v", ErrUnboundedRun, where, err)
	}
	body, err := a.longest(in, func(i int) []int {
		var out []int
		for _, s := range succ(i) {
			if s != h {
				out = append(out, s)
			}
		}
		return out
	}, map[int]bool{h: true})
	if err != nil {
		return 0, err
	}
	if body > maxRun/trips {
		return 0, fmt.Errorf("%w: %s runs more than %d instructions", ErrUnboundedRun, where, int64(maxRun))
	}
	return trips * body, nil
}

// provedTrips returns how many times the counted loop of nodes in, with
// header h and back edge from latch, runs its body.
func (a *runAnalysis) provedTrips(in map[int]bool, h, latch int) (int64, error) {
	insts := a.k.Instructions
	br := insts[latch]
	if br.Mnemonic != "bra" || br.Predicate == "" {
		return 0, fmt.Errorf("back edge is not a conditional branch")
	}
	pred, negated := strings.TrimPrefix(br.Predicate, "@"), false
	if strings.HasPrefix(pred, "!") {
		pred, negated = pred[1:], true
	}
	// The straight-line code ending at the branch: each instruction's only
	// predecessor is the one before it.
	start := latch
	for start > 0 && in[start-1] && len(a.g.pred[start]) == 1 && a.g.pred[start][0] == start-1 && start != h {
		start--
	}
	setp := -1
	for i := latch - 1; i >= start; i-- {
		if setp < 0 && defines(insts[i], pred) {
			setp = i
		}
	}
	if setp < 0 || insts[setp].Mnemonic != "setp" || insts[setp].Predicate != "" {
		return 0, fmt.Errorf("predicate %s is not set by an unguarded setp before the branch", pred)
	}
	cmpOp, cmpType, ok := setpParts(insts[setp].Opcode)
	ops := operands(insts[setp].Operands)
	if !ok || len(ops) != 3 || ops[0] != pred {
		return 0, fmt.Errorf("setp %q is not a comparison of a register with an immediate", insts[setp].Raw)
	}
	limit, ok := immediate(ops[2])
	if !ok || !isRegister(ops[1]) {
		return 0, fmt.Errorf("setp %q does not compare a register with an immediate", strings.TrimSpace(insts[setp].Raw))
	}
	reg := ops[1]
	var defsIn []int
	for i := range insts {
		if in[i] && defines(insts[i], pred) && i != setp {
			return 0, fmt.Errorf("predicate %s is set twice in the loop", pred)
		}
		if in[i] && defines(insts[i], reg) {
			defsIn = append(defsIn, i)
		}
	}
	if len(defsIn) != 1 || defsIn[0] < start || defsIn[0] >= latch {
		return 0, fmt.Errorf("%s is not defined once in the loop, beside its setp", reg)
	}
	step := defsIn[0]
	inc, ok := increment(insts[step], reg, reg)
	if !ok {
		// nvcc also steps a counter through a copy: t = reg + imm, then
		// mov reg, t after the setp has read reg.
		inc, ok = a.copiedIncrement(in, start, step, reg)
	}
	if !ok {
		return 0, fmt.Errorf("%s is updated by %q, not an add or sub of an immediate", reg, strings.TrimSpace(insts[step].Raw))
	}
	init, err := a.initial(in, h, reg)
	if err != nil {
		return 0, err
	}
	width := 32
	if strings.HasSuffix(cmpType, "64") {
		width = 64
	}
	signed := strings.HasPrefix(cmpType, "s")
	mask := ^uint64(0) >> (64 - width)
	v := uint64(init) & mask
	lim := uint64(limit) & mask
	for n := int64(1); n <= maxTrips; n++ {
		var c bool
		if step < setp {
			v = (v + uint64(inc)) & mask
			c = compare(cmpOp, v, lim, width, signed)
		} else {
			c = compare(cmpOp, v, lim, width, signed)
			v = (v + uint64(inc)) & mask
		}
		if c == negated {
			return n, nil
		}
	}
	return 0, fmt.Errorf("more than %d trips", maxTrips)
}

// initial returns the immediate that reg holds on every entry to the loop
// with nodes in and header h.
func (a *runAnalysis) initial(in map[int]bool, h int, reg string) (int64, error) {
	insts := a.k.Instructions
	def := -1
	for i := range insts {
		if !in[i] && defines(insts[i], reg) {
			if def >= 0 {
				return 0, fmt.Errorf("%s is defined more than once outside the loop", reg)
			}
			def = i
		}
	}
	if def < 0 {
		return 0, fmt.Errorf("%s is not initialized outside the loop", reg)
	}
	ops := operands(insts[def].Operands)
	if insts[def].Mnemonic != "mov" || insts[def].Predicate != "" || len(ops) != 2 {
		return 0, fmt.Errorf("%s is initialized by %q, not a mov of an immediate", reg, strings.TrimSpace(insts[def].Raw))
	}
	v, ok := immediate(ops[1])
	if !ok {
		return 0, fmt.Errorf("%s is initialized by %q, not a mov of an immediate", reg, strings.TrimSpace(insts[def].Raw))
	}
	// Every entry to the loop must pass def: with def removed, no path from
	// the kernel's entry or from an exit of the loop reaches the header from
	// outside the loop.
	if in[0] {
		return 0, fmt.Errorf("the loop begins the kernel")
	}
	seen := map[int]bool{0: true}
	stack := []int{0}
	for i := range insts {
		if in[i] {
			for _, s := range a.g.succ[i] {
				if !in[s] && !seen[s] {
					seen[s] = true
					stack = append(stack, s)
				}
			}
		}
	}
	for len(stack) > 0 {
		i := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if i == def {
			continue
		}
		for _, s := range a.g.succ[i] {
			if s == h {
				return 0, fmt.Errorf("the loop can be entered without passing %q", strings.TrimSpace(insts[def].Raw))
			}
			if !in[s] && !seen[s] {
				seen[s] = true
				stack = append(stack, s)
			}
		}
	}
	return v, nil
}

// increment returns the constant inst adds to src to write dst, if inst
// is "add dst, src, imm", "add dst, imm, src" or "sub dst, src, imm".
func increment(inst Instruction, dst, src string) (int64, bool) {
	ops := operands(inst.Operands)
	if inst.Predicate != "" || len(ops) != 3 || ops[0] != dst {
		return 0, false
	}
	switch inst.Mnemonic {
	case "add":
		if ops[1] == src {
			return immediate(ops[2])
		}
		if ops[2] == src {
			return immediate(ops[1])
		}
	case "sub":
		if ops[1] == src {
			v, ok := immediate(ops[2])
			return -v, ok
		}
	}
	return 0, false
}

// copiedIncrement returns the constant the loop adds to reg when its one
// definition in the loop, insts[step], is "mov reg, t" and t's one
// definition in the loop is "add t, reg, imm" (or sub) earlier in the same
// straight-line code that starts at start.
func (a *runAnalysis) copiedIncrement(in map[int]bool, start, step int, reg string) (int64, bool) {
	insts := a.k.Instructions
	ops := operands(insts[step].Operands)
	if insts[step].Mnemonic != "mov" || insts[step].Predicate != "" || len(ops) != 2 || !isRegister(ops[1]) {
		return 0, false
	}
	t := ops[1]
	def := -1
	for i := range insts {
		if in[i] && defines(insts[i], t) {
			if def >= 0 {
				return 0, false
			}
			def = i
		}
	}
	if def < start || def >= step {
		return 0, false
	}
	return increment(insts[def], t, reg)
}

// noDest lists the mnemonics whose first operand is not written.
var noDest = map[string]bool{
	"st": true, "red": true, "bra": true, "ret": true, "exit": true, "trap": true,
	"bar": true, "barrier": true, "membar": true, "fence": true, "prefetch": true,
	"prefetchu": true, "cp": true, "call": true, "brkpt": true, "nanosleep": true,
	"pmevent": true, "griddepcontrol": true, "mbarrier": true, "elect": true,
}

// defines reports whether inst may write reg.
func defines(inst Instruction, reg string) bool {
	if noDest[inst.Mnemonic] {
		return false
	}
	ops := operands(inst.Operands)
	if len(ops) == 0 {
		return false
	}
	dst := strings.Trim(ops[0], "{} ")
	for _, d := range strings.FieldsFunc(dst, func(r rune) bool { return r == ',' || r == '|' || r == ' ' }) {
		if d == reg {
			return true
		}
	}
	return false
}

// operands splits an operand list on top-level commas.
func operands(s string) []string {
	var out []string
	depth, from := 0, 0
	for i, r := range s {
		switch r {
		case '{', '[':
			depth++
		case '}', ']':
			depth--
		case ',':
			if depth == 0 {
				out = append(out, strings.TrimSpace(s[from:i]))
				from = i + 1
			}
		}
	}
	if t := strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(s[from:]), ";")); t != "" {
		out = append(out, t)
	}
	return out
}

func isRegister(s string) bool { return strings.HasPrefix(s, "%") && !strings.ContainsAny(s, "+[]{} ") }

// immediate parses a PTX integer literal.
func immediate(s string) (int64, bool) {
	s = strings.TrimSuffix(strings.TrimSpace(s), "U")
	if v, err := strconv.ParseInt(s, 0, 64); err == nil {
		return v, true
	}
	if v, err := strconv.ParseUint(s, 0, 64); err == nil {
		return int64(v), true
	}
	return 0, false
}

// setpParts returns the comparison and type of an integer setp opcode,
// such as "ne" and "s32" from "setp.ne.s32".
func setpParts(opcode string) (op, typ string, ok bool) {
	f := strings.Split(opcode, ".")
	if len(f) != 3 || f[0] != "setp" {
		return "", "", false
	}
	switch f[2] {
	case "s32", "u32", "b32", "s64", "u64", "b64":
	default:
		return "", "", false
	}
	switch f[1] {
	case "eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs":
		return f[1], f[2], true
	}
	return "", "", false
}

// compare evaluates a setp comparison of width-bit values a and b.
func compare(op string, a, b uint64, width int, signed bool) bool {
	switch op {
	case "eq":
		return a == b
	case "ne":
		return a != b
	case "lo":
		signed = false
		op = "lt"
	case "ls":
		signed = false
		op = "le"
	case "hi":
		signed = false
		op = "gt"
	case "hs":
		signed = false
		op = "ge"
	}
	var less, equal bool
	equal = a == b
	if signed {
		shift := uint(64 - width)
		less = int64(a<<shift)>>shift < int64(b<<shift)>>shift
	} else {
		less = a < b
	}
	switch op {
	case "lt":
		return less
	case "le":
		return less || equal
	case "gt":
		return !less && !equal
	case "ge":
		return !less
	}
	return false
}

// sccs returns the strongly connected components of the graph of nodes and
// succ, in reverse topological order, and each node's component index.
func sccs(nodes map[int]bool, succ func(int) []int) ([][]int, []int) {
	n := 0
	for i := range nodes {
		n = max(n, i+1)
	}
	comp := make([]int, n)
	index := make([]int, n)
	low := make([]int, n)
	onStack := make([]bool, n)
	for i := range comp {
		comp[i], index[i] = -1, -1
	}
	var comps [][]int
	var stack []int
	next := 0
	// Iterative Tarjan: each frame is a node and how many of its
	// successors have been visited.
	type frame struct {
		v, i int
		s    []int
	}
	order := make([]int, 0, len(nodes))
	for v := range nodes {
		order = append(order, v)
	}
	slices.Sort(order)
	for _, root := range order {
		if index[root] >= 0 {
			continue
		}
		frames := []frame{{v: root, s: succ(root)}}
		index[root], low[root] = next, next
		next++
		stack = append(stack, root)
		onStack[root] = true
		for len(frames) > 0 {
			f := &frames[len(frames)-1]
			if f.i < len(f.s) {
				w := f.s[f.i]
				f.i++
				if index[w] < 0 {
					index[w], low[w] = next, next
					next++
					stack = append(stack, w)
					onStack[w] = true
					frames = append(frames, frame{v: w, s: succ(w)})
				} else if onStack[w] {
					low[f.v] = min(low[f.v], index[w])
				}
				continue
			}
			v := f.v
			frames = frames[:len(frames)-1]
			if len(frames) > 0 {
				p := frames[len(frames)-1].v
				low[p] = min(low[p], low[v])
			}
			if low[v] == index[v] {
				var members []int
				for {
					w := stack[len(stack)-1]
					stack = stack[:len(stack)-1]
					onStack[w] = false
					comp[w] = len(comps)
					members = append(members, w)
					if w == v {
						break
					}
				}
				comps = append(comps, members)
			}
		}
	}
	return comps, comp
}

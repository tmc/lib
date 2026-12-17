package ptxdrf

import (
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// prog is one entry prepared for exploration.
type prog struct {
	f       *ptxast.Func
	ins     []*ptxast.Instr
	block   []int // block of each pc
	first   []int // first pc of each block
	target  map[int]int
	ipdom   []int // immediate post-dominator block, or -1 for the exit
	succs   [][]int
	shared  map[string]bool
	n       int
	dims    [3]int
	opt     Options
	memSync bool // the entry synchronizes through memory, which is not modeled
	conds   map[string]*cond
	den     *denominator // nil outside Check
	// regNames holds the declared registers, which inline assembly
	// may name without a % prefix.
	regNames map[string]bool
	// win is set in the step of barrier induction.
	win *window
}

var errNoShape = errors.New("no .reqntid or .maxntid and no Options.Block")

func newProg(m *ptxast.Module, f *ptxast.Func, opt Options) (*prog, error) {
	p := &prog{f: f, target: make(map[int]int), shared: make(map[string]bool), opt: opt, conds: map[string]*cond{}}
	for _, d := range m.Decls {
		if v, ok := d.(*ptxast.Var); ok && v.Space == "shared" {
			for _, dd := range v.Declared {
				p.shared[dd.Name] = true
			}
		}
	}
	p.regNames = map[string]bool{}
	ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
		if v, ok := s.(*ptxast.Var); ok && v.Space == "shared" {
			for _, dd := range v.Declared {
				p.shared[dd.Name] = true
			}
		}
		if v, ok := s.(*ptxast.Var); ok && v.Space == "reg" {
			for _, dd := range v.Declared {
				p.regNames[dd.Name] = true
			}
		}
		return true
	})
	// Inline assembly names its block-scoped registers without a %
	// prefix, which the parser reads as symbols.
	ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
		if in, ok := s.(*ptxast.Instr); ok {
			for i, a := range in.Args {
				in.Args[i] = p.regOperand(a)
			}
		}
		return true
	})
	scopeRegs(f)
	g := ptxpass.NewCFG(f)
	at := make(map[*ptxast.Instr]int)
	for _, b := range g.Blocks {
		p.first = append(p.first, len(p.ins))
		for _, in := range b.Instrs {
			at[in] = len(p.ins)
			p.ins = append(p.ins, in)
			p.block = append(p.block, b.Index)
		}
		var s []int
		for _, x := range b.Succs {
			s = append(s, x.Index)
		}
		p.succs = append(p.succs, s)
	}
	for in, b := range g.Target {
		p.target[at[in]] = p.first[b.Index]
	}
	p.ipdom = postDominators(p.succs)
	p.n, p.dims = opt.Block[0]*opt.Block[1]*opt.Block[2], opt.Block
	if p.n == 0 {
		p.n, p.dims = blockThreads(f)
	}
	if p.n == 0 {
		return nil, errNoShape
	}
	for _, in := range p.ins {
		if memorySync(in) {
			p.memSync = true
		}
	}
	return p, nil
}

// memorySync reports whether in can synchronize threads through memory,
// which the checker does not model.
func memorySync(in *ptxast.Instr) bool {
	switch in.Mnemonic {
	case "atom", "red":
		return true
	case "ld", "st":
		return in.HasMod("acquire") || in.HasMod("release") || in.HasMod("volatile") || in.HasMod("relaxed")
	case "fence", "membar":
		// Fences are modeled; they synchronize only with the mbarrier
		// operations they make patterns with.
		return false
	}
	return false
}

func blockThreads(f *ptxast.Func) (int, [3]int) {
	for _, name := range []string{".reqntid", ".maxntid"} {
		for _, d := range f.Attrs {
			if d.Name != name {
				continue
			}
			dims := [3]int{1, 1, 1}
			fields := strings.Split(d.Args, ",")
			if len(fields) > 3 {
				return 0, dims
			}
			for i, s := range fields {
				var v int
				if _, err := fmt.Sscan(strings.TrimSpace(s), &v); err != nil || v < 1 {
					return 0, dims
				}
				dims[i] = v
			}
			n := dims[0] * dims[1] * dims[2]
			if n > 1024 {
				return 0, dims
			}
			return n, dims
		}
	}
	return 0, [3]int{}
}

// postDominators returns the immediate post-dominator of each block, or
// -1 when only the exit post-dominates it.
func postDominators(succs [][]int) []int {
	n := len(succs)
	exit := n
	pdom := make([][]bool, n+1)
	for i := range pdom {
		pdom[i] = make([]bool, n+1)
		for j := range pdom[i] {
			pdom[i][j] = true
		}
	}
	pdom[exit] = make([]bool, n+1)
	pdom[exit][exit] = true
	for changed := true; changed; {
		changed = false
		for b := n - 1; b >= 0; b-- {
			ss := succs[b]
			if len(ss) == 0 {
				ss = []int{exit}
			}
			next := make([]bool, n+1)
			for j := range next {
				next[j] = true
			}
			for _, s := range ss {
				for j := range next {
					next[j] = next[j] && pdom[s][j]
				}
			}
			next[b] = true
			if !slices.Equal(next, pdom[b]) {
				pdom[b], changed = next, true
			}
		}
	}
	ipdom := make([]int, n)
	for b := range n {
		ipdom[b] = -1
		// The immediate post-dominator is the strict post-dominator
		// that every other strict post-dominator post-dominates.
		for c := range n {
			if c == b || !pdom[b][c] {
				continue
			}
			imm := true
			for d := range n {
				if d != b && d != c && pdom[b][d] && !pdom[c][d] {
					imm = false
					break
				}
			}
			if imm {
				ipdom[b] = c
				break
			}
		}
	}
	return ipdom
}

type evKind uint8

const (
	evAccess    evKind = iota
	evBar              // bar.sync, barrier.sync, bar.red: arrive and wait
	evBarArrive        // bar.arrive: arrive only
	evWarpSync         // bar.warp.sync
	evInit             // mbarrier.init
	evArrive           // mbarrier.arrive, arrive.expect_tx, expect_tx
	evWait             // a blocking mbarrier parity wait
	evCopy             // cp.async.bulk into shared memory with complete_tx
	evBulkRead         // cp.async.bulk from shared memory, bulk-group completion
	evCommit           // cp.async.bulk.commit_group
	evWaitGroup        // cp.async.bulk.wait_group
	evFence            // fence.proxy.async
	evMemFence         // fence.sc, fence.acq_rel, fence.acquire, fence.release, membar
	evInval            // mbarrier.inval
)

// An event is one step of a group in program order. All members of the
// group at the time share its position in their traces; members lists the
// threads that perform it.
type event struct {
	kind    evKind
	pc      int
	line    int
	prev    int
	depth   int
	members []int // threads that perform it
	owners  []int // the group's members, whose traces hold it
	maybe   bool
	iter    int

	// accesses
	write, atomic bool
	addr          *val
	off           int64
	size          int64
	sizeKnown     bool

	// synchronization
	key     string
	occ     int
	count   int64
	counted bool // evBar or evBarArrive names its thread count
	tx      int64
	parity  []int64
	group   int    // bulk-group count for evWaitGroup
	mask    uint32 // member mask of evWarpSync
	read    bool   // evWaitGroup is wait_group.read
	// relaxed marks an mbarrier update or wait that orders no memory:
	// .relaxed, or a standalone expect_tx, which PTX allows only as
	// .relaxed. A relaxed wait still observes its phase, so it still
	// blocks until the phase completes.
	relaxed bool
	// acquire and release give an evMemFence's semantics.
	acquire, release bool
	// oneshot marks the wait of a one-shot test assumed true: a phase
	// that never completes makes the world infeasible, not a deadlock.
	oneshot bool
	// pre marks an event of the induction step that precedes the
	// loop. Its pairs are the base's to check.
	pre bool
}

type gstate uint8

const (
	running gstate = iota
	exited
	truncated
	split
)

// A group is a set of threads at the same program point with the same
// history.
type group struct {
	members []int
	pc      int
	regs    map[string]*val
	preds   map[string]*pval
	last    int
	back    map[int]int
	iter    int
	occ     map[string]int
	state   gstate
	pre     bool // in the induction step, not yet at the loop's header
}

func (g *group) clone() *group {
	h := *g
	h.regs = maps.Clone(g.regs)
	h.preds = maps.Clone(g.preds)
	h.back = maps.Clone(g.back)
	h.occ = maps.Clone(g.occ)
	return &h
}

// A world is one exploration: an assignment to the uniform conditions met
// so far, and the groups and events that follow from it.
type world struct {
	groups  []*group // all groups, including finished ones
	queue   []int    // indexes of running groups
	assume  map[string]bool
	order   []string // conditions in the order assumed
	ev      []event
	steps   int
	unknown []Note
	bound   []Note // back edges where a group stopped at the unroll bound before an access
	heads   []int  // pc of each bound note's loop header
}

func (w *world) clone() *world {
	v := &world{
		assume: maps.Clone(w.assume),
		order:  slices.Clone(w.order),
		ev:     slices.Clip(w.ev),
		steps:  w.steps,
		queue:  slices.Clone(w.queue),
	}
	v.unknown = slices.Clip(w.unknown)
	v.bound = slices.Clip(w.bound)
	v.heads = slices.Clip(w.heads)
	for _, g := range w.groups {
		v.groups = append(v.groups, g.clone())
	}
	return v
}

// errFork asks the explorer to fork the world on a condition.
type errFork struct{ cond string }

func (e *errFork) Error() string { return "fork on " + e.cond }

// errAbort ends the world with an unknown verdict.
type errAbort struct{ note Note }

func (e *errAbort) Error() string { return e.note.Reason }

func (p *prog) abort(pc int, format string, args ...any) error {
	return &errAbort{Note{Line: p.ins[pc].Line, Reason: fmt.Sprintf(format, args...)}}
}

// explore runs every world to completion and calls done on each.
func (p *prog) explore(done func(*world)) error {
	root := &group{pc: 0, regs: map[string]*val{}, preds: map[string]*pval{}, last: -1, back: map[int]int{}, occ: map[string]int{}, pre: p.win != nil}
	for t := range p.n {
		root.members = append(root.members, t)
	}
	stack := []*world{{groups: []*group{root}, queue: []int{0}, assume: map[string]bool{}}}
	worlds := 0
	for len(stack) > 0 {
		w := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		err := p.run(w)
		var f *errFork
		var a *errAbort
		switch {
		case err == nil:
			worlds++
			done(w)
		case asFork(err, &f):
			if worlds+len(stack) >= p.opt.maxWorlds() {
				return fmt.Errorf("more than %d paths", p.opt.maxWorlds())
			}
			for _, b := range []bool{false, true} {
				v := w.clone()
				v.assume[f.cond] = b
				v.order = append(v.order, condText(f.cond, b))
				stack = append(stack, v)
			}
		case asAbort(err, &a):
			worlds++
			w.unknown = append(w.unknown, a.note)
			done(w)
		default:
			return err
		}
	}
	return nil
}

func asFork(err error, f **errFork) bool {
	x, ok := err.(*errFork)
	*f = x
	return ok
}

func asAbort(err error, a **errAbort) bool {
	x, ok := err.(*errAbort)
	*a = x
	return ok
}

func condText(c string, b bool) string {
	if b {
		return c
	}
	return condNot(c)
}

func (p *prog) run(w *world) error {
	for len(w.queue) > 0 {
		gi := w.queue[0]
		g := w.groups[gi]
		if err := p.runGroup(w, g); err != nil {
			return err
		}
		if g.state != running {
			w.queue = w.queue[1:]
		}
	}
	return nil
}

// runGroup runs g until it ends, splits or forks the world.
func (p *prog) runGroup(w *world, g *group) error {
	for g.state == running {
		if g.pc >= len(p.ins) {
			g.state = exited
			return nil
		}
		w.steps++
		if w.steps > p.opt.maxSteps() {
			return p.abort(g.pc, "more than %d steps", p.opt.maxSteps())
		}
		if err := p.step(w, g); err != nil {
			return err
		}
	}
	return nil
}

// emit appends an event performed by threads of g.
func (w *world) emit(g *group, e event) int {
	e.prev = g.last
	if g.last >= 0 {
		e.depth = w.ev[g.last].depth + 1
	} else {
		e.depth = 1
	}
	if e.members == nil {
		e.members = g.members
	}
	e.owners = g.members
	e.iter = g.iter
	e.pre = g.pre
	w.ev = append(w.ev, e)
	g.last = len(w.ev) - 1
	return g.last
}

// guard returns the members of g for which in runs, those for which that
// is unknown, and an error when it depends on a uniform condition the
// world has not decided.
func (p *prog) guard(w *world, g *group, in *ptxast.Instr) (run, maybe []int, err error) {
	if in.Guard == nil {
		return g.members, nil, nil
	}
	pv := g.preds[in.Guard.Pred]
	if pv == nil {
		return nil, g.members, nil
	}
	if pv.cond != "" {
		b, ok := w.assume[pv.cond]
		if !ok {
			if nb, ok := w.assume[condNot(pv.cond)]; ok {
				b = !nb
			} else {
				return nil, nil, &errFork{pv.cond}
			}
		}
		if b != in.Guard.Neg {
			return g.members, nil, nil
		}
		return nil, nil, nil
	}
	for _, t := range g.members {
		switch b := pv.bits[t]; {
		case b < 0:
			maybe = append(maybe, t)
		case (b == 1) != in.Guard.Neg:
			run = append(run, t)
		}
	}
	return run, maybe, nil
}

func (p *prog) step(w *world, g *group) error {
	if p.win != nil && g.pre && g.pc == p.win.l.head {
		p.enter(w, g)
	}
	in := p.ins[g.pc]
	if p.win != nil && !g.pre && in.Mnemonic == "bra" && p.win.l.exits(p, g.pc) {
		// S1: every thread leaves the loop in the same iteration.
		if pv := g.preds[in.Guard.Pred]; pv == nil || pv.cond == "" {
			return p.abort(g.pc, "the loop's exit at line %d is not a uniform condition", in.Line)
		}
	}
	run, maybe, err := p.guard(w, g, in)
	if err != nil {
		return err
	}
	if in.Mnemonic == "bra" || in.Mnemonic == "brx" {
		return p.branch(w, g, in, run, maybe)
	}
	if len(run) == 0 && len(maybe) == 0 {
		g.pc++
		return nil
	}
	switch in.Mnemonic {
	case "ret", "exit", "trap":
		if len(maybe) > 0 || len(run) != len(g.members) {
			return p.abort(g.pc, "%s under a guard that does not hold for every thread", in.Mnemonic)
		}
		g.state = exited
		return nil
	case "call":
		return p.abort(g.pc, "call is not modeled")
	}
	handled, err := p.sync(w, g, in, run, maybe)
	if err != nil || handled {
		if err == nil {
			g.pc++
		}
		return err
	}
	if err := p.access(w, g, in, run, maybe); err != nil {
		return err
	}
	p.define(g, in, run, maybe)
	g.pc++
	return nil
}

// branch takes a direct branch for the threads of g in run.
func (p *prog) branch(w *world, g *group, in *ptxast.Instr, run, maybe []int) error {
	if in.Mnemonic == "brx" {
		return p.abort(g.pc, "indirect branch")
	}
	tgt, ok := p.target[g.pc]
	if !ok {
		return p.abort(g.pc, "branch target not found")
	}
	if len(maybe) > 0 {
		return p.hammock(w, g)
	}
	if len(run) == len(g.members) {
		return p.jump(w, g, tgt)
	}
	if len(run) == 0 {
		g.pc++
		return nil
	}
	// Split: the threads in run take the branch.
	taken := g.clone()
	fall := g.clone()
	in2 := make(map[int]bool, len(run))
	for _, t := range run {
		in2[t] = true
	}
	taken.members, fall.members = nil, nil
	for _, t := range g.members {
		if in2[t] {
			taken.members = append(taken.members, t)
		} else {
			fall.members = append(fall.members, t)
		}
	}
	fall.pc++
	g.state = split
	if err := p.jump(w, taken, tgt); err != nil {
		return err
	}
	for _, h := range []*group{taken, fall} {
		w.groups = append(w.groups, h)
		if h.state == running {
			w.queue = append(w.queue, len(w.groups)-1)
		}
	}
	return nil
}

func (p *prog) jump(w *world, g *group, tgt int) error {
	if tgt <= g.pc {
		g.back[tgt]++
		g.iter++
		if p.win != nil && tgt == p.win.l.head && !g.pre {
			// The step covers iterations J and J+1.
			if g.back[tgt] > 1 {
				g.state = truncated
				return nil
			}
		} else if g.back[tgt] > p.opt.unroll() {
			if exit, ok := p.skipLoop(g, tgt); ok {
				g.pc = exit
				return nil
			}
			// The group stops here. What it would do next is not in
			// the unit: if that includes an access or a barrier,
			// the unit cannot prove or dismiss it.
			g.state = truncated
			if pc := p.reachesAccess(tgt); pc >= 0 {
				w.bound = append(w.bound, Note{Line: p.ins[g.pc].Line,
					Reason: fmt.Sprintf("unroll bound reached: the back edge to line %d is taken more than %d times, and %s at line %d is not explored after it", p.ins[tgt].Line, p.opt.unroll(), p.ins[pc].Opcode(), p.ins[pc].Line)})
				w.heads = append(w.heads, tgt)
			}
			return nil
		}
	}
	g.pc = tgt
	return nil
}

// reachesAccess returns the pc of an instruction reachable from pc that
// accesses shared or global memory or synchronizes, or -1.
func (p *prog) reachesAccess(pc int) int {
	seen := map[int]bool{}
	stack := []int{p.block[pc]}
	for len(stack) > 0 {
		b := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if seen[b] {
			continue
		}
		seen[b] = true
		start, last := p.first[b], len(p.ins)
		if b == p.block[pc] {
			start = pc
		}
		if b+1 < len(p.first) {
			last = p.first[b+1]
		}
		for x := start; x < last; x++ {
			in := p.ins[x]
			if effect(in, p) != "" && in.Mnemonic != "ret" && in.Mnemonic != "exit" {
				return x
			}
			switch in.Mnemonic {
			case "ld", "st", "atom", "red", "ldu":
				if in.HasMod("global") {
					return x
				}
			}
		}
		stack = append(stack, p.succs[b]...)
	}
	return -1
}

// hammock skips the region between a branch whose outcome is unknown per
// thread and its immediate post-dominator, when the region neither
// accesses shared memory nor synchronizes. Registers it may write become
// unknown.
func (p *prog) hammock(w *world, g *group) error {
	b := p.block[g.pc]
	end := p.ipdom[b]
	seen := map[int]bool{}
	stack := slices.Clone(p.succs[b])
	for len(stack) > 0 {
		x := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if x == end || seen[x] {
			continue
		}
		seen[x] = true
		stack = append(stack, p.succs[x]...)
	}
	// Walk the region in block order, so the note names the same
	// instruction on every run.
	for _, x := range sortedBlocks(seen) {
		last := len(p.ins)
		if x+1 < len(p.first) {
			last = p.first[x+1]
		}
		for pc := p.first[x]; pc < last; pc++ {
			in := p.ins[pc]
			if reason := effect(in, p); reason != "" {
				return p.abort(g.pc, "branch outcome unknown per thread, and its region has %s at line %d", reason, in.Line)
			}
			defs, _, _ := ptxpass.Access(in)
			for _, r := range defs {
				delete(g.regs, r)
				delete(g.preds, r)
				g.regs[r] = unknownVal
			}
		}
	}
	if end < 0 {
		g.state = exited
		return nil
	}
	return p.jump(w, g, p.first[end])
}

// effect names what in does beyond writing registers and global memory,
// or returns "".
func effect(in *ptxast.Instr, p *prog) string {
	switch in.Mnemonic {
	case "ret", "exit", "trap":
		return "a return"
	case "bar", "barrier", "mbarrier", "fence", "membar", "tcgen05", "wgmma", "cp", "call", "elect", "setmaxnreg":
		return in.Mnemonic
	case "ld", "st", "atom", "red", "ldmatrix", "stmatrix", "ldu":
		if in.HasMod("global") || in.HasMod("param") || in.HasMod("const") || in.HasMod("local") {
			return ""
		}
		return "a memory access that may be shared"
	}
	return ""
}

// special returns the value of a special register.
func (p *prog) special(name string) *val {
	c := make([]int64, p.n)
	dx, dy := p.dims[0], p.dims[1]
	switch name {
	case "%tid.x":
		for t := range c {
			c[t] = int64(t % dx)
		}
	case "%tid.y":
		for t := range c {
			c[t] = int64(t / dx % dy)
		}
	case "%tid.z":
		for t := range c {
			c[t] = int64(t / (dx * dy))
		}
	case "%laneid":
		for t := range c {
			c[t] = int64(t % 32)
		}
	case "%ntid.x", "%ntid.y", "%ntid.z":
		v := p.dims[name[len(name)-1]-'x']
		for t := range c {
			c[t] = int64(v)
		}
	case "%ctaid.x", "%ctaid.y", "%ctaid.z", "%nctaid.x", "%nctaid.y", "%nctaid.z",
		"%clusterid.x", "%clusterid.y", "%clusterid.z", "%cluster_ctarank", "%cluster_nctarank",
		"%cluster_ctaid.x", "%cluster_ctaid.y", "%cluster_ctaid.z", "%dynamic_smem_size":
		return &val{c: c, sym: []term{{name, 1}}}
	default:
		return unknownVal
	}
	return &val{c: c}
}

func (p *prog) konst(k int64) *val {
	c := make([]int64, p.n)
	for t := range c {
		c[t] = k
	}
	return &val{c: c}
}

// param returns the index of the kernel parameter named name, or -1.
func (p *prog) param(name string) int {
	i := 0
	for _, q := range p.f.Params {
		for _, d := range q.Declared {
			if d.Name == name {
				return i
			}
			i++
		}
	}
	return -1
}

// operand returns the integer value of x for g.
func (p *prog) operand(g *group, x ptxast.Operand) *val {
	switch x := x.(type) {
	case *ptxast.Reg:
		if ptx.IsSpecialRegister(x.Base()) {
			return p.special(x.Name)
		}
		if v := g.regs[x.Name]; v != nil {
			return v
		}
		return unknownVal
	case *ptxast.Imm:
		if k, ok := x.Int(); ok {
			return p.konst(k)
		}
	case *ptxast.Sym:
		if p.shared[x.Name] {
			v := p.konst(x.Offset)
			v.sym = []term{{"&" + x.Name, 1}}
			return v
		}
		if i := p.param(x.Name); i >= 0 {
			v := p.konst(x.Offset)
			v.sym = []term{{fmt.Sprintf("&param:%d", i), 1}}
			return v
		}
	}
	return unknownVal
}

// setReg writes v to register r for the threads in run, keeping other
// members' values; maybe threads get an unknown value.
func (p *prog) setReg(g *group, r string, v *val, run, maybe []int) {
	if len(maybe) > 0 {
		g.regs[r] = unknownVal
		return
	}
	if len(run) == len(g.members) {
		g.regs[r] = v
		return
	}
	old := g.regs[r]
	if old == nil || old.unknown || v.unknown || old.symKey() != v.symKey() {
		g.regs[r] = unknownVal
		return
	}
	c := slices.Clone(old.c)
	for _, t := range run {
		c[t] = v.c[t]
	}
	g.regs[r] = &val{c: c, sym: v.sym}
}

func (p *prog) setPred(g *group, r string, v *pval, run, maybe []int) {
	if len(run) == len(g.members) && len(maybe) == 0 {
		g.preds[r] = v
		return
	}
	old := g.preds[r]
	bits := make([]int8, p.n)
	for t := range bits {
		bits[t] = -1
	}
	if old != nil && old.cond == "" {
		copy(bits, old.bits)
	}
	if v.cond == "" {
		for _, t := range run {
			bits[t] = v.bits[t]
		}
	} else {
		for _, t := range run {
			bits[t] = -1
		}
	}
	for _, t := range maybe {
		bits[t] = -1
	}
	g.preds[r] = &pval{bits: bits}
}

func (p *prog) unknownPred() *pval {
	bits := make([]int8, p.n)
	for t := range bits {
		bits[t] = -1
	}
	return &pval{bits: bits}
}

// width returns the bit width and signedness of an integer type modifier.
func width(in *ptxast.Instr) (int, bool) {
	for _, m := range slices.Backward(in.Mods) {
		if len(m) >= 2 && (m[0] == 'u' || m[0] == 's' || m[0] == 'b') {
			var n int
			if _, err := fmt.Sscan(m[1:], &n); err == nil && (n == 8 || n == 16 || n == 32 || n == 64) {
				return n, m[0] == 's'
			}
		}
	}
	return 64, false
}

func wrap(x int64, bits int, signed bool) int64 {
	if bits >= 64 {
		return x
	}
	x &= 1<<bits - 1
	if signed && x&(1<<(bits-1)) != 0 {
		x -= 1 << bits
	}
	return x
}

// define updates the registers in writes.
func (p *prog) define(g *group, in *ptxast.Instr, run, maybe []int) {
	if len(in.Args) == 0 {
		return
	}
	dst, isReg := in.Args[0].(*ptxast.Reg)
	if in.Mnemonic == "setp" || in.Mnemonic == "and" || in.Mnemonic == "or" || in.Mnemonic == "xor" || in.Mnemonic == "not" || in.Mnemonic == "mov" || in.Mnemonic == "selp" {
		if in.HasMod("pred") || in.Mnemonic == "setp" {
			p.definePred(g, in, run, maybe)
			return
		}
	}
	if in.Mnemonic == "shfl" || in.Mnemonic == "elect" {
		p.defineWarp(g, in, run, maybe)
		return
	}
	var v *val
	if isReg {
		v = p.eval(g, in)
		if v.unknown {
			v = p.opaque(g, in)
		}
	}
	defs, _, _ := ptxpass.Access(in)
	for _, r := range defs {
		if isReg && r == dst.Name && v != nil {
			p.setReg(g, r, v, run, maybe)
			continue
		}
		p.setReg(g, r, unknownVal, g.members, nil)
		if _, ok := g.preds[r]; ok {
			g.preds[r] = p.unknownPred()
		}
	}
}

// opaque returns a pure instruction's result as a new uniform unknown
// when every input is the same for all members of g, named by the
// instruction and its inputs so that equal computations get equal names.
func (p *prog) opaque(g *group, in *ptxast.Instr) *val {
	if !pureOp[in.Mnemonic] && !(in.Mnemonic == "ld" && in.HasMod("param")) {
		return unknownVal
	}
	var b strings.Builder
	b.WriteString(in.Opcode())
	b.WriteByte('(')
	for i, x := range in.Args[1:] {
		v := p.operand(g, x)
		if _, isPred := x.(*ptxast.Reg); isPred && g.preds[x.(*ptxast.Reg).Name] != nil {
			pv := g.preds[x.(*ptxast.Reg).Name]
			if pv.cond == "" {
				k, ok := uniformBits(g, pv)
				if !ok {
					return unknownVal
				}
				fmt.Fprint(&b, k)
			} else {
				b.WriteString(pv.cond)
			}
		} else {
			c, ok := v.uniformOver(g.members)
			if !ok {
				return unknownVal
			}
			fmt.Fprintf(&b, "%s%+d", v.symKey(), c)
		}
		if i+2 < len(in.Args) {
			b.WriteString(", ")
		}
	}
	b.WriteByte(')')
	v := p.konst(0)
	v.sym = []term{{b.String(), 1}}
	return v
}

var pureOp = map[string]bool{
	"add": true, "sub": true, "mul": true, "mad": true, "div": true, "rem": true,
	"min": true, "max": true, "abs": true, "neg": true, "and": true, "or": true, "xor": true, "not": true,
	"shl": true, "shr": true, "shf": true, "bfe": true, "bfi": true, "clz": true, "popc": true, "prmt": true,
	"mov": true, "cvt": true, "cvta": true, "selp": true, "slct": true, "mul24": true, "mad24": true, "brev": true, "bfind": true,
}

// floatType reports whether in has a floating-point type modifier.
func floatType(in *ptxast.Instr) bool {
	for _, m := range in.Mods {
		if m == "bf16" || m == "bf16x2" || m == "tf32" || len(m) >= 3 && m[0] == 'f' && m[1] >= '0' && m[1] <= '9' {
			return true
		}
	}
	return false
}

// intType reports whether m is a scalar integer type: u, s or b of 8,
// 16, 32 or 64 bits.
func intType(m string) bool {
	switch m {
	case "u8", "u16", "u32", "u64", "s8", "s16", "s32", "s64", "b8", "b16", "b32", "b64":
		return true
	}
	return false
}

// evalMods lists, per instruction eval models, the modifiers other than
// a scalar integer type that it evaluates exactly. Any other modifier
// changes the value in a way eval does not model (PTX 9.7.1).
var evalMods = map[string][]string{
	"mov": nil, "cvt": nil, "selp": nil, "neg": nil, "not": nil,
	"and": nil, "or": nil, "xor": nil, "shl": nil, "shr": nil,
	"min": nil, "max": nil, "div": nil, "rem": nil,
	"add": {"sat"}, "sub": {"sat"},
	"mul": {"lo", "hi", "wide"}, "mad": {"lo", "wide"},
	"cvta": {"to", "global", "shared", "shared::cta", "shared::cluster", "local", "const", "param"},
	"ld":   {"param"},
}

// modeled reports whether eval models every modifier of in.
func modeled(in *ptxast.Instr) bool {
	extra, ok := evalMods[in.Mnemonic]
	if !ok {
		return false
	}
	types := 0
	for _, m := range in.Mods {
		switch {
		case intType(m):
			types++
		case !slices.Contains(extra, m):
			return false
		}
	}
	if in.Mnemonic == "cvt" {
		return types == 2
	}
	return types == 1
}

// eval returns the value in writes to its first operand, or unknown.
// Operands are read at the instruction's type, and the result is
// exact: an instruction or modifier eval does not model gives unknown.
func (p *prog) eval(g *group, in *ptxast.Instr) *val {
	if !modeled(in) {
		return unknownVal
	}
	arg := func(i int) *val {
		if i >= len(in.Args) {
			return unknownVal
		}
		return p.operand(g, in.Args[i])
	}
	bits, signed := width(in)
	// lin returns a + kb*b at the given width. The symbolic parts do
	// not wrap: the checker assumes address arithmetic does not.
	lin := func(a, b *val, kb int64, bits int) *val {
		if a.unknown || b.unknown {
			return unknownVal
		}
		c := make([]int64, p.n)
		for _, t := range g.members {
			c[t] = a.c[t] + kb*b.c[t]
		}
		v := &val{c: c, sym: addTerms(a.sym, b.sym, kb)}
		if len(v.sym) == 0 {
			for _, t := range g.members {
				c[t] = wrap(c[t], bits, signed)
			}
		}
		return v
	}
	// concrete applies f per thread to operands read at the
	// instruction's type, when no operand has a symbolic part, and
	// wraps the result to the given width.
	concrete := func(f func(a, b int64) (int64, bool), out int, xs ...*val) *val {
		for _, x := range xs {
			if x.unknown || len(x.sym) > 0 {
				return unknownVal
			}
		}
		c := make([]int64, p.n)
		for _, t := range g.members {
			var a, b int64
			a = wrap(xs[0].c[t], bits, signed)
			if len(xs) > 1 {
				b = wrap(xs[1].c[t], bits, signed)
			}
			r, ok := f(a, b)
			if !ok {
				return unknownVal
			}
			c[t] = wrap(r, out, signed)
		}
		return &val{c: c}
	}
	// mul returns a*b: at the instruction's width, or exactly at twice
	// it for .wide.
	mul := func(a, b *val) *val {
		if a.unknown || b.unknown || len(a.sym) > 0 && len(b.sym) > 0 {
			return unknownVal
		}
		wide := in.HasMod("wide")
		if wide && bits >= 64 {
			return unknownVal
		}
		if len(a.sym) > 0 {
			a, b = b, a
		}
		if len(b.sym) > 0 {
			// a has no symbolic part.
			k, ok := a.uniformOver(g.members)
			if !ok {
				return unknownVal
			}
			c := make([]int64, p.n)
			for _, t := range g.members {
				c[t] = k * b.c[t]
			}
			return &val{c: c, sym: scaleTerms(b.sym, k)}
		}
		out := bits
		if wide {
			out = 2 * bits
		}
		return concrete(func(a, b int64) (int64, bool) { return a * b, true }, out, a, b)
	}
	minInt := -int64(1) << (bits - 1)
	maxInt := int64(1)<<(bits-1) - 1
	switch in.Mnemonic {
	case "mov", "cvta":
		if len(in.Args) == 2 {
			return arg(1)
		}
	case "cvt":
		if len(in.Args) != 2 {
			return unknownVal
		}
		a := arg(1)
		if a.unknown || len(a.sym) > 0 {
			// The checker assumes address arithmetic does not wrap.
			return a
		}
		// Read at the source type, then wrap to the destination type.
		bits, signed = width(&ptxast.Instr{Mods: in.Mods[1:]})
		src := concrete(func(a, _ int64) (int64, bool) { return a, true }, bits, a)
		bits, signed = width(&ptxast.Instr{Mods: in.Mods[:1]})
		return concrete(func(a, _ int64) (int64, bool) { return a, true }, bits, src)
	case "ld":
		if len(in.Args) == 2 {
			if a, ok := in.Args[1].(*ptxast.Addr); ok {
				if s, ok := a.Base.(*ptxast.Sym); ok {
					if i := p.param(s.Name); i >= 0 {
						v := p.konst(0)
						v.sym = []term{{fmt.Sprintf("param:%d+%d", i, s.Offset+a.Offset), 1}}
						return v
					}
				}
			}
		}
	case "add", "sub":
		kb := int64(1)
		if in.Mnemonic == "sub" {
			kb = -1
		}
		if !in.HasMod("sat") {
			return lin(arg(1), arg(2), kb, bits)
		}
		// .sat applies to .s32 only and clamps (PTX 9.7.1.1, 9.7.1.2).
		if bits != 32 || !signed {
			return unknownVal
		}
		return concrete(func(a, b int64) (int64, bool) {
			return max(minInt, min(maxInt, a+kb*b)), true
		}, bits, arg(1), arg(2))
	case "neg":
		return lin(p.konst(0), arg(1), -1, bits)
	case "mul":
		switch {
		case in.HasMod("lo"), in.HasMod("wide"):
			return mul(arg(1), arg(2))
		case in.HasMod("hi"):
			if bits > 32 {
				return unknownVal
			}
			return concrete(func(a, b int64) (int64, bool) {
				if signed {
					return (a * b) >> bits, true
				}
				return int64(uint64(a) * uint64(b) >> bits), true
			}, bits, arg(1), arg(2))
		}
	case "mad":
		out := bits
		if in.HasMod("wide") {
			out = 2 * bits
		}
		return lin(mul(arg(1), arg(2)), arg(3), 1, out)
	case "shl":
		// The shift amount is .u32, clamped to the width (PTX 9.7.8.7).
		a, s := arg(1), arg(2)
		if s.unknown || len(s.sym) > 0 {
			return unknownVal
		}
		if len(a.sym) == 0 {
			return concrete(func(a, b int64) (int64, bool) {
				if n := uint32(b); n < uint32(bits) {
					return a << n, true
				}
				return 0, true
			}, bits, a, s)
		}
		// A symbolic value shifts by a uniform amount as a product.
		k, ok := s.uniformOver(g.members)
		if !ok {
			return unknownVal
		}
		if n := uint32(k); n < uint32(bits) {
			return mul(a, p.konst(1<<n))
		}
		return p.konst(0)
	case "shr":
		s := arg(2)
		if s.unknown || len(s.sym) > 0 {
			return unknownVal
		}
		amt := make([]int64, p.n)
		for _, t := range g.members {
			// The shift amount is .u32, clamped to the width (PTX
			// 9.7.8.8): a signed shift fills with the sign bit, an
			// unsigned one with zeros.
			amt[t] = min(int64(uint32(s.c[t])), int64(bits))
		}
		a := arg(1)
		if a.unknown || len(a.sym) > 0 {
			return unknownVal
		}
		c := make([]int64, p.n)
		for _, t := range g.members {
			x, n := wrap(a.c[t], bits, signed), amt[t]
			switch {
			case signed:
				c[t] = x >> min(n, 63)
			case n >= 64:
				c[t] = 0
			default:
				c[t] = int64(uint64(x) & mask(bits) >> n)
			}
			c[t] = wrap(c[t], bits, signed)
		}
		return &val{c: c}
	case "and":
		return concrete(func(a, b int64) (int64, bool) { return a & b, true }, bits, arg(1), arg(2))
	case "or":
		return concrete(func(a, b int64) (int64, bool) { return a | b, true }, bits, arg(1), arg(2))
	case "xor":
		return concrete(func(a, b int64) (int64, bool) { return a ^ b, true }, bits, arg(1), arg(2))
	case "not":
		return concrete(func(a, _ int64) (int64, bool) { return ^a, true }, bits, arg(1))
	case "min", "max":
		mx := in.Mnemonic == "max"
		return concrete(func(a, b int64) (int64, bool) {
			if signed {
				if (a > b) == mx {
					return a, true
				}
				return b, true
			}
			if (uint64(a)&mask(bits) > uint64(b)&mask(bits)) == mx {
				return a, true
			}
			return b, true
		}, bits, arg(1), arg(2))
	case "div", "rem":
		return concrete(func(a, b int64) (int64, bool) {
			if b == 0 || signed && a == minInt && b == -1 {
				return 0, false
			}
			if !signed {
				x, y := uint64(a)&mask(bits), uint64(b)&mask(bits)
				if in.Mnemonic == "div" {
					return int64(x / y), true
				}
				return int64(x % y), true
			}
			if in.Mnemonic == "div" {
				return a / b, true
			}
			return a % b, true
		}, bits, arg(1), arg(2))
	case "selp":
		if len(in.Args) == 4 {
			a, b := arg(1), arg(2)
			pr, ok := in.Args[3].(*ptxast.Reg)
			if !ok {
				return unknownVal
			}
			pv := g.preds[pr.Name]
			if pv == nil || pv.cond != "" || a.unknown || b.unknown || a.symKey() != b.symKey() {
				return unknownVal
			}
			c := make([]int64, p.n)
			for _, t := range g.members {
				switch pv.bits[t] {
				case 1:
					c[t] = a.c[t]
				case 0:
					c[t] = b.c[t]
				default:
					return unknownVal
				}
			}
			return &val{c: c, sym: a.sym}
		}
	}
	return unknownVal
}

// pred returns the value of a predicate operand.
func (p *prog) pred(g *group, x ptxast.Operand) *pval {
	neg := false
	if n, ok := x.(*ptxast.Not); ok {
		neg, x = true, n.X
	}
	var v *pval
	switch x := x.(type) {
	case *ptxast.Reg:
		v = g.preds[x.Name]
	case *ptxast.Imm:
		k, ok := x.Int()
		if ok {
			bits := make([]int8, p.n)
			for t := range bits {
				if k != 0 {
					bits[t] = 1
				}
			}
			v = &pval{bits: bits}
		}
	}
	if v == nil {
		return p.unknownPred()
	}
	if !neg {
		return v
	}
	if v.cond != "" {
		return &pval{cond: condNot(v.cond)}
	}
	bits := make([]int8, p.n)
	for t, b := range v.bits {
		if b < 0 {
			bits[t] = -1
		} else {
			bits[t] = 1 - b
		}
	}
	return &pval{bits: bits}
}

// combine applies a boolean operator to predicate values.
func (p *prog) combine(g *group, op string, a, b *pval) *pval {
	if a.cond != "" || b.cond != "" {
		// A uniform condition combines into an opaque uniform
		// condition only with another uniform one.
		ka, kb := a.cond, b.cond
		if ka == "" {
			if k, ok := uniformBits(g, a); ok {
				ka = fmt.Sprint(k)
			}
		}
		if kb == "" {
			if k, ok := uniformBits(g, b); ok {
				kb = fmt.Sprint(k)
			}
		}
		if ka == "" || kb == "" {
			return p.unknownPred()
		}
		switch {
		case op == "and" && (ka == "0" || kb == "0"):
			return p.constPred(false)
		case op == "or" && (ka == "1" || kb == "1"):
			return p.constPred(true)
		case op != "xor" && ka == "1" && op == "and":
			return &pval{cond: kb}
		case op != "xor" && kb == "1" && op == "and":
			return &pval{cond: ka}
		case op == "or" && ka == "0":
			return &pval{cond: kb}
		case op == "or" && kb == "0":
			return &pval{cond: ka}
		}
		key := "(" + ka + " " + op + " " + kb + ")"
		p.conds[key] = &cond{bop: op, x: ka, y: kb}
		return &pval{cond: key}
	}
	bits := make([]int8, p.n)
	for _, t := range g.members {
		x, y := a.bits[t], b.bits[t]
		switch op {
		case "and":
			switch {
			case x == 0 || y == 0:
				bits[t] = 0
			case x < 0 || y < 0:
				bits[t] = -1
			default:
				bits[t] = 1
			}
		case "or":
			switch {
			case x == 1 || y == 1:
				bits[t] = 1
			case x < 0 || y < 0:
				bits[t] = -1
			default:
				bits[t] = 0
			}
		case "xor":
			if x < 0 || y < 0 {
				bits[t] = -1
			} else {
				bits[t] = x ^ y
			}
		}
	}
	return &pval{bits: bits}
}

func uniformBits(g *group, v *pval) (int8, bool) {
	if v.cond != "" || len(g.members) == 0 {
		return 0, false
	}
	b := v.bits[g.members[0]]
	for _, t := range g.members {
		if v.bits[t] != b || b < 0 {
			return 0, false
		}
	}
	return b, true
}

func (p *prog) constPred(b bool) *pval {
	bits := make([]int8, p.n)
	if b {
		for t := range bits {
			bits[t] = 1
		}
	}
	return &pval{bits: bits}
}

func (p *prog) definePred(g *group, in *ptxast.Instr, run, maybe []int) {
	set := func(x ptxast.Operand, v *pval) {
		if r, ok := x.(*ptxast.Reg); ok {
			p.setPred(g, r.Name, v, run, maybe)
		}
	}
	switch in.Mnemonic {
	case "mov":
		if len(in.Args) == 2 {
			set(in.Args[0], p.pred(g, in.Args[1]))
		}
		return
	case "not":
		if len(in.Args) == 2 {
			set(in.Args[0], p.pred(g, &ptxast.Not{X: in.Args[1]}))
		}
		return
	case "and", "or", "xor":
		if len(in.Args) == 3 {
			set(in.Args[0], p.combine(g, in.Mnemonic, p.pred(g, in.Args[1]), p.pred(g, in.Args[2])))
		}
		return
	case "selp":
		set(in.Args[0], p.unknownPred())
		return
	}
	// setp.cmp[.bop].type d[|e], a, b[, c]
	if len(in.Args) < 3 {
		return
	}
	var cmpOp, bop string
	for _, m := range in.Mods {
		switch m {
		case "eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs":
			cmpOp = m
		case "and", "or", "xor":
			bop = m
		}
	}
	v := p.compare(g, in, cmpOp, p.operand(g, in.Args[1]), p.operand(g, in.Args[2]))
	var d, e ptxast.Operand = in.Args[0], nil
	if pr, ok := in.Args[0].(*ptxast.Pair); ok {
		d, e = pr.A, pr.B
	}
	neg := negate(p, g, v)
	if bop != "" && len(in.Args) == 4 {
		c := p.pred(g, in.Args[3])
		v = p.combine(g, bop, v, c)
		neg = p.combine(g, bop, neg, c)
	}
	set(d, v)
	if e != nil {
		set(e, neg)
	}
}

func negate(p *prog, g *group, v *pval) *pval {
	if v.cond != "" {
		return &pval{cond: condNot(v.cond)}
	}
	bits := make([]int8, p.n)
	for _, t := range g.members {
		if v.bits[t] < 0 {
			bits[t] = -1
		} else {
			bits[t] = 1 - v.bits[t]
		}
	}
	return &pval{bits: bits}
}

// compare evaluates an integer comparison.
func (p *prog) compare(g *group, in *ptxast.Instr, op string, a, b *val) *pval {
	bits, signed := width(in)
	if op == "lo" || op == "ls" || op == "hi" || op == "hs" {
		signed = false
	}
	if a.unknown || b.unknown || op == "" || floatType(in) {
		return p.unknownPred()
	}
	d := addTerms(a.sym, b.sym, -1)
	if len(d) == 0 && len(a.sym) == 0 {
		out := make([]int8, p.n)
		for _, t := range g.members {
			x, y := wrap(a.c[t], bits, signed), wrap(b.c[t], bits, signed)
			var r bool
			if signed {
				r = cmpInt(op, x, y)
			} else {
				r = cmpUint(op, uint64(x)&mask(bits), uint64(y)&mask(bits))
			}
			if r {
				out[t] = 1
			}
		}
		return &pval{bits: out}
	}
	if len(d) == 0 {
		// Equal symbolic parts: the comparison depends on the
		// per-thread parts only if the arithmetic does not wrap.
		if op == "eq" || op == "ne" {
			out := make([]int8, p.n)
			for _, t := range g.members {
				if (a.c[t] == b.c[t]) == (op == "eq") {
					out[t] = 1
				}
			}
			return &pval{bits: out}
		}
		return p.unknownPred()
	}
	ca, ok1 := a.uniformOver(g.members)
	cb, ok2 := b.uniformOver(g.members)
	if !ok1 || !ok2 {
		return p.unknownPred()
	}
	c := &cond{op: op, signed: signed, bits: bits, a: a.sym, ka: ca, b: b.sym, kb: cb}
	key := c.String()
	p.conds[key] = c
	return &pval{cond: key}
}

func mask(bits int) uint64 {
	if bits >= 64 {
		return ^uint64(0)
	}
	return 1<<bits - 1
}

func cmpInt(op string, x, y int64) bool {
	switch op {
	case "eq":
		return x == y
	case "ne":
		return x != y
	case "lt":
		return x < y
	case "le":
		return x <= y
	case "gt":
		return x > y
	case "ge":
		return x >= y
	}
	return false
}

func cmpUint(op string, x, y uint64) bool {
	switch op {
	case "eq":
		return x == y
	case "ne":
		return x != y
	case "lt", "lo":
		return x < y
	case "le", "ls":
		return x <= y
	case "gt", "hi":
		return x > y
	case "ge", "hs":
		return x >= y
	}
	return false
}

// defineWarp handles shfl.sync and elect.sync.
func (p *prog) defineWarp(g *group, in *ptxast.Instr, run, maybe []int) {
	defs, _, _ := ptxpass.Access(in)
	clear := func() {
		for _, r := range defs {
			p.setReg(g, r, unknownVal, g.members, nil)
			if _, ok := g.preds[r]; ok {
				g.preds[r] = p.unknownPred()
			}
		}
	}
	member := make(map[int]bool, len(g.members))
	for _, t := range g.members {
		member[t] = true
	}
	switch in.Mnemonic {
	case "shfl":
		// shfl.sync.idx.b32 d[|p], a, lane, 31, -1
		if !in.HasMod("idx") || len(in.Args) != 5 || len(maybe) > 0 || len(run) != len(g.members) {
			clear()
			return
		}
		a, lane, clamp, m := p.operand(g, in.Args[1]), p.operand(g, in.Args[2]), p.operand(g, in.Args[3]), p.operand(g, in.Args[4])
		cl, ok1 := clamp.uniformOver(g.members)
		mk, ok2 := m.uniformOver(g.members)
		if a.unknown || lane.unknown || len(lane.sym) > 0 || !ok1 || !ok2 || cl != 31 || uint32(mk) != 0xffffffff {
			clear()
			return
		}
		c := make([]int64, p.n)
		for _, t := range g.members {
			src := t&^31 + int(lane.c[t]&31)
			if !member[src] {
				clear()
				return
			}
			c[t] = a.c[src]
		}
		d := in.Args[0]
		if pr, ok := d.(*ptxast.Pair); ok {
			d = pr.A
			if r, ok := pr.B.(*ptxast.Reg); ok {
				p.setPred(g, r.Name, p.constPred(true), run, nil)
			}
		}
		if r, ok := d.(*ptxast.Reg); ok {
			p.setReg(g, r.Name, &val{c: c, sym: a.sym}, run, nil)
		}
	case "elect":
		// elect.sync d|p, membermask: one lane per warp, assumed the
		// lowest member of the group in the mask.
		if !p.opt.ElectLowest || len(in.Args) != 2 || len(maybe) > 0 || len(run) != len(g.members) {
			clear()
			return
		}
		m := p.operand(g, in.Args[1])
		mk, ok := m.uniformOver(g.members)
		pr, ok2 := in.Args[0].(*ptxast.Pair)
		if !ok || !ok2 || len(m.sym) > 0 {
			clear()
			return
		}
		lead := map[int]int{}
		for _, t := range g.members {
			if uint32(mk)&(1<<(t%32)) == 0 {
				continue
			}
			if l, ok := lead[t/32]; !ok || t < l {
				lead[t/32] = t
			}
		}
		bits := make([]int8, p.n)
		c := make([]int64, p.n)
		for _, t := range g.members {
			if lead[t/32] == t {
				bits[t] = 1
			}
			c[t] = int64(lead[t/32] % 32)
		}
		if r, ok := pr.A.(*ptxast.Reg); ok {
			p.setReg(g, r.Name, &val{c: c}, run, nil)
		}
		if r, ok := pr.B.(*ptxast.Reg); ok {
			p.setPred(g, r.Name, &pval{bits: bits}, run, nil)
		}
	}
}

// regOperand returns a, with a symbol that names a declared register
// replaced by that register.
func (p *prog) regOperand(a ptxast.Operand) ptxast.Operand {
	switch x := a.(type) {
	case *ptxast.Sym:
		if p.regNames[x.Name] && x.Offset == 0 && !p.shared[x.Name] {
			return &ptxast.Reg{Name: x.Name}
		}
	case *ptxast.Addr:
		if b := p.regOperand(x.Base); b != x.Base {
			y := *x
			y.Base = b
			return &y
		}
	}
	return a
}

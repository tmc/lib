package ptxdischarge

import (
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// A prog is a kernel entry's instructions and their control flow.
type prog struct {
	fn     *ptxast.Func
	ins    []*ptxast.Instr
	pcOf   map[int]int // source line to pc
	succ   [][]int
	pred   [][]int
	defs   [][]string // registers each instruction may write
	exact  []bool     // it writes all of defs whenever it runs
	params map[string]int
	loops  []*loop
	loopAt map[int]*loop // loop by header pc
}

// A loop is a natural loop: a head and the back edges to it.
type loop struct {
	head    int
	latches []int // the sources of the back edges
	body    []bool
	// irreducible marks a loop entered other than at its head, which
	// the slice does not model.
	irreducible bool
	// ivs holds the basic induction variables of a loop with one back
	// edge.
	ivs map[string]iv
}

// latch returns the source of l's one back edge, or -1.
func (l *loop) latch() int {
	if len(l.latches) != 1 {
		return -1
	}
	return l.latches[0]
}

// An iv is a register whose one write in the loop body adds a
// constant on every iteration: r = r + step at pc.
type iv struct {
	pc    int
	step  int64
	width int
}

func newProg(f *ptxast.Func) *prog {
	p := &prog{fn: f, pcOf: map[int]int{}, params: map[string]int{}, loopAt: map[int]*loop{}}
	i := 0
	for _, v := range f.Params {
		for _, d := range v.Declared {
			p.params[d.Name] = i
			i++
		}
	}
	g := ptxpass.NewCFG(f)
	starts := make(map[*ptxpass.Block]int)
	var labelled []int
	for _, b := range g.Blocks {
		starts[b] = len(p.ins)
		if len(b.Labels) != 0 {
			labelled = append(labelled, len(p.ins))
		}
		p.ins = append(p.ins, b.Instrs...)
	}
	n := len(p.ins)
	p.succ = make([][]int, n)
	p.pred = make([][]int, n)
	for pc, in := range p.ins {
		p.pcOf[in.Line] = pc
		d, _, exact := ptxpass.Access(in)
		p.defs = append(p.defs, d)
		p.exact = append(p.exact, exact && in.Guard == nil)
		next := pc+1 < n
		switch in.Mnemonic {
		case "bra":
			if b := g.Target[in]; b != nil {
				p.succ[pc] = append(p.succ[pc], starts[b])
			}
			next = next && in.Guard != nil
		case "brx":
			p.succ[pc] = append(p.succ[pc], labelled...)
			next = false
		case "ret", "exit", "trap":
			next = next && in.Guard != nil
		}
		if next {
			p.succ[pc] = append(p.succ[pc], pc+1)
		}
	}
	for pc, ss := range p.succ {
		for _, s := range ss {
			p.pred[s] = append(p.pred[s], pc)
		}
	}
	p.findLoops()
	return p
}

// findLoops finds natural loops and their induction variables.
func (p *prog) findLoops() {
	backs := map[int][]int{}
	for pc, ss := range p.succ {
		for _, s := range ss {
			if s <= pc {
				backs[s] = append(backs[s], pc)
			}
		}
	}
	for h, latches := range backs {
		l := &loop{head: h, latches: latches, body: make([]bool, len(p.ins))}
		l.body[h] = true
		stack := slices.Clone(latches)
		for len(stack) > 0 {
			x := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if l.body[x] {
				continue
			}
			l.body[x] = true
			stack = append(stack, p.pred[x]...)
		}
		for x, in := range l.body {
			if !in || x == h {
				continue
			}
			for _, q := range p.pred[x] {
				if !l.body[q] {
					l.irreducible = true
				}
			}
		}
		p.loops = append(p.loops, l)
		p.loopAt[h] = l
	}
	for _, l := range p.loops {
		if !l.irreducible && l.latch() >= 0 {
			l.ivs = p.inductionVars(l)
		}
	}
}

// inductionVars returns l's basic induction variables: registers with
// one unguarded write in l, of the form add r, r, c or sub r, r, c, that
// runs on every iteration: every path from the head to the latch
// passes it, and no loop nested in l contains it.
func (p *prog) inductionVars(l *loop) map[string]iv {
	writes := map[string][]int{}
	for pc, in := range l.body {
		if in {
			for _, r := range p.defs[pc] {
				writes[r] = append(writes[r], pc)
			}
		}
	}
	out := map[string]iv{}
	for r, pcs := range writes {
		if len(pcs) != 1 {
			continue
		}
		pc := pcs[0]
		in := p.ins[pc]
		if in.Guard != nil || (in.Mnemonic != "add" && in.Mnemonic != "sub") || len(in.Args) != 3 {
			continue
		}
		w, _, ok := intType(in, 0)
		if !ok {
			continue
		}
		c, ok := immArg(in.Args[2])
		if !ok || !isReg(in.Args[1], r) {
			if in.Mnemonic == "add" {
				c, ok = immArg(in.Args[1])
				ok = ok && isReg(in.Args[2], r)
			}
			if !ok {
				continue
			}
		}
		if in.Mnemonic == "sub" {
			c = -c
		}
		if !p.dominatesLatch(l, pc) || p.nested(l, pc) {
			continue
		}
		out[r] = iv{pc: pc, step: c, width: w}
	}
	return out
}

// dominatesLatch reports whether every path in l from its head to its
// latch passes pc.
func (p *prog) dominatesLatch(l *loop, pc int) bool {
	latch := l.latch()
	if latch < 0 {
		return false
	}
	if pc == l.head || pc == latch {
		return true
	}
	seen := make([]bool, len(p.ins))
	stack := []int{l.head}
	for len(stack) > 0 {
		x := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if seen[x] || x == pc || !l.body[x] {
			continue
		}
		if x == latch {
			return false
		}
		seen[x] = true
		for _, s := range p.succ[x] {
			if s != l.head {
				stack = append(stack, s)
			}
		}
	}
	return true
}

// nested reports whether a loop inside l other than l contains pc.
func (p *prog) nested(l *loop, pc int) bool {
	for _, m := range p.loops {
		if m != l && m.body[pc] && l.body[m.head] {
			return true
		}
	}
	return false
}

// within returns the writes of r that may reach the end of one of the
// instructions starts without crossing the head of l into an earlier
// iteration (with l nil, in the whole function), and whether some path
// reaches l's head, or the function entry, without a write: then r holds
// the value it had at the start of the iteration, or none.
func (p *prog) within(r string, starts []int, l *loop) (defs []int, open bool) {
	seen := make(map[int]bool)
	stack := slices.Clone(starts)
	for len(stack) > 0 {
		x := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if seen[x] {
			continue
		}
		seen[x] = true
		if writes(p.defs[x], r) {
			defs = append(defs, x)
			if p.exact[x] {
				continue
			}
		}
		if l != nil && x == l.head || x == 0 {
			open = true
			continue
		}
		stack = append(stack, p.pred[x]...)
	}
	return defs, open
}

func writes(defs []string, r string) bool {
	return slices.Contains(defs, r)
}

// innermost returns the innermost loop that contains pc, or nil.
func (p *prog) innermost(pc int) *loop {
	var best *loop
	for _, l := range p.loops {
		if l.body[pc] && (best == nil || best.body[l.head]) {
			best = l
		}
	}
	return best
}

// parent returns the innermost loop that strictly contains l, or nil.
func (p *prog) parent(l *loop) *loop {
	var best *loop
	for _, m := range p.loops {
		if m != l && m.body[l.head] && (best == nil || best.body[m.head]) {
			best = m
		}
	}
	return best
}

// outside returns the predecessors of l's head outside l.
func (p *prog) outside(l *loop) []int {
	var out []int
	for _, q := range p.pred[l.head] {
		if !l.body[q] {
			out = append(out, q)
		}
	}
	return out
}

// writesIn reports whether l writes r.
func (p *prog) writesIn(l *loop, r string) bool {
	for pc, in := range l.body {
		if in && writes(p.defs[pc], r) {
			return true
		}
	}
	return false
}

// lastIteration reports whether pc in l runs in the iteration in which
// l exits: l leaves only from its latch, and every path from the head
// to the latch passes pc.
func (p *prog) lastIteration(l *loop, pc int) bool {
	if l.irreducible || l.latch() < 0 {
		return false
	}
	for x, in := range l.body {
		if !in {
			continue
		}
		for _, s := range p.succ[x] {
			if !l.body[s] && x != l.latch() {
				return false
			}
		}
	}
	return p.dominatesLatch(l, pc)
}

// reachableWithout reports whether pc is reachable from the entry
// without taking the edge from -> to.
func (p *prog) reachableWithout(pc, from, to int) bool {
	seen := make([]bool, len(p.ins))
	stack := []int{0}
	for len(stack) > 0 {
		x := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if x == pc {
			return true
		}
		if seen[x] {
			continue
		}
		seen[x] = true
		for _, s := range p.succ[x] {
			if x != from || s != to {
				stack = append(stack, s)
			}
		}
	}
	return false
}

// intType returns the width and signedness of the i-th integer type
// modifier of in.
func intType(in *ptxast.Instr, i int) (w int, signed, ok bool) {
	for _, m := range in.Mods {
		if len(m) < 2 {
			continue
		}
		switch m[0] {
		case 's', 'u', 'b':
		default:
			continue
		}
		n, err := strconv.Atoi(m[1:])
		if err != nil || (n != 8 && n != 16 && n != 32 && n != 64) {
			continue
		}
		if i > 0 {
			i--
			continue
		}
		return n, m[0] == 's', true
	}
	return 0, false, false
}

func immArg(a ptxast.Operand) (int64, bool) {
	x, ok := a.(*ptxast.Imm)
	if !ok || strings.HasPrefix(x.Text, "0f") || strings.HasPrefix(x.Text, "0d") {
		return 0, false
	}
	return x.Int()
}

func isReg(a ptxast.Operand, r string) bool {
	x, ok := a.(*ptxast.Reg)
	return ok && x.Base() == r
}

package ptxdrf

import (
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// A loop is the natural loop of the back edges to one header.
type loop struct {
	head    int          // pc of the header's first instruction
	blocks  map[int]bool // blocks of the loop, including the header's
	latches []int        // blocks with a back edge to the header
	barrier int          // pc of the separating barrier
	affine  map[string]ptxast.Operand
	written []string // registers written in the loop, sorted
}

// A window is the step of barrier induction for one loop: an
// exploration from the entry in which every group, on reaching the
// loop's header, jumps to an arbitrary iteration J >= 1.
type window struct {
	l    *loop
	iter string // name of the uniform unknown J
	min  string // key of the condition J >= 1
}

// naturalLoop returns the natural loop whose header is the instruction
// at pc: the blocks from which a back edge to it is reached without
// passing it. It refuses a loop entered other than through its header.
func (p *prog) naturalLoop(pc int) (*loop, string) {
	hb := p.block[pc]
	if p.first[hb] != pc {
		return nil, "header is not the start of a block"
	}
	preds := make([][]int, len(p.succs))
	for b, ss := range p.succs {
		for _, s := range ss {
			preds[s] = append(preds[s], b)
		}
	}
	l := &loop{head: pc, blocks: map[int]bool{hb: true}, affine: map[string]ptxast.Operand{}}
	var stack []int
	for _, b := range preds[hb] {
		if p.last(b) >= pc {
			l.latches = append(l.latches, b)
			stack = append(stack, b)
		}
	}
	if len(l.latches) == 0 {
		return nil, "no back edge"
	}
	for len(stack) > 0 {
		b := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if l.blocks[b] {
			continue
		}
		l.blocks[b] = true
		stack = append(stack, preds[b]...)
	}
	// The header dominates the loop: no block of it is reachable from
	// the entry without passing the header.
	seen := map[int]bool{hb: true}
	stack = []int{0}
	for len(stack) > 0 {
		b := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if seen[b] {
			continue
		}
		seen[b] = true
		if l.blocks[b] {
			return nil, fmt.Sprintf("entered other than through its header, at line %d", p.ins[p.first[b]].Line)
		}
		stack = append(stack, p.succs[b]...)
	}
	return l, ""
}

// loopAt returns the natural loop whose header is the instruction at
// pc, or a reason v1 of barrier induction does not apply to it.
//
// The rule (design note 20261216-ptxdrf-induction-design.md) needs one
// entry through the header; no nested loop; no return; no
// synchronization other than full-CTA barriers, warp barriers and
// fences; and a full-CTA barrier B that every path from the header to a
// latch passes. Loop-carried registers are affine in J or unknown.
func (p *prog) loopAt(pc int) (*loop, string) {
	l, why := p.naturalLoop(pc)
	if why != "" {
		return nil, why
	}
	hb := p.block[pc]
	defs := map[string][]int{}
	for _, b := range sortedBlocks(l.blocks) {
		for x := p.first[b]; x <= p.last(b); x++ {
			in := p.ins[x]
			if why := inductionRefuses(in, p.n); why != "" {
				return nil, fmt.Sprintf("%s at line %d", why, in.Line)
			}
			d, _, _ := ptxpass.Access(in)
			for _, r := range d {
				defs[r] = append(defs[r], x)
			}
		}
		// A block of the loop reaches a latch, so an edge leaving
		// the loop is one arm of a conditional branch.
		for _, s := range p.succs[b] {
			if l.blocks[s] && s != hb && p.first[s] <= p.last(b) {
				return nil, fmt.Sprintf("nested loop at line %d", p.ins[p.first[s]].Line)
			}
		}
	}
	l.barrier = -1
	for _, b := range sortedBlocks(l.blocks) {
		if !l.everyPath(p, b) {
			continue
		}
		for x := p.first[b]; x <= p.last(b) && l.barrier < 0; x++ {
			if isFullCTABarrier(p.ins[x], p.n) {
				l.barrier = x
			}
		}
	}
	if l.barrier < 0 {
		return nil, "no full-CTA barrier on every path through it"
	}
	for r, xs := range defs {
		l.written = append(l.written, r)
		if len(xs) == 1 && l.everyPath(p, p.block[xs[0]]) {
			if k := affineStep(p.ins[xs[0]], r, defs); k != nil {
				l.affine[r] = k
			}
		}
	}
	slices.Sort(l.written)
	return l, ""
}

// last returns the pc of the last instruction of block b.
func (p *prog) last(b int) int {
	if b+1 < len(p.first) {
		return p.first[b+1] - 1
	}
	return len(p.ins) - 1
}

func sortedBlocks(m map[int]bool) []int {
	var bs []int
	for b := range m {
		bs = append(bs, b)
	}
	slices.Sort(bs)
	return bs
}

// everyPath reports whether every path from the header to a back edge
// passes through block x.
func (l *loop) everyPath(p *prog, x int) bool {
	hb := p.block[l.head]
	if x == hb {
		return true
	}
	seen := map[int]bool{x: true}
	stack := []int{hb}
	for len(stack) > 0 {
		b := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if seen[b] {
			continue
		}
		seen[b] = true
		if slices.Contains(l.latches, b) {
			return false
		}
		for _, s := range p.succs[b] {
			if l.blocks[s] && s != hb {
				stack = append(stack, s)
			}
		}
	}
	return true
}

// inductionRefuses names what in does that v1 of barrier induction does
// not handle in a loop, or returns "".
func inductionRefuses(in *ptxast.Instr, cta int) string {
	switch in.Mnemonic {
	case "ret", "exit", "trap", "call", "brx":
		return in.Opcode()
	case "mbarrier", "cp", "wgmma", "tcgen05", "setmaxnreg", "griddepcontrol":
		return in.Opcode() + " (asynchronous and mbarrier synchronization are not inducted over)"
	case "bar", "barrier":
		if in.HasMod("warp") {
			return ""
		}
		if !isFullCTABarrier(in, cta) {
			return in.Opcode() + " (only full-CTA barriers are inducted over)"
		}
	}
	return ""
}

// affineStep returns the step of r if in, r's only definition in the
// loop, adds to r a constant or a register the loop does not write.
// A subtracted step is returned as a negOperand.
func affineStep(in *ptxast.Instr, r string, defs map[string][]int) ptxast.Operand {
	if in.Guard != nil || in.Mnemonic != "add" && in.Mnemonic != "sub" || len(in.Args) != 3 ||
		!slices.ContainsFunc(in.Mods, intType) || in.HasMod("cc") || in.HasMod("sat") {
		return nil
	}
	same := func(a ptxast.Operand) bool {
		x, ok := a.(*ptxast.Reg)
		return ok && x.Name == r
	}
	invariant := func(a ptxast.Operand) bool {
		switch a := a.(type) {
		case *ptxast.Imm:
			_, ok := a.Int()
			return ok
		case *ptxast.Reg:
			return defs[a.Name] == nil
		}
		return false
	}
	switch {
	case same(in.Args[1]) && invariant(in.Args[2]):
		if in.Mnemonic == "sub" {
			return negOperand{in.Args[2]}
		}
		return in.Args[2]
	case in.Mnemonic == "add" && same(in.Args[2]) && invariant(in.Args[1]):
		return in.Args[1]
	}
	return nil
}

// negOperand is the negation of a step subtracted each iteration.
type negOperand struct{ ptxast.Operand }

// exits reports whether the branch at pc can leave the loop.
func (l *loop) exits(p *prog, pc int) bool {
	b := p.block[pc]
	if !l.blocks[b] || p.last(b) != pc {
		return false
	}
	for _, s := range p.succs[b] {
		if !l.blocks[s] {
			return true
		}
	}
	return false
}

// enter moves g, which has just reached the loop's header for the first
// time, to iteration J: affine registers become r + k*J, and every other
// register the loop writes becomes unknown.
func (p *prog) enter(w *world, g *group) {
	v := p.win
	l := v.l
	for _, r := range l.written {
		k, ok := l.affine[r]
		if !ok || g.regs[r] == nil || g.regs[r].unknown {
			if _, ok := g.preds[r]; ok {
				delete(g.preds, r)
			}
			g.regs[r] = unknownVal
			continue
		}
		neg := false
		if n, ok := k.(negOperand); ok {
			k, neg = n.Operand, true
		}
		s := p.operand(g, k)
		c, ok := s.uniformOver(g.members)
		if !ok || len(s.sym) > 0 {
			g.regs[r] = unknownVal
			continue
		}
		if neg {
			c = -c
		}
		x := *g.regs[r]
		x.sym = addTerms(x.sym, []term{{v.iter, c}}, 1)
		g.regs[r] = &x
	}
	g.pre = false
	g.iter = 0
	if _, ok := w.assume[v.min]; !ok {
		w.assume[v.min] = true
		w.order = append(w.order, v.min)
	}
}

// induct runs the step of barrier induction for the loop whose header is
// at pc, calling done on each of its worlds. It returns why the rule
// does not apply, or "".
func (p *prog) induct(pc int, done func(*prog) func(*world)) string {
	l, why := p.loopAt(pc)
	if why != "" {
		return why
	}
	iter := fmt.Sprintf("J@%d", p.ins[pc].Line)
	min := &cond{op: "ge", bits: 32, a: []term{{iter, 1}}, kb: 1}
	key := min.String()
	p.conds[key] = min
	q := *p
	q.win = &window{l: l, iter: iter, min: key}
	if err := q.explore(done(&q)); err != nil {
		return err.Error()
	}
	return ""
}

// skipLoop moves g past the loop whose header is at pc when the loop
// neither touches shared memory nor synchronizes and has one exit
// target: the registers the loop writes become unknown, as for a
// hammock, and it returns the exit's pc.
func (p *prog) skipLoop(g *group, pc int) (int, bool) {
	l, why := p.naturalLoop(pc)
	if why != "" {
		return 0, false
	}
	exit := -1
	for _, b := range sortedBlocks(l.blocks) {
		for x := p.first[b]; x <= p.last(b); x++ {
			if effect(p.ins[x], p) != "" {
				return 0, false
			}
		}
		for _, s := range p.succs[b] {
			if !l.blocks[s] {
				if exit >= 0 && exit != s {
					return 0, false
				}
				exit = s
			}
		}
	}
	if exit < 0 {
		return 0, false
	}
	for _, b := range sortedBlocks(l.blocks) {
		for x := p.first[b]; x <= p.last(b); x++ {
			defs, _, _ := ptxpass.Access(p.ins[x])
			for _, r := range defs {
				delete(g.preds, r)
				g.regs[r] = unknownVal
			}
		}
	}
	return p.first[exit], true
}

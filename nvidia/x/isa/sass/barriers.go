package sass

import (
	"cmp"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// A BarrierIssue is a CTA barrier that some threads of a block can reach
// in a way the others do not match.
type BarrierIssue struct {
	Address uint64 // the barrier
	Opcode  string
	Proved  bool   // the mismatch is proved; otherwise it is undecided
	Reason  string // what was proved, or what is missing
}

func (b BarrierIssue) String() string {
	if b.Proved {
		return fmt.Sprintf("%#x %s: %s", b.Address, b.Opcode, b.Reason)
	}
	return fmt.Sprintf("%#x %s: unknown: %s", b.Address, b.Opcode, b.Reason)
}

// barrierOperands returns the barrier id and thread count of a BAR.SYNC or
// BAR.ARV with immediate operands; count is 0 when the barrier names
// none, which means every thread of the CTA. ok is false for any other
// form, such as a register id.
func barrierOperands(inst Instruction) (id, count int64, ok bool) {
	mods := opcodeMods(inst.Opcode)
	if BaseOpcode(inst.Opcode) != "BAR" || !strings.Contains(mods, ".SYNC.") && !strings.Contains(mods, ".ARV.") {
		return 0, 0, false
	}
	ops := splitOperands(inst.Operands)
	if len(ops) == 0 || len(ops) > 2 {
		return 0, 0, false
	}
	id, ok = effectImmediate(strings.TrimSpace(ops[0]))
	if !ok {
		return 0, 0, false
	}
	if len(ops) == 2 {
		if count, ok = effectImmediate(strings.TrimSpace(ops[1])); !ok {
			return 0, 0, false
		}
	}
	return id, count, true
}

// ctaBarrier reports whether inst is BAR.SYNC of every thread in the CTA,
// and its id.
func ctaBarrier(inst Instruction) (int64, bool) {
	id, count, ok := barrierOperands(inst)
	return id, ok && count == 0 && strings.Contains(opcodeMods(inst.Opcode), ".SYNC.")
}

// A pcond is a predicate an ISETP computed: a cmp b, or its negation.
type pcond struct {
	cmp      string // LT, LE, GT, GE, EQ, NE
	unsigned bool
	neg      bool
	a, b     sym
}

func (c pcond) eval(t int64) (bool, bool) {
	a, ok1 := evalTidMasked(c.a, t)
	b, ok2 := evalTidMasked(c.b, t)
	if !ok1 || !ok2 {
		return false, false
	}
	if c.unsigned {
		a, b = int64(uint32(a)), int64(uint32(b))
	} else {
		a, b = int64(int32(a)), int64(int32(b))
	}
	var r bool
	switch c.cmp {
	case "LT":
		r = a < b
	case "LE":
		r = a <= b
	case "GT":
		r = a > b
	case "GE":
		r = a >= b
	case "EQ":
		r = a == b
	case "NE":
		r = a != b
	default:
		return false, false
	}
	return r != c.neg, true
}

// evalTidMasked also evaluates right shifts and masks of threadIdx.x,
// as SHF and LOP3 make them for warp and lane indexes.
func evalTidMasked(s sym, t int64) (int64, bool) {
	if s.unknown {
		return 0, false
	}
	v := s.c
	for _, tm := range s.terms {
		x := t
		switch {
		case tm.key == "tid":
		case tm.tidShift != 0:
			x >>= tm.tidShift
		default:
			var ok bool
			if x, ok = evalAndKey(tm.key, t); !ok {
				return 0, false
			}
		}
		v += tm.coef * x
	}
	return v, true
}

// evalAndKey evaluates an and(X,M) atom whose X is affine in tid or a
// logical right shift of tid.
func evalAndKey(key string, t int64) (int64, bool) {
	inner, ok := strings.CutPrefix(key, "and(")
	if !ok || !strings.HasSuffix(inner, ")") {
		return 0, false
	}
	inner = inner[:len(inner)-1]
	i := strings.LastIndexByte(inner, ',')
	if i < 0 {
		return 0, false
	}
	m, err := strconv.ParseUint(inner[i+1:], 16, 32)
	if err != nil {
		return 0, false
	}
	x := inner[:i]
	if x == "" {
		return 0, false
	}
	// x is "%#x" of the constant, then the signed coefficient and atom.
	j := strings.IndexAny(x[1:], "+-")
	if j < 0 {
		return 0, false
	}
	coeff, atom, ok := strings.Cut(x[j+1:], "*")
	if !ok {
		return 0, false
	}
	c, err1 := strconv.ParseInt(x[:j+1], 0, 64)
	k, err2 := strconv.ParseInt(coeff, 10, 64)
	if err1 != nil || err2 != nil {
		return 0, false
	}
	if atom != "tid" {
		suffix, ok := strings.CutPrefix(atom, "tid>>")
		if !ok {
			return 0, false
		}
		shift, err := strconv.ParseUint(suffix, 10, 5)
		if err != nil {
			return 0, false
		}
		t = int64(uint32(t) >> shift)
	}
	return int64(uint32(c+k*t) & uint32(m)), true
}

// isetp returns the conditions an unguarded ISETP or UISETP writes to its
// two predicate results, under state st, when it combines with PT.
func isetp(inst Instruction, st asyncState) (dst [2]string, c pcond, ok bool) {
	op := inst.Opcode
	base := BaseOpcode(op)
	if base != "ISETP" && base != "UISETP" {
		return dst, c, false
	}
	parts := strings.Split(op, ".")
	if len(parts) < 3 || slices.Contains(parts, "EX") || !slices.Contains(parts, "AND") {
		return dst, c, false
	}
	c.cmp = parts[1]
	c.unsigned = slices.Contains(parts, "U32")
	ops := splitOperands(inst.Operands)
	if len(ops) != 5 || strings.TrimSpace(ops[4]) != "PT" && strings.TrimSpace(ops[4]) != "UPT" {
		return dst, c, false
	}
	c.a, c.b = st.operand(ops[2]), st.operand(ops[3])
	return [2]string{strings.TrimSpace(ops[0]), strings.TrimSpace(ops[1])}, c, true
}

// branchCond returns the condition under which block b's final branch is
// taken, read from an ISETP earlier in the block.
func (f *symFlow) branchCond(b int) (pcond, string, bool) {
	insts := f.g.Blocks[b].Instructions
	last := insts[len(insts)-1]
	if BaseOpcode(last.Opcode) != "BRA" || len(splitOperands(last.Operands)) != 1 {
		return pcond{}, "the block does not end in a guarded branch", false
	}
	if always, _ := guard(last.Predicate); always {
		return pcond{}, "the branch is unconditional", false
	}
	var c pcond
	have := false
	f.each(b, func(i int, inst Instruction, ctx *instCtx) {
		if i == len(insts)-1 {
			c, have = ctx.guardCond(inst.Predicate)
		}
	})
	if !have {
		return pcond{}, "the branch predicate is not an ISETP of the same block", false
	}
	return c, "", true
}

// nextBarrier returns the barrier instruction every thread that passes
// instruction i of block b reaches next, before any other barrier, a
// call or an exit, if it is a whole-CTA BAR.SYNC of id that every such
// thread runs.
func (f *symFlow) nextBarrier(b, i int, id int64) (Instruction, bool) {
	insts := f.g.Blocks[b].Instructions
	for _, inst := range insts[i+1:] {
		if guardNever(inst.Predicate) {
			continue
		}
		if exits(inst) || BaseOpcode(inst.Opcode) == "CALL" {
			return Instruction{}, false
		}
		if isBarrier(inst) {
			bid, ok := ctaBarrier(inst)
			always, _ := guard(inst.Predicate)
			return inst, ok && always && bid == id
		}
	}
	for x := f.ipdom[b]; x >= 0 && x < f.exit; x = f.ipdom[x] {
		bar, j, bid, ok := f.blockCTABarrier(x, -1)
		if !ok {
			continue
		}
		if bid != id || !f.runsAll(x, j) || !f.clearTo2(b, x, j) {
			return Instruction{}, false
		}
		return bar, true
	}
	return Instruction{}, false
}

// clearTo2 reports whether every path from the end of block b reaches
// instruction j of block join, which post-dominates b, without a
// barrier, a call or an exit on the way.
func (f *symFlow) clearTo2(b, join, j int) bool {
	for _, x := range region(f.succ, b, join) {
		if x >= f.exit {
			return false
		}
		insts := f.g.Blocks[x].Instructions
		if x == join {
			insts = insts[:j]
		}
		for _, inst := range insts {
			if guardNever(inst.Predicate) {
				continue
			}
			if isBarrier(inst) || exits(inst) || BaseOpcode(inst.Opcode) == "CALL" {
				return false
			}
		}
	}
	return true
}

// split returns two threads below blockX for which c differs: one for
// which it holds and one for which it does not. ok is false if c is not a
// function of threadIdx.x; both are -1 if every thread agrees.
func split(c pcond, blockX int) (yes, no int64, ok bool) {
	yes, no = -1, -1
	for t := range int64(blockX) {
		r, ok := c.eval(t)
		if !ok {
			return -1, -1, false
		}
		switch {
		case r && yes < 0:
			yes = t
		case !r && no < 0:
			no = t
		}
	}
	if yes < 0 || no < 0 {
		return -1, -1, true
	}
	return yes, no, true
}

// guardedBarriers checks the guarded whole-CTA barriers of block b, as
// ptxas writes __syncthreads() inside a short if: @!P0 BAR.SYNC 0x0.
func (f *symFlow) guardedBarriers(b, blockX int) []BarrierIssue {
	if !f.seen[b] || !f.postDominates(b, 0) || f.inLoop(b) {
		return nil
	}
	var out []BarrierIssue
	f.each(b, func(i int, inst Instruction, c *instCtx) {
		id, ok := ctaBarrier(inst)
		if always, _ := guard(inst.Predicate); !ok || always || !f.reaches(b, i) {
			return
		}
		later, ok := f.nextBarrier(b, i, id)
		if !ok {
			return
		}
		is := BarrierIssue{Address: inst.Address, Opcode: inst.Opcode}
		defer func() { out = append(out, is) }()
		cond, ok := c.guardCond(inst.Predicate)
		if !ok {
			is.Reason = fmt.Sprintf("runs under the guard %s only, before the barrier at %#x, but the guard is not an ISETP of the same block", strings.TrimSpace(inst.Predicate), later.Address)
			return
		}
		if blockX <= 0 {
			is.Reason = fmt.Sprintf("runs under the guard %s only, before the barrier at %#x, and blockDim.x is not known", strings.TrimSpace(inst.Predicate), later.Address)
			return
		}
		yes, no, ok := split(cond, blockX)
		switch {
		case !ok:
			is.Reason = fmt.Sprintf("runs under the guard %s only, before the barrier at %#x, but the guard is not a function of threadIdx.x", strings.TrimSpace(inst.Predicate), later.Address)
		case yes < 0:
			is.Address = 0 // every thread agrees: not an issue
		default:
			is.Proved = true
			is.Reason = fmt.Sprintf("threadIdx.x=%d waits here while threadIdx.x=%d skips it under the guard %s and arrives at the barrier at %#x", yes, no, strings.TrimSpace(inst.Predicate), later.Address)
		}
	})
	return slices.DeleteFunc(out, func(is BarrierIssue) bool { return is.Address == 0 })
}

// CheckBarriers returns the CTA barriers of fn whose participation the
// threads of a block, of shape block when it is known (EIATTR_REQNTID or
// a known launch) and zero otherwise, do not match. maxThreads bounds the
// threads of the block (EIATTR_MAX_THREADS), or is 0.
//
// A barrier is reported as proved when two threads that every launch of
// that shape has meet it differently. Two cases are checked:
//
//   - A BAR.SYNC or BAR.ARV whose immediate thread count is more than the
//     block has, than maxThreads, or than 1024, can never complete. It is
//     proved only if a thread that exists reaches it: its block is on
//     every path from the entry, nothing earlier in the block can leave,
//     and it is unguarded or its guard is an ISETP that holds for that
//     thread. Otherwise it is unproved.
//   - A BAR.SYNC of the whole CTA that one side of a branch runs and the
//     other does not, followed by a BAR.SYNC with the same id that both
//     sides then run. The branch is on every path from the entry and not
//     in a loop, its condition is an ISETP of threadIdx.x (or a mask of
//     it) against a constant, and two threads of the block go different
//     ways. The side with the barrier runs it in every thread that takes
//     it; the other side reaches the join without a barrier, a call or an
//     exit. The threads of the first side wait at their barrier while the
//     others arrive at the later one, so the two are matched with each
//     other, which the kernel does not mean.
//
// The same structure under a condition the analysis cannot evaluate, or
// with a block shape that is not known, is reported unproved.
//
// A zero block means the shape is not known; otherwise a zero dimension
// counts as 1, so [3]int{256} is a block of 256 threads.
func CheckBarriers(fn *Function, block [3]int, maxThreads int) ([]BarrierIssue, error) {
	if fn == nil {
		return nil, fmt.Errorf("check barriers: nil function")
	}
	g, err := NewCFG(fn)
	if err != nil {
		return nil, err
	}
	if g.IsDegenerate {
		return nil, ErrDegenerate
	}
	if block[0] > 0 {
		block = [3]int{block[0], max(block[1], 1), max(block[2], 1)}
	}
	threads := int64(block[0]) * int64(block[1]) * int64(block[2])
	f, err := newSymFlow(g)
	if err != nil {
		return nil, err
	}
	exist := int64(0) // highest threadIdx.x every launch has
	if block[0] > 0 {
		exist = int64(block[0]) - 1
	}
	var out []BarrierIssue
	for b := range g.Blocks {
		if !f.seen[b] {
			continue
		}
		all := f.postDominates(b, 0)
		f.each(b, func(i int, inst Instruction, c *instCtx) {
			_, count, ok := barrierOperands(inst)
			if !ok || count == 0 {
				return
			}
			var why string
			switch {
			case count > 1024:
				why = fmt.Sprintf("waits for %d threads, more than a CTA can have", count)
			case threads > 0 && count > threads:
				why = fmt.Sprintf("waits for %d threads, more than the %d of the block", count, threads)
			case maxThreads > 0 && count > int64(maxThreads):
				why = fmt.Sprintf("waits for %d threads, more than the %d a block of this kernel can have", count, maxThreads)
			default:
				return
			}
			is := BarrierIssue{inst.Address, inst.Opcode, false, why}
			defer func() { out = append(out, is) }()
			if !all || !f.reaches(b, i) {
				is.Reason += ", but it is not shown that a thread reaches it"
				return
			}
			cond, ok := c.guardCond(inst.Predicate)
			if !ok {
				is.Reason += ", but its guard is not known"
				return
			}
			for t := range exist + 1 {
				if run, ok := cond.eval(t); ok && run {
					is.Proved = true
					return
				}
			}
			is.Reason += ", but no thread every launch has is shown to pass its guard"
		})
	}
	for d := range g.Blocks {
		if is, ok := f.divergentBarrier(d, block[0]); ok {
			out = append(out, is)
		}
		out = append(out, f.guardedBarriers(d, block[0])...)
	}
	slices.SortStableFunc(out, func(a, b BarrierIssue) int { return cmp.Compare(a.Address, b.Address) })
	return out, nil
}

// uniformBarrierBranch recognizes a branch on a comparison of constant
// memory values, for example blockDim.x >> 1 != 0 at a reduction loop.
// BRA.U and the uniform register file promise agreement within a warp,
// not across the CTA. Require a chain of unconditional definitions in
// this block back to fixed constant addresses, with no live inputs.
func uniformBarrierBranch(insts []Instruction) bool {
	last := insts[len(insts)-1]
	ops := splitOperands(last.Operands)
	if last.Opcode != "BRA.U" || last.Predicate != "" || len(ops) != 2 {
		return false
	}
	p, ok := parseRegister(ops[0])
	if !ok || p.Class != UPred {
		return false
	}
	uniform := make(map[Register]bool)
	for _, inst := range insts[:len(insts)-1] {
		defs, uses, ok := DefsUses(inst)
		if !ok || BaseOpcode(inst.Opcode) == "CALL" {
			clear(uniform)
			continue
		}
		known := false
		switch inst.Opcode {
		case "LDCU", "ULDC":
			src := splitOperands(inst.Operands)
			if len(src) == 2 {
				_, known = bankParam(src[1])
			}
		case "USHF.R.U32.HI", "UISETP.NE.U32.AND", "UISETP.EQ.U32.AND":
			known = true
			for _, r := range uses {
				known = known && uniform[r]
			}
		}
		for _, r := range defs {
			uniform[r] = known && inst.Predicate == ""
		}
	}
	return uniform[p]
}

// divergentBarrier checks the branch that ends block d, for blockDim.x
// blockX or 0 when it is not known.
func (f *symFlow) divergentBarrier(d, blockX int) (BarrierIssue, bool) {
	g := f.g
	if !f.seen[d] || len(f.succ[d]) != 2 || slices.Contains(f.succ[d], f.exit) {
		return BarrierIssue{}, false
	}
	var taken, fall = -1, -1
	for _, e := range g.Edges {
		if e.From != d {
			continue
		}
		switch e.Kind {
		case Taken:
			taken = e.To
		case FallThrough:
			fall = e.To
		}
	}
	join := f.ipdom[d]
	if taken < 0 || fall < 0 || join >= f.exit || join < 0 {
		return BarrierIssue{}, false
	}
	for _, sides := range [][2]int{{taken, fall}, {fall, taken}} {
		with, without := sides[0], sides[1]
		bar, id, ok := f.firstCTABarrier(with, join)
		if !ok || !f.clearTo(without, join) {
			continue
		}
		later, ok := f.ctaBarrierFrom(join, id)
		if !ok || !f.postDominates(d, 0) || f.inLoop(d) || !f.dominates(d, bar.block) {
			continue
		}
		if uniformBarrierBranch(g.Blocks[d].Instructions) {
			return BarrierIssue{}, false
		}
		is := BarrierIssue{Address: bar.inst.Address, Opcode: bar.inst.Opcode}
		c, why, ok := f.branchCond(d)
		if !ok {
			is.Reason = fmt.Sprintf("runs on one side of the branch at %#x only, before the barrier at %#x, but %s", lastAddr(g, d), later.Address, why)
			return is, true
		}
		if blockX <= 0 {
			is.Reason = fmt.Sprintf("runs on one side of the branch at %#x only, before the barrier at %#x, and blockDim.x is not known", lastAddr(g, d), later.Address)
			return is, true
		}
		yes, no, ok := split(c, blockX)
		if !ok {
			is.Reason = fmt.Sprintf("runs on one side of the branch at %#x only, before the barrier at %#x, but its condition is not a function of threadIdx.x", lastAddr(g, d), later.Address)
			return is, true
		}
		if yes < 0 {
			return BarrierIssue{}, false // every thread goes the same way
		}
		tWith, tWithout := yes, no // threads that take the branch, and that do not
		if with != taken {
			tWith, tWithout = no, yes
		}
		is.Proved = true
		is.Reason = fmt.Sprintf("threadIdx.x=%d waits here while threadIdx.x=%d skips it at the branch at %#x and arrives at the barrier at %#x", tWith, tWithout, lastAddr(g, d), later.Address)
		return is, true
	}
	return BarrierIssue{}, false
}

func lastAddr(g *CFG, b int) uint64 {
	insts := g.Blocks[b].Instructions
	return insts[len(insts)-1].Address
}

type barrierAt struct {
	block int
	inst  Instruction
}

// firstCTABarrier returns a whole-CTA BAR.SYNC every thread runs between
// entering block from and reaching block join, which post-dominates it.
func (f *symFlow) firstCTABarrier(from, join int) (barrierAt, int64, bool) {
	for x := from; x != join; x = f.ipdom[x] {
		if x < 0 || x >= f.exit {
			return barrierAt{}, 0, false
		}
		if inst, i, id, ok := f.blockCTABarrier(x, -1); ok && f.runsAll(x, i) {
			return barrierAt{x, inst}, id, true
		}
	}
	return barrierAt{}, 0, false
}

// ctaBarrierFrom returns a whole-CTA BAR.SYNC of id that every thread
// entering block from runs before it leaves the function.
func (f *symFlow) ctaBarrierFrom(from int, id int64) (Instruction, bool) {
	for x := from; x >= 0 && x < f.exit; x = f.ipdom[x] {
		if inst, i, _, ok := f.blockCTABarrier(x, id); ok && f.runsAll(x, i) {
			return inst, true
		}
	}
	return Instruction{}, false
}

// blockCTABarrier returns the first whole-CTA BAR.SYNC of block b, of id
// if id >= 0.
func (f *symFlow) blockCTABarrier(b int, id int64) (Instruction, int, int64, bool) {
	for i, inst := range f.g.Blocks[b].Instructions {
		if guardNever(inst.Predicate) {
			continue
		}
		if bid, ok := ctaBarrier(inst); ok && (id < 0 || bid == id) {
			return inst, i, bid, true
		}
	}
	return Instruction{}, 0, 0, false
}

// clearTo reports whether every path from block from reaches block join
// without a barrier, a call or an exit.
func (f *symFlow) clearTo(from, join int) bool {
	for _, x := range region(f.succ, -1, join, from) {
		if x == join {
			continue
		}
		if x >= f.exit {
			return false
		}
		for _, inst := range f.g.Blocks[x].Instructions {
			if guardNever(inst.Predicate) {
				continue
			}
			if isBarrier(inst) || exits(inst) || BaseOpcode(inst.Opcode) == "CALL" {
				return false
			}
		}
	}
	return true
}

// inLoop reports whether block b can reach itself.
func (f *symFlow) inLoop(b int) bool {
	for _, x := range region(f.succ, b, -1) {
		if x == b {
			return true
		}
	}
	return false
}

// dominates reports whether every path from the entry to block b passes
// block d.
func (f *symFlow) dominates(d, b int) bool {
	if d == b || d == 0 {
		return true
	}
	seen := make([]bool, f.exit+1)
	work := []int{0}
	for len(work) > 0 {
		x := work[len(work)-1]
		work = work[:len(work)-1]
		if x == d || seen[x] {
			continue
		}
		if x == b {
			return false
		}
		seen[x] = true
		work = append(work, f.succ[x]...)
	}
	return true
}

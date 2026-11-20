package sass

import (
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
)

// Effects are the global memory effects a kernel's instructions have
// through its parameters, and the asynchronous copies it issues.
type Effects struct {
	Function string
	Params   []ParamAccess // by Offset

	// Unresolved lists the addresses of global accesses whose base register
	// no parameter reaches: pointers loaded from memory, computed through
	// shared memory, or merged from two parameters on different paths.
	Unresolved []uint64

	// Globals counts the global accesses through the address of a module
	// global, such as a lookup table, rather than through a parameter.
	Globals int

	// AsyncCopies counts the global-to-shared copies (LDGSTS, UBLKCP,
	// UTMALDG) and Waits the instructions that wait for them (DEPBAR, and
	// the mbarrier waits SYNCS.PHASECHK and SYNCS.*TRYWAIT).
	AsyncCopies, Waits int
}

// A ParamAccess is the global memory one parameter's value reaches.
type ParamAccess struct {
	Offset      int // the parameter's byte offset in the parameter block
	Read, Write bool
	Accesses    int // instructions that reach it

	// Align is the alignment the accesses require of the parameter: a
	// w-byte access at constant offset c needs gcd(w, c), which every valid
	// base satisfies, and a w-byte access at a register offset needs w,
	// on the assumption that the compiler chose w for an aligned base.
	Align int

	// Extent is one past the highest byte reached when every access is at
	// a constant offset from the parameter, and -1 otherwise.
	Extent int64

	// MinAlign is the smallest alignment any one access requires.
	MinAlign int

	// Checked is nonzero when the kernel tests the parameter's low bits
	// at run time, masking with Checked-1 into a predicate, as a kernel
	// does that takes a vector path only for aligned pointers.
	Checked int
}

// Required returns the alignment a launch must give the parameter. A
// kernel that checks the alignment at run time needs only what its
// narrowest access does: which accesses its check guards is not followed,
// so the requirement is the one every path meets.
func (p ParamAccess) Required() int {
	if p.Checked > 0 {
		return p.MinAlign
	}
	return p.Align
}

// A MissingWaitError reports a shared memory read that an asynchronous copy
// reaches on some path with no wait for it in between, where the read
// touches bytes the copy writes. Extraction fails: the kernel has a race,
// not a contract.
type MissingWaitError struct {
	Function string
	Copy     uint64 // address of the copy
	Use      uint64 // address of the shared read
}

func (e *MissingWaitError) Error() string {
	return fmt.Sprintf("%s: shared read at %#x can run before the asynchronous copy at %#x completes", e.Function, e.Use, e.Copy)
}

// ParamBase returns the bank offset of the parameter block for target, for
// a listing whose cubin is not at hand. [CubinImage.ParamLayout] reads it
// from the cubin.
func ParamBase(target string) (int, error) {
	n, err := smNumber(target)
	if err != nil {
		return 0, err
	}
	switch {
	case n >= 100:
		return 0x380, nil
	case n >= 90:
		return 0x210, nil
	case n >= 70:
		return 0x160, nil
	}
	return 0, fmt.Errorf("param base: no parameter layout known for %s", target)
}

func smNumber(target string) (int, error) {
	s, ok := strings.CutPrefix(target, "sm_")
	if !ok {
		return 0, fmt.Errorf("target %q is not sm_NN", target)
	}
	s = strings.TrimRight(s, "af")
	n, err := strconv.Atoi(s)
	if err != nil {
		return 0, fmt.Errorf("target %q is not sm_NN", target)
	}
	return n, nil
}

// ExtractEffects reads fn's global memory effects through the parameters of
// layout l, and checks its asynchronous copies. Only the 8-byte parameters
// of l can hold a pointer; a layout with no Params, for a listing without
// its cubin, lets every word of the block from l.Base on hold one.
//
// A forward dataflow over the control flow graph follows each parameter
// word from its constant bank load (LDC, LDCU, ULDC) through moves (MOV,
// UMOV, R2UR, and IMAD Rd, RZ, RZ, Rc) and address arithmetic (IADD3,
// IADD3.X, IADD.64, IMAD.WIDE, UIMAD.WIDE, LEA, LEA.HI.X, VIADD, UIADD3) into the address of each global
// load, store, atomic and asynchronous copy. A register defined any other
// way holds no parameter. Where two paths reach a block with the same
// parameter at different offsets, the offset becomes a register offset;
// with different parameters, the register holds none. A CALL to a
// subroutine in fn clears the registers that subroutine defines, and any
// other CALL clears every register.
//
// Every asynchronous copy must be committed (LDGDEPBAR) and waited for
// (DEPBAR) before any shared memory read (LDS, LDSM) on every path that
// touches its bytes, or be waited for through an mbarrier. A subroutine
// that issues a copy returns with it outstanding at an unknown address,
// and so does a CALL to code outside fn. A DEPBAR is
// taken to wait for every committed group. A copy still in flight at a
// read is compared with it by address, followed symbolically from
// threadIdx.x, constant bank words and loop-carried uniform registers:
// a read whose bytes provably differ from the copy's in every pair of
// threads needs no wait. An address spilled to local memory (STL) and
// loaded back (LDL) keeps its value, unless a store that may touch the
// word comes between: an STL that overlaps it or whose address is not a
// known offset from the same base, a generic store or atomic (ST, ATOM,
// RED), or a CALL. The threads a copy or read may run in are those of its
// path: a comparison of threadIdx.x with a constant (ISETP, alone or
// combined by AND or OR with another predicate) that guards a branch, an
// exit or the instruction itself narrows the range of threadIdx.x past
// it, until the predicate is written again or a CALL. Only the first
// destination of an ISETP is followed. A read that provably touches the bytes its own
// thread's copy writes is a [*MissingWaitError]; one the analysis can
// decide neither way is an [*UnprovedWaitError].
//
// A proof across threads needs facts the analysis checks rather than
// assumes:
//
//   - A value is the same in every thread only if it is built from
//     constant bank words, CTA-wide special registers and such values,
//     and where two paths define it differently, only if no branch that
//     threads may take different ways reaches the join before its
//     post-dominator. A branch is uniform when its predicate is computed
//     from uniform values alone.
//   - A DEPBAR completes only the waiting thread's copies. Another
//     thread's copies count as complete only after a block-wide barrier
//     (BAR.SYNC with no thread count) follows the wait; until then a read
//     must be apart from every other thread's copy. This also keeps a
//     thread from comparing its read against copies another thread
//     issued in a different iteration of a loop.
//   - A read on one side of a divergent branch, before its
//     post-dominator, while another side issues a copy, is unproved: the
//     reading thread's path does not hold the other thread's copy.
//
// What remains assumed is what the rest of this analysis assumes: every
// path in the control flow graph can run. The clause covers reads of
// copied bytes; a copy that overwrites bytes another thread is still
// reading is not checked. Without the cubin, threadIdx.x is bounded by
// the hardware limit of 1024.
func ExtractEffects(fn *Function, l ParamLayout) (*Effects, error) {
	return extractEffects(fn, l, 0)
}

// extractEffects is [ExtractEffects] for a kernel launched with at most
// threads threads in x, or any number if threads is 0.
func extractEffects(fn *Function, l ParamLayout, threads int) (*Effects, error) {
	g, err := NewCFG(fn)
	if err != nil {
		return nil, fmt.Errorf("extract effects: %w", err)
	}
	if g.IsDegenerate {
		return nil, fmt.Errorf("extract effects: %s has an indirect branch", fn.Name)
	}
	e := &Effects{Function: fn.Name}
	if err := checkAsync(g, e, threads); err != nil {
		return nil, err
	}
	calls := callClobbers(g, l)
	in := propagate(g, l, calls)
	params := make(map[int]*ParamAccess)
	unresolved := make(map[uint64]bool)
	for b, blk := range g.Blocks {
		st := in[b].clone()
		for _, inst := range blk.Instructions {
			if guardNever(inst.Predicate) {
				continue
			}
			if a, ok := globalAccess(inst); ok {
				o, ok := st[a.base]
				ok = ok && a.resolved && !o.hi && (o.guard == "" || o.guard == inst.Predicate)
				switch {
				case ok && o.param >= 0:
					record(params, o, a)
				case ok && o.global:
					e.Globals++
				default:
					unresolved[inst.Address] = true
				}
			}
			st.apply(inst, l, calls)
		}
	}
	checks := alignChecks(fn, l)
	for _, off := range slices.Sorted(maps.Keys(params)) {
		p := params[off]
		p.Checked = checks[off]
		e.Params = append(e.Params, *p)
	}
	e.Unresolved = slices.Sorted(maps.Keys(unresolved))
	return e, nil
}

func record(params map[int]*ParamAccess, o origin, a access) {
	p := params[o.param]
	if p == nil {
		p = &ParamAccess{Offset: o.param}
		params[o.param] = p
	}
	p.Accesses++
	p.Read = p.Read || a.read
	p.Write = p.Write || a.write
	off := o.off + a.off
	need := a.width
	if !o.variable && !a.variable {
		need = gcd(a.width, off)
	}
	p.Align = max(p.Align, need)
	if p.MinAlign == 0 || need < p.MinAlign {
		p.MinAlign = need
	}
	if o.variable || a.variable {
		p.Extent = -1
		return
	}
	if p.Extent >= 0 {
		p.Extent = max(p.Extent, off+int64(a.width))
	}
}

func gcd(w int, off int64) int {
	if off < 0 {
		off = -off
	}
	a, b := int64(w), off
	for b != 0 {
		a, b = b, a%b
	}
	return int(a)
}

// An origin is what a 32-bit register holds of a parameter: the word at
// block offset param (or of no parameter, when param is -1), plus off, plus
// a register offset when variable. hi marks the upper half of a pointer.
// global marks the address of a module global, read from a constant bank
// other than 0, in place of a parameter. A value defined under a predicate
// holds only for instructions under the same guard.
type origin struct {
	param    int
	off      int64
	variable bool
	hi       bool
	global   bool
	guard    string
}

func (o origin) tracked() bool { return o.param >= 0 || o.global }

var noParam = origin{param: -1}

// A regState maps registers to what they hold. A register absent from the
// map has not been defined on any path; noParam means it holds something
// other than a parameter.
type regState map[Register]origin

func (s regState) clone() regState { return maps.Clone(s) }

func join(a, b origin) origin {
	switch {
	case a == b:
		return a
	case !a.tracked() || a.param != b.param || a.global != b.global || a.hi != b.hi || a.guard != b.guard:
		return noParam
	}
	return origin{param: a.param, variable: true, hi: a.hi, global: a.global, guard: a.guard}
}

// merge joins t into s and reports whether s changed.
func (s regState) merge(t regState) bool {
	changed := false
	for r, o := range t {
		old, ok := s[r]
		switch {
		case !ok:
			s[r] = o
			changed = true
		case old != o:
			if j := join(old, o); j != old {
				s[r] = j
				changed = true
			}
		}
	}
	return changed
}

// callClobbers returns, for each CALL in g, the registers the subroutine it
// enters can define: every destination in the blocks reachable from its
// Call edge. A call with no Call edge enters code outside g.
func callClobbers(g *CFG, l ParamLayout) map[uint64][]Register {
	out := make(map[uint64][]Register)
	for _, e := range g.Edges {
		if e.Kind != Call {
			continue
		}
		blk := g.Blocks[e.From]
		call := blk.Instructions[len(blk.Instructions)-1]
		defs := regState{}
		seen := map[int]bool{e.To: true}
		for work := []int{e.To}; len(work) > 0; {
			b := work[0]
			work = work[1:]
			for _, inst := range g.Blocks[b].Instructions {
				inst.Predicate = ""
				defs.step(inst, l)
			}
			for _, f := range g.Edges {
				if f.From == b && !seen[f.To] {
					seen[f.To] = true
					work = append(work, f.To)
				}
			}
		}
		out[call.Address] = slices.SortedFunc(maps.Keys(defs), func(a, b Register) int {
			return int(a.Class)*1000 + a.Num - (int(b.Class)*1000 + b.Num)
		})
	}
	return out
}

// apply applies inst to s, entering a CALL through calls.
func (s regState) apply(inst Instruction, l ParamLayout, calls map[uint64][]Register) {
	if BaseOpcode(inst.Opcode) != "CALL" {
		s.step(inst, l)
		return
	}
	defs, ok := calls[inst.Address]
	if !ok {
		for r := range s {
			s[r] = noParam
		}
		return
	}
	for _, r := range defs {
		s[r] = noParam
	}
}

// propagate returns the register state on entry to each block.
func propagate(g *CFG, l ParamLayout, calls map[uint64][]Register) []regState {
	in := make([]regState, len(g.Blocks))
	for i := range in {
		in[i] = regState{}
	}
	work := []int{0}
	queued := map[int]bool{0: true}
	for len(work) > 0 {
		b := work[0]
		work = work[1:]
		queued[b] = false
		st := in[b].clone()
		for _, inst := range g.Blocks[b].Instructions {
			if !guardNever(inst.Predicate) {
				st.apply(inst, l, calls)
			}
		}
		for _, s := range g.Successors(b) {
			if in[s].merge(st) && !queued[s] {
				queued[s] = true
				work = append(work, s)
			}
		}
	}
	return in
}

func guardNever(pred string) bool {
	_, never := guard(pred)
	return never
}

// step applies inst to s.
func (s regState) step(inst Instruction, l ParamLayout) {
	base_, mods, _ := strings.Cut(inst.Opcode, ".")
	tok := strings.Split(mods, ".")
	ops := splitOperands(inst.Operands)
	always, _ := guard(inst.Predicate)
	predicated := !always
	set := func(r Register, o origin) {
		if r.Sink() {
			return
		}
		if predicated && o.tracked() {
			if old, ok := s[r]; !ok || old != o {
				o.guard = inst.Predicate
			}
		}
		s.kill(r)
		s[r] = o
	}
	reg := func(i int) (Register, bool) {
		if i >= len(ops) {
			return Register{}, false
		}
		return parseRegister(ops[i])
	}
	src := func(i int) (origin, bool) {
		if i >= len(ops) {
			return noParam, false
		}
		r, ok := parseRegister(ops[i])
		if !ok {
			return noParam, false
		}
		o, ok := s[r]
		if !ok || r.Sink() || o.guard != "" && o.guard != inst.Predicate {
			return noParam, false
		}
		o.guard = ""
		return o, o.tracked()
	}
	// pointer returns the one source among ops[from:] holding a parameter's
	// lower half, and whether every other source is a constant, adding the
	// constant to the result.
	pointer := func(from int, hi bool) (origin, bool) {
		var p origin
		found, constant := false, true
		var sum int64
		for i := from; i < len(ops); i++ {
			if o, ok := src(i); ok {
				if found || o.hi != hi {
					return noParam, false
				}
				p, found = o, true
				continue
			}
			if n, ok := effectImmediate(ops[i]); ok {
				sum += n
				continue
			}
			if r, ok := parseRegister(ops[i]); ok && (r.Sink() || r.Class == Pred || r.Class == UPred) {
				continue // a zero, or a carry
			}
			constant = false
		}
		if !found {
			return noParam, false
		}
		if constant && !hi {
			p.off += sum
		} else {
			p.variable = p.variable || !constant
		}
		return p, true
	}
	defs := func(o origin) {
		d, ok := reg(0)
		if !ok {
			return
		}
		set(d, o)
	}

	switch base_ {
	case "LDC", "LDCU", "ULDC":
		d, ok := reg(0)
		if !ok {
			break
		}
		n := words(tok)
		bank, off, ok := bankOffset(ops)
		for k := 0; k < n; k++ {
			o := noParam
			switch {
			case ok && bank != 0:
				o = origin{param: -1, global: true, hi: k%2 == 1}
			case ok:
				o = l.word(off + 4*k - l.Base)
			}
			set(Register{d.Class, d.Num + k}, o)
		}
		return
	case "MOV", "UMOV", "R2UR":
		d, ok := reg(0)
		r, rok := reg(1)
		if !ok || !rok || len(ops) != 2 {
			break
		}
		for k := 0; k < words(tok); k++ {
			o := noParam
			if q := (Register{r.Class, r.Num + k}); !r.Sink() {
				if v, ok := s[q]; ok && (v.guard == "" || v.guard == inst.Predicate) {
					v.guard = ""
					o = v
				}
			}
			set(Register{d.Class, d.Num + k}, o)
		}
		return
	case "IMAD", "UIMAD":
		zero := func(i int) bool { r, ok := reg(i); return ok && r.Sink() }
		switch {
		case !slices.Contains(tok, "WIDE") && !slices.Contains(tok, "HI") && len(ops) >= 4 && zero(1) && zero(2):
			// IMAD Rd, RZ, RZ, Rc is a move, and IMAD.X adds a carry.
			if o, ok := src(3); ok {
				if slices.Contains(tok, "X") {
					o.variable = true
				}
				defs(o)
				return
			}
		case slices.Contains(tok, "WIDE") && len(ops) == 4:
			// IMAD.WIDE Rd, Ra, Rb, Rc adds the 32-bit product Ra*Rb to
			// the pair Rc.
			d, _ := reg(0)
			if o, ok := src(3); ok && !o.hi {
				o.variable = true
				set(d, o)
				o.hi = true
				set(Register{d.Class, d.Num + 1}, o)
				return
			}
			s.clobber(d, 2)
			return
		}
	case "IADD":
		if slices.Contains(tok, "64") && len(ops) == 3 {
			d, _ := reg(0)
			if o, ok := pointer(1, false); ok {
				set(d, o)
				set(Register{d.Class, d.Num + 1}, origin{param: o.param, variable: true, hi: true, global: o.global})
				return
			}
			s.clobber(d, 2)
			return
		}
	case "IADD3", "UIADD3", "VIADD", "UIADD":
		hi := slices.Contains(tok, "X")
		from := 1
		if r, ok := reg(1); ok && (r.Class == Pred || r.Class == UPred) {
			from = 2 // a carry-out predicate
			if r2, ok := reg(2); ok && (r2.Class == Pred || r2.Class == UPred) {
				from = 3
			}
		}
		if o, ok := pointer(from, hi); ok {
			if hi {
				o = origin{param: o.param, variable: true, hi: true, global: o.global}
			}
			defs(o)
			s.clobberPreds(ops[1:from])
			return
		}
	case "LEA", "ULEA":
		// LEA Rd, [Pd,] Ra, Rb, shift computes Rb + (Ra << shift).
		hi := slices.Contains(tok, "HI")
		if hi && !slices.Contains(tok, "X") {
			break
		}
		from := 1
		if r, ok := reg(1); ok && (r.Class == Pred || r.Class == UPred) {
			from = 2
		}
		if from+1 < len(ops) {
			if o, ok := src(from + 1); ok && o.hi == hi {
				o.variable = true
				defs(o)
				s.clobberPreds(ops[1:from])
				return
			}
		}
	}
	s.clobberDefs(base_, tok, ops)
}

func (s regState) clobber(r Register, n int) {
	for k := 0; k < n; k++ {
		if q := (Register{r.Class, r.Num + k}); !q.Sink() {
			s.kill(q)
			s[q] = noParam
		}
	}
}

func (s regState) clobberPreds(ops []string) {
	for _, op := range ops {
		if r, ok := parseRegister(op); ok && !r.Sink() {
			s.kill(r)
			s[r] = noParam
		}
	}
}

// kill drops the values guarded by r, when r is a predicate being redefined.
func (s regState) kill(r Register) {
	if r.Class != Pred && r.Class != UPred {
		return
	}
	for q, o := range s {
		if o.guard == "" {
			continue
		}
		if g, ok := parseRegister(strings.TrimPrefix(strings.TrimPrefix(o.guard, "@"), "!")); ok && g == r {
			s[q] = noParam
		}
	}
}

// clobberDefs marks the destinations of an instruction step does not model
// as holding no parameter: the first operand, unless it is a memory
// reference, and the operand after a leading predicate destination. A
// destination is widened by the opcode's width modifier, to four registers
// for a matrix instruction, and to a pair for a double precision result,
// which carries no width modifier.
func (s regState) clobberDefs(op string, tok []string, ops []string) {
	if len(ops) == 0 || storeLike(op) {
		return
	}
	n := words(tok)
	switch op {
	case "HMMA", "IMMA", "DMMA", "BMMA", "LDSM", "HGMMA", "IGMMA", "QMMA", "OMMA":
		n = max(n, 4)
	case "DADD", "DMUL", "DFMA", "DMNMX", "DSETP":
		n = max(n, 2)
	case "I2F", "F2F", "F2I", "I2I", "FRND", "I2FP", "F2IP":
		if len(tok) > 0 && (tok[0] == "F64" || tok[0] == "U64" || tok[0] == "S64") {
			n = max(n, 2)
		}
	}
	def := func(tok string) {
		if strings.Contains(tok, "[") {
			return
		}
		if r, ok := parseRegister(tok); ok {
			s.clobber(r, n)
		}
	}
	def(ops[0])
	if r, ok := parseRegister(ops[0]); ok && (r.Class == Pred || r.Class == UPred) && len(ops) > 1 {
		def(ops[1])
	}
}

func storeLike(op string) bool {
	switch op {
	case "STG", "STS", "STL", "ST", "RED", "REDG", "REDUX", "LDGSTS", "UBLKCP", "UTMALDG", "UTMASTG",
		"BAR", "BRA", "BSSY", "BSYNC", "EXIT", "RET", "DEPBAR", "LDGDEPBAR", "MEMBAR", "ERRBAR",
		"WARPSYNC", "NOP", "CCTL", "FENCE", "ARRIVES", "YIELD", "BPT":
		return true
	}
	return false
}

// words returns the number of 32-bit registers an opcode's width modifier
// names.
func words(tok []string) int {
	switch {
	case slices.Contains(tok, "128"):
		return 4
	case slices.Contains(tok, "64"), slices.Contains(tok, "WIDE"):
		return 2
	}
	return 1
}

// bankOffset reads the bank and offset of a c[bank][off] operand. The offset
// of a bank other than 0 may be a register: that bank holds the addresses
// of module globals, and which one is not needed.
func bankOffset(ops []string) (bank, off int, ok bool) {
	if len(ops) < 2 {
		return 0, 0, false
	}
	b, rest, ok := strings.Cut(strings.TrimPrefix(ops[1], "c["), "][")
	if !ok || !strings.HasPrefix(ops[1], "c[") {
		return 0, 0, false
	}
	nb, err := strconv.ParseInt(b, 0, 64)
	if err != nil {
		return 0, 0, false
	}
	if nb != 0 {
		return int(nb), 0, true
	}
	n, err := strconv.ParseInt(strings.TrimSuffix(rest, "]"), 0, 64)
	if err != nil {
		return 0, 0, false
	}
	return 0, int(n), true
}

func effectImmediate(s string) (int64, bool) {
	neg := strings.HasPrefix(s, "-")
	n, err := strconv.ParseInt(strings.TrimPrefix(s, "-"), 0, 64)
	if err != nil || !strings.HasPrefix(strings.TrimPrefix(s, "-"), "0x") && strings.TrimPrefix(s, "-") != "0" {
		return 0, false
	}
	if neg {
		n = -n
	}
	return n, true
}

// An access is one global memory access: base register plus off, plus a
// register offset when variable. An access whose address step cannot read
// is not resolved.
type access struct {
	base        Register
	off         int64
	variable    bool
	resolved    bool
	width       int
	read, write bool
}

// globalAccess decodes the global address operand of a load, store, atomic
// or asynchronous copy. The address is the last bracketed operand, as in
// desc[UR4][R2.64+0x10].
func globalAccess(inst Instruction) (access, bool) {
	op, mods, _ := strings.Cut(inst.Opcode, ".")
	tok := strings.Split(mods, ".")
	var a access
	switch op {
	case "LDG", "LD":
		a.read = true
	case "STG", "ST", "RED", "REDG":
		a.write = true
	case "ATOMG", "ATOM":
		a.read, a.write = true, true
	case "LDGSTS":
		a.read = true
	case "UBLKCP", "UBLKRED", "UTMALDG", "UTMASTG", "UTMAREDG", "SULD", "SUST", "SURED", "SUATOM":
		// Bulk and tensor copies address global memory through a uniform
		// register or a tensor map, surfaces through a descriptor: the
		// access is real and its parameter is not followed.
		return access{read: true}, true
	default:
		return access{}, false
	}
	a.width = accessBytes(tok)
	i := strings.LastIndex(inst.Operands, "[")
	j := strings.LastIndex(inst.Operands, "]")
	if i < 0 || j < i {
		return a, true
	}
	reg, off, _ := strings.Cut(inst.Operands[i+1:j], "+")
	reg = strings.TrimSpace(reg)
	r, ok := parseRegister(reg)
	if !ok || r.Sink() || r.Class == GPR && !strings.HasSuffix(reg, ".64") {
		return a, true // a 32-bit or absolute address
	}
	a.base = r
	if off = strings.TrimSpace(off); off != "" {
		if n, ok := effectImmediate(off); ok {
			a.off = n
		} else if _, ok := parseRegister(off); ok {
			a.variable = true
		} else {
			return a, true
		}
	}
	a.resolved = true
	return a, true
}

func accessBytes(tok []string) int {
	for _, t := range tok {
		switch t {
		case "U8", "S8":
			return 1
		case "U16", "S16":
			return 2
		case "64":
			return 8
		case "128":
			return 16
		}
	}
	return 4
}

// Asynchronous copy state, as bits.
const (
	uncommitted = 1 << iota // issued, not yet in a committed group
	committed               // in a committed group not yet waited for
	barriered               // tracked by an mbarrier not yet waited for
)

// alignChecks finds the run-time alignment tests in fn: a LOP3 that ANDs
// a register with a low mask (0x3, 0x7, 0xf, ...) into a predicate. It
// returns, for each 8-byte parameter whose value reaches the tested
// register, the mask plus one. Reaching is a backward slice in program
// order through the register operands of each defining instruction, back
// to the constant bank load of a parameter word; it does not follow the
// control flow graph, and an OR of several pointers, tested once,
// reaches each of them.
func alignChecks(fn *Function, l ParamLayout) map[int]int {
	checks := make(map[int]int)
	var du []sliceRegs // of fn.Instructions, once one LOP3 needs them
	for i, inst := range fn.Instructions {
		op, _, _ := strings.Cut(inst.Opcode, ".")
		if op != "LOP3" || guardNever(inst.Predicate) {
			continue
		}
		ops := splitOperands(inst.Operands)
		if len(ops) < 4 {
			continue
		}
		if r, ok := parseRegister(ops[0]); !ok || r.Class != Pred || r.Sink() {
			continue
		}
		mask := int64(-1)
		var srcs []Register
		for _, tok := range ops[2:] {
			if n, ok := effectImmediate(tok); ok && mask < 0 && n > 0 && n < 0x1000 && n&(n+1) == 0 {
				mask = n
				continue
			}
			if r, ok := parseRegister(tok); ok && r.Class == GPR && !r.Sink() {
				srcs = append(srcs, r)
			}
		}
		if mask < 0 || len(srcs) == 0 {
			continue
		}
		if du == nil {
			du = make([]sliceRegs, len(fn.Instructions))
			for j, inst := range fn.Instructions {
				du[j].defs, du[j].uses = sliceDefsUses(inst)
			}
		}
		for _, off := range sliceParams(fn.Instructions[:i], du[:i], srcs, l) {
			checks[off] = max(checks[off], int(mask+1))
		}
	}
	return checks
}

// sliceRegs are the registers one instruction defines and uses, as
// [sliceDefsUses] reads them.
type sliceRegs struct{ defs, uses []Register }

// sliceParams returns the offsets of the 8-byte parameters whose low
// words reach regs at the end of insts, following each register back to
// its last definition. du[i] is sliceDefsUses(insts[i]).
func sliceParams(insts []Instruction, du []sliceRegs, regs []Register, l ParamLayout) []int {
	var offs []int
	seen := make(map[int]bool)
	type item struct {
		r   Register
		end int // search definitions before this index
		d   int // depth
	}
	work := make([]item, 0, len(regs))
	for _, r := range regs {
		work = append(work, item{r, len(insts), 0})
	}
	// An item searched once at depth d reaches every parameter it can
	// reach at a depth of d or more, and has added them already: searching
	// it again finds nothing new. Without this the search is exponential
	// in the depth on long arithmetic chains.
	type key struct {
		r   Register
		end int
	}
	depth := make(map[key]int)
	for len(work) > 0 {
		it := work[len(work)-1]
		work = work[:len(work)-1]
		if it.d > 16 {
			continue
		}
		k := key{it.r, it.end}
		if d, ok := depth[k]; ok && d <= it.d {
			continue
		}
		depth[k] = it.d
		for j := it.end - 1; j >= 0; j-- {
			defs, uses := du[j].defs, du[j].uses
			if !slices.Contains(defs, it.r) {
				continue
			}
			ops := splitOperands(insts[j].Operands)
			if base, _, _ := strings.Cut(insts[j].Opcode, "."); base == "LDC" || base == "LDCU" || base == "ULDC" {
				if bank, off, ok := bankOffset(ops); ok && bank == 0 {
					if o := l.word(off - l.Base); o.param >= 0 && !o.hi && !seen[o.param] {
						seen[o.param] = true
						offs = append(offs, o.param)
					}
				}
				break
			}
			for _, u := range uses {
				work = append(work, item{u, j, it.d + 1})
			}
			break
		}
	}
	return offs
}

// sliceDefsUses is DefsUses, or, for an opcode outside its subset, the
// first register operand as the definition and the other registers as
// uses, which is how SASS orders operands.
func sliceDefsUses(inst Instruction) (defs, uses []Register) {
	if d, u, ok := DefsUses(inst); ok {
		return d, u
	}
	for i, tok := range splitOperands(inst.Operands) {
		for _, f := range strings.FieldsFunc(tok, func(r rune) bool { return strings.ContainsRune("[]+- ", r) }) {
			r, ok := parseRegister(f)
			if !ok || r.Class != GPR || r.Sink() {
				continue
			}
			if i == 0 {
				defs = append(defs, r)
			} else {
				uses = append(uses, r)
			}
		}
	}
	return defs, uses
}

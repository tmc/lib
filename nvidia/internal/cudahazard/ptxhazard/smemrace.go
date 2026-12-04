package ptxhazard

import (
	"cmp"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

const ruleSmemRace = "smem-race"

// checkSmemRace reports pairs of shared-memory accesses by two different
// threads of a CTA that can touch the same byte with no CTA barrier
// between them, at least one of them a write (PTX ISA 9.5 §8.6, data
// races; §9.7.13.1, bar.sync).
//
// The check runs only when .reqntid or .maxntid gives the block size, and
// it takes .maxntid to be the launched size. It evaluates every address
// and guard for each thread of the block. A register is evaluated through
// its last definition earlier in the same basic block, or else through the
// only definition in the function that reaches it, and only if that
// definition is unguarded. Values are per-thread integers plus a linear combination of
// CTA-uniform unknowns: %ctaid, kernel parameters, and results computed
// from uniform inputs alone. shfl.sync.idx with a constant source lane
// reads that lane of the same warp. Other values, including loaded and
// loop-carried ones, are unknown. An access with an unknown address is
// never reported, and a guard with an unknown predicate does not narrow
// the threads that run an access, so every finding names two threads and
// a byte.
//
// Two accesses can race when a path leads from one to the other, possibly
// across a loop back edge, without passing an unguarded bar.sync,
// barrier.sync, bar.red or barrier.red of any barrier id, or a
// mbarrier.try_wait or test_wait. Treating named barriers and mbarrier
// waits as full CTA barriers can hide races; it keeps the check quiet on
// warp-specialized pipelines it cannot model. Writes are st.shared,
// st.bulk with a shared destination, atomics and reductions on shared
// memory, and non-bulk cp.async to shared memory. Two atomics never race,
// and one store run by many threads is not reported when every thread
// stores the same value. A cp.async write is complete only after its
// thread waits for its group, so until then a barrier does not order it,
// and it races even with later accesses of the thread that issued it.
func checkSmemRace(c *ptxCheck) {
	n, dims := blockThreads(c.fn)
	if n == 0 {
		return
	}
	e := newSmemEval(c, n, dims)
	var acc []*smemAccess
	for pc, in := range c.ins {
		if a := e.access(pc, in); a != nil {
			acc = append(acc, a)
		}
	}
	if len(acc) == 0 || !slices.ContainsFunc(acc, func(a *smemAccess) bool { return a.write }) {
		return
	}
	e.threadSets(acc)
	for i, a := range acc {
		if a.mask.empty() {
			continue
		}
		reachA, pendingA := c.barrierFree(a.pc, a.async)
		for _, b := range acc[i:] {
			if !a.write && !b.write || a.atomic && b.atomic || b.mask.empty() ||
				b.object != a.object || !maps.Equal(a.sym, b.sym) {
				continue
			}
			reachB, pendingB := c.barrierFree(b.pc, b.async)
			// a == b is the case of two threads running one access.
			if a != b && !reachA[b.pc] && !reachB[a.pc] {
				continue
			}
			// An unfinished cp.async races even with its own thread.
			same := a.async && pendingA[b.pc] || b.async && pendingB[a.pc]
			w, x := a, b
			if !a.write || b.async && !a.async {
				w, x = b, a
			}
			if w == x && !w.async && e.uniformData(w.pc) {
				continue // every thread stores the same value
			}
			t, u, off, ok := smemWitness(w, x, same)
			if !ok {
				continue
			}
			kind := "load"
			if x.write {
				kind = "store"
			}
			msg := fmt.Sprintf("shared store may race with the %s at line %d: thread %d stores and thread %d accesses byte %d of %s with no barrier between them",
				kind, c.ins[x.pc].Line, t, u, off, w.object)
			if w == x {
				msg = fmt.Sprintf("threads %d and %d store to byte %d of %s with no barrier between them", t, u, off, w.object)
			}
			if w.async {
				msg = fmt.Sprintf("cp.async may race with the %s at line %d: thread %d copies to and thread %d accesses byte %d of %s before the copy is waited for and a barrier is passed",
					kind, c.ins[x.pc].Line, t, u, off, w.object)
			}
			c.report(w.pc, ruleSmemRace, msg)
		}
	}
}

// blockThreads returns the thread count and dimensions given by .reqntid,
// or else by .maxntid, or zero.
func blockThreads(f *ptxast.Func) (int, [3]int) {
	for _, name := range []string{".reqntid", ".maxntid"} {
		for _, d := range f.Attrs {
			if d.Name == name {
				return parseNtid(d.Args)
			}
		}
	}
	return 0, [3]int{}
}

func parseNtid(s string) (int, [3]int) {
	dims := [3]int{1, 1, 1}
	fields := strings.Split(s, ",")
	if len(fields) > 3 {
		return 0, dims
	}
	for i, f := range fields {
		v, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || v < 1 {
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

// A threadMask is a set of thread indices within a CTA.
type threadMask []uint64

func newMask(n int, all bool) threadMask {
	m := make(threadMask, (n+63)/64)
	if all {
		for t := range n {
			m.set(t)
		}
	}
	return m
}

func (m threadMask) set(t int)      { m[t/64] |= 1 << (t % 64) }
func (m threadMask) has(t int) bool { return m[t/64]&(1<<(t%64)) != 0 }

func (m threadMask) empty() bool {
	for _, w := range m {
		if w != 0 {
			return false
		}
	}
	return true
}

// union adds src to m and reports growth.
func (m threadMask) union(src threadMask) bool {
	grew := false
	for i, w := range src {
		if m[i]|w != m[i] {
			m[i] |= w
			grew = true
		}
	}
	return grew
}

// A smemValue is a per-thread integer v plus a CTA-uniform part sym, a
// linear combination of opaque values that are the same in every thread
// of the CTA, such as %ctaid.x or a kernel parameter. Two values compare
// per thread only when their uniform parts are equal. If object is set,
// the value is a byte address into that shared object.
type smemValue struct {
	object string
	sym    map[string]int64
	v      []int64
}

// invariant reports whether x is the same in every thread.
func (x *smemValue) invariant() bool {
	for _, a := range x.v {
		if a != x.v[0] {
			return false
		}
	}
	return true
}

func (x *smemValue) scale(c int64) *smemValue {
	out := &smemValue{v: make([]int64, len(x.v))}
	for t, a := range x.v {
		out.v[t] = a * c
	}
	for k, a := range x.sym {
		if out.sym == nil {
			out.sym = make(map[string]int64)
		}
		out.sym[k] = a * c
	}
	return out
}

// plus returns x + sign*y.
func (x *smemValue) plus(y *smemValue, sign int64) *smemValue {
	out := &smemValue{v: make([]int64, len(x.v)), sym: maps.Clone(x.sym)}
	for t := range x.v {
		out.v[t] = x.v[t] + sign*y.v[t]
	}
	for k, a := range y.sym {
		if out.sym == nil {
			out.sym = make(map[string]int64)
		}
		out.sym[k] += sign * a
		if out.sym[k] == 0 {
			delete(out.sym, k)
		}
	}
	return out
}

// A smemAccess is one shared-memory access with an evaluated address.
type smemAccess struct {
	pc     int
	object string
	sym    map[string]int64 // uniform part of the offset
	off    []int64          // per-thread byte offset into object
	size   []int64          // per-thread byte count
	write  bool
	atomic bool
	async  bool       // cp.async: the write completes at a later wait
	mask   threadMask // threads that may run it
}

type smemEval struct {
	c       *ptxCheck
	n       int
	dims    [3]int
	def     map[string]int           // the defining pc of each single-definition register
	multi   map[string][]int         // the defining pcs of every other register
	reaches map[smemDef]map[int]bool // by multiDef: pcs a definition reaches
	defines []map[string]bool        // the registers each instruction may write
	use     int                      // the instruction whose operands are evaluated
	val     map[int]*smemValue
	pred    map[string][]bool
	busy    map[int]bool
	objects map[string]string // shared variable to object
}

func newSmemEval(c *ptxCheck, n int, dims [3]int) *smemEval {
	e := &smemEval{
		c: c, n: n, dims: dims, def: make(map[string]int),
		multi: make(map[string][]int), reaches: make(map[smemDef]map[int]bool),
		val: make(map[int]*smemValue), pred: make(map[string][]bool),
		busy: make(map[int]bool), objects: make(map[string]string),
		defines: make([]map[string]bool, len(c.ins)),
	}
	multi := make(map[string]bool)
	for pc, in := range c.ins {
		defs, _, _ := ptxpass.Access(in)
		e.defines[pc] = make(map[string]bool, len(defs))
		for _, r := range defs {
			e.defines[pc][r] = true
			if _, seen := e.def[r]; seen || in.Guard != nil {
				multi[r] = true
			}
			e.def[r] = pc
		}
	}
	for pc := range c.ins {
		for r := range e.defines[pc] {
			if multi[r] {
				e.multi[r] = append(e.multi[r], pc)
			}
		}
	}
	for r := range multi {
		delete(e.def, r)
	}
	// Every dynamic shared declaration names the one launch allocation.
	addVar := func(v *ptxast.Var) {
		if v.Space != "shared" {
			return
		}
		for _, d := range v.Declared {
			obj := d.Name
			if slices.Contains(v.Linkage, "extern") || slices.Contains(d.Dims, -1) {
				obj = "dynamic shared memory"
			}
			e.objects[d.Name] = obj
		}
	}
	for _, decl := range c.module.Decls {
		if v, ok := decl.(*ptxast.Var); ok {
			addVar(v)
		}
	}
	ptxast.Inspect(c.fn.Body, func(s ptxast.Stmt) bool {
		if v, ok := s.(*ptxast.Var); ok {
			addVar(v)
		}
		return true
	})
	return e
}

func (e *smemEval) konst(x int64) *smemValue {
	v := make([]int64, e.n)
	for t := range v {
		v[t] = x
	}
	return &smemValue{v: v}
}

// atom returns an opaque CTA-uniform value.
func (e *smemEval) atom(name string) *smemValue {
	return &smemValue{v: make([]int64, e.n), sym: map[string]int64{name: 1}}
}

// operand evaluates an integer or address operand.
func (e *smemEval) operand(x ptxast.Operand) *smemValue {
	switch x := x.(type) {
	case *ptxast.Imm:
		n, ok := x.Int()
		if !ok {
			return nil
		}
		return e.konst(n)
	case *ptxast.Sym:
		obj, ok := e.objects[x.Name]
		if !ok {
			return nil
		}
		v := e.konst(x.Offset)
		v.object = obj
		return v
	case *ptxast.Reg:
		return e.reg(x.Name)
	}
	return nil
}

func (e *smemEval) reg(name string) *smemValue {
	switch name {
	case "%tid.x", "%tid.y", "%tid.z", "%laneid", "%ntid.x", "%ntid.y", "%ntid.z":
		v := make([]int64, e.n)
		for t := range v {
			x, y, z := t%e.dims[0], t/e.dims[0]%e.dims[1], t/(e.dims[0]*e.dims[1])
			v[t] = map[string]int64{
				"%tid.x": int64(x), "%tid.y": int64(y), "%tid.z": int64(z), "%laneid": int64(t % 32),
				"%ntid.x": int64(e.dims[0]), "%ntid.y": int64(e.dims[1]), "%ntid.z": int64(e.dims[2]),
			}[name]
		}
		return &smemValue{v: v}
	case "%ctaid.x", "%ctaid.y", "%ctaid.z", "%nctaid.x", "%nctaid.y", "%nctaid.z",
		"%clusterid.x", "%clusterid.y", "%clusterid.z", "%cluster_ctarank":
		return e.atom(name)
	}
	pc, ok := e.defAt(name)
	if !ok {
		return nil
	}
	if r, ok := e.val[pc]; ok {
		return r
	}
	if e.busy[pc] {
		return nil
	}
	e.busy[pc] = true
	use := e.use
	e.use = pc
	in := e.c.ins[pc]
	r := e.define(in)
	if r == nil && e.uniformInputs(in) {
		r = e.atom(fmt.Sprintf("%s@%d", name, pc))
	}
	e.use = use
	delete(e.busy, pc)
	e.val[pc] = r
	return r
}

// defAt returns the instruction that defines register name for its use
// at e.use: the last earlier definition in the same basic block, or else
// the only definition in the function that reaches e.use. A guarded
// definition gives none.
func (e *smemEval) defAt(name string) (int, bool) {
	for i := e.use - 1; i >= 0; i-- {
		in := e.c.ins[i]
		if e.defines[i][name] {
			return i, in.Guard == nil
		}
		if e.c.header[i] {
			break
		}
	}
	if pc, ok := e.def[name]; ok {
		return pc, true
	}
	return e.multiDef(name)
}

// multiDef returns the definition of a register written more than once
// when it is the only one that reaches e.use, as nvcc's reuse of a
// register for a later loop counter leaves the earlier value intact. A
// guarded definition gives none.
func (e *smemEval) multiDef(name string) (int, bool) {
	defs := e.multi[name]
	found := -1
	for _, q := range defs {
		k := smemDef{q, name}
		r, ok := e.reaches[k]
		if !ok {
			r = e.reachWithout(q, name)
			e.reaches[k] = r
		}
		if !r[e.use] {
			continue
		}
		if found >= 0 || e.c.ins[q].Guard != nil {
			return 0, false
		}
		found = q
	}
	return found, found >= 0
}

// A smemDef is one register written by one instruction.
type smemDef struct {
	pc   int
	name string
}

// reachWithout returns the pcs reachable from the instruction after q
// without passing another definition of register name.
func (e *smemEval) reachWithout(q int, name string) map[int]bool {
	seen := make(map[int]bool)
	stack := []int{q}
	for len(stack) > 0 {
		pc := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		var succ []int
		targets, jumps := e.c.jumps[pc]
		if !jumps || e.c.ins[pc].Guard != nil {
			succ = append(succ, pc+1)
		}
		succ = append(succ, targets...)
		for _, t := range succ {
			if t < 0 || t >= len(e.c.ins) || seen[t] {
				continue
			}
			seen[t] = true
			if !e.defines[t][name] || e.c.ins[t].Guard != nil {
				stack = append(stack, t)
			}
		}
	}
	return seen
}

// uniformInputs reports whether in computes its result from CTA-uniform
// inputs alone, so that its result is CTA-uniform too.
func (e *smemEval) uniformInputs(in *ptxast.Instr) bool {
	switch in.Mnemonic {
	case "ld":
		if !in.HasMod("param") || len(in.Args) != 2 {
			return false
		}
		a, ok := in.Args[1].(*ptxast.Addr)
		if !ok {
			return false
		}
		// Kernel parameters are the same in every thread. Their address
		// is a parameter symbol, or a register moved from one.
		switch b := a.Base.(type) {
		case *ptxast.Sym:
			return true
		case *ptxast.Reg:
			pc, ok := e.def[b.Name]
			if !ok {
				return false
			}
			d := e.c.ins[pc]
			if d.Mnemonic != "mov" || len(d.Args) != 2 {
				return false
			}
			_, sym := d.Args[1].(*ptxast.Sym)
			return sym
		}
		return false
	case "mov", "cvt", "cvta", "add", "sub", "mul", "mad", "shl", "shr", "and", "or", "xor",
		"not", "neg", "div", "rem", "min", "max", "selp", "bfe", "bfi", "prmt", "abs":
	default:
		return false
	}
	if len(in.Args) < 2 {
		return false
	}
	for _, a := range in.Args[1:] {
		switch a := a.(type) {
		case *ptxast.Imm:
		case *ptxast.Reg:
			if e.c.regType[a.Base()] == "pred" {
				p := e.predicate(a.Name)
				if p == nil || slices.Contains(p, !p[0]) {
					return false
				}
				continue
			}
			x := e.reg(a.Name)
			if x == nil || x.object != "" || !x.invariant() {
				return false
			}
		default:
			return false
		}
	}
	return true
}

// define evaluates the integer result of in, or returns nil.
func (e *smemEval) define(in *ptxast.Instr) *smemValue {
	args := in.Args
	if len(args) < 2 {
		return nil
	}
	if p, ok := args[0].(*ptxast.Pair); ok && in.Mnemonic == "shfl" {
		args = append([]ptxast.Operand{p.A}, args[1:]...)
	}
	bits, signed := smemType(in)
	switch in.Mnemonic {
	case "mov", "cvt", "cvta":
		if len(args) != 2 || in.HasMod("pred") || isFloat(in) {
			return nil
		}
		x := e.operand(args[1])
		if x == nil || x.object != "" || in.Mnemonic == "cvta" {
			return x
		}
		return e.wrap(x, bits, signed)
	case "shfl":
		// shfl.sync.idx d, a, lane, 31, membermask
		if !in.HasMod("idx") || len(args) != 5 {
			return nil
		}
		var c [3]int64
		for i, a := range args[2:] {
			x := e.operand(a)
			if x == nil || x.object != "" || len(x.sym) != 0 || !x.invariant() {
				return nil
			}
			c[i] = x.v[0]
		}
		l, clamp, mask := c[0], c[1], uint32(c[2])
		if l < 0 || l > 31 || clamp != 31 || mask != 0xffffffff {
			return nil
		}
		x := e.operand(args[1])
		if x == nil {
			return nil
		}
		v := make([]int64, e.n)
		for t := range v {
			src := t&^31 + int(l)
			if src >= e.n {
				return nil
			}
			v[t] = x.v[src]
		}
		return &smemValue{object: x.object, sym: x.sym, v: v}
	}
	if isFloat(in) {
		return nil
	}
	var xs []*smemValue
	for _, a := range args[1:] {
		x := e.operand(a)
		if x == nil {
			return nil
		}
		xs = append(xs, x)
	}
	// constant returns the value of a thread-invariant operand without a
	// uniform part.
	constant := func(x *smemValue) (int64, bool) {
		if x.object != "" || len(x.sym) != 0 || !x.invariant() {
			return 0, false
		}
		return x.v[0], true
	}
	// product returns x*y if one factor is a constant.
	product := func(x, y *smemValue) *smemValue {
		if x.object != "" || y.object != "" {
			return nil
		}
		if c, ok := constant(x); ok {
			return y.scale(c)
		}
		if c, ok := constant(y); ok {
			return x.scale(c)
		}
		if len(x.sym) != 0 || len(y.sym) != 0 {
			return nil
		}
		out := &smemValue{v: make([]int64, e.n)}
		for t := range out.v {
			out.v[t] = x.v[t] * y.v[t]
		}
		return out
	}
	// sum returns x + sign*y, keeping the shared object of an address.
	sum := func(x, y *smemValue, sign int64) *smemValue {
		var object string
		switch {
		case x.object != "" && y.object != "":
			if sign > 0 || x.object != y.object {
				return nil
			}
		case y.object != "":
			if sign < 0 {
				return nil
			}
			object = y.object
		default:
			object = x.object
		}
		out := x.plus(y, sign)
		out.object = object
		return out
	}
	finish := func(x *smemValue) *smemValue {
		if x == nil || x.object != "" || len(x.sym) != 0 {
			return x
		}
		return e.wrap(x, bits, signed)
	}
	binary := func(f func(a, b int64) (int64, bool)) *smemValue {
		if len(xs) != 2 || xs[0].object != "" || xs[1].object != "" || len(xs[0].sym) != 0 || len(xs[1].sym) != 0 {
			return nil
		}
		out := &smemValue{v: make([]int64, e.n)}
		for t := range out.v {
			r, ok := f(xs[0].v[t], xs[1].v[t])
			if !ok {
				return nil
			}
			out.v[t] = r
		}
		return e.wrap(out, bits, signed)
	}
	switch in.Mnemonic {
	case "add", "sub":
		if len(xs) != 2 || in.HasMod("sat") || in.HasMod("cc") {
			return nil
		}
		sign := int64(1)
		if in.Mnemonic == "sub" {
			sign = -1
		}
		return finish(sum(xs[0], xs[1], sign))
	case "mul":
		if in.HasMod("hi") || len(xs) != 2 {
			return nil
		}
		if in.HasMod("wide") {
			bits *= 2
		}
		return finish(product(xs[0], xs[1]))
	case "mad":
		if len(xs) != 3 || in.HasMod("hi") || in.HasMod("cc") {
			return nil
		}
		if in.HasMod("wide") {
			bits *= 2
		}
		p := product(xs[0], xs[1])
		if p == nil {
			return nil
		}
		return finish(sum(xs[2], p, 1))
	case "shl":
		if len(xs) != 2 {
			return nil
		}
		if c, ok := constant(xs[1]); ok && c >= 0 && c < 63 && xs[0].object == "" {
			return finish(xs[0].scale(1 << c))
		}
		return nil
	case "shr":
		return binary(func(a, b int64) (int64, bool) {
			if b < 0 || b > 63 {
				return 0, false
			}
			if !signed {
				a = int64(uint64(a) & (1<<bits - 1))
			}
			return a >> b, true
		})
	case "and":
		return binary(func(a, b int64) (int64, bool) { return a & b, true })
	case "or":
		return binary(func(a, b int64) (int64, bool) { return a | b, true })
	case "xor":
		return binary(func(a, b int64) (int64, bool) { return a ^ b, true })
	case "div", "rem":
		return binary(func(a, b int64) (int64, bool) {
			if b == 0 {
				return 0, false
			}
			if !signed {
				ua, ub := uint64(a)&(1<<bits-1), uint64(b)&(1<<bits-1)
				if in.Mnemonic == "div" {
					return int64(ua / ub), true
				}
				return int64(ua % ub), true
			}
			if in.Mnemonic == "div" {
				return a / b, true
			}
			return a % b, true
		})
	case "min":
		return binary(func(a, b int64) (int64, bool) { return min(a, b), true })
	case "max":
		return binary(func(a, b int64) (int64, bool) { return max(a, b), true })
	}
	return nil
}

// smemType returns the integer width and signedness of in.
func smemType(in *ptxast.Instr) (int, bool) {
	for i := len(in.Mods) - 1; i >= 0; i-- {
		m := in.Mods[i]
		if n := ptx.TypeBitSize(m); n != 0 && n <= 64 {
			return n, m[0] == 's'
		}
	}
	return 64, true
}

func isFloat(in *ptxast.Instr) bool {
	for _, m := range in.Mods {
		if m[0] == 'f' && ptx.TypeBitSize(m) != 0 || strings.HasPrefix(m, "bf16") || strings.HasPrefix(m, "e4m3") || strings.HasPrefix(m, "e5m2") {
			return true
		}
	}
	return false
}

func (e *smemEval) wrap(x *smemValue, bits int, signed bool) *smemValue {
	if bits >= 64 {
		return x
	}
	out := &smemValue{object: x.object, v: make([]int64, e.n)}
	shift := 64 - bits
	for t, a := range x.v {
		if signed {
			out.v[t] = a << shift >> shift
		} else {
			out.v[t] = int64(uint64(a) << shift >> shift)
		}
	}
	return out
}

// predicate evaluates a predicate register per thread, or returns nil.
func (e *smemEval) predicate(name string) []bool {
	pc, ok := e.defAt(name)
	if !ok {
		return nil
	}
	key := fmt.Sprint(pc, name)
	if p, ok := e.pred[key]; ok {
		return p
	}
	if e.busy[pc] {
		return nil
	}
	e.busy[pc] = true
	use := e.use
	e.use = pc
	p := e.definePred(e.c.ins[pc], name)
	e.use = use
	delete(e.busy, pc)
	e.pred[key] = p
	return p
}

func (e *smemEval) definePred(in *ptxast.Instr, name string) []bool {
	out := make([]bool, e.n)
	switch {
	case in.Mnemonic == "setp" && len(in.Args) == 3:
		neg := false
		if pair, ok := in.Args[0].(*ptxast.Pair); ok {
			neg = ptxast.FormatOperand(pair.B) == name
		}
		a, b := e.operand(in.Args[1]), e.operand(in.Args[2])
		if a == nil || b == nil || a.object != b.object || !maps.Equal(a.sym, b.sym) || isFloat(in) {
			return nil
		}
		bits, signed := smemType(in)
		if len(a.sym) == 0 {
			a, b = e.wrap(a, bits, signed), e.wrap(b, bits, signed)
		}
		for t := range out {
			x, y := a.v[t], b.v[t]
			less := x < y
			if !signed {
				less = uint64(x)&(1<<bits-1) < uint64(y)&(1<<bits-1)
			}
			var r bool
			switch {
			case in.HasMod("eq"):
				r = x == y
			case in.HasMod("ne"):
				r = x != y
			case in.HasMod("lt"), in.HasMod("lo"):
				r = less
			case in.HasMod("le"), in.HasMod("ls"):
				r = less || x == y
			case in.HasMod("gt"), in.HasMod("hi"):
				r = !less && x != y
			case in.HasMod("ge"), in.HasMod("hs"):
				r = !less
			default:
				return nil
			}
			out[t] = r != neg
		}
		return out
	case in.Mnemonic == "mov" && in.HasMod("pred") && len(in.Args) == 2:
		if r, ok := in.Args[1].(*ptxast.Reg); ok {
			return e.predicate(r.Name)
		}
	case in.Mnemonic == "not" && in.HasMod("pred") && len(in.Args) == 2:
		if r, ok := in.Args[1].(*ptxast.Reg); ok {
			if p := e.predicate(r.Name); p != nil {
				for t := range out {
					out[t] = !p[t]
				}
				return out
			}
		}
	case (in.Mnemonic == "and" || in.Mnemonic == "or" || in.Mnemonic == "xor") && in.HasMod("pred") && len(in.Args) == 3:
		x, y := e.predOperand(in.Args[1]), e.predOperand(in.Args[2])
		if x == nil || y == nil {
			return nil
		}
		for t := range out {
			switch in.Mnemonic {
			case "and":
				out[t] = x[t] && y[t]
			case "or":
				out[t] = x[t] || y[t]
			default:
				out[t] = x[t] != y[t]
			}
		}
		return out
	}
	return nil
}

func (e *smemEval) predOperand(x ptxast.Operand) []bool {
	switch x := x.(type) {
	case *ptxast.Reg:
		return e.predicate(x.Name)
	case *ptxast.Not:
		if p := e.predOperand(x.X); p != nil {
			out := make([]bool, len(p))
			for t := range p {
				out[t] = !p[t]
			}
			return out
		}
	}
	return nil
}

// access evaluates a shared-memory access at pc, or returns nil if in
// is not one or its address is unknown.
func (e *smemEval) access(pc int, in *ptxast.Instr) *smemAccess {
	e.use = pc
	if in.Mnemonic == "cp" && in.HasMod("async") && !in.HasMod("bulk") && len(in.Args) >= 3 &&
		(in.HasMod("ca") || in.HasMod("cg")) && in.HasMod("shared") {
		// cp.async.ca.shared.global [dst], [src], cp-size{, src-size}
		size := e.operand(in.Args[2])
		if size == nil || size.object != "" || len(size.sym) != 0 {
			return nil
		}
		a := e.at(pc, in.Args[0], size)
		if a != nil {
			a.write, a.async = true, true
		}
		return a
	}
	if len(in.Args) < 2 || in.HasMod("shared::cluster") || in.HasMod("global") ||
		in.HasMod("local") || in.HasMod("param") || in.HasMod("const") {
		return nil
	}
	a := &smemAccess{pc: pc}
	addr := in.Args[0]
	var size *smemValue
	switch in.Mnemonic {
	case "ld":
		addr = in.Args[1]
	case "st":
		a.write = true
		if in.HasMod("bulk") {
			// st.bulk [a], size, initval
			size = e.operand(in.Args[1])
		}
	case "atom":
		addr = in.Args[1]
		a.write, a.atomic = true, true
	case "red":
		a.write, a.atomic = true, true
	default:
		return nil
	}
	if size == nil {
		n := int64(proxyStoreSize(in))
		if n == 0 || in.HasMod("bulk") {
			return nil
		}
		size = e.konst(n)
	}
	if size.object != "" || len(size.sym) != 0 {
		return nil
	}
	b := e.at(pc, addr, size)
	if b != nil {
		b.write, b.atomic = a.write, a.atomic
	}
	return b
}

// uniformData reports whether every thread running the store in stores
// the same value.
func (e *smemEval) uniformData(pc int) bool {
	e.use = pc
	in := e.c.ins[pc]
	if in.Mnemonic != "st" || in.HasMod("bulk") || len(in.Args) != 2 {
		return false
	}
	uniform := true
	var visit func(x ptxast.Operand)
	visit = func(x ptxast.Operand) {
		switch x := x.(type) {
		case *ptxast.Imm:
		case *ptxast.Vec:
			for _, y := range x.Elems {
				visit(y)
			}
		default:
			v := e.operand(x)
			uniform = uniform && v != nil && v.invariant()
		}
	}
	visit(in.Args[1])
	return uniform
}

// at returns an access of size bytes at the shared address addr.
func (e *smemEval) at(pc int, addr ptxast.Operand, size *smemValue) *smemAccess {
	p, ok := addr.(*ptxast.Addr)
	if !ok {
		return nil
	}
	base := e.operand(p.Base)
	if base == nil || base.object == "" {
		return nil
	}
	a := &smemAccess{pc: pc, object: base.object, sym: base.sym, size: size.v, off: make([]int64, e.n)}
	for t := range a.off {
		a.off[t] = base.v[t] + p.Offset
	}
	return a
}

// threadSets computes the threads that may run each access, narrowing
// at guards whose predicates can be evaluated per thread. Predicates
// defined more than once, such as a flag set to false on one branch and
// to true on another, are tracked along each path: at a join, a thread
// keeps the value of the path it arrived on.
func (e *smemEval) threadSets(acc []*smemAccess) {
	at := make(map[int]*smemAccess)
	for _, a := range acc {
		a.mask = newMask(e.n, false)
		at[a.pc] = a
	}
	guards := make(map[*ptxast.Guard]int)
	for pc, in := range e.c.ins {
		if in.Guard != nil {
			guards[in.Guard] = pc
		}
	}
	type pathPred struct{ val, known threadMask }
	type state struct {
		mask  threadMask // threads that may be on the path
		preds map[string]pathPred
	}
	clone := func(s *state) *state {
		return &state{slices.Clone(s.mask), maps.Clone(s.preds)}
	}
	// value returns a predicate operand per thread for the threads on
	// the path, or nil.
	value := func(s *state, x ptxast.Operand, pc int) []bool {
		neg := false
		if n, ok := x.(*ptxast.Not); ok {
			x, neg = n.X, true
		}
		var v []bool
		switch x := x.(type) {
		case *ptxast.Imm:
			n, ok := x.Int()
			if !ok {
				return nil
			}
			v = make([]bool, e.n)
			for t := range v {
				v[t] = n != 0
			}
		case *ptxast.Reg:
			if p, ok := s.preds[x.Name]; ok {
				v = make([]bool, e.n)
				for t := range v {
					if s.mask.has(t) && !p.known.has(t) {
						return nil
					}
					v[t] = p.val.has(t)
				}
			} else {
				e.use = pc
				v = e.predicate(x.Name)
			}
		}
		if v != nil && neg {
			v = slices.Clone(v)
			for t := range v {
				v[t] = !v[t]
			}
		}
		return v
	}
	merge := func(d, s *state) bool {
		old := slices.Clone(d.mask)
		changed := d.mask.union(s.mask)
		names := maps.Clone(d.preds)
		maps.Copy(names, s.preds)
		for name := range names {
			dp, dok := d.preds[name]
			sp, sok := s.preds[name]
			out := pathPred{newMask(e.n, false), newMask(e.n, false)}
			for w := range old {
				inD, inS := old[w], s.mask[w]
				var kD, kS, vD, vS uint64
				if dok {
					kD, vD = dp.known[w], dp.val[w]
				}
				if sok {
					kS, vS = sp.known[w], sp.val[w]
				}
				out.known[w] = (^inD | kD) & (^inS | kS) & (inD | inS) &^ (inD & inS & (vD ^ vS))
				out.val[w] = (inD&vD | ^inD&vS) & out.known[w]
			}
			if !dok || !slices.Equal(out.known, dp.known) || !slices.Equal(out.val, dp.val) {
				d.preds[name] = out
				changed = true
			}
		}
		return changed
	}
	assume := func(s *state, g *ptxast.Guard, executed bool) {
		p := value(s, &ptxast.Reg{Name: g.Pred}, guards[g])
		if p == nil {
			return
		}
		for t := range e.n {
			if p[t] == g.Neg == executed {
				s.mask[t/64] &^= 1 << (t % 64)
			}
		}
	}
	step := func(s *state, pc int, in *ptxast.Instr) {
		if a := at[pc]; a != nil {
			a.mask.union(s.mask)
		}
		for name := range e.defines[pc] {
			if e.c.regType[name] != "pred" {
				continue
			}
			var v []bool
			switch {
			case in.Mnemonic == "setp":
				e.use = pc
				v = e.definePred(in, name)
			case in.Mnemonic == "mov" && len(in.Args) == 2:
				v = value(s, in.Args[1], pc)
			case in.Mnemonic == "not" && len(in.Args) == 2:
				v = value(s, &ptxast.Not{X: in.Args[1]}, pc)
			case (in.Mnemonic == "and" || in.Mnemonic == "or" || in.Mnemonic == "xor") && len(in.Args) == 3:
				x, y := value(s, in.Args[1], pc), value(s, in.Args[2], pc)
				if x != nil && y != nil {
					v = make([]bool, e.n)
					for t := range v {
						switch in.Mnemonic {
						case "and":
							v[t] = x[t] && y[t]
						case "or":
							v[t] = x[t] || y[t]
						default:
							v[t] = x[t] != y[t]
						}
					}
				}
			}
			if v == nil {
				delete(s.preds, name)
				continue
			}
			p := pathPred{newMask(e.n, false), newMask(e.n, true)}
			for t, b := range v {
				if b {
					p.val.set(t)
				}
			}
			s.preds[name] = p
		}
	}
	start := &state{newMask(e.n, true), make(map[string]pathPred)}
	flow(e.c, start, clone, merge, assume, step, nil)
}

// barrierFree returns the instructions reachable from just after pc on
// a path that passes no barrier. For the cp.async at pc, a barrier counts
// only after a wait that completes the copy's group (PTX ISA 9.5
// §9.7.9.25.3): cp.async.wait_all, or cp.async.wait_group N once more
// than N groups have been committed since the copy. pending holds the
// instructions reachable before such a wait.
func (c *ptxCheck) barrierFree(pc int, async bool) (reach, pending map[int]bool) {
	key := pc
	if async {
		key = -1 - pc
	}
	if c.reach == nil {
		c.reach = make(map[int][2]map[int]bool)
	}
	if r, ok := c.reach[key]; ok {
		return r[0], r[1]
	}
	// commits counts cp.async.commit_group since the copy, up to 8, or
	// is -1 once the copy is complete.
	type node struct {
		pc      int
		commits int
	}
	reach, pending = make(map[int]bool), make(map[int]bool)
	seen := make(map[node]bool)
	var stack []node
	push := func(n node) {
		if n.pc < 0 || n.pc >= len(c.ins) || seen[n] {
			return
		}
		seen[n] = true
		reach[n.pc] = true
		if n.commits >= 0 {
			pending[n.pc] = true
		}
		if orders(c.ins[n.pc]) && (!async || n.commits < 0) {
			return
		}
		stack = append(stack, n)
	}
	next := func(n node) {
		in := c.ins[n.pc]
		if async && n.commits >= 0 && in.Guard == nil && in.Mnemonic == "cp" && in.HasMod("async") {
			switch {
			case in.HasMod("wait_all"):
				n.commits = -1
			case in.HasMod("commit_group"):
				n.commits = min(n.commits+1, 8)
			case in.HasMod("wait_group") && len(in.Args) == 1:
				if lit, ok := in.Args[0].(*ptxast.Imm); ok {
					if k, ok := lit.Int(); ok && int64(n.commits) > k {
						n.commits = -1
					}
				}
			}
		}
		targets, jumps := c.jumps[n.pc]
		if !jumps || in.Guard != nil {
			push(node{n.pc + 1, n.commits})
		}
		for _, t := range targets {
			push(node{t, n.commits})
		}
	}
	next(node{pc, 0})
	for len(stack) > 0 {
		n := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		next(n)
	}
	if !async {
		pending = nil
	}
	c.reach[key] = [2]map[int]bool{reach, pending}
	return reach, pending
}

// orders reports whether in is an unguarded barrier that the check
// treats as ordering every thread of the CTA.
func orders(in *ptxast.Instr) bool {
	if in.Guard != nil {
		return false
	}
	switch in.Mnemonic {
	case "bar", "barrier":
		if in.HasMod("cluster") || in.HasMod("warp") || in.HasMod("arrive") {
			return false
		}
		return true
	case "mbarrier":
		return in.HasMod("try_wait") || in.HasMod("test_wait")
	}
	return false
}

// smemWitness finds a thread t running a and a thread u running b whose
// byte ranges overlap, and returns them with the first common byte. The
// threads differ unless same is set.
func smemWitness(a, b *smemAccess, same bool) (t, u int, off int64, ok bool) {
	type span struct {
		lo, hi int64 // [lo, hi)
		t      int
		side   int // 0 for a, 1 for b
	}
	var spans []span
	for t := range a.off {
		if a.mask.has(t) && a.size[t] > 0 {
			spans = append(spans, span{a.off[t], a.off[t] + a.size[t], t, 0})
		}
		if b != a && b.mask.has(t) && b.size[t] > 0 {
			spans = append(spans, span{b.off[t], b.off[t] + b.size[t], t, 1})
		}
	}
	slices.SortFunc(spans, func(x, y span) int {
		return cmp.Or(cmp.Compare(x.lo, y.lo), cmp.Compare(x.t, y.t))
	})
	// Sweep in address order. For each side keep the open span reaching
	// furthest and the furthest of any other thread: an earlier span of
	// another thread overlaps s exactly when one of these two does.
	type open struct {
		s  span
		ok bool
	}
	var best [2][2]open
	for _, s := range spans {
		other := 1 - s.side
		if b == a {
			other = 0
		}
		for _, o := range best[other] {
			if o.ok && o.s.hi > s.lo && (o.s.t != s.t || same && b != a) {
				if s.side == 0 && b != a {
					return s.t, o.s.t, s.lo, true
				}
				return o.s.t, s.t, s.lo, true
			}
		}
		bs := &best[s.side]
		switch {
		case !bs[0].ok || s.hi > bs[0].s.hi:
			if bs[0].ok && bs[0].s.t != s.t {
				bs[1] = bs[0]
			}
			bs[0] = open{s, true}
		case s.t != bs[0].s.t && (!bs[1].ok || s.hi > bs[1].s.hi):
			bs[1] = open{s, true}
		}
	}
	return 0, 0, 0, false
}

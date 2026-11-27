package layout

import (
	"fmt"
	"math/bits"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// This file specializes a PTX kernel for a fixed launch: it resolves every
// branch and unrolls every loop, so that each group of threads that takes the
// same path becomes one finite sequence of synchronization operations.

type specKind uint8

const (
	opInit    specKind = iota // mbarrier.init
	opInval                   // mbarrier.inval
	opUpdate                  // a thread's arrive, expect_tx or complete_tx
	opCopy                    // bulk copy that performs complete_tx when done
	opMMA                     // tcgen05 operation tracked by a later commit
	opCommit                  // tcgen05.commit that arrives once the tracked work is done
	opWait                    // blocking try_wait retry loop
	opBarSync                 // bar.sync collective
)

type specOp struct {
	kind   specKind
	line   int
	opcode string
	bar    string // barrier symbol+offset
	da, dx int64  // update label: arrivals and transaction bytes
	parity int    // parity wait: 0 or 1; state wait: -1
	token  opRef  // state wait: the arrival that produced its token
	barID  int64  // bar.sync: barrier number
	barN   int64  // bar.sync: participating threads
	occ    int    // bar.sync: occurrence of barID along this path
}

type opRef struct{ role, op int }

type specRole struct {
	parent  int
	threads []int
	ops     []specOp
}

type specError struct {
	line   int
	opcode string
	reason string
}

func (e *specError) Error() string {
	return fmt.Sprintf("line %d: %s: %s", e.line, e.opcode, e.reason)
}

type vkind uint8

const (
	vUnknown vkind = iota
	vInt
	vSym   // address: sym plus offset
	vToken // mbarrier state token
)

// An svalue is the value of one register across the members of a thread group.
type svalue struct {
	kind vkind
	sym  string
	c    int64   // the value, or the offset from sym, when uniform
	v    []int64 // per-member values when they differ; nil when uniform
	// flag marks a value computed from a try_wait result whose retry loop has
	// not yet been resolved: c is its value if the wait succeeded, alt if not.
	flag bool
	alt  int64
	tok  opRef
}

var unknown = svalue{}

func intValue(c int64) svalue { return svalue{kind: vInt, c: c} }

func (x svalue) at(i int) int64 {
	if x.v != nil {
		return x.v[i]
	}
	return x.c
}

func (x svalue) uniform() bool { return x.v == nil }

func (x svalue) known() bool { return x.kind == vInt || x.kind == vSym }

// vector returns a value with per-member values f(i), collapsed when uniform.
func vector(kind vkind, sym string, n int, f func(i int) int64) svalue {
	out := svalue{kind: kind, sym: sym}
	if n == 0 {
		return out
	}
	first := f(0)
	var v []int64
	for i := 1; i < n; i++ {
		x := f(i)
		if v == nil && x != first {
			v = make([]int64, n)
			for j := 0; j < i; j++ {
				v[j] = first
			}
		}
		if v != nil {
			v[i] = x
		}
	}
	if v == nil {
		out.c = first
	} else {
		out.v = v
	}
	return out
}

func (x svalue) slice(idx []int) svalue {
	if x.v == nil {
		return x
	}
	return vector(x.kind, x.sym, len(idx), func(i int) int64 { return x.v[idx[i]] })
}

const clusterBarID int64 = -1000

type specializer struct {
	k            *ptx.Kernel
	l            SyncLaunch
	labels       map[string]int
	params       map[string]bool
	roles        []specRole
	work         []*walker
	elect        bool // an elect.sync result was used
	clusterModel bool // cta_group::2, multicast::cluster, or barrier.cluster was modeled on local CTA
	maxLoop      int
	maxSteps     int
}

type walker struct {
	s       *specializer
	role    int
	members []int // linear thread indices
	regs    map[string]svalue
	pc      int
	steps   int
	loops   map[int]int
	occ     map[int64]int
	pending int    // instruction index of an unresolved try_wait, or -1
	waitSig string // the operands of the pending try_wait
}

func specialize(k *ptx.Kernel, l SyncLaunch) ([]specRole, []string, error) {
	s := &specializer{
		k:        k,
		l:        l,
		labels:   make(map[string]int),
		params:   make(map[string]bool),
		maxLoop:  l.MaxLoopIterations,
		maxSteps: l.MaxSteps,
	}
	if s.maxLoop <= 0 {
		s.maxLoop = 4096
	}
	if s.maxSteps <= 0 {
		s.maxSteps = 1 << 22
	}
	for _, lb := range k.Labels {
		s.labels[lb.Name] = lb.Instruction
	}
	for _, p := range k.Params {
		s.params[p.Name] = true
	}
	n := l.Block[0] * l.Block[1] * l.Block[2]
	all := make([]int, n)
	for i := range all {
		all[i] = i
	}
	root := &walker{s: s, role: s.newRole(-1, all), members: all, regs: make(map[string]svalue), loops: make(map[int]int), occ: make(map[int64]int), pending: -1}
	s.work = append(s.work, root)
	for len(s.work) > 0 {
		w := s.work[len(s.work)-1]
		s.work = s.work[:len(s.work)-1]
		if err := w.run(); err != nil {
			return nil, nil, err
		}
	}
	var assumptions []string
	if s.elect {
		assumptions = append(assumptions, "elect.sync elects the lowest lane of its member mask")
	}
	if s.clusterModel {
		assumptions = append(assumptions, "cta_group::2, multicast::cluster, and barrier.cluster are checked on the local CTA mbarrier")
	}
	return s.roles, assumptions, nil
}

func (s *specializer) newRole(parent int, threads []int) int {
	s.roles = append(s.roles, specRole{parent: parent, threads: threads})
	return len(s.roles) - 1
}

func (w *walker) fail(inst ptx.Instruction, format string, args ...any) error {
	return &specError{line: inst.Line, opcode: inst.Opcode, reason: fmt.Sprintf(format, args...)}
}

func (w *walker) emit(op specOp) int {
	r := &w.s.roles[w.role]
	r.ops = append(r.ops, op)
	return len(r.ops) - 1
}

// split ends this walker and continues each group of member indices as a new
// role from the current instruction. Groups are ordered by first member.
func (w *walker) split(groups [][]int) {
	sort.Slice(groups, func(i, j int) bool { return w.members[groups[i][0]] < w.members[groups[j][0]] })
	children := make([]*walker, len(groups))
	for gi, idx := range groups {
		members := make([]int, len(idx))
		for i, j := range idx {
			members[i] = w.members[j]
		}
		regs := make(map[string]svalue, len(w.regs))
		for name, v := range w.regs {
			regs[name] = v.slice(idx)
		}
		loops := make(map[int]int, len(w.loops))
		for pc, n := range w.loops {
			loops[pc] = n
		}
		occ := make(map[int64]int, len(w.occ))
		for id, n := range w.occ {
			occ[id] = n
		}
		children[gi] = &walker{
			s: w.s, role: w.s.newRole(w.role, members), members: members, regs: regs,
			pc: w.pc, steps: w.steps, loops: loops, occ: occ, pending: w.pending, waitSig: w.waitSig,
		}
	}
	// Push in reverse so the first group runs first.
	for i := len(children) - 1; i >= 0; i-- {
		w.s.work = append(w.s.work, children[i])
	}
}

func (w *walker) singletons() [][]int {
	g := make([][]int, len(w.members))
	for i := range g {
		g[i] = []int{i}
	}
	return g
}

// partition groups member indices by key.
func (w *walker) partition(key func(i int) string) [][]int {
	byKey := make(map[string]int)
	var groups [][]int
	for i := range w.members {
		k := key(i)
		g, ok := byKey[k]
		if !ok {
			g = len(groups)
			byKey[k] = g
			groups = append(groups, nil)
		}
		groups[g] = append(groups[g], i)
	}
	return groups
}

// run walks instructions until the path ends or the group splits.
func (w *walker) run() error {
	insts := w.s.k.Instructions
	for w.pc < len(insts) {
		inst := insts[w.pc]
		w.steps++
		if w.steps > w.s.maxSteps {
			return w.fail(inst, "path exceeds %d instructions", w.s.maxSteps)
		}
		guard, err := w.guard(inst)
		if err != nil {
			if w.pending < 0 && w.skipSyncFreeHammock(inst) {
				continue
			}
			return err
		}
		if guard.allFalse && !guard.flag {
			w.pc++
			continue
		}
		if guard.mixed != nil {
			if isALU(inst) {
				if err := w.alu(inst, guard.mixed); err != nil {
					return err
				}
				w.pc++
				continue
			}
			w.split(w.partition(func(i int) string { return strconv.FormatBool(guard.mixed[i]) }))
			return nil
		}
		done, err := w.step(inst, guard)
		if err != nil || done {
			return err
		}
	}
	if w.pending >= 0 {
		return w.fail(insts[w.pending], "try_wait result is not consumed by a retry loop")
	}
	return nil
}

type guardValue struct {
	allFalse bool
	mixed    []bool // per member, when members disagree
	flag     bool   // guard derives from an unresolved try_wait
	alt      bool   // guard value if the wait did not succeed
}

func (w *walker) guard(inst ptx.Instruction) (guardValue, error) {
	if inst.Predicate == "" {
		return guardValue{}, nil
	}
	p := strings.TrimPrefix(inst.Predicate, "@")
	neg := strings.HasPrefix(p, "!")
	p = strings.TrimPrefix(p, "!")
	v := w.operand(p)
	if v.kind != vInt {
		return guardValue{}, w.fail(inst, "guard %s depends on data", inst.Predicate)
	}
	val := func(x int64) bool { return (x != 0) != neg }
	if v.flag {
		g := guardValue{flag: true, alt: val(v.alt)}
		g.allFalse = !val(v.c)
		return g, nil
	}
	if v.uniform() {
		return guardValue{allFalse: !val(v.c)}, nil
	}
	mixed := make([]bool, len(w.members))
	for i := range mixed {
		mixed[i] = val(v.v[i])
	}
	return guardValue{mixed: mixed}, nil
}

// step executes one instruction whose guard holds for every member. It
// reports whether the walker has ended.
func (w *walker) step(inst ptx.Instruction, g guardValue) (bool, error) {
	op := inst.Opcode
	if op == "bra" || op == "bra.uni" {
		return false, w.branch(inst, g)
	}
	if g.flag {
		return true, w.fail(inst, "try_wait result guards an instruction other than its retry branch")
	}
	switch {
	case op == "ret" || op == "exit":
		if w.pending >= 0 {
			return true, w.fail(w.s.k.Instructions[w.pending], "try_wait result is not consumed by a retry loop")
		}
		return true, nil
	case strings.HasPrefix(op, "brx") || op == "call" || strings.HasPrefix(op, "call."):
		return true, w.fail(inst, "indirect branch or call")
	case strings.HasPrefix(op, "mbarrier.try_wait") || strings.HasPrefix(op, "mbarrier.test_wait"):
		return w.wait(inst)
	}
	if w.pending >= 0 && !isALU(inst) && !isIgnored(inst) {
		return true, w.fail(inst, "instruction between try_wait at line %d and its retry branch", w.s.k.Instructions[w.pending].Line)
	}
	if isALU(inst) {
		w.pc++
		return false, w.alu(inst, nil)
	}
	if strings.HasPrefix(op, "ld.param") {
		w.ldParam(inst)
		w.pc++
		return false, nil
	}
	if done, handled, err := w.protocol(inst); handled || err != nil {
		if !done && err == nil {
			w.pc++
		}
		return done, err
	}
	if isIgnored(inst) {
		w.pc++
		return false, nil
	}
	if strings.Contains(op, "mbarrier") {
		return true, w.fail(inst, "mbarrier instruction form is outside the model")
	}
	w.kill(inst)
	w.pc++
	return false, nil
}

func (w *walker) branch(inst ptx.Instruction, g guardValue) error {
	target, ok := w.s.labels[strings.TrimSpace(inst.Operands)]
	if !ok {
		return w.fail(inst, "branch target %q is not a label", inst.Operands)
	}
	next := w.pc + 1
	if g.flag {
		// A branch on a try_wait result: the successful path continues, and
		// the failed path must be a pure retry of the same wait.
		succ, fail := next, next
		if !g.allFalse {
			succ = target
		}
		if g.alt {
			fail = target
		}
		if succ == fail {
			w.pc = succ
			return nil
		}
		if err := w.retry(inst, fail); err != nil {
			return err
		}
		w.pending = -1
		for name, v := range w.regs {
			if v.flag {
				v.flag = false
				w.regs[name] = v
			}
		}
		w.pc = succ
		return nil
	}
	if g.allFalse {
		w.pc = next
		return nil
	}
	if target <= w.pc {
		w.loops[w.pc]++
		if w.loops[w.pc] > w.s.maxLoop {
			return w.fail(inst, "loop exceeds %d iterations", w.s.maxLoop)
		}
	}
	w.pc = target
	return nil
}

// retry checks that the failed path of a try_wait, starting at pc, reaches
// the same try_wait with the same operands and no other effect. Registers it
// changes become unknown on the successful path, since the number of retries
// is not fixed.
func (w *walker) retry(br ptx.Instruction, pc int) error {
	insts := w.s.k.Instructions
	waitInst := insts[w.pending]
	saved := w.regs
	walk := make(map[string]svalue, len(saved))
	for name, v := range saved {
		if v.flag {
			v = intValue(v.alt)
		}
		walk[name] = v
	}
	written := make(map[string]bool)
	w.regs = walk
	defer func() { w.regs = saved }()
	for n := 0; n < 256; n++ {
		if pc == w.pending {
			after, err := waitOperands(w, waitInst, walk)
			if err != nil {
				return err
			}
			if after != w.waitSig {
				return w.fail(br, "retry of try_wait at line %d changes its operands", waitInst.Line)
			}
			for name := range written {
				if !sameValue(walk[name], saved[name]) {
					saved[name] = unknown
				}
			}
			return nil
		}
		if pc >= len(insts) {
			break
		}
		inst := insts[pc]
		g, err := w.guard(inst)
		if err != nil {
			return err
		}
		if g.mixed != nil {
			return w.fail(inst, "retry path of try_wait at line %d diverges", waitInst.Line)
		}
		switch {
		case g.allFalse:
			pc++
		case inst.Opcode == "bra" || inst.Opcode == "bra.uni":
			t, ok := w.s.labels[strings.TrimSpace(inst.Operands)]
			if !ok {
				return w.fail(inst, "branch target %q is not a label", inst.Operands)
			}
			pc = t
		case strings.HasPrefix(inst.Opcode, "nanosleep"):
			pc++
		case isALU(inst):
			for _, d := range destinations(inst) {
				written[d] = true
			}
			if err := w.alu(inst, nil); err != nil {
				return err
			}
			pc++
		default:
			return w.fail(inst, "retry path of try_wait at line %d has a side effect", waitInst.Line)
		}
	}
	return w.fail(br, "failed path of try_wait at line %d does not return to it", waitInst.Line)
}

func waitOperands(w *walker, inst ptx.Instruction, regs map[string]svalue) (string, error) {
	saved := w.regs
	w.regs = regs
	defer func() { w.regs = saved }()
	ops := ptx.SplitOperands(inst.Operands)
	if len(ops) < 3 {
		return "", w.fail(inst, "missing operands")
	}
	a, b := w.operand(ops[1]), w.operand(ops[2])
	return fmt.Sprint(a.kind, a.sym, a.c, a.v, b.kind, b.c, b.v, b.tok), nil
}

func sameValue(a, b svalue) bool {
	if a.kind != b.kind || a.sym != b.sym || a.c != b.c || a.flag != b.flag || a.tok != b.tok || len(a.v) != len(b.v) {
		return false
	}
	for i := range a.v {
		if a.v[i] != b.v[i] {
			return false
		}
	}
	return true
}

func (w *walker) wait(inst ptx.Instruction) (bool, error) {
	if w.pending >= 0 {
		return true, w.fail(inst, "try_wait before the retry branch of the try_wait at line %d", w.s.k.Instructions[w.pending].Line)
	}
	// test_wait does not block, but in a retry loop it is equivalent to
	// try_wait; a one-shot probe of either is rejected below.
	ops := ptx.SplitOperands(inst.Operands)
	if len(ops) < 3 {
		return true, w.fail(inst, "missing operands")
	}
	if len(w.members) > 1 {
		// Each thread waits on its own: one lane's wait must not order
		// another lane's later operations.
		w.split(w.singletons())
		return true, nil
	}
	bar, err := w.barrier(inst, ops[1])
	if err != nil {
		return true, err
	}
	op := specOp{kind: opWait, line: inst.Line, opcode: inst.Opcode, bar: bar, parity: -1}
	arg := w.operand(ops[2])
	if strings.Contains(inst.Opcode, ".parity") {
		if arg.kind != vInt || arg.flag || (arg.c != 0 && arg.c != 1) {
			return true, w.fail(inst, "wait parity is not a resolved 0 or 1")
		}
		op.parity = int(arg.c)
	} else {
		if arg.kind != vToken {
			return true, w.fail(inst, "wait state is not a token from a resolved mbarrier.arrive")
		}
		op.token = arg.tok
	}
	dst := strings.TrimSpace(ops[0])
	if dst == "_" || dst == "" {
		return true, w.fail(inst, "try_wait result is discarded")
	}
	if w.waitSig, err = waitOperands(w, inst, w.regs); err != nil {
		return true, err
	}
	w.emit(op)
	w.regs[dst] = svalue{kind: vInt, c: 1, flag: true, alt: 0}
	w.pending = w.pc
	w.pc++
	return false, nil
}

// barrier resolves an mbarrier address operand to symbol+offset.
func (w *walker) barrier(inst ptx.Instruction, operand string) (string, error) {
	v := w.operand(operand)
	if v.kind != vSym || !v.uniform() || v.flag {
		return "", w.fail(inst, "mbarrier address %s is not a resolved shared symbol", operand)
	}
	if v.c == 0 {
		return v.sym, nil
	}
	return fmt.Sprintf("%s%+d", v.sym, v.c), nil
}

func (w *walker) count(inst ptx.Instruction, operand, what string) (int64, error) {
	v := w.operand(operand)
	if v.kind != vInt || !v.uniform() || v.flag {
		return 0, w.fail(inst, "%s %s is not resolved", what, operand)
	}
	return v.c, nil
}

// protocol handles synchronization instructions. It reports whether the
// walker ended and whether the instruction was handled.
func (w *walker) protocol(inst ptx.Instruction) (done, handled bool, err error) {
	op := inst.Opcode
	ops := ptx.SplitOperands(inst.Operands)
	update := func(build func() (specOp, error)) (bool, bool, error) {
		if len(w.members) > 1 {
			// Each thread's update is its own contributor.
			w.split(w.singletons())
			return true, true, nil
		}
		o, err := build()
		if err != nil {
			return true, true, err
		}
		o.line, o.opcode = inst.Line, inst.Opcode
		idx := w.emit(o)
		if len(ops) > 0 && (o.kind == opUpdate) && strings.HasPrefix(op, "mbarrier.arrive") {
			if d := strings.TrimSpace(ops[0]); d != "_" && d != "" {
				w.regs[d] = svalue{kind: vToken, tok: opRef{w.role, idx}}
			}
		}
		return false, true, nil
	}
	need := func(n int) error {
		if len(ops) < n {
			return w.fail(inst, "missing operands")
		}
		return nil
	}
	switch {
	case strings.HasPrefix(op, "mbarrier.init"):
		return update(func() (specOp, error) {
			if err := need(2); err != nil {
				return specOp{}, err
			}
			bar, err := w.barrier(inst, ops[0])
			if err != nil {
				return specOp{}, err
			}
			n, err := w.count(inst, ops[1], "arrival count")
			if err != nil {
				return specOp{}, err
			}
			if n <= 0 || n > maxMBarrierCount {
				return specOp{}, w.fail(inst, "arrival count %d outside [1, %d]", n, maxMBarrierCount)
			}
			return specOp{kind: opInit, bar: bar, da: n}, nil
		})
	case strings.HasPrefix(op, "mbarrier.inval"):
		return update(func() (specOp, error) {
			if err := need(1); err != nil {
				return specOp{}, err
			}
			bar, err := w.barrier(inst, ops[0])
			return specOp{kind: opInval, bar: bar}, err
		})
	case strings.HasPrefix(op, "mbarrier.arrive_drop"), strings.Contains(op, ".noComplete"):
		return true, true, w.fail(inst, "arrive_drop and .noComplete are outside the model")
	case strings.HasPrefix(op, "mbarrier.arrive"):
		return update(func() (specOp, error) {
			if err := need(2); err != nil {
				return specOp{}, err
			}
			bar, err := w.barrier(inst, ops[1])
			if err != nil {
				return specOp{}, err
			}
			o := specOp{kind: opUpdate, bar: bar, da: -1}
			if strings.Contains(op, ".expect_tx") {
				if err := need(3); err != nil {
					return specOp{}, err
				}
				if o.dx, err = w.count(inst, ops[2], "transaction count"); err != nil {
					return specOp{}, err
				}
			} else if len(ops) >= 3 {
				n, err := w.count(inst, ops[2], "arrival count")
				if err != nil {
					return specOp{}, err
				}
				o.da = -n
			}
			return o, nil
		})
	case strings.HasPrefix(op, "mbarrier.expect_tx"), strings.HasPrefix(op, "mbarrier.complete_tx"):
		return update(func() (specOp, error) {
			if err := need(2); err != nil {
				return specOp{}, err
			}
			bar, err := w.barrier(inst, ops[0])
			if err != nil {
				return specOp{}, err
			}
			n, err := w.count(inst, ops[1], "transaction count")
			if strings.HasPrefix(op, "mbarrier.complete_tx") {
				n = -n
			}
			return specOp{kind: opUpdate, bar: bar, dx: n}, err
		})
	case strings.HasPrefix(op, "mbarrier.pending_count"):
		w.kill(inst)
		return false, true, nil
	case strings.HasPrefix(op, "cp.async.bulk") && strings.Contains(op, "mbarrier::complete_tx"):
		if strings.Contains(op, "shared::cluster.shared::cta") {
			return true, true, w.fail(inst, "cluster-to-cluster bulk copy is outside the model")
		}
		if strings.Contains(op, ".multicast") || strings.Contains(op, ".cta_group::2") {
			w.s.clusterModel = true
		}
		return update(func() (specOp, error) {
			var barOp string
			var bytes int64
			if strings.HasPrefix(op, "cp.async.bulk.tensor") {
				if err := need(3); err != nil {
					return specOp{}, err
				}
				barOp = ops[2]
				tm := w.operand(extractTensorMap(ops[1]))
				if tm.kind != vSym || !tm.uniform() || tm.c != 0 {
					return specOp{}, w.fail(inst, "tensor map %s is not a resolved parameter", extractTensorMap(ops[1]))
				}
				n, ok := w.s.l.TensorBytes[tm.sym]
				if !ok {
					return specOp{}, w.fail(inst, "bytes per copy of tensor map %s are not given in SyncLaunch.TensorBytes", tm.sym)
				}
				bytes = n
			} else {
				if err := need(4); err != nil {
					return specOp{}, err
				}
				barOp = ops[3]
				var err error
				if bytes, err = w.count(inst, ops[2], "copy size"); err != nil {
					return specOp{}, err
				}
			}
			bar, err := w.barrier(inst, barOp)
			return specOp{kind: opCopy, bar: bar, dx: -bytes}, err
		})
	case strings.HasPrefix(op, "clusterlaunchcontrol.try_cancel") && strings.Contains(op, "mbarrier::complete_tx"):
		if strings.Contains(op, ".multicast") {
			w.s.clusterModel = true
		}
		return update(func() (specOp, error) {
			if err := need(2); err != nil {
				return specOp{}, err
			}
			bar, err := w.barrier(inst, ops[1])
			return specOp{kind: opCopy, bar: bar, dx: -16}, err
		})
	case strings.HasPrefix(op, "clusterlaunchcontrol.query_cancel"):
		w.kill(inst)
		return false, true, nil
	case strings.HasPrefix(op, "cp.async.mbarrier"), strings.HasPrefix(op, "st.async"), strings.HasPrefix(op, "red.async"), strings.HasPrefix(op, "clusterlaunchcontrol"):
		return true, true, w.fail(inst, "asynchronous mbarrier notification form is outside the model")
	case strings.HasPrefix(op, "tcgen05.mma"), strings.HasPrefix(op, "tcgen05.cp"), strings.HasPrefix(op, "tcgen05.shift"):
		if strings.Contains(op, ".cta_group::2") {
			w.s.clusterModel = true
		}
		w.emit(specOp{kind: opMMA, line: inst.Line, opcode: op})
		return false, true, nil
	case strings.HasPrefix(op, "tcgen05.commit"):
		if !strings.Contains(op, "mbarrier::arrive::one") {
			return true, true, w.fail(inst, "tcgen05.commit form is outside the model")
		}
		if strings.Contains(op, ".multicast") || strings.Contains(op, ".cta_group::2") {
			w.s.clusterModel = true
		}
		return update(func() (specOp, error) {
			if err := need(1); err != nil {
				return specOp{}, err
			}
			bar, err := w.barrier(inst, ops[0])
			return specOp{kind: opCommit, bar: bar, da: -1}, err
		})
	case isBarSync(op):
		if err := need(1); err != nil {
			return true, true, err
		}
		id, err := w.count(inst, ops[0], "barrier number")
		if err != nil {
			return true, true, err
		}
		n := int64(w.s.l.Block[0] * w.s.l.Block[1] * w.s.l.Block[2])
		if len(ops) >= 2 {
			if n, err = w.count(inst, ops[1], "barrier thread count"); err != nil {
				return true, true, err
			}
		}
		w.emit(specOp{kind: opBarSync, line: inst.Line, opcode: op, barID: id, barN: n, occ: w.occ[id]})
		w.occ[id]++
		return false, true, nil
	case strings.HasPrefix(op, "barrier.cluster.arrive"):
		w.s.clusterModel = true
		return false, true, nil
	case strings.HasPrefix(op, "barrier.cluster.wait"):
		w.s.clusterModel = true
		n := int64(w.s.l.Block[0] * w.s.l.Block[1] * w.s.l.Block[2])
		w.emit(specOp{kind: opBarSync, line: inst.Line, opcode: op, barID: clusterBarID, barN: n, occ: w.occ[clusterBarID]})
		w.occ[clusterBarID]++
		return false, true, nil
	case strings.HasPrefix(op, "bar.warp.sync"):
		return w.warpSync(inst, ops)
	case strings.HasPrefix(op, "shfl.sync"):
		return w.shflSync(inst, ops)
	case strings.HasPrefix(op, "bar.") || strings.HasPrefix(op, "barrier."):
		return true, true, w.fail(inst, "barrier form is outside the model")
	case strings.HasPrefix(op, "elect.sync"):
		return false, true, w.electSync(inst, ops)
	}
	return false, false, nil
}

// skipSyncFreeHammock conservatively skips a data-dependent forward branch
// whose skipped region [w.pc+1, target) contains only allowlisted pure local
// non-sync, non-shared instructions and forward branches strictly inside
// [w.pc+1, target]. All registers written inside the region are marked unknown.
func (w *walker) skipSyncFreeHammock(inst ptx.Instruction) bool {
	if inst.Opcode != "bra" && inst.Opcode != "bra.uni" {
		return false
	}
	target, ok := w.s.labels[strings.TrimSpace(inst.Operands)]
	if !ok || target <= w.pc || target > len(w.s.k.Instructions) {
		return false
	}
	insts := w.s.k.Instructions
	for i := w.pc + 1; i < target; i++ {
		sub := insts[i]
		op := sub.Opcode
		if op == "bra" || op == "bra.uni" {
			t, ok := w.s.labels[strings.TrimSpace(sub.Operands)]
			if !ok || t <= i || t > target {
				return false
			}
			continue
		}
		if !isSyncFreeLocalOp(op) {
			return false
		}
	}
	for i := w.pc + 1; i < target; i++ {
		for _, d := range destinations(insts[i]) {
			w.regs[d] = unknown
		}
	}
	w.pc = target
	return true
}

// syncFreeLocalMnemonics is the strict allowlist of pure local, non-sync,
// non-shared PTX mnemonics permitted inside a skipped data-dependent hammock.
var syncFreeLocalMnemonics = map[string]bool{
	"mov": true, "cvt": true, "cvta": true, "selp": true, "setp": true, "set": true,
	"slct": true, "prmt": true, "bfe": true, "bfi": true, "bfind": true, "brev": true,
	"clz": true, "popc": true, "copysign": true, "testp": true,
	"add": true, "sub": true, "mul": true, "mad": true, "fma": true, "div": true,
	"rem": true, "abs": true, "neg": true, "min": true, "max": true, "sad": true,
	"dp4a": true, "dp2a": true, "rcp": true, "sqrt": true, "rsqrt": true,
	"sin": true, "cos": true, "lg2": true, "ex2": true, "tanh": true,
	"and": true, "or": true, "xor": true, "not": true, "cnot": true,
	"shl": true, "shr": true, "shf": true, "lop3": true, "nop": true,
}

func isSyncFreeLocalOp(op string) bool {
	if op == "" {
		return false
	}
	// Defense-in-depth: reject any synchronization, shared-memory, collective,
	// async, atomic, warp/warpgroup, or cluster-scoped op regardless of prefix.
	for _, sub := range []string{
		".sync", ".aligned", "shared", "wgmma", "multimem",
		"setmaxnreg", "griddepcontrol", "tcgen05", "mbarrier", "cp.async",
	} {
		if strings.Contains(op, sub) {
			return false
		}
	}
	parts := strings.Split(op, ".")
	mn := parts[0]
	for _, part := range parts {
		for _, tok := range strings.Split(part, "::") {
			switch tok {
			case "bar", "barrier", "atom", "red", "volatile", "async",
				"acquire", "release", "acq_rel", "relaxed", "proxy",
				"mmio", "cluster", "sync", "aligned", "shared":
				return false
			}
		}
	}
	if syncFreeLocalMnemonics[mn] {
		return true
	}
	// Allow only ordinary non-shared, non-volatile, non-ordering loads/stores
	// with an explicit non-shared address space (global, local, const, param).
	if mn == "ld" || mn == "st" {
		hasSpace := false
		for _, mod := range parts[1:] {
			switch mod {
			case "global", "local", "const", "param":
				hasSpace = true
			}
		}
		return hasSpace
	}
	return false
}

// shflSync models shfl.sync.* as a warp collective of the lanes in its member
// mask, one instance per warp, matched by occurrence like bar.warp.sync.
func (w *walker) shflSync(inst ptx.Instruction, ops []string) (done, handled bool, err error) {
	if len(ops) < 5 {
		return true, true, w.fail(inst, "missing operands")
	}
	mask, err := w.count(inst, ops[len(ops)-1], "member mask")
	if err != nil {
		return true, true, err
	}
	mask &= 1<<32 - 1
	warp := w.members[0] / 32
	for _, t := range w.members {
		if t/32 != warp {
			w.split(w.partition(func(i int) string { return strconv.Itoa(w.members[i] / 32) }))
			return true, true, nil
		}
		if mask&(1<<(t%32)) == 0 {
			return true, true, w.fail(inst, "thread %d executes shfl.sync outside its member mask", t)
		}
	}
	id := -1024 - int64(warp)
	w.emit(specOp{kind: opBarSync, line: inst.Line, opcode: inst.Opcode, barID: id, barN: int64(bits.OnesCount64(uint64(mask))), occ: w.occ[id]})
	w.occ[id]++
	w.kill(inst)
	return false, true, nil
}

// warpSync models bar.warp.sync as a collective of the lanes in its member
// mask, one instance per warp, matched by occurrence like bar.sync. A group
// spanning several warps splits by warp first.
func (w *walker) warpSync(inst ptx.Instruction, ops []string) (done, handled bool, err error) {
	if len(ops) < 1 {
		return true, true, w.fail(inst, "missing operands")
	}
	mask, err := w.count(inst, ops[0], "member mask")
	if err != nil {
		return true, true, err
	}
	mask &= 1<<32 - 1
	warp := w.members[0] / 32
	for _, t := range w.members {
		if t/32 != warp {
			w.split(w.partition(func(i int) string { return strconv.Itoa(w.members[i] / 32) }))
			return true, true, nil
		}
		if mask&(1<<(t%32)) == 0 {
			return true, true, w.fail(inst, "thread %d executes bar.warp.sync outside its member mask", t)
		}
	}
	id := -1 - int64(warp) // named barriers are 0 to 15
	w.emit(specOp{kind: opBarSync, line: inst.Line, opcode: inst.Opcode, barID: id, barN: int64(bits.OnesCount64(uint64(mask))), occ: w.occ[id]})
	w.occ[id]++
	return false, true, nil
}

func isBarSync(op string) bool {
	for _, p := range []string{"bar.sync", "bar.cta.sync", "barrier.sync", "barrier.cta.sync"} {
		if op == p || strings.HasPrefix(op, p+".") {
			return true
		}
	}
	return false
}

func (w *walker) electSync(inst ptx.Instruction, ops []string) error {
	if !w.s.l.ElectLowest {
		return w.fail(inst, "PTX does not specify which lane elect.sync elects; set SyncLaunch.ElectLowest to assume the lowest")
	}
	if len(ops) < 2 {
		return w.fail(inst, "missing operands")
	}
	mask, err := w.count(inst, ops[1], "member mask")
	if err != nil {
		return err
	}
	in := make(map[int]bool, len(w.members))
	for _, t := range w.members {
		in[t] = true
	}
	n := w.s.l.Block[0] * w.s.l.Block[1] * w.s.l.Block[2]
	leader := make(map[int]int) // warp -> leader lane
	for _, t := range w.members {
		wp, lane := t/32, t%32
		if mask&(1<<lane) == 0 {
			return w.fail(inst, "thread %d executes elect.sync outside its member mask", t)
		}
		if _, ok := leader[wp]; ok {
			continue
		}
		leader[wp] = -1
		for l := 0; l < 32; l++ {
			if mask&(1<<l) == 0 || wp*32+l >= n {
				continue
			}
			if !in[wp*32+l] {
				return w.fail(inst, "lane %d of warp %d in the member mask does not execute this elect.sync", l, wp)
			}
			if leader[wp] < 0 {
				leader[wp] = l
			}
		}
	}
	w.s.elect = true
	d, p, _ := strings.Cut(ops[0], "|")
	nm := len(w.members)
	if d = strings.TrimSpace(d); d != "_" && d != "" {
		w.regs[d] = vector(vInt, "", nm, func(i int) int64 { return int64(leader[w.members[i]/32]) })
	}
	if p = strings.TrimSpace(p); p != "" {
		w.regs[p] = vector(vInt, "", nm, func(i int) int64 {
			if w.members[i]%32 == leader[w.members[i]/32] {
				return 1
			}
			return 0
		})
	}
	return nil
}

// isIgnored reports instructions without register results or effects that
// the synchronization model tracks.
func isIgnored(inst ptx.Instruction) bool {
	op := inst.Opcode
	for _, p := range []string{"fence", "membar", "nanosleep", "setmaxnreg", "prefetch", "griddepcontrol", "pmevent", "tcgen05.fence", "tcgen05.wait", "tcgen05.relinquish_alloc_permit", "tcgen05.dealloc", "tcgen05.alloc"} {
		if op == p || strings.HasPrefix(op, p+".") || strings.HasPrefix(op, p+":") {
			return true
		}
	}
	return false
}

var aluOps = map[string]bool{
	"mov": true, "cvt": true, "cvta": true, "add": true, "sub": true, "mul": true, "mad": true,
	"div": true, "rem": true, "min": true, "max": true, "and": true, "or": true, "xor": true,
	"not": true, "neg": true, "abs": true, "shl": true, "shr": true, "selp": true, "setp": true,
	"popc": true,
}

func isALU(inst ptx.Instruction) bool {
	if !aluOps[inst.Mnemonic] {
		return false
	}
	// Vector moves and float arithmetic are not evaluated; alu marks their
	// results unknown.
	return true
}

func destinations(inst ptx.Instruction) []string {
	ops := ptx.SplitOperands(inst.Operands)
	if len(ops) == 0 {
		return nil
	}
	first := strings.TrimSpace(ops[0])
	if strings.HasPrefix(first, "[") {
		return nil
	}
	var out []string
	for _, f := range strings.FieldsFunc(first, func(r rune) bool { return strings.ContainsRune("{}|, \t", r) }) {
		if f != "_" && !isImmediate(f) {
			out = append(out, f)
		}
	}
	return out
}

func isImmediate(s string) bool {
	if s == "" {
		return false
	}
	c := s[0]
	return c == '-' || c >= '0' && c <= '9'
}

// kill marks the register results of an unmodeled instruction unknown.
func (w *walker) kill(inst ptx.Instruction) {
	if isIgnored(inst) {
		return
	}
	op := inst.Opcode
	for _, p := range []string{"st.", "red.", "cp.", "tcgen05.mma", "tcgen05.commit", "tcgen05.cp", "tcgen05.shift", "tcgen05.st", "bar.", "barrier.", "trap", "brkpt"} {
		if strings.HasPrefix(op, p) || op == strings.TrimSuffix(p, ".") {
			return
		}
	}
	for _, d := range destinations(inst) {
		w.regs[d] = unknown
	}
}

// ldParam resolves a scalar parameter load from SyncLaunch.Args.
func (w *walker) ldParam(inst ptx.Instruction) {
	ops := ptx.SplitOperands(inst.Operands)
	dsts := destinations(inst)
	if len(ops) != 2 || len(dsts) != 1 {
		w.kill(inst)
		return
	}
	name := cleanAddress(ops[1])
	v, ok := w.s.l.Args[name]
	types := opTypes(inst.Opcode)
	if !ok || len(types) == 0 {
		w.regs[dsts[0]] = unknown
		return
	}
	w.regs[dsts[0]] = intValue(norm(v, types[len(types)-1]))
}

// operand evaluates an operand for every member.
func (w *walker) operand(s string) svalue {
	s = strings.TrimSpace(s)
	if s == "" || s == "_" {
		return unknown
	}
	if strings.HasPrefix(s, "[") && strings.HasSuffix(s, "]") {
		s = strings.TrimSpace(s[1 : len(s)-1])
		base, off := s, int64(0)
		if i := strings.LastIndexAny(s, "+-"); i > 0 {
			if n, err := strconv.ParseInt(strings.TrimSpace(s[i+1:]), 0, 64); err == nil {
				base = strings.TrimSpace(s[:i])
				off = n
				if s[i] == '-' {
					off = -n
				}
			}
		}
		v := w.operand(base)
		return addConst(v, off, len(w.members))
	}
	if s[0] == '!' {
		v := w.operand(s[1:])
		if v.kind != vInt {
			return unknown
		}
		return mapInt(v, len(w.members), func(x int64) int64 { return b2i(x == 0) })
	}
	if isImmediate(s) {
		if strings.HasPrefix(s, "0f") || strings.HasPrefix(s, "0d") || strings.HasPrefix(s, "0F") || strings.HasPrefix(s, "0D") {
			return unknown
		}
		if n, err := strconv.ParseInt(s, 0, 64); err == nil {
			return intValue(n)
		}
		if n, err := strconv.ParseUint(s, 0, 64); err == nil {
			return intValue(int64(n))
		}
		return unknown
	}
	if v, ok := w.regs[s]; ok {
		return v
	}
	if strings.HasPrefix(s, "%") {
		return w.special(s)
	}
	if strings.ContainsAny(s, "{}|() \t") {
		return unknown
	}
	if base, off, ok := strings.Cut(s, "+"); ok {
		if n, err := strconv.ParseInt(off, 0, 64); err == nil {
			return addConst(w.operand(base), n, len(w.members))
		}
		return unknown
	}
	return svalue{kind: vSym, sym: s}
}

func addConst(v svalue, off int64, n int) svalue {
	if off == 0 || !v.known() || v.flag {
		if v.flag && off != 0 {
			return unknown
		}
		return v
	}
	return vector(v.kind, v.sym, n, func(i int) int64 { return v.at(i) + off })
}

func mapInt(v svalue, n int, f func(int64) int64) svalue {
	out := vector(vInt, "", n, func(i int) int64 { return f(v.at(i)) })
	if v.flag {
		out.flag, out.alt = true, f(v.alt)
	}
	return out
}

func b2i(b bool) int64 {
	if b {
		return 1
	}
	return 0
}

func (w *walker) special(s string) svalue {
	l := w.s.l
	dim := func(d [3]int, axis string) (int64, bool) {
		switch axis {
		case "x":
			return int64(d[0]), true
		case "y":
			return int64(d[1]), true
		case "z":
			return int64(d[2]), true
		}
		return 0, false
	}
	name, axis, _ := strings.Cut(strings.TrimPrefix(s, "%"), ".")
	n := len(w.members)
	bx, by := l.Block[0], l.Block[1]
	switch name {
	case "tid":
		return vector(vInt, "", n, func(i int) int64 {
			t := w.members[i]
			switch axis {
			case "x":
				return int64(t % bx)
			case "y":
				return int64(t / bx % by)
			}
			return int64(t / (bx * by))
		})
	case "laneid":
		return vector(vInt, "", n, func(i int) int64 { return int64(w.members[i] % 32) })
	case "ntid":
		if v, ok := dim(l.Block, axis); ok {
			return intValue(v)
		}
	case "ctaid":
		if v, ok := dim(l.CTA, axis); ok {
			return intValue(v)
		}
	case "nctaid":
		if v, ok := dim(l.Grid, axis); ok {
			return intValue(v)
		}
	}
	return unknown
}

// opType returns the last type suffix of an opcode, such as "u32".
func opTypes(op string) []string {
	var out []string
	for _, p := range strings.Split(op, ".")[1:] {
		if len(p) >= 2 && strings.ContainsRune("usbf", rune(p[0])) {
			if _, err := strconv.Atoi(p[1:]); err == nil {
				out = append(out, p)
			}
		}
		if p == "pred" {
			out = append(out, p)
		}
	}
	return out
}

func width(t string) (bits int, signed, float, ok bool) {
	if t == "pred" {
		return 1, false, false, true
	}
	n, err := strconv.Atoi(t[1:])
	if err != nil {
		return 0, false, false, false
	}
	return n, t[0] == 's', t[0] == 'f', true
}

// norm reduces x to the representation of type t: zero- or sign-extended
// from its width.
func norm(x int64, t string) int64 {
	n, signed, _, ok := width(t)
	if !ok || n >= 64 {
		return x
	}
	if n == 1 {
		return b2i(x != 0)
	}
	shift := 64 - uint(n)
	if signed {
		return x << shift >> shift
	}
	return int64(uint64(x) << shift >> shift)
}

// alu evaluates an integer register instruction. With mask set, members
// whose guard is false keep their previous values.
func (w *walker) alu(inst ptx.Instruction, mask []bool) error {
	ops := ptx.SplitOperands(inst.Operands)
	dsts := destinations(inst)
	if len(ops) < 2 || len(dsts) == 0 {
		w.kill(inst)
		return nil
	}
	n := len(w.members)
	types := opTypes(inst.Opcode)
	var typ string
	if len(types) > 0 {
		typ = types[len(types)-1]
	}
	for _, t := range types {
		if t[0] == 'f' {
			w.setMasked(dsts, unknown, mask)
			return nil
		}
	}
	src := make([]svalue, 0, len(ops)-1)
	for _, o := range ops[1:] {
		v := w.operand(o)
		src = append(src, v)
	}
	parts := strings.Split(inst.Opcode, ".")
	mn := inst.Mnemonic
	var res, res2 svalue
	hasRes2 := false
	switch mn {
	case "mov", "cvta":
		res = src[0]
		if res.kind == vInt && typ != "" {
			res = mapInt(res, n, func(x int64) int64 { return norm(x, typ) })
		}
	case "cvt":
		if len(types) < 2 {
			res = unknown
			break
		}
		dt, st := types[0], types[1]
		res = src[0]
		if res.kind == vInt {
			res = mapInt(res, n, func(x int64) int64 { return norm(norm(x, st), dt) })
		} else if res.kind == vSym {
			if b, _, _, _ := width(dt); b < 32 {
				res = unknown
			}
		}
	case "setp":
		res, res2, hasRes2 = w.setp(parts, typ, src)
	default:
		res = w.arith(mn, parts, typ, src)
	}
	w.setMasked(dsts[:1], res, mask)
	if len(dsts) > 1 {
		if hasRes2 {
			w.setMasked(dsts[1:2], res2, mask)
		} else {
			w.setMasked(dsts[1:], unknown, mask)
		}
	}
	return nil
}

func (w *walker) setMasked(dsts []string, v svalue, mask []bool) {
	for _, d := range dsts {
		if mask == nil {
			w.regs[d] = v
			continue
		}
		old, ok := w.regs[d]
		if !ok || !v.known() || !old.known() || v.kind != old.kind || v.sym != old.sym || v.flag || old.flag {
			w.regs[d] = unknown
			continue
		}
		w.regs[d] = vector(v.kind, v.sym, len(w.members), func(i int) int64 {
			if mask[i] {
				return v.at(i)
			}
			return old.at(i)
		})
	}
}

// lift applies f per member to integer sources, propagating try_wait flags.
func lift(n int, src []svalue, f func(x []int64) (int64, bool)) svalue {
	flagged := false
	for _, s := range src {
		if s.kind != vInt {
			return unknown
		}
		flagged = flagged || s.flag
	}
	ok := true
	args := make([]int64, len(src))
	out := vector(vInt, "", n, func(i int) int64 {
		for j, s := range src {
			args[j] = s.at(i)
		}
		r, good := f(args)
		ok = ok && good
		return r
	})
	if !ok {
		return unknown
	}
	if flagged {
		for _, s := range src {
			if !s.uniform() {
				return unknown
			}
		}
		for j, s := range src {
			args[j] = s.c
			if s.flag {
				args[j] = s.alt
			}
		}
		r, good := f(args)
		if !good {
			return unknown
		}
		out.flag, out.alt = true, r
	}
	return out
}

func (w *walker) arith(mn string, parts []string, typ string, src []svalue) svalue {
	n := len(w.members)
	has := func(q string) bool {
		for _, p := range parts[1:] {
			if p == q {
				return true
			}
		}
		return false
	}
	wide := has("wide")
	if has("hi") || has("cc") || has("sat") {
		return unknown
	}
	rt := typ
	if wide && typ != "" {
		b, s, _, _ := width(typ)
		rt = fmt.Sprintf("%c%d", map[bool]byte{true: 's', false: 'u'}[s], 2*b)
	}
	in := func(x int64) int64 { return norm(x, typ) }
	// Address arithmetic.
	switch mn {
	case "add":
		if len(src) == 2 {
			a, b := src[0], src[1]
			if a.kind == vSym && b.kind == vInt && !b.flag {
				return vector(vSym, a.sym, n, func(i int) int64 { return a.at(i) + b.at(i) })
			}
			if b.kind == vSym && a.kind == vInt && !a.flag {
				return vector(vSym, b.sym, n, func(i int) int64 { return a.at(i) + b.at(i) })
			}
		}
	case "sub":
		if len(src) == 2 {
			a, b := src[0], src[1]
			if a.kind == vSym && b.kind == vInt && !b.flag {
				return vector(vSym, a.sym, n, func(i int) int64 { return a.at(i) - b.at(i) })
			}
			if a.kind == vSym && b.kind == vSym && a.sym == b.sym {
				return vector(vInt, "", n, func(i int) int64 { return a.at(i) - b.at(i) })
			}
		}
	case "mad":
		if len(src) == 3 && src[2].kind == vSym && src[0].kind == vInt && src[1].kind == vInt && !src[0].flag && !src[1].flag {
			a, b, c := src[0], src[1], src[2]
			return vector(vSym, c.sym, n, func(i int) int64 { return in(a.at(i))*in(b.at(i)) + c.at(i) })
		}
	}
	shift := func(x []int64) uint64 { return uint64(norm(x[1], "u32")) }
	var f func(x []int64) (int64, bool)
	switch mn {
	case "add":
		f = func(x []int64) (int64, bool) { return in(x[0]) + in(x[1]), true }
	case "sub":
		f = func(x []int64) (int64, bool) { return in(x[0]) - in(x[1]), true }
	case "mul":
		f = func(x []int64) (int64, bool) { return in(x[0]) * in(x[1]), true }
	case "mad":
		f = func(x []int64) (int64, bool) {
			if wide {
				return in(x[0])*in(x[1]) + x[2], true
			}
			return in(x[0])*in(x[1]) + in(x[2]), true
		}
	case "div", "rem":
		f = func(x []int64) (int64, bool) {
			a, b := in(x[0]), in(x[1])
			if b == 0 {
				return 0, false
			}
			if _, s, _, _ := width(typ); !s {
				ua, ub := uint64(a), uint64(b)
				if mn == "div" {
					return int64(ua / ub), true
				}
				return int64(ua % ub), true
			}
			if mn == "div" {
				return a / b, true
			}
			return a % b, true
		}
	case "min", "max":
		f = func(x []int64) (int64, bool) {
			a, b := in(x[0]), in(x[1])
			less := a < b
			if _, s, _, _ := width(typ); !s {
				less = uint64(a) < uint64(b)
			}
			if less == (mn == "min") {
				return a, true
			}
			return b, true
		}
	case "and":
		f = func(x []int64) (int64, bool) { return x[0] & x[1], true }
	case "or":
		f = func(x []int64) (int64, bool) { return x[0] | x[1], true }
	case "xor":
		f = func(x []int64) (int64, bool) { return x[0] ^ x[1], true }
	case "not":
		f = func(x []int64) (int64, bool) {
			if typ == "pred" {
				return b2i(x[0] == 0), true
			}
			return ^x[0], true
		}
	case "neg":
		f = func(x []int64) (int64, bool) { return -in(x[0]), true }
	case "abs":
		f = func(x []int64) (int64, bool) {
			if a := in(x[0]); a < 0 {
				return -a, true
			}
			return in(x[0]), true
		}
	case "popc":
		f = func(x []int64) (int64, bool) { return int64(bits.OnesCount64(uint64(in(x[0])))), true }
		rt = "u32"
	case "shl":
		f = func(x []int64) (int64, bool) {
			s := shift(x)
			if b, _, _, _ := width(typ); s >= uint64(b) {
				return 0, true
			}
			return in(x[0]) << s, true
		}
	case "shr":
		f = func(x []int64) (int64, bool) {
			s := shift(x)
			b, signed, _, _ := width(typ)
			if s >= uint64(b) {
				s = uint64(b) - 1
				if !signed {
					return 0, true
				}
			}
			if signed {
				return in(x[0]) >> s, true
			}
			return int64(uint64(in(x[0])) >> s), true
		}
	case "selp":
		f = func(x []int64) (int64, bool) {
			if x[2] != 0 {
				return x[0], true
			}
			return x[1], true
		}
	default:
		return unknown
	}
	if typ == "" {
		return unknown
	}
	v := lift(n, src, f)
	if v.kind == vInt {
		v = mapInt(v, n, func(x int64) int64 { return norm(x, rt) })
	}
	return v
}

func (w *walker) setp(parts []string, typ string, src []svalue) (svalue, svalue, bool) {
	n := len(w.members)
	if len(parts) < 3 || len(src) < 2 {
		return unknown, unknown, false
	}
	cmp := parts[1]
	boolOp := ""
	if len(parts) >= 4 && (parts[2] == "and" || parts[2] == "or" || parts[2] == "xor") {
		boolOp = parts[2]
	}
	if boolOp != "" && len(src) < 3 {
		return unknown, unknown, false
	}
	_, signed, _, _ := width(typ)
	compare := func(a, b int64) (bool, bool) {
		a, b = norm(a, typ), norm(b, typ)
		ua, ub := uint64(a), uint64(b)
		switch cmp {
		case "eq":
			return a == b, true
		case "ne":
			return a != b, true
		case "lt", "lo":
			if signed && cmp == "lt" {
				return a < b, true
			}
			return ua < ub, true
		case "le", "ls":
			if signed && cmp == "le" {
				return a <= b, true
			}
			return ua <= ub, true
		case "gt", "hi":
			if signed && cmp == "gt" {
				return a > b, true
			}
			return ua > ub, true
		case "ge", "hs":
			if signed && cmp == "ge" {
				return a >= b, true
			}
			return ua >= ub, true
		}
		return false, false
	}
	combine := func(c bool, x []int64) int64 {
		switch boolOp {
		case "and":
			return b2i(c && x[2] != 0)
		case "or":
			return b2i(c || x[2] != 0)
		case "xor":
			return b2i(c != (x[2] != 0))
		}
		return b2i(c)
	}
	args := src[:2]
	if boolOp != "" {
		args = src[:3]
	}
	// Comparing two addresses within one symbol compares offsets.
	if args[0].kind == vSym && args[1].kind == vSym && args[0].sym == args[1].sym {
		args = append([]svalue{{kind: vInt, c: args[0].c, v: args[0].v}, {kind: vInt, c: args[1].c, v: args[1].v}}, args[2:]...)
	}
	p := lift(n, args, func(x []int64) (int64, bool) {
		c, ok := compare(x[0], x[1])
		return combine(c, x), ok
	})
	q := lift(n, args, func(x []int64) (int64, bool) {
		c, ok := compare(x[0], x[1])
		return combine(!c, x), ok
	})
	return p, q, true
}

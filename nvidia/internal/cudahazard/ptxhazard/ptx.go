package ptxhazard

import (
	"cmp"
	"slices"

	"github.com/tmc/lib/nvidia/internal/cudahazard"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

const (
	ruleInit      = "mbarrier-init"
	ruleExpect    = "dangling-expect-tx"
	ruleProxy     = "async-proxy-fence"
	ruleCluster   = "cluster-barrier"
	ruleTMEM      = "tmem-wait"
	ruleIndex     = "index-overflow"
	ruleRMW       = "uniform-rmw"
	ruleCrossCTA  = "cross-cta"
	ruleZeroIndex = "zero-extent-index"
	ruleBudget    = "range-budget"
)

// PTXFinding describes a static hazard at a one-based PTX source line.
// Severity is "error" or "warning". Scope and Space describe the
// reported operation, with zero for unspecified. For a proxy read they
// describe its shared source; for a TMEM handoff they describe its barrier.
type PTXFinding struct {
	Function string
	Line     int
	Rule     string
	Severity string
	Message  string
	Scope    cudahazard.ExecutionScope
	Space    cudahazard.MemorySpace
}

// CheckPTX checks each function body in src for synchronization and address
// hazards and returns findings in source order. It accepts PTX text and uses
// the .target directive to select architecture-specific checks.
//
// Two checks reason about global memory symbolically. uniform-rmw reports a
// load and store of one CTA-uniform address by every thread of a CTA, and
// cross-cta reports a store and a load, or two stores, in distinct CTAs of
// one launch that can touch the same bytes with no grid synchronization
// between them.
//
// mbarrier-parity-order reports a parity wait that every lane of a warp runs
// when the warp's elected lane can, before any warp collective, start
// work that completes the barrier's next phase: a lane that has not yet
// waited then waits for the phase after it, and can hang.
//
// The analysis follows direct branches and both outcomes of predicated
// instructions. It remembers the most recent guard until a register write
// or another guard supersedes it. Indirect branches may reach any label;
// calls fall through. Registers of the same name in nested scopes can be
// conflated. Only the shared-memory race check evaluates other threads,
// and only for a block whose size .reqntid or .maxntid gives. The checks
// do not resolve arbitrary pointers, validate launch dimensions, or prove
// absence of hazards.
//
// The range checks hold each entry to DefaultContract. CheckPTXContract
// takes a contract per entry instead.
func CheckPTX(src []byte) ([]PTXFinding, error) {
	return CheckPTXContract(src, nil)
}

// CheckPTXContract is like CheckPTX, but the index-overflow and
// ctaid-scale checks hold each kernel entry to contract(entry), the
// bounds its host code establishes. A nil contract func, or a nil result,
// means DefaultContract.
func CheckPTXContract(src []byte, contract func(entry string) *Contract) ([]PTXFinding, error) {
	m, err := ptxast.Parse(src)
	if err != nil {
		return nil, err
	}
	var out []PTXFinding
	for _, f := range m.Funcs() {
		if f.Body == nil {
			continue
		}
		c := newPTXCheck(m, f)
		if contract != nil && f.Entry {
			c.contract = contract(f.Name)
		}
		checkInit(c)
		checkExpect(c)
		checkParityOrder(c)
		checkProxy(c)
		checkCluster(c)
		checkTMEM(c)
		checkTMA(c)
		checkCommit(c)
		checkIndex(c)
		checkSmemRace(c)
		checkGlobal(c)
		v := newValues(c)
		checkScale(c, v)
		checkCeilDiv(c, v)
		checkLoop(c, v)
		checkZero(c)
		for finding := range c.findings {
			out = append(out, finding.PTXFinding)
		}
	}
	slices.SortFunc(out, func(a, b PTXFinding) int {
		return cmp.Or(cmp.Compare(a.Line, b.Line), cmp.Compare(a.Function, b.Function),
			cmp.Compare(a.Rule, b.Rule), cmp.Compare(a.Message, b.Message))
	})
	return out, nil
}

type ptxSite struct {
	pc int
	PTXFinding
}

type ptxCheck struct {
	module   *ptxast.Module
	fn       *ptxast.Func
	ins      []*ptxast.Instr
	regType  map[string]string
	findings map[ptxSite]bool

	// jumps holds the taken successors of control transfers. -1 denotes
	// an explicit exit. All other instructions execute in sequence.
	jumps  map[int][]int
	header map[int]bool // start of a basic block, or just after a guard

	// elect maps a predicate defined only by full-warp elect.sync, or
	// only by its negation, to the value it has in the elected lane.
	elect map[string]bool

	// def maps each register written once to its definition. It is
	// computed on first use.
	def map[string]*ptxast.Instr

	reach map[int][2]map[int]bool // barrier-free successors, by checkSmemRace

	// contract bounds the entry's inputs; nil means DefaultContract.
	contract *Contract
}

// rangeContract returns the contract the range checks hold c's entry to.
func (c *ptxCheck) rangeContract() *Contract {
	if c.contract != nil {
		return c.contract
	}
	return DefaultContract()
}

func newPTXCheck(m *ptxast.Module, f *ptxast.Func) *ptxCheck {
	c := &ptxCheck{
		module: m, fn: f, regType: make(map[string]string),
		findings: make(map[ptxSite]bool), jumps: make(map[int][]int), header: make(map[int]bool),
	}
	c.resolveRegs()
	g := ptxpass.NewCFG(f)
	starts := make(map[*ptxpass.Block]int)
	var targets []int
	for _, b := range g.Blocks {
		start := len(c.ins)
		starts[b] = start
		if len(b.Labels) != 0 {
			targets = append(targets, start)
		}
		c.header[start] = true
		c.ins = append(c.ins, b.Instrs...)
	}
	for pc, in := range c.ins {
		if in.Guard != nil {
			c.header[pc+1] = true
		}
		switch in.Mnemonic {
		case "bra":
			c.jumps[pc] = nil
			if b := g.Target[in]; b != nil {
				c.jumps[pc] = []int{starts[b]}
			}
		case "brx":
			c.jumps[pc] = targets
		case "ret", "exit", "trap":
			c.jumps[pc] = []int{-1}
		}
	}
	c.elect = c.electPredicates()
	return c
}

func (c *ptxCheck) report(pc int, rule, message string) {
	f := PTXFinding{Function: c.fn.Name, Line: c.ins[pc].Line, Rule: rule, Severity: "error", Message: message}
	switch rule {
	case ruleInit, ruleExpect, ruleTMEM, ruleCommit, ruleParityOrder:
		f.Scope, f.Space = cudahazard.ScopeCTA, cudahazard.MemoryShared
		in := c.ins[pc]
		if in.HasMod("cluster") || in.HasMod("shared::cluster") {
			f.Scope = cudahazard.ScopeCluster
		}
		if in.HasMod("shared::cluster") {
			f.Space = cudahazard.MemoryDSMEM
		}
	case ruleProxy:
		in := c.ins[pc]
		if in.Mnemonic == "cp" {
			// The last state space in cp.async.bulk is the source.
			for _, m := range in.Mods {
				switch m {
				case "shared", "shared::cta":
					f.Scope, f.Space = cudahazard.ScopeCTA, cudahazard.MemoryShared
				case "shared::cluster":
					f.Scope, f.Space = cudahazard.ScopeCluster, cudahazard.MemoryDSMEM
				}
			}
		}
	case ruleCluster:
		f.Scope = cudahazard.ScopeCluster
	case ruleSmemRace:
		f.Scope, f.Space = cudahazard.ScopeCTA, cudahazard.MemoryShared
	case ruleIndex, ruleScale, ruleCeilDiv, ruleBound, ruleLoop, ruleDiv, ruleZeroIndex, ruleBudget,
		ruleTMA, ruleShl, ruleAdd:
		f.Severity = "warning"
	}
	c.findings[ptxSite{pc, f}] = true
}

type predicate struct {
	name  string
	value bool
}

// electPredicates finds the predicates whose value depends only on
// whether the thread is the full-warp elect.sync leader. PTX ISA 9.5
// §9.7.15.15: the same leader is elected for the same membermask every
// time, so all such predicates in a converged warp agree. Besides the
// elect.sync predicate and its negation, it follows the CUTLASS
// cute::elect_one_sync lowering: "@p mov.s32 r, 1" over r = 0, tested
// by setp.eq or setp.ne against either value.
func (c *ptxCheck) electPredicates() map[string]bool {
	ndefs := make(map[string]int)
	for _, in := range c.ins {
		barrierDefs(in, func(name string) { ndefs[name]++ })
	}
	// before[pc] is the value a guarded mov at pc overwrites, if an
	// earlier instruction in the same block set it from an immediate.
	// warp[pc] reports an elect.sync over the full warp.
	before := make(map[int]int64)
	warp := make(map[int]bool)
	imm := make(map[string]int64)
	value := func(x ptxast.Operand) (int64, bool) {
		if v, ok := immValue(x); ok {
			return v, true
		}
		v, ok := imm[operandText(x)]
		return v, ok
	}
	for pc, in := range c.ins {
		if c.header[pc] {
			clear(imm)
		}
		if in.Mnemonic == "elect" && len(in.Args) == 2 {
			n, ok := value(in.Args[1])
			warp[pc] = ok && uint32(n) == 0xffffffff
		}
		if in.Mnemonic == "mov" && len(in.Args) == 2 && in.Guard != nil {
			if r, ok := in.Args[0].(*ptxast.Reg); ok {
				if v, ok := imm[r.Name]; ok {
					before[pc] = v
				}
			}
		}
		barrierDefs(in, func(name string) { delete(imm, name) })
		if in.Mnemonic != "mov" || len(in.Args) != 2 || in.Guard != nil {
			continue
		}
		r, isReg := in.Args[0].(*ptxast.Reg)
		if v, ok := value(in.Args[1]); isReg && ok {
			imm[r.Name] = v
		}
	}
	type flag struct{ leader, other int64 }
	polarity := make(map[string]bool) // predicate: its value in the leader
	flags := make(map[string]flag)    // register: its value in the leader and elsewhere
	for changed := true; changed; {
		changed = false
		// The qualifying definitions of each name.
		pols := make(map[string][]bool)
		vals := make(map[string][]flag)
		inits := make(map[string]int)
		for pc, in := range c.ins {
			switch {
			case in.Mnemonic == "elect" && len(in.Args) == 2:
				if pair, ok := in.Args[0].(*ptxast.Pair); ok && warp[pc] {
					pols[operandText(pair.B)] = append(pols[operandText(pair.B)], true)
				}
			case in.Mnemonic == "not" && in.HasMod("pred") && len(in.Args) == 2:
				if v, ok := polarity[operandText(in.Args[1])]; ok {
					dst := operandText(in.Args[0])
					pols[dst] = append(pols[dst], !v)
				}
			case in.Mnemonic == "setp" && len(in.Args) == 3 && (in.HasMod("eq") || in.HasMod("ne")):
				f, ok := flags[operandText(in.Args[1])]
				k, isImm := immValue(in.Args[2])
				if !ok || !isImm || k != f.leader && k != f.other {
					break
				}
				// eq holds in the leader iff k is the leader's value.
				dst := operandText(in.Args[0])
				pols[dst] = append(pols[dst], (k == f.leader) == in.HasMod("eq"))
			case in.Mnemonic == "mov" && in.Guard != nil && len(in.Args) == 2:
				old, ok := before[pc]
				p, isElect := polarity[in.Guard.Pred]
				n, isImm := immValue(in.Args[1])
				if !ok || !isElect || !isImm || n == old {
					break
				}
				dst := operandText(in.Args[0])
				if p != in.Guard.Neg {
					vals[dst] = append(vals[dst], flag{n, old})
				} else {
					vals[dst] = append(vals[dst], flag{old, n})
				}
			case in.Mnemonic == "mov" && in.Guard == nil && len(in.Args) == 2:
				inits[operandText(in.Args[0])]++
			}
		}
		for name, vs := range pols {
			if len(vs) == ndefs[name] && !slices.Contains(vs, !vs[0]) {
				if old, ok := polarity[name]; !ok || old != vs[0] {
					polarity[name], changed = vs[0], true
				}
			}
		}
		// A flag has one guarded write and one unguarded initializer.
		for name, vs := range vals {
			if len(vs) == 1 && inits[name] == 1 && ndefs[name] == 2 {
				if old, ok := flags[name]; !ok || old != vs[0] {
					flags[name], changed = vs[0], true
				}
			}
		}
	}
	return polarity
}

// flow computes the least fixed point of a rule's forward transfer.
// merge grows dst to include src and reports growth. clone gives each
// path its own mutable state. step runs only when an instruction executes.
// assume and end, if non-nil, observe guard decisions and function exits.
func flow[T any](c *ptxCheck, initial T, clone func(T) T, merge func(dst, src T) bool,
	assume func(T, *ptxast.Guard, bool), step func(T, int, *ptxast.Instr), end func(T, int)) {
	if len(c.ins) == 0 {
		return
	}
	// elected is 1 on a path where the thread is the elect.sync
	// leader, 2 where it is not, and 0 where that is unknown.
	type point struct {
		pc int
		predicate
		elected int8
	}
	// The queue is a heap that yields the earliest point first, so that a
	// loop body runs after everything that flows into its header.
	less := func(a, b point) bool {
		return cmp.Or(cmp.Compare(a.pc, b.pc), cmp.Compare(a.name, b.name),
			cmpBool(a.value, b.value), cmp.Compare(a.elected, b.elected)) < 0
	}
	states := map[point]T{}
	queued := map[point]bool{}
	var queue []point
	push := func(p point, s T) {
		if old, ok := states[p]; ok {
			if !merge(old, s) {
				return
			}
		} else {
			states[p] = clone(s)
		}
		if queued[p] {
			return
		}
		queued[p] = true
		queue = append(queue, p)
		for i := len(queue) - 1; i > 0; {
			parent := (i - 1) / 2
			if !less(queue[i], queue[parent]) {
				break
			}
			queue[i], queue[parent] = queue[parent], queue[i]
			i = parent
		}
	}
	pop := func() point {
		p := queue[0]
		n := len(queue) - 1
		queue[0] = queue[n]
		queue = queue[:n]
		for i := 0; ; {
			least := i
			for _, k := range []int{2*i + 1, 2*i + 2} {
				if k < n && less(queue[k], queue[least]) {
					least = k
				}
			}
			if least == i {
				break
			}
			queue[i], queue[least] = queue[least], queue[i]
			i = least
		}
		delete(queued, p)
		return p
	}
	push(point{}, initial)
	for len(queue) > 0 {
		p := pop()
		s := clone(states[p])
		pc, known, elected := p.pc, p.predicate, p.elected
		for {
			in := c.ins[pc]
			if g := in.Guard; g != nil {
				take := known.name != g.Pred || known.value != g.Neg
				skip := known.name != g.Pred || known.value == g.Neg
				takeElected, skipElected := elected, elected
				if leader, ok := c.elect[g.Pred]; ok {
					// The guard holds in the leader if the leader's
					// value of the predicate is the one it requires.
					takeElected, skipElected = 2, 1
					if leader != g.Neg {
						takeElected, skipElected = 1, 2
					}
					take = take && elected != skipElected
					skip = skip && elected != takeElected
				}
				if skip {
					off := clone(s)
					if assume != nil {
						assume(off, g, false)
					}
					if pc+1 < len(c.ins) {
						push(point{pc + 1, predicate{g.Pred, g.Neg}, skipElected}, off)
					} else if end != nil {
						end(off, pc)
					}
				}
				if !take {
					break
				}
				if assume != nil {
					assume(s, g, true)
				}
				known, elected = predicate{g.Pred, !g.Neg}, takeElected
			}
			step(s, pc, in)
			if known.name != "" && writesPredicate(in, known.name) {
				known = predicate{}
			}
			if targets, jumps := c.jumps[pc]; jumps {
				for _, target := range targets {
					if target >= 0 {
						push(point{target, known, elected}, s)
					} else if end != nil {
						end(s, pc)
					}
				}
				break
			}
			pc++
			if pc == len(c.ins) {
				if end != nil {
					end(s, pc-1)
				}
				break
			}
			if c.header[pc] {
				push(point{pc, known, elected}, s)
				break
			}
		}
	}
}

func writesPredicate(in *ptxast.Instr, name string) bool {
	// ptxpass.Access conservatively models unknown instructions. elect
	// and setp additionally allow a discarded first destination, _|p.
	if (in.Mnemonic == "elect" || in.Mnemonic == "setp") && len(in.Args) != 0 {
		writes := false
		ptxast.Regs(in.Args[0], func(r *ptxast.Reg) { writes = writes || r.Name == name })
		return writes
	}
	defs, _, _ := ptxpass.Access(in)
	return slices.Contains(defs, name)
}

// operandText returns x as PTX source. A register, the common case, needs
// no printer.
func operandText(x ptxast.Operand) string {
	if r, ok := x.(*ptxast.Reg); ok {
		return r.Name
	}
	return ptxast.FormatOperand(x)
}

func cmpBool(a, b bool) int {
	switch {
	case a == b:
		return 0
	case a:
		return 1
	}
	return -1
}

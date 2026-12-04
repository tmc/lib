package ptxhazard

import (
	"cmp"
	"slices"

	"github.com/tmc/lib/nvidia/internal/cudahazard"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

const (
	ruleInit    = "mbarrier-init"
	ruleExpect  = "dangling-expect-tx"
	ruleProxy   = "async-proxy-fence"
	ruleCluster = "cluster-barrier"
	ruleTMEM    = "tmem-wait"
	ruleIndex   = "index-overflow"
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
// The analysis follows direct branches and both outcomes of predicated
// instructions. It remembers the most recent guard until a register write
// or another guard supersedes it. Indirect branches may reach any label;
// calls fall through. Registers of the same name in nested scopes can be
// conflated. The checks do not simulate other threads, resolve arbitrary
// pointers, validate launch dimensions, or prove absence of hazards.
func CheckPTX(src []byte) ([]PTXFinding, error) {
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
		checkInit(c)
		checkExpect(c)
		checkProxy(c)
		checkCluster(c)
		checkTMEM(c)
		checkIndex(c)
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
}

func newPTXCheck(m *ptxast.Module, f *ptxast.Func) *ptxCheck {
	c := &ptxCheck{
		module: m, fn: f, regType: make(map[string]string),
		findings: make(map[ptxSite]bool), jumps: make(map[int][]int), header: make(map[int]bool),
	}
	c.resolveRegs()
	g := ptxpass.NewCFG(f)
	label := make(map[string]int)
	var targets []int
	for _, b := range g.Blocks {
		start := len(c.ins)
		for _, l := range b.Labels {
			label[l] = start
		}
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
			if len(in.Args) == 1 {
				if s, ok := in.Args[0].(*ptxast.Sym); ok {
					if target, found := label[s.Name]; found {
						c.jumps[pc] = []int{target}
					}
				}
			}
		case "brx":
			c.jumps[pc] = targets
		case "ret", "exit", "trap":
			c.jumps[pc] = []int{-1}
		}
	}
	return c
}

func (c *ptxCheck) report(pc int, rule, message string) {
	f := PTXFinding{Function: c.fn.Name, Line: c.ins[pc].Line, Rule: rule, Severity: "error", Message: message}
	switch rule {
	case ruleInit, ruleExpect, ruleTMEM:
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
	case ruleIndex:
		f.Severity = "warning"
	}
	c.findings[ptxSite{pc, f}] = true
}

type predicate struct {
	name  string
	value bool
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
	type point struct {
		pc int
		predicate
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
		if !queued[p] {
			queue = append(queue, p)
			queued[p] = true
		}
	}
	push(point{}, initial)
	for len(queue) > 0 {
		p := queue[0]
		queue = queue[1:]
		delete(queued, p)
		s := clone(states[p])
		pc, known := p.pc, p.predicate
		for {
			in := c.ins[pc]
			if g := in.Guard; g != nil {
				take := known.name != g.Pred || known.value != g.Neg
				skip := known.name != g.Pred || known.value == g.Neg
				if skip {
					off := clone(s)
					if assume != nil {
						assume(off, g, false)
					}
					if pc+1 < len(c.ins) {
						push(point{pc + 1, predicate{g.Pred, g.Neg}}, off)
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
				known = predicate{g.Pred, !g.Neg}
			}
			step(s, pc, in)
			if known.name != "" && writesPredicate(in, known.name) {
				known = predicate{}
			}
			if targets, jumps := c.jumps[pc]; jumps {
				for _, target := range targets {
					if target >= 0 {
						push(point{target, known}, s)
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
				push(point{pc, known}, s)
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

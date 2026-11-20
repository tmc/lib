package ptxpass

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// A Pass rewrites a module in place.
type Pass interface {
	Name() string
	Run(m *ptxast.Module) (changed bool, err error)
}

// Run applies passes to m in order and reports which of them changed it.
func Run(m *ptxast.Module, passes ...Pass) (changed []string, err error) {
	for _, p := range passes {
		c, err := p.Run(m)
		if err != nil {
			return changed, fmt.Errorf("ptxpass: %s: %w", p.Name(), err)
		}
		if c {
			changed = append(changed, p.Name())
		}
	}
	return changed, nil
}

// DeadRegs deletes instructions whose only effect is to write registers
// that are never read afterwards, repeating until none is left.
//
// Only arithmetic, logic, mov, cvt, setp, selp and similar instructions
// are deleted, never a load, store, atomic, barrier, branch or call, an
// instruction with .cc, or one that writes a register through a vector
// or pair it cannot see all of. Register declarations are kept.
type DeadRegs struct{}

func (DeadRegs) Name() string { return "deadregs" }

func (DeadRegs) Run(m *ptxast.Module) (bool, error) {
	changed := false
	for _, f := range m.Funcs() {
		if f.Body != nil && RemoveDeadRegs(f) > 0 {
			changed = true
		}
	}
	return changed, nil
}

// RemoveDeadRegs applies DeadRegs to f and returns the number of
// instructions it deleted.
//
// A function in which a nested block redeclares a register of an
// enclosing one is left unchanged: the analysis does not tell the two
// apart.
func RemoveDeadRegs(f *ptxast.Func) int {
	if shadows(f.Body, nil) {
		return 0
	}
	total := 0
	for {
		g := NewCFG(f)
		lv := NewLiveness(g)
		dead := make(map[*ptxast.Instr]bool)
		for _, b := range g.Blocks {
			live := make(Set)
			for r := range lv.Out[b.Index] {
				live[r] = true
			}
			for i := len(b.Instrs) - 1; i >= 0; i-- {
				in := b.Instrs[i]
				if removable(in, live) {
					dead[in] = true
					continue
				}
				step(live, in)
			}
		}
		if len(dead) == 0 {
			return total
		}
		total += len(dead)
		deleteInstrs(f.Body, dead)
	}
}

// shadows reports whether a block nested in b declares a name declared
// in an enclosing block.
func shadows(b *ptxast.Block, outer map[string]bool) bool {
	scope := make(map[string]bool, len(outer))
	for k := range outer {
		scope[k] = true
	}
	for _, s := range b.Stmts {
		if v, ok := s.(*ptxast.Var); ok {
			for _, d := range v.Declared {
				for _, name := range declaredNames(d) {
					if outer[name] {
						return true
					}
					scope[name] = true
				}
			}
		}
	}
	for _, s := range b.Stmts {
		if nb, ok := s.(*ptxast.Block); ok && shadows(nb, scope) {
			return true
		}
	}
	return false
}

// declaredNames returns the names d declares: %r0 to %r4 for %r<5>.
func declaredNames(d ptxast.Declarator) []string {
	if d.Count == 0 {
		return []string{d.Name}
	}
	names := make([]string, d.Count)
	for i := range names {
		names[i] = d.Name + strconv.Itoa(i)
	}
	return names
}

// removable reports whether in is pure and writes only registers not in
// live.
func removable(in *ptxast.Instr, live Set) bool {
	if !pure[in.Mnemonic] || in.HasMod("cc") || len(in.Args) == 0 {
		return false
	}
	defs, _, _ := Access(in)
	if len(defs) == 0 {
		return false
	}
	for _, r := range defs {
		if live[r] {
			return false
		}
	}
	return true
}

func deleteInstrs(b *ptxast.Block, dead map[*ptxast.Instr]bool) {
	out := b.Stmts[:0]
	for _, s := range b.Stmts {
		switch s := s.(type) {
		case *ptxast.Instr:
			if dead[s] {
				continue
			}
		case *ptxast.Block:
			deleteInstrs(s, dead)
		}
		out = append(out, s)
	}
	b.Stmts = out
}

// TimingProbe instruments functions with a timer read at entry and before
// every ret and exit. Each instrumented function f gets a module-scope
// variable, named by ProbeSymbol(f), of two .u64 counters that every
// thread adds to on its way out: [0] the total elapsed clock, [1] the
// number of exits. Their quotient is the mean time per thread.
//
// A guarded ret or exit is probed under the same guard. A function that
// ends without ret or exit is not probed at its end. Every exiting thread
// performs its own red.global.add on the same two addresses, so on a large
// grid the probe's atomics serialize and add to the time they measure.
type TimingProbe struct {
	Clock string   // a 64-bit clock register; "" means %globaltimer (ns)
	Funcs []string // the functions to instrument; nil means every kernel
}

// ProbeSymbol returns the name of the counters TimingProbe adds for the
// function named fn.
func ProbeSymbol(fn string) string { return "__ptxprobe_" + fn }

// probeReg is the register prefix the probe declares.
const probeReg = "%ptxprobe"

func (TimingProbe) Name() string { return "timingprobe" }

func (p TimingProbe) Run(m *ptxast.Module) (bool, error) {
	clock := p.Clock
	if clock == "" {
		clock = "%globaltimer"
	}
	want := make(map[string]bool)
	for _, name := range p.Funcs {
		want[name] = true
	}
	changed := false
	for i := 0; i < len(m.Decls); i++ {
		f, ok := m.Decls[i].(*ptxast.Func)
		if !ok || f.Body == nil || (p.Funcs == nil && !f.Entry) || (p.Funcs != nil && !want[f.Name]) {
			continue
		}
		delete(want, f.Name)
		if err := probe(f, clock); err != nil {
			return changed, err
		}
		v := &ptxast.Var{
			Linkage: []string{"visible"}, Space: "global", Align: 8, Type: "u64",
			Declared: []ptxast.Declarator{{Name: ProbeSymbol(f.Name), Dims: []int{2}}},
		}
		m.Decls = append(m.Decls[:i], append([]ptxast.Decl{v}, m.Decls[i:]...)...)
		i++
		changed = true
	}
	for name := range want {
		return changed, fmt.Errorf("no function %s with a body", name)
	}
	return changed, nil
}

func probe(f *ptxast.Func, clock string) error {
	var clash bool
	ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
		if v, ok := s.(*ptxast.Var); ok {
			for _, d := range v.Declared {
				if strings.HasPrefix(d.Name, probeReg) {
					clash = true
				}
			}
		}
		return true
	})
	if clash {
		return fmt.Errorf("%s: already declares %s registers", f.Name, probeReg)
	}
	start, end, delta := reg(0), reg(1), reg(2)
	sym := ProbeSymbol(f.Name)
	exit := func(g *ptxast.Guard) []ptxast.Stmt {
		ins := []*ptxast.Instr{
			{Mnemonic: "mov", Mods: []string{"u64"}, Args: []ptxast.Operand{end, &ptxast.Reg{Name: clock}}},
			{Mnemonic: "sub", Mods: []string{"u64"}, Args: []ptxast.Operand{delta, end, start}},
			{Mnemonic: "red", Mods: []string{"global", "add", "u64"}, Args: []ptxast.Operand{&ptxast.Addr{Base: &ptxast.Sym{Name: sym}}, delta}},
			{Mnemonic: "red", Mods: []string{"global", "add", "u64"}, Args: []ptxast.Operand{&ptxast.Addr{Base: &ptxast.Sym{Name: sym}, Offset: 8}, &ptxast.Imm{Text: "1"}}},
		}
		stmts := make([]ptxast.Stmt, len(ins))
		for i, in := range ins {
			if g != nil {
				in.Guard = &ptxast.Guard{Neg: g.Neg, Pred: g.Pred}
			}
			stmts[i] = in
		}
		return stmts
	}
	var visit func(b *ptxast.Block)
	visit = func(b *ptxast.Block) {
		var out []ptxast.Stmt
		for _, s := range b.Stmts {
			switch s := s.(type) {
			case *ptxast.Block:
				visit(s)
			case *ptxast.Instr:
				if s.Mnemonic == "ret" || s.Mnemonic == "exit" {
					out = append(out, exit(s.Guard)...)
				}
			}
			out = append(out, s)
		}
		b.Stmts = out
	}
	visit(f.Body)
	head := []ptxast.Stmt{
		&ptxast.Var{Space: "reg", Type: "b64", Declared: []ptxast.Declarator{{Name: probeReg, Count: 3}}},
		&ptxast.Instr{Mnemonic: "mov", Mods: []string{"u64"}, Args: []ptxast.Operand{start, &ptxast.Reg{Name: clock}}},
	}
	f.Body.Stmts = append(head, f.Body.Stmts...)
	return nil
}

func reg(i int) *ptxast.Reg { return &ptxast.Reg{Name: fmt.Sprintf("%s%d", probeReg, i)} }

package ptxpass

import (
	"regexp"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// pure lists the instructions with no effect beyond writing their
// destination registers, which dead-register elimination may delete.
var pure = map[string]bool{
	"add": true, "sub": true, "mul": true, "mad": true, "fma": true, "div": true, "rem": true,
	"min": true, "max": true, "abs": true, "neg": true, "mul24": true, "mad24": true, "sad": true,
	"and": true, "or": true, "xor": true, "not": true, "cnot": true, "lop3": true,
	"shl": true, "shr": true, "shf": true, "bfe": true, "bfi": true, "brev": true,
	"clz": true, "popc": true, "prmt": true, "bfind": true,
	"mov": true, "cvt": true, "cvta": true, "setp": true, "selp": true, "set": true, "slct": true,
	"rcp": true, "sqrt": true, "rsqrt": true, "ex2": true, "lg2": true, "sin": true, "cos": true,
	"tanh": true, "copysign": true, "testp": true,
}

// noDest lists instructions that write no register: every register
// operand is read.
var noDest = map[string]bool{
	"st": true, "red": true, "bra": true, "ret": true,
	"exit": true, "membar": true, "fence": true, "prefetch": true, "prefetchu": true,
	"trap": true, "nanosleep": true,
}

// destFirst lists the instructions known to write their first operand
// and not read it, in addition to the pure ones.
var destFirst = map[string]bool{"ld": true, "ldu": true, "atom": true}

// Access returns the registers instruction in writes and reads. Special
// registers such as %tid.x are not included, and a component such as
// %r.x is reported as its register %r.
//
// If exact is true, the instruction writes every register in defs
// whenever it runs. Otherwise defs are only registers it may write: the
// instruction is guarded, or its operand roles are not known to this
// package. For an instruction with unknown roles, defs holds only the
// registers of its first operand, and every register operand, the first
// included, is also in uses.
func Access(in *ptxast.Instr) (defs, uses []string, exact bool) {
	add := func(list *[]string) func(*ptxast.Reg) {
		return func(r *ptxast.Reg) {
			if !ptx.IsSpecialRegister(r.Base()) {
				*list = append(*list, r.Base())
			}
		}
	}
	if g := in.Guard; g != nil {
		add(&uses)(&ptxast.Reg{Name: g.Pred})
	}
	known := (pure[in.Mnemonic] || destFirst[in.Mnemonic] || noDest[in.Mnemonic]) && !in.HasMod("cc")
	for _, x := range in.Args {
		if raw, ok := x.(*ptxast.RawOperand); ok {
			// Registers in text this package does not model are read,
			// and the instruction's roles are unknown.
			for _, name := range rawReg.FindAllString(raw.Text, -1) {
				add(&uses)(&ptxast.Reg{Name: name})
			}
			known = false
		}
	}
	for i, x := range in.Args {
		if i == 0 && known && !noDest[in.Mnemonic] && isDest(x) {
			ptxast.Regs(x, add(&defs))
			continue
		}
		if i == 0 && !known && isDest(x) {
			ptxast.Regs(x, add(&defs))
		}
		ptxast.Regs(x, add(&uses))
	}
	if noDest[in.Mnemonic] && known {
		return nil, uses, true
	}
	return defs, uses, known && in.Guard == nil
}

var rawReg = regexp.MustCompile(`%[A-Za-z_$][A-Za-z0-9_$]*`)

// isDest reports whether x has the form of a destination: registers, a
// vector of them, or a p|q pair.
func isDest(x ptxast.Operand) bool {
	switch x := x.(type) {
	case *ptxast.Reg:
		return true
	case *ptxast.Vec:
		for _, e := range x.Elems {
			if _, ok := e.(*ptxast.Reg); !ok {
				if s, ok := e.(*ptxast.Sym); !ok || s.Name != "_" {
					return false
				}
			}
		}
		return true
	case *ptxast.Pair:
		return isDest(x.A) && isDest(x.B)
	}
	return false
}

// A DefUse records, for each register of a function, the instructions
// that write and read it, in source order. It ignores control flow; see
// Liveness for a flow-sensitive view.
type DefUse struct {
	Defs map[string][]*ptxast.Instr
	Uses map[string][]*ptxast.Instr
}

// NewDefUse computes the def-use chains of f.
func NewDefUse(f *ptxast.Func) *DefUse {
	du := &DefUse{Defs: make(map[string][]*ptxast.Instr), Uses: make(map[string][]*ptxast.Instr)}
	for _, in := range ptxast.Instrs(f.Body) {
		defs, uses, _ := Access(in)
		for _, r := range dedup(defs) {
			du.Defs[r] = append(du.Defs[r], in)
		}
		for _, r := range dedup(uses) {
			du.Uses[r] = append(du.Uses[r], in)
		}
	}
	return du
}

func dedup(rs []string) []string {
	if len(rs) < 2 {
		return rs
	}
	seen := make(map[string]bool, len(rs))
	out := rs[:0:0]
	for _, r := range rs {
		if !seen[r] {
			seen[r] = true
			out = append(out, r)
		}
	}
	return out
}

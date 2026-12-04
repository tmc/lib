package ptxhazard

import (
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

const (
	ruleShl = "shl-wrap"
	ruleAdd = "add-wrap"
)

// PTX ISA §§5.1.6.1 (kernel parameters), 6.4.1 (addresses as operands)
// and 9.7.1.3–4 (mul and mad). The .lo variants keep the low word. A
// low product that reaches a 64-bit address wraps if its exact value can
// leave the 32-bit range: 2^31 if a signed widening carries it there,
// 2^32 if an unsigned one does. nvcc emits mul.lo.s32 for uint32_t
// operands too, so the widening, not the modifier, sets the bound.
// checkIndex reports index-overflow at each overflow witness under the
// entry's contract. If the range pass runs out of work budget, it
// reports range-budget instead, once for the function.
func checkIndex(c *ptxCheck) {
	if !c.fn.Entry || !slices.ContainsFunc(c.ins, lowProduct) && !hostWrapCandidate(c) {
		return
	}
	p := runRanges(c, c.rangeContract())
	if p.exhausted {
		c.report(0, ruleBudget, fmt.Sprintf("range pass work budget exhausted; %d index sites unranged", len(p.reached)))
		return
	}
	for _, s := range p.sites() {
		if s.Verdict != OverflowWitness {
			continue
		}
		pc := p.pcOf[s.Line]
		bits := "2^31"
		if s.Bound != math.MaxInt32 {
			bits = "2^32"
		}
		c.report(pc, ruleIndex, fmt.Sprintf("possible %s overflow; safe iff %s", bits, s.Pre))
	}
	for pc, kind := range p.kind {
		v := p.site[pc]
		if !p.reported[pc] || !v.known || v.loss != "" {
			continue
		}
		what := "shl of a parameter"
		if kind == ruleAdd {
			what = "add of two parameters"
		}
		c.report(pc, kind, fmt.Sprintf("32-bit %s can pass 2^31-1 before it is widened or compared; safe iff %s",
			what, p.precondition(v, math.MaxInt32)))
	}
}

// hostWrapCandidate reports whether c has a site of shl-wrap or
// add-wrap: a 32-bit shl of a parameter by an immediate, or a 32-bit add
// of two parameters.
func hostWrapCandidate(c *ptxCheck) bool {
	for _, in := range c.ins {
		if intType(in) != 32 || len(in.Args) != 3 || !c.paramReg(in.Args[1]) {
			continue
		}
		if _, shift := imm(in.Args[2]); in.Mnemonic == "shl" && shift || in.Mnemonic == "add" && c.paramReg(in.Args[2]) {
			return true
		}
	}
	return false
}

// paramReg reports whether x is a register written once, by a load of a
// kernel parameter.
func (c *ptxCheck) paramReg(x ptxast.Operand) bool {
	r, ok := x.(*ptxast.Reg)
	if !ok {
		return false
	}
	c.singleDefs()
	in := c.def[r.Name]
	return in != nil && in.Mnemonic == "ld" && (in.HasMod("param") || in.HasMod("param::entry"))
}
func lowProduct(in *ptxast.Instr) bool {
	return (in.Mnemonic == "mul" || in.Mnemonic == "mad") &&
		in.HasMod("lo") && (in.HasMod("s32") || in.HasMod("u32"))
}

// addOrigins returns the union without changing either input. States copied
// at a branch can therefore share their register values.
func addOrigins(dst, src []int) []int {
	if len(dst) == 0 {
		return src
	}
	dst = slices.Clip(dst)
	for _, pc := range src {
		if !slices.Contains(dst, pc) {
			dst = append(dst, pc)
		}
	}
	return dst
}

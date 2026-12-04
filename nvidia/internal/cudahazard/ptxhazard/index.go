package ptxhazard

import (
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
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
	if !c.fn.Entry || !slices.ContainsFunc(c.ins, lowProduct) {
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

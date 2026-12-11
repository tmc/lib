package sass

import (
	"regexp"
	"slices"

	"github.com/tmc/lib/nvidia/x/cuda"
)

var (
	bulkGlobalAddress = regexp.MustCompile(`^\[(UR[0-9]+)\]$`)
	ldgGlobalAddress  = regexp.MustCompile(`^desc\[UR[0-9]+\]\[(R[0-9]+)\.64\]$`)
	directConstant    = regexp.MustCompile(`^c\[0x[0-9a-f]+\]\[0x[0-9a-f]+\]$`)
)

// UnfencedBulkDestinations reports PCs of possible generic loads from a
// bulk async copy's global destination after a proxy-restricted wait.
// It recognizes the contiguous sequence on Hopper and newer architectures
// (SM >= 9.0) that support bulk async copies (UBLKCP.G.S), with both 64-bit
// addresses loaded from the same constant slot in the same basic block.
// The absence of an advisory does not imply ordering.
func UnfencedBulkDestinations(fn *Function, target string) ([]uint64, error) {
	sm, err := cuda.ParseSM(target)
	if err != nil || !sm.AtLeast(9, 0) {
		return nil, nil
	}
	if !slices.ContainsFunc(fn.Instructions, func(i Instruction) bool { return i.Opcode == "UBLKCP.G.S" }) {
		return nil, nil
	}
	g, err := NewCFG(fn)
	if err != nil {
		return nil, err
	}
	var pcs []uint64
	for _, block := range g.Blocks {
		insts := block.Instructions
		for i := 0; i+3 < len(insts); i++ {
			copy, commit, wait, load := insts[i], insts[i+1], insts[i+2], insts[i+3]
			if copy.Opcode != "UBLKCP.G.S" || commit.Opcode != "UTMACMDFLUSH" ||
				wait.Opcode != "DEPBAR.LE" || wait.Operands != "SB0, 0x0" || load.Opcode != "LDG.E.STRONG.SYS" ||
				copy.Predicate != "" || commit.Predicate != "" || wait.Predicate != "" || load.Predicate != "" {
				continue
			}
			dst, src := splitOperands(copy.Operands), splitOperands(load.Operands)
			if len(dst) != 3 || len(src) != 2 {
				continue
			}
			d, r := bulkGlobalAddress.FindStringSubmatch(dst[0]), ldgGlobalAddress.FindStringSubmatch(src[1])
			if d == nil || r == nil {
				continue
			}
			bank := bulkAddressConstant(insts[:i], d[1], "LDCU.64")
			if bank != "" && bank == bulkAddressConstant(insts[:i], r[1], "LDC.64") {
				pcs = append(pcs, load.Address)
			}
		}
	}
	return pcs, nil
}

// bulkAddressConstant stops at the first definition of either half of base.
// An unknown instruction or conditional definition leaves the address unknown.
func bulkAddressConstant(insts []Instruction, base, opcode string) string {
	lo, ok := parseRegister(base)
	if !ok || lo.Sink() {
		return ""
	}
	hi := Register{Class: lo.Class, Num: lo.Num + 1}
	if hi.Sink() {
		return ""
	}
	for i := len(insts) - 1; i >= 0; i-- {
		inst := insts[i]
		if inst.Opcode == "FENCE.VIEW.ASYNC.S" { // No register outputs.
			continue
		}
		defs, _, ok := DefsUses(inst)
		if !ok {
			return ""
		}
		if !slices.Contains(defs, lo) && !slices.Contains(defs, hi) {
			continue
		}
		ops := splitOperands(inst.Operands)
		if inst.Opcode == opcode && inst.Predicate == "" && len(ops) == 2 &&
			ops[0] == base && directConstant.MatchString(ops[1]) {
			return ops[1]
		}
		return ""
	}
	return ""
}

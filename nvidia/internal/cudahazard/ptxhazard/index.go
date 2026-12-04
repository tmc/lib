package ptxhazard

import (
	"maps"
	"slices"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// PTX ISA §§5.1.6.1 (kernel parameters), 6.4.1 (addresses as operands)
// and 9.7.1.3–4 (mul and mad). The .lo variants keep the low word.
// Following a result into a wider address says nothing about the values
// supplied by the host. In particular, unsigned multiplication wraps at
// 2^32, although a signed 32-bit index runs out of range at 2^31.
func checkIndex(c *ptxCheck) {
	if !c.fn.Entry || len(c.fn.Params) == 0 || !slices.ContainsFunc(c.ins, lowProduct) {
		return
	}
	params := make(map[string]bool)
	for _, v := range c.fn.Params {
		for _, d := range v.Declared {
			params[d.Name] = true
		}
	}

	// Every tracked value derives from a formal parameter. Its origins
	// are the low products it has passed through. The sentinel -1 marks
	// values reaching a register directly from a parameter load.
	type state = map[string][]int
	merge := func(dst, src state) bool {
		changed := false
		for r, origins := range src {
			v := addOrigins(dst[r], origins)
			if len(v) != len(dst[r]) {
				dst[r] = v
				changed = true
			}
		}
		return changed
	}
	step := func(s state, pc int, in *ptxast.Instr) {
		for _, arg := range in.Args {
			a, ok := arg.(*ptxast.Addr)
			if !ok {
				continue
			}
			r, ok := a.Base.(*ptxast.Reg)
			if !ok {
				continue
			}
			switch c.regType[r.Base()] {
			case "b64", "s64", "u64":
				for _, origin := range s[r.Base()] {
					if origin >= 0 {
						c.report(origin, ruleIndex, "possible 2^31 overflow")
					}
				}
			}
		}

		defs, _, _ := ptxpass.Access(in)
		if len(defs) == 0 {
			return
		}
		var value []int
		switch in.Mnemonic {
		case "ld":
			if in.HasMod("param::entry") {
				value = []int{-1}
			} else if in.HasMod("param") && len(in.Args) == 2 {
				if a, ok := in.Args[1].(*ptxast.Addr); ok {
					if p, ok := a.Base.(*ptxast.Sym); ok && params[p.Name] {
						value = []int{-1}
					}
				}
			}
		case "mov", "cvt", "cvta", "add", "sub", "mul", "mad", "neg", "abs",
			"div", "rem", "shl", "shr", "shf", "and", "or", "xor", "not",
			"min", "max", "bfe", "bfi", "lop3", "selp":
			args := in.Args[1:]
			if in.Mnemonic == "selp" && len(args) == 3 {
				args = args[:2]
			}
			for _, arg := range args {
				ptxast.Regs(arg, func(r *ptxast.Reg) {
					value = addOrigins(value, s[r.Base()])
				})
			}
			if len(value) != 0 && lowProduct(in) {
				value = addOrigins(value, []int{pc})
			}
		}
		for _, r := range defs {
			if len(value) == 0 {
				delete(s, r)
			} else {
				s[r] = value
			}
		}
	}
	flow(c, state{}, maps.Clone[state], merge, nil, step, nil)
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

package ptxhazard

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

const ruleTMA = "tma-range"

// checkTMA reports a tensor store whose coordinate places a tile in one
// segment of a tensor map that flattens several segments into one
// dimension. PTX ISA 9.7.9.27 (cp.async.bulk.tensor) clips a box only at
// the tensor map's extent. A coordinate g*P + B*t, where P is a 32-bit
// kernel parameter and B a constant, starts a B-element tile at offset
// B*t of segment g. The kernel launches tiles up to P, so the last one
// spans [B*t, B*t+B), which passes P unless P is a multiple of B; its
// excess lands in segment g+1. The tensor map's extent and box are
// host-built and not in the PTX, so the rule takes B as the box and
// states P % B == 0 as the condition for safety.
//
// The coordinate is followed through single-definition registers:
// mov, add, sub, shl by an immediate, and 32-bit mul.lo and mad.lo.
// Any other value is an opaque term. B is the largest constant
// coefficient of a term without P.
func checkTMA(c *ptxCheck) {
	if !c.fn.Entry {
		return
	}
	var v *values
	params := map[string]int{}
	i := 0
	for _, p := range c.fn.Params {
		for _, d := range p.Declared {
			params[d.Name] = i
			i++
		}
	}
	for pc, in := range c.ins {
		if !tensorStore(in) {
			continue
		}
		if v == nil {
			v = newValues(c)
		}
		coords := tensorCoords(in)
		for _, x := range coords {
			e := v.linear(params, x, 0)
			sym, b, ok := segmented(e)
			if !ok {
				continue
			}
			c.report(pc, ruleTMA, fmt.Sprintf("a %d-wide tile at coordinate g*%s + %d*t can cross into segment g+1; safe iff %s %% %d == 0",
				b, sym, b, sym, b))
			break
		}
	}
}

// tensorStore reports whether in copies or reduces a shared tile into a
// global tensor through a tensor map.
func tensorStore(in *ptxast.Instr) bool {
	if in.Mnemonic != "cp" || !in.HasMod("tensor") {
		return false
	}
	// The destination state space comes first: cp.async.bulk.tensor.2d.global.shared::cta
	// and cp.reduce.async.bulk.tensor.2d.global.shared::cta.
	for _, m := range in.Mods {
		switch m {
		case "global":
			return true
		case "shared", "shared::cta", "shared::cluster":
			return false
		}
	}
	return false
}

// tensorCoords returns the coordinate operands of a tensor copy: the
// vector inside its tensor-map address operand.
func tensorCoords(in *ptxast.Instr) []ptxast.Operand {
	for _, a := range in.Args {
		if t, ok := a.(*ptxast.CoordAddr); ok {
			return t.Coords
		}
	}
	return nil
}

// maxLinearDepth bounds how many definitions linear follows.
const maxLinearDepth = 24

// linear returns x as a poly over parameter atoms ("param:p<i>") and
// opaque register atoms ("reg:<name>"), or nil.
func (v *values) linear(params map[string]int, x ptxast.Operand, depth int) poly {
	if n, ok := imm(x); ok {
		return constPoly(n)
	}
	r := reg(x)
	if r == "" {
		return nil
	}
	opaque := atomPoly("reg:" + r)
	pc := v.def(r)
	if pc < 0 || depth > maxLinearDepth {
		return opaque
	}
	in := v.c.ins[pc]
	if in.Guard != nil {
		return opaque
	}
	arg := func(i int) poly {
		if i >= len(in.Args) {
			return nil
		}
		return v.linear(params, in.Args[i], depth+1)
	}
	var out poly
	switch in.Mnemonic {
	case "ld":
		if (in.HasMod("param") || in.HasMod("param::entry")) && intType(in) == 32 && len(in.Args) == 2 {
			if a, ok := in.Args[1].(*ptxast.Addr); ok {
				if s, ok := a.Base.(*ptxast.Sym); ok {
					if i, ok := params[s.Name]; ok {
						sym := "p" + strconv.Itoa(i)
						if off := s.Offset + a.Offset; off != 0 {
							sym += "@" + strconv.FormatInt(off, 10)
						}
						return atomPoly("param:" + sym)
					}
				}
			}
		}
	case "mov":
		if len(in.Args) == 2 && intType(in) != 0 {
			out = arg(1)
		}
	case "add":
		if intType(in) == 32 {
			out = addPoly(arg(1), arg(2), 1)
		}
	case "sub":
		if intType(in) == 32 {
			out = addPoly(arg(1), arg(2), -1)
		}
	case "shl":
		if k, ok := imm(in.Args[2]); ok && intType(in) == 32 && k >= 0 && k < 32 {
			out = scalePoly(arg(1), 1<<k)
		}
	case "mul":
		if in.HasMod("lo") && intType(in) == 32 {
			out = mulPoly(arg(1), arg(2))
		}
	case "mad":
		if in.HasMod("lo") && intType(in) == 32 {
			out = addPoly(mulPoly(arg(1), arg(2)), arg(3), 1)
		}
	}
	if out == nil {
		return opaque
	}
	return out
}

// segmented finds the terms g*P and B*t in e. It returns P's symbol and
// B.
func segmented(e poly) (string, int64, bool) {
	sym := ""
	var b int64
	for m, k := range e {
		atoms := monomialAtoms(m)
		var ps []string
		for _, a := range atoms {
			if s, ok := strings.CutPrefix(a, "param:"); ok {
				ps = append(ps, s)
			}
		}
		switch {
		case len(atoms) == 2 && len(ps) == 1 && k == 1:
			sym = ps[0]
		case len(atoms) == 1 && len(ps) == 0 && k > b:
			b = k
		}
	}
	return sym, b, sym != "" && b >= 2
}

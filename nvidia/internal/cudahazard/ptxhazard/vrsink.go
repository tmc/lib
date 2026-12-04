package ptxhazard

import (
	"math/big"
	"strings"
)

// checkCeilDiv reports the rounding add of a 32-bit ceiling division,
// (n + d-1) / d, whose numerator is a host product. A host that checks
// n < 2^31 still lets n + d-1 wrap, and the quotient turns negative. The
// division may be div, a shift for a power of two (with the signed
// round-toward-zero fixup), or a mul.hi by the reciprocal.
//
// When the rounded value reaches a compare, checkCeilDiv also reports the
// product as a wrap into a bound check.
func checkCeilDiv(c *ptxCheck, v *values) {
	for pc, in := range c.ins {
		if in.Mnemonic != "add" || intType(in) != 32 || len(in.Args) != 3 {
			continue
		}
		n := reg(in.Args[1])
		k, ok := imm(in.Args[2])
		if n == "" || !ok || k < 1 || k >= 1<<30 {
			continue
		}
		product := v.hostProduct(n)
		if product < 0 || !v.divides(pc, k+1) {
			continue
		}
		c.report(pc, ruleCeilDiv, "possible 2^31 overflow of a rounded-up quotient")
		for _, u := range v.slice(pc) {
			if c.ins[u].Mnemonic == "setp" {
				c.report(product, ruleBound, "possible 2^31 overflow into a bound check")
				break
			}
		}
	}
}

// hostProduct returns the pc of the 32-bit low product of host values
// that alone writes r, or -1.
func (v *values) hostProduct(r string) int {
	pc := v.def(r)
	if pc < 0 {
		return -1
	}
	in := v.c.ins[pc]
	if !lowProduct(in) && !(in.Mnemonic == "shl" && intType(in) == 32) {
		return -1
	}
	if len(in.Args) < 3 {
		return -1
	}
	if x := reg(in.Args[1]); x != "" && v.host[x] {
		return pc
	}
	if x := reg(in.Args[2]); x != "" && v.host[x] {
		return pc
	}
	return -1
}

// divides reports whether the value written at pc is divided by d: by
// div, by a shift when d is a power of two, or by a mul.hi with the
// reciprocal of d followed by a shift. One add between the two, such as
// the sign fixup before an arithmetic shift, is allowed.
func (v *values) divides(pc int, d int64) bool {
	t := dst(v.c.ins[pc])
	check := func(u int, t string) bool {
		in := v.c.ins[u]
		if len(in.Args) != 3 || reg(in.Args[1]) != t {
			return false
		}
		k, ok := imm(in.Args[2])
		if !ok {
			return false
		}
		switch in.Mnemonic {
		case "div":
			return k == d
		case "shr":
			return k > 0 && k < 32 && int64(1)<<k == d
		case "mul":
			if !in.HasMod("hi") || intType(in) != 32 {
				return false
			}
			h := dst(in)
			for _, s := range v.uses[h] {
				sh := v.c.ins[s]
				if sh.Mnemonic != "shr" || len(sh.Args) != 3 || reg(sh.Args[1]) != h {
					continue
				}
				if e, ok := imm(sh.Args[2]); ok && e >= 0 && e < 32 && reciprocal(k, d, 32+e) {
					return true
				}
			}
		}
		return false
	}
	for _, u := range v.uses[t] {
		if check(u, t) {
			return true
		}
		in := v.c.ins[u]
		if in.Mnemonic == "add" && intType(in) == 32 {
			h := dst(in)
			for _, w := range v.uses[h] {
				if check(w, h) {
					return true
				}
			}
		}
	}
	return false
}

// reciprocal reports whether m is ceil(2^e / d), the multiplier of a
// division by d: 0 <= m·d - 2^e < d.
func reciprocal(m, d int64, e int64) bool {
	if m <= 0 || d <= 1 {
		return false
	}
	x := new(big.Int).Mul(big.NewInt(m), big.NewInt(d))
	x.Sub(x, new(big.Int).Lsh(big.NewInt(1), uint(e)))
	return x.Sign() >= 0 && x.Cmp(big.NewInt(d)) < 0
}

// checkLoop reports a 32-bit loop counter that can step past its bound
// and wrap. The counter is a register incremented by a step of at least
// 2 (or by a register) and compared with a host value at the loop's back
// edge. With i < n and n near 2^31, i + step wraps negative and the loop
// does not end.
func checkLoop(c *ptxCheck, v *values) {
	for pc, in := range c.ins {
		if in.Mnemonic != "bra" || in.Guard == nil {
			continue
		}
		targets := c.jumps[pc]
		if len(targets) != 1 || targets[0] > pc || targets[0] < 0 {
			continue
		}
		top := targets[0]
		s := v.def(in.Guard.Pred)
		if s < top || s > pc {
			continue
		}
		cmp := c.ins[s]
		if cmp.Mnemonic != "setp" || intType(cmp) != 32 || len(cmp.Args) != 3 {
			continue
		}
		op := ""
		for _, m := range cmp.Mods {
			switch m {
			case "lt", "lo", "le", "ls", "ne", "gt", "hi", "ge", "hs":
				op = m
			}
		}
		if in.Guard.Neg {
			op = negate(op)
		}
		i, n := reg(cmp.Args[1]), reg(cmp.Args[2])
		switch op {
		case "gt", "hi", "ge", "hs":
			i, n = n, i
			op = map[string]string{"gt": "lt", "hi": "lo", "ge": "le", "hs": "ls"}[op]
		}
		if i == "" || n == "" || !v.host[n] || op == "" {
			continue
		}
		inc := v.increment(i, top, pc)
		if inc < 0 {
			continue
		}
		step := c.ins[inc].Args[2]
		k, isImm := imm(step)
		if isImm && k < 1 || isImm && k == 1 && op != "le" && op != "ls" {
			continue
		}
		if v.quotient(n) && (isImm && k < 1<<30 || special(v, reg(step))) {
			continue // n < 2^30, so n + step fits
		}
		c.report(inc, ruleLoop, "32-bit loop counter can wrap past its bound")
	}
}

// quotient reports whether r is written by a division or right shift
// by a constant of at least 2, so that r < 2^30.
func (v *values) quotient(r string) bool {
	pc := v.def(r)
	if pc < 0 {
		return false
	}
	in := v.c.ins[pc]
	if len(in.Args) != 3 {
		return false
	}
	k, ok := imm(in.Args[2])
	switch in.Mnemonic {
	case "shr":
		return ok && k >= 1
	case "div":
		return ok && k >= 2
	}
	return false
}

// special reports whether r holds a special register such as %nctaid.x,
// at most 2^31-1, which with a bound below 2^30 cannot wrap.
func special(v *values, r string) bool {
	pc := v.def(r)
	if pc < 0 {
		return false
	}
	in := v.c.ins[pc]
	if in.Mnemonic != "mov" || len(in.Args) != 2 {
		return false
	}
	s := reg(in.Args[1])
	return strings.HasPrefix(s, "%nctaid.") || strings.HasPrefix(s, "%ntid.") || strings.HasPrefix(s, "%nclusterid.")
}

// increment returns the pc of an add in [top, end] that writes i from
// i itself or from a register of the loop, or -1.
func (v *values) increment(i string, top, end int) int {
	for _, d := range v.defs[i] {
		if d < top || d > end {
			continue
		}
		in := v.c.ins[d]
		if in.Mnemonic != "add" || intType(in) != 32 || len(in.Args) != 3 {
			continue
		}
		src := reg(in.Args[1])
		if src == i || len(v.defs[src]) > 1 {
			return d
		}
	}
	return -1
}

func negate(op string) string {
	return map[string]string{
		"lt": "ge", "ge": "lt", "le": "gt", "gt": "le",
		"lo": "hs", "hs": "lo", "ls": "hi", "hi": "ls",
		"ne": "eq",
	}[op]
}

// PTX ISA §9.7.1.6 (div): an integer division by zero gives an
// unspecified value, and C++ makes it undefined. checkDiv reports a
// register divisor that comes from data with no lower bound above zero:
// a float rounded to an integer, a load, an atomic or a shuffle. A
// divisor clamped by max with a positive constant, or tested against
// zero anywhere in the function, is taken as non-zero. Parameter
// divisors need a launch contract and are not reported.
func checkDiv(c *ptxCheck, v *values) {
	for pc, in := range c.ins {
		if in.Mnemonic != "div" && in.Mnemonic != "rem" || intType(in) == 0 || len(in.Args) != 3 {
			continue
		}
		d := reg(in.Args[2])
		if d == "" || !v.mayBeZero(d, 0) || v.testedZero(d) {
			continue
		}
		c.report(pc, ruleDiv, "divisor may be zero")
	}
}

// mayBeZero reports whether r is written from data whose range includes
// zero, following moves, conversions between integer widths, sums with
// non-negative values and minima.
func (v *values) mayBeZero(r string, depth int) bool {
	pc := v.def(r)
	if pc < 0 || depth > 8 {
		return false
	}
	in := v.c.ins[pc]
	switch in.Mnemonic {
	case "cvt":
		if len(in.Mods) >= 2 {
			from := in.Mods[len(in.Mods)-1]
			if from == "f32" || from == "f64" || from == "f16" || from == "bf16" {
				return true
			}
		}
		if len(in.Args) == 2 {
			return v.mayBeZero(reg(in.Args[1]), depth+1)
		}
	case "ld", "ldu":
		// A generic load may read a parameter block passed by
		// pointer; only loads from data spaces count.
		return in.HasMod("global") || in.HasMod("shared") || in.HasMod("shared::cta") || in.HasMod("local")
	case "atom", "shfl":
		return true
	case "mov":
		if len(in.Args) == 2 {
			return v.mayBeZero(reg(in.Args[1]), depth+1)
		}
	case "min":
		if len(in.Args) == 3 {
			return v.mayBeZero(reg(in.Args[1]), depth+1) || v.mayBeZero(reg(in.Args[2]), depth+1)
		}
	}
	return false
}

// testedZero reports whether some setp compares r with zero.
func (v *values) testedZero(r string) bool {
	for _, u := range v.uses[r] {
		in := v.c.ins[u]
		if in.Mnemonic != "setp" || len(in.Args) != 3 {
			continue
		}
		for _, x := range in.Args[1:] {
			if k, ok := imm(x); ok && k == 0 {
				return true
			}
		}
	}
	return false
}

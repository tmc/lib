package sass

import (
	"fmt"
	"math/bits"
	"slices"
	"strconv"
	"strings"
)

// A linear form is const + sum(coef * atom) modulo 2^32: the value of an
// integer expression that ptxas may compute with IADD3, IMAD, LEA,
// LEA.HI, VIADD or a left shift, in any grouping.
type linTerm struct {
	atom int
	coef uint32
}

type linear struct {
	k     uint32
	terms []linTerm // sorted by atom, non-zero coef
}

func (l linear) addTerm(atom int, coef uint32) linear {
	if coef == 0 {
		return l
	}
	for i := range l.terms {
		if l.terms[i].atom == atom {
			c := l.terms[i].coef + coef
			if c == 0 {
				l.terms = slices.Delete(l.terms, i, i+1)
			} else {
				l.terms[i].coef = c
			}
			return l
		}
		if l.terms[i].atom > atom {
			l.terms = slices.Insert(l.terms, i, linTerm{atom, coef})
			return l
		}
	}
	l.terms = append(l.terms, linTerm{atom, coef})
	return l
}

func (x *blockExec) lin(v int) linear {
	g := x.fx.g
	v = g.resolve(v)
	var l linear
	n := g.nodes[v]
	switch {
	case strings.HasPrefix(n.label, "imm:"):
		u, _ := strconv.ParseUint(strings.TrimPrefix(n.label, "imm:0x"), 16, 64)
		l.k = uint32(u)
	case n.label == "lin":
		l.terms = make([]linTerm, 0, n.comm)
		for _, t := range n.args[:n.comm] {
			term := g.nodes[g.resolve(t)]
			l = l.addTerm(g.resolve(term.args[1]), x.immVal(term.args[0]))
		}
		l.k = x.immVal(n.args[len(n.args)-1])
	case n.label == "mod:-":
		l = x.lin(n.args[0]).scale(^uint32(0))
	case n.label == "mod:~":
		l = x.lin(n.args[0]).scale(^uint32(0))
		l.k--
	default:
		l.terms = []linTerm{{v, 1}}
	}
	return l
}

func (x *blockExec) immVal(v int) uint32 {
	u, _ := strconv.ParseUint(strings.TrimPrefix(x.fx.g.nodes[x.fx.g.resolve(v)].label, "imm:0x"), 16, 64)
	return uint32(u)
}

func (l linear) scale(c uint32) linear {
	if c == 0 {
		return linear{}
	}
	terms := make([]linTerm, len(l.terms))
	for i, t := range l.terms {
		terms[i] = linTerm{t.atom, t.coef * c}
	}
	return linear{k: l.k * c, terms: terms}
}

func (l linear) plus(m linear) linear {
	if len(l.terms) == 0 {
		return linear{k: l.k + m.k, terms: slices.Clone(m.terms)}
	}
	if len(m.terms) == 0 {
		return linear{k: l.k + m.k, terms: slices.Clone(l.terms)}
	}
	r := linear{k: l.k + m.k, terms: make([]linTerm, 0, len(l.terms)+len(m.terms))}
	i, j := 0, 0
	for i < len(l.terms) && j < len(m.terms) {
		a, b := l.terms[i], m.terms[j]
		switch {
		case a.atom < b.atom:
			r.terms = append(r.terms, a)
			i++
		case b.atom < a.atom:
			r.terms = append(r.terms, b)
			j++
		default:
			if c := a.coef + b.coef; c != 0 {
				r.terms = append(r.terms, linTerm{a.atom, c})
			}
			i++
			j++
		}
	}
	r.terms = append(r.terms, l.terms[i:]...)
	r.terms = append(r.terms, m.terms[j:]...)
	return r
}

// constant reports whether l has no atoms, and its value.
func (l linear) constant() (uint32, bool) {
	if len(l.terms) > 0 {
		return 0, false
	}
	return l.k, true
}

// single reports whether l has exactly one atom, and its term.
func (l linear) single() (t struct {
	atom int
	coef uint32
}, ok bool) {
	if len(l.terms) != 1 {
		return t, false
	}
	return struct {
		atom int
		coef uint32
	}{l.terms[0].atom, l.terms[0].coef}, true
}

// node returns l as a value: an immediate, a lone atom, or a lin node of
// commuting terms coef*atom and then the constant.
func (x *blockExec) node(l linear) int {
	if len(l.terms) == 0 {
		return x.imm(uint64(l.k))
	}
	if len(l.terms) == 1 && l.k == 0 && l.terms[0].coef == 1 {
		return l.terms[0].atom
	}
	// A coefficient with t trailing zeros discards the atom's top t
	// bits; simplify each atom to the bits that remain.
	changed := false
	for _, t := range l.terms {
		if tz := bits.TrailingZeros32(t.coef); tz > 0 {
			if d := x.demand(t.atom, 32-tz); d != t.atom {
				changed = true
				break
			}
		}
	}
	// Factor trailing zero bits and split disjoint bit runs in masked atoms:
	// coef * (u & (m << j)) is (coef << j) * ((u >> j) & m), and non-contiguous
	// masks split into contiguous bit-slice summands.
	for _, t := range l.terms {
		nd := x.fx.g.nodes[x.fx.g.resolve(t.atom)]
		if nd.label == "LOP3.LUT" && len(nd.args) == 5 &&
			x.fx.g.nodes[x.fx.g.resolve(nd.args[2])].label == "imm:0x0" &&
			isImm(x.fx.g, x.fx.g.resolve(nd.args[1])) &&
			isImm(x.fx.g, x.fx.g.resolve(nd.args[3])) && x.immVal(nd.args[3]) == 0xc0 {
			if m := x.immVal(nd.args[1]); m != 0 && (bits.TrailingZeros32(m) > 0 || (len(bitRuns(m)) > 1 && len(bitRuns(m)) <= 4)) {
				changed = true
				break
			}
		}
	}
	if changed {
		demanded := linear{k: l.k, terms: make([]linTerm, 0, len(l.terms))}
		for _, t := range l.terms {
			d := t.atom
			coef := t.coef
			if tz := bits.TrailingZeros32(coef); tz > 0 {
				d = x.demand(d, 32-tz)
			}
			nd := x.fx.g.nodes[x.fx.g.resolve(d)]
			if nd.label == "LOP3.LUT" && len(nd.args) == 5 &&
				x.fx.g.nodes[x.fx.g.resolve(nd.args[2])].label == "imm:0x0" &&
				isImm(x.fx.g, x.fx.g.resolve(nd.args[1])) &&
				isImm(x.fx.g, x.fx.g.resolve(nd.args[3])) && x.immVal(nd.args[3]) == 0xc0 {
				if m := x.immVal(nd.args[1]); m != 0 {
					runs := bitRuns(m)
					if len(runs) >= 1 && len(runs) <= 4 && (len(runs) > 1 || bits.TrailingZeros32(m) > 0) {
						for _, run := range runs {
							j := uint32(bits.TrailingZeros32(run))
							cRun := coef << j
							if cRun != 0 {
								demanded = demanded.addTerm(x.and(x.shr(nd.args[0], j), run>>j), cRun)
							}
						}
						continue
					}
					if j := uint32(bits.TrailingZeros32(m)); j > 0 {
						if cRun := coef << j; cRun != 0 {
							demanded = demanded.addTerm(x.and(x.shr(nd.args[0], j), m>>j), cRun)
						}
						continue
					}
				}
			}
			if coef != 0 {
				demanded = demanded.addTerm(d, coef)
			}
		}
		if demanded.k != l.k || !slices.Equal(demanded.terms, l.terms) {
			return x.node(demanded)
		}
	}
	// Signed high-word identity (Hacker's Delight 8-3):
	// part:1(mad64.u32(a, b, c)) + shr.s32(a, 31)*b + shr.s32(b, 31)*a
	// equals part:1(mad64.s32(a, b, c)) for all 32-bit a, b and 64-bit c.
	for _, t := range l.terms {
		if t.coef != 1 {
			continue
		}
		p1 := x.fx.g.nodes[x.fx.g.resolve(t.atom)]
		if p1.label != "part:1" {
			continue
		}
		mn := x.fx.g.nodes[x.fx.g.resolve(p1.args[0])]
		if mn.label != "mad64.u32" || len(mn.args) != 3 {
			continue
		}
		a, b := x.fx.g.resolve(mn.args[0]), x.fx.g.resolve(mn.args[1])
		c1, _ := x.integer("IMAD", []int{x.shrS32(a, 31), b, x.imm(0)})
		c2, _ := x.integer("IMAD", []int{x.shrS32(b, 31), a, x.imm(0)})
		corr := x.lin(c1).plus(x.lin(c2))
		if len(corr.terms) == 0 && corr.k == 0 {
			continue
		}
		matches := corr.k == 0
		for _, ct := range corr.terms {
			found := false
			for _, lt := range l.terms {
				if lt.atom == ct.atom && lt.coef == ct.coef {
					found = true
					break
				}
			}
			if !found {
				matches = false
				break
			}
		}
		if matches {
			madS := x.add("mad64.s32", 2, a, b, mn.args[2])
			x.part(madS, 0)
			reduced := l.addTerm(t.atom, ^uint32(0)).plus(corr.scale(^uint32(0))).addTerm(x.part(madS, 1), 1)
			return x.node(reduced)
		}
	}
	var buf [8]int
	var args []int
	if len(l.terms)+1 <= len(buf) {
		args = buf[:0]
	} else {
		args = make([]int, 0, len(l.terms)+1)
	}
	for _, t := range l.terms {
		args = append(args, x.add("term", 0, x.imm(uint64(t.coef)), t.atom))
	}
	args = append(args, x.imm(uint64(l.k)))
	return x.add("lin", len(l.terms), args...)
}

// demand returns a value whose low n bits equal v's, simplified by
// discarding what the other bits depend on: PRMT bytes and AND masks
// above bit n.
func (x *blockExec) demand(v int, n int) int {
	g := x.fx.g
	v = g.resolve(v)
	nd := g.nodes[v]
	low := uint32(1)<<n - 1
	if n >= 32 {
		low = ^uint32(0)
	}
	switch {
	case nd.label == "shr.s32" && len(nd.args) == 2 && isImm(g, g.resolve(nd.args[1])):
		if r := x.immVal(nd.args[1]); r < 32 && n+int(r) <= 32 {
			return x.demand(x.shr(nd.args[0], r), n)
		}
	case nd.label == "PRMT" && len(nd.args) == 3 && isImm(g, g.resolve(nd.args[1])):
		sel := x.immVal(nd.args[1])
		bytes := (n + 7) / 8
		var out uint32
		usesA, usesB, identity := false, false, true
		for k := range bytes {
			nib := sel >> (4 * k) & 0xf
			out |= nib << (4 * k)
			usesA = usesA || nib&7 < 4
			usesB = usesB || nib&7 >= 4
			identity = identity && nib == uint32(k)
		}
		a0, a2 := g.resolve(nd.args[0]), g.resolve(nd.args[2])
		if identity {
			return x.demand(a0, n)
		}
		if in := g.nodes[a0]; !usesB && in.label == "PRMT" && len(in.args) == 3 && isImm(g, g.resolve(in.args[1])) {
			// Bytes of a PRMT's bytes: compose the selectors.
			inner := x.immVal(in.args[1])
			var sel uint32
			ok := true
			for k := range bytes {
				nib := inner >> (4 * (out >> (4 * k) & 7)) & 0xf
				ok = ok && out>>(4*k)&8 == 0 && nib < 8
				sel |= nib << (4 * k)
			}
			if ok {
				return x.demand(x.add("PRMT", 0, in.args[0], x.imm(uint64(sel)), in.args[2]), n)
			}
		}
		a, b := a0, a2
		if !usesA && usesB {
			// Only B's bytes: select them from A instead.
			var sel uint32
			for k := range bytes {
				sel |= (out>>(4*k)&0xf - 4) << (4 * k)
			}
			return x.demand(x.add("PRMT", 0, b, x.imm(uint64(sel)), x.imm(0)), n)
		}
		if !usesA {
			a = x.imm(0)
		}
		if !usesB {
			b = x.imm(0)
		}
		if bytes == 4 {
			if out == sel && a == a0 && b == a2 {
				return v
			}
			return x.add("PRMT", 0, a, x.imm(uint64(out)), b)
		}
		return x.add(fmt.Sprintf("PRMT.low%d", bytes*8), 0, a, x.imm(uint64(out)), b)
	case nd.label == "LOP3.LUT" && len(nd.args) >= 4 && isImm(g, g.resolve(nd.args[1])) && isImm(g, g.resolve(nd.args[3])):
		m, lut := x.immVal(nd.args[1]), x.immVal(nd.args[3])
		switch {
		case lut == 0xc0 && m&low == low: // a & m
			return x.demand(nd.args[0], n)
		case lut == 0xc0 && len(nd.args) == 5 && g.nodes[g.resolve(nd.args[2])].label == "imm:0x0":
			// Only the low n bits are read. If the mask clears only low
			// bits of those, it is a shift; otherwise drop the rest of
			// it, as a mask written for n bits has none.
			if r := x.and(nd.args[0], m&low|^low); g.nodes[r].label != "LOP3.LUT" {
				return x.demand(r, n)
			}
			if r := x.and(nd.args[0], m&low); r != v {
				return x.demand(r, n)
			}
		case lut == 0xfc && m&low == 0: // a | m
			return x.demand(nd.args[0], n)
		}
	case nd.label == "or" && len(nd.args) == 2:
		if g.nonZeroBits(nd.args[1], 24)&low == 0 {
			return x.demand(nd.args[0], n)
		}
		if g.nonZeroBits(nd.args[0], 24)&low == 0 {
			return x.demand(nd.args[1], n)
		}
	}
	return v
}

func isImm(g *graph, v int) bool { return strings.HasPrefix(g.nodes[v].label, "imm:") }

// shift returns the shift amount immediate v holds, if it is one below 32.
func (x *blockExec) shift(v int) (uint32, bool) {
	if !strings.HasPrefix(x.fx.g.nodes[v].label, "imm:") {
		return 0, false
	}
	s := x.immVal(v)
	return s, s < 32
}

// integer computes an integer instruction's value in canonical form, or
// reports false to leave it as written. label is the canonical opcode,
// args its sources. Instructions that also write a carry are left alone,
// since the carry depends on how the sum was grouped.
func (x *blockExec) integer(label string, args []int) (int, bool) {
	switch label {
	case "IADD", "VIADD":
		if len(args) != 2 {
			return 0, false
		}
		return x.node(x.lin(args[0]).plus(x.lin(args[1]))), true
	case "IADD3":
		if len(args) != 3 {
			return 0, false
		}
		return x.node(x.lin(args[0]).plus(x.lin(args[1])).plus(x.lin(args[2]))), true
	case "VIADDMNMX", "VIADDMNMX.U32":
		if len(args) != 4 {
			return 0, false
		}
		sum := x.node(x.lin(args[0]).plus(x.lin(args[1])))
		mnmx := "IMNMX" + strings.TrimPrefix(label, "VIADDMNMX")
		return x.add(mnmx, 2, sum, args[2], args[3]), true
	case "IMAD", "IMAD.SHL.U32", "IMAD.IADD", "IMAD.U32", "IMAD.MOV", "IMAD.MOV.U32":
		if len(args) != 3 {
			return 0, false
		}
		a, b, c := x.lin(args[0]), x.lin(args[1]), x.lin(args[2])
		if k, ok := a.constant(); ok {
			return x.node(b.scale(k).plus(c)), true
		}
		if k, ok := b.constant(); ok {
			return x.node(a.scale(k).plus(c)), true
		}
		return x.node(x.lin(x.add("mul.lo", 2, args[0], args[1])).plus(c)), true
	case "IMAD.HI", "IMAD.HI.U32":
		if len(args) != 3 {
			return 0, false
		}
		c64 := args[2]
		if isImm(x.fx.g, c64) {
			c64 = x.vec([]int{c64, x.imm(0)})
		}
		madLabel := "mad64.s32"
		if label == "IMAD.HI.U32" {
			madLabel = "mad64.u32"
		}
		mad := x.add(madLabel, 2, args[0], args[1], c64)
		x.part(mad, 0)
		return x.part(mad, 1), true
	case "IADD.X":
		if len(args) != 3 {
			return 0, false
		}
		return x.addx(args[:2], args[2]), true
	case "IADD3.X":
		// IADD3.X d, a, b, c, cin, cin2: a + b + c + cin + cin2.
		if len(args) != 5 {
			return 0, false
		}
		if x.fx.g.nodes[args[4]].label == "false" {
			return x.addx(args[:3], args[3]), true
		}
		if v, ok := x.add64Three(args[:3], args[3], args[4]); ok {
			return v, true
		}
		return 0, false
	case "IMAD.X":
		// IMAD.X d, a, b, c, cin: a*b + c + cin.
		if len(args) != 4 {
			return 0, false
		}
		a, b := x.lin(args[0]), x.lin(args[1])
		var p []int
		switch ka, aok := a.constant(); {
		case aok && ka == 0:
		case aok && ka == 1:
			p = []int{args[1]}
		default:
			switch kb, bok := b.constant(); {
			case bok && kb == 0:
			case bok && kb == 1:
				p = []int{args[0]}
			default:
				return 0, false
			}
		}
		return x.addx(append(p, args[2]), args[3]), true
	case "LEA":
		if len(args) != 3 {
			return 0, false
		}
		s, ok := x.shift(args[2])
		if !ok {
			return 0, false
		}
		return x.node(x.lin(args[0]).scale(1 << s).plus(x.lin(args[1]))), true
	case "LEA.HI":
		// LEA.HI d, a, b, c, s: b + ({c, a} << s) >> 32.
		if len(args) != 4 {
			return 0, false
		}
		s, ok := x.shift(args[3])
		if !ok || s == 0 {
			return 0, false
		}
		hi := x.lin(x.shr(args[0], 32-s))
		return x.node(hi.plus(x.lin(args[1])).plus(x.lin(args[2]).scale(1 << s))), true
	case "LEA.HI.SX32":
		if len(args) != 3 {
			return 0, false
		}
		s, ok := x.shift(args[2])
		if !ok || s == 0 {
			return 0, false
		}
		hi := x.lin(x.shrS32(args[0], 32-s))
		return x.node(hi.plus(x.lin(args[1]))), true
	case "LEA.HI.X":
		if len(args) != 5 {
			return 0, false
		}
		s, ok := x.shift(args[3])
		if !ok {
			return 0, false
		}
		if x.fx.g.nodes[args[4]].label == "part:1000" {
			l := x.fx.g.nodes[x.fx.g.nodes[args[4]].args[0]]
			if l.label == "LEA" && len(l.args) == 3 && l.args[0] == args[0] && l.args[2] == args[3] {
				return x.part(x.shlAdd64(args[0], args[2], s, l.args[1], args[1]), 1), true
			}
		}
		if x.fx.g.nodes[args[4]].label == "false" && s > 0 {
			hi := x.lin(x.shr(args[0], 32-s))
			return x.node(hi.plus(x.lin(args[1])).plus(x.lin(args[2]).scale(1 << s))), true
		}
	case "LEA.HI.X.SX32":
		if len(args) != 4 {
			return 0, false
		}
		s, ok := x.shift(args[2])
		if !ok {
			return 0, false
		}
		if x.fx.g.nodes[args[3]].label == "part:1000" {
			l := x.fx.g.nodes[x.fx.g.nodes[args[3]].args[0]]
			if l.label == "LEA" && len(l.args) == 3 && l.args[0] == args[0] && l.args[2] == args[2] {
				return x.part(x.shlAdd64(args[0], x.shrS32(args[0], 31), s, l.args[1], args[1]), 1), true
			}
		}
		if s == 1 {
			// For every 32-bit signed a, (sext64(a) << 1) >> 32 is shr.s32(a, 31).
			return x.addx([]int{x.shrS32(args[0], 31), args[1]}, args[3]), true
		}
	case "LOP3.LUT":
		// LOP3.LUT d, a, b, c, lut, p with one register input and the
		// rest constants is often a mask: (R8 & 0x3e) written with
		// lut 0xe2 and c = RZ.
		if len(args) != 5 || !isImm(x.fx.g, args[3]) || x.fx.g.nodes[args[4]].label != "false" {
			return 0, false
		}
		lut := x.immVal(args[3])
		if isImm(x.fx.g, args[0]) && isImm(x.fx.g, args[1]) && isImm(x.fx.g, args[2]) {
			return x.imm(uint64(evalLOP3(x.immVal(args[0]), x.immVal(args[1]), x.immVal(args[2]), lut))), true
		}
		if v, k, ok := x.mask(args[:3], lut); ok {
			return x.and(v, k), true
		}
		if u, w, ok := x.orTerms(args[:3], lut); ok {
			return x.or(u, w), true
		}
		if v, ok := x.lop3SplitMask(args[:3], lut); ok {
			return v, true
		}
		return 0, false
	case "SHF.L.U32", "SHF.L.W.U32":
		if len(args) != 3 || x.fx.g.nodes[args[2]].label != "imm:0x0" {
			return 0, false
		}
		s, ok := x.shift(args[1])
		if !ok {
			return 0, false
		}
		return x.node(x.lin(args[0]).scale(1 << s)), true
	case "SHF.R.U32.HI", "SHF.R.S32.HI":
		if len(args) != 3 || x.fx.g.nodes[args[0]].label != "imm:0x0" {
			return 0, false
		}
		s, ok := x.shift(args[1])
		if !ok {
			return 0, false
		}
		if s == 0 {
			return args[2], true
		}
		if label == "SHF.R.S32.HI" {
			return x.shrS32(args[2], s), true
		}
		return x.shr(args[2], s), true
	case "PRMT":
		if len(args) != 3 || !isImm(x.fx.g, args[1]) {
			return 0, false
		}
		return x.prmtVal(args[0], x.immVal(args[1]), args[2])
	}
	return 0, false
}

func evalPRMT(a, sel, b uint32) uint32 {
	var out uint32
	for k := range 4 {
		nib := (sel >> (4 * k)) & 0xf
		idx := nib & 7
		var bv uint32
		if idx < 4 {
			bv = (a >> (8 * idx)) & 0xff
		} else {
			bv = (b >> (8 * (idx - 4))) & 0xff
		}
		if nib&8 != 0 {
			if bv&0x80 != 0 {
				bv = 0xff
			} else {
				bv = 0
			}
		}
		out |= bv << (8 * k)
	}
	return out
}

func (x *blockExec) prmtVal(a int, sel uint32, b int) (int, bool) {
	g := x.fx.g
	a, b = g.resolve(a), g.resolve(b)
	if isImm(g, a) && isImm(g, b) {
		return x.imm(uint64(evalPRMT(x.immVal(a), sel, x.immVal(b)))), true
	}
	ab := g.nonZeroBits(a, 24)
	bb := g.nonZeroBits(b, 24)
	var byteZero [4]bool
	var byteIdentA [4]bool
	for k := range 4 {
		nib := (sel >> (4 * k)) & 0xf
		var sb uint32
		if nib&7 < 4 {
			sb = (ab >> (8 * (nib & 3))) & 0xff
		} else {
			sb = (bb >> (8 * ((nib & 7) - 4))) & 0xff
		}
		if nib&8 != 0 {
			if sb&0x80 == 0 {
				sb = 0
			} else {
				sb = 0xff
			}
		}
		byteZero[k] = sb == 0
		byteIdentA[k] = (nib == uint32(k)) || (sb == 0 && ((ab>>(8*k))&0xff) == 0)
	}
	if byteIdentA[0] && byteIdentA[1] && byteIdentA[2] && byteIdentA[3] {
		return a, true
	}
	if byteIdentA[0] && byteIdentA[1] && byteZero[2] && byteZero[3] {
		return x.and(a, 0xffff), true
	}
	if byteIdentA[0] && byteZero[1] && byteZero[2] && byteZero[3] {
		return x.and(a, 0xff), true
	}
	return 0, false
}

// mask reports whether the three-input function lut of ins, all
// immediates but one, v, is v & k: each bit of the result either is 0 or
// is v's bit.
func (x *blockExec) mask(ins []int, lut uint32) (v int, k uint32, ok bool) {
	v = -1
	var consts [3]uint32
	for i, a := range ins {
		if isImm(x.fx.g, a) {
			consts[i] = x.immVal(a)
			continue
		}
		if v >= 0 {
			return 0, 0, false
		}
		v = i
	}
	if v < 0 {
		return 0, 0, false
	}
	for bit := range 32 {
		var f [2]uint32
		for vb := range uint32(2) {
			idx := 0
			for i := range 3 {
				b := consts[i] >> bit & 1
				if i == v {
					b = vb
				}
				idx |= int(b) << (2 - i)
			}
			f[vb] = lut >> idx & 1
		}
		switch f {
		case [2]uint32{0, 0}:
		case [2]uint32{0, 1}:
			k |= 1 << bit
		default:
			return 0, 0, false
		}
	}
	return ins[v], k, true
}

func evalLOP3(a, b, c, lut uint32) uint32 {
	var out uint32
	for bit := range 32 {
		idx := ((a >> bit & 1) << 2) | ((b >> bit & 1) << 1) | (c >> bit & 1)
		if lut>>idx&1 != 0 {
			out |= 1 << bit
		}
	}
	return out
}

// lop3SplitMask decomposes LOP3.LUT(in0, in1, in2, lut) when an immediate
// mask M partitions the 32 bits into two pure OR/identity/constant slices,
// such as bit-field insert (u & ~M) | (w & M) or masked OR u | (w & M).
func (x *blockExec) lop3SplitMask(ins []int, lut uint32) (int, bool) {
	g := x.fx.g
	mIdx := -1
	var M uint32
	for i, a := range ins {
		a = g.resolve(a)
		if isImm(g, a) {
			v := x.immVal(a)
			if v != 0 && v != ^uint32(0) {
				mIdx = i
				M = v
				break
			}
		}
	}
	if mIdx < 0 {
		return 0, false
	}
	var idx [2]int
	n := 0
	for i := range 3 {
		if i != mIdx {
			idx[n] = i
			n++
		}
	}
	u, w := g.resolve(ins[idx[0]]), g.resolve(ins[idx[1]])
	eval2 := func(mb uint32) uint32 {
		var tbl uint32
		for ub := range uint32(2) {
			for wb := range uint32(2) {
				var b [3]uint32
				b[mIdx] = mb
				b[idx[0]] = ub
				b[idx[1]] = wb
				t := (b[0] << 2) | (b[1] << 1) | b[2]
				if lut>>t&1 != 0 {
					tbl |= 1 << (2*ub + wb)
				}
			}
		}
		return tbl
	}
	valid := func(tbl uint32) bool {
		switch tbl {
		case 0x0, 0xf, 0xc, 0xa, 0xe:
			return true
		}
		return false
	}
	t0, t1 := eval2(0), eval2(1)
	if !valid(t0) || !valid(t1) {
		return 0, false
	}
	switch {
	case t1 == 0xe && t0 == 0xc:
		return x.or(u, x.and(w, M)), true
	case t1 == 0xc && t0 == 0xe:
		return x.or(u, x.and(w, ^M)), true
	case t1 == 0xe && t0 == 0xa:
		return x.or(w, x.and(u, M)), true
	case t1 == 0xa && t0 == 0xe:
		return x.or(w, x.and(u, ^M)), true
	}
	sliceVal := func(tbl, mask uint32) int {
		switch tbl {
		case 0x0:
			return x.imm(0)
		case 0xf:
			return x.imm(uint64(mask))
		case 0xc:
			return x.and(u, mask)
		case 0xa:
			return x.and(w, mask)
		default:
			return x.or(x.and(u, mask), x.and(w, mask))
		}
	}
	return x.or(sliceVal(t1, M), sliceVal(t0, ^M)), true
}

// orTerms reports whether lut of ins, with at least one zero input, computes
// the bitwise OR of the other two inputs.
func (x *blockExec) orTerms(ins []int, lut uint32) (u, w int, ok bool) {
	z := -1
	for i, a := range ins {
		if x.fx.g.nodes[a].label == "imm:0x0" {
			z = i
			break
		}
	}
	if z < 0 {
		return 0, 0, false
	}
	var idx [2]int
	n := 0
	for i := range 3 {
		if i != z {
			idx[n] = i
			n++
		}
	}
	for ub := range uint32(2) {
		for wb := range uint32(2) {
			var bits [3]uint32
			bits[idx[0]] = ub
			bits[idx[1]] = wb
			t := (bits[0] << 2) | (bits[1] << 1) | bits[2]
			if (lut >> t & 1) != (ub | wb) {
				return 0, 0, false
			}
		}
	}
	return ins[idx[0]], ins[idx[1]], true
}

// or returns u | w in canonical form: u + w when their possible 1-bits are
// disjoint, or a commutative or node otherwise.
func (x *blockExec) or(u, w int) int {
	g := x.fx.g
	u, w = g.resolve(u), g.resolve(w)
	if g.nodes[u].label == "imm:0x0" {
		return w
	}
	if g.nodes[w].label == "imm:0x0" || u == w {
		return u
	}
	if isImm(g, u) && isImm(g, w) {
		return x.imm(uint64(x.immVal(u) | x.immVal(w)))
	}
	if g.nonZeroBits(u, 24)&g.nonZeroBits(w, 24) == 0 {
		return x.node(x.lin(u).plus(x.lin(w)))
	}
	if isImm(g, u) {
		u, w = w, u
	}
	if isImm(g, w) {
		if nu := g.nodes[u]; nu.label == "or" && len(nu.args) == 2 {
			a0, a1 := g.resolve(nu.args[0]), g.resolve(nu.args[1])
			if isImm(g, a1) {
				return x.or(a0, x.imm(uint64(x.immVal(a1)|x.immVal(w))))
			}
			if isImm(g, a0) {
				return x.or(a1, x.imm(uint64(x.immVal(a0)|x.immVal(w))))
			}
		}
	}
	return x.add("or", 2, u, w)
}

func (x *blockExec) selVal(cond, t, f int) int {
	g := x.fx.g
	cond, t, f = g.resolve(cond), g.resolve(t), g.resolve(f)
	switch g.nodes[cond].label {
	case "true":
		return t
	case "false":
		return f
	}
	if t == f {
		return t
	}
	return x.add("sel", 0, cond, t, f)
}

// specializeLOP3 restricts lut to the bit positions in k by fixing any input
// whose bits on k are all 0 or all 1.
func (x *blockExec) specializeLOP3(ins [3]int, lut, k uint32) ([3]int, uint32, bool) {
	g := x.fx.g
	changed := false
	for j := range 3 {
		ins[j] = g.resolve(ins[j])
		bitMask := uint32(1) << (2 - j)
		switch {
		case g.nonZeroBits(ins[j], 24)&k == 0:
			var nl uint32
			for idx := range uint32(8) {
				src := idx &^ bitMask
				if lut>>src&1 != 0 {
					nl |= 1 << idx
				}
			}
			if ins[j] != x.imm(0) || nl != lut {
				ins[j] = x.imm(0)
				lut = nl
				changed = true
			}
		case isImm(g, ins[j]) && x.immVal(ins[j])&k == k:
			var nl uint32
			for idx := range uint32(8) {
				src := idx | bitMask
				if lut>>src&1 != 0 {
					nl |= 1 << idx
				}
			}
			ins[j] = x.imm(0)
			lut = nl
			changed = true
		}
	}
	return ins, lut, changed
}

// and returns v & k in canonical form, as LOP3.LUT v, k, RZ, 0xc0.
// A mask of a multiple of 2^s moves inside it, (t << s) & k being
// (t & k >> s) << s, and masks of masks, bitwise ORs, P2Rs and sels combine.
func (x *blockExec) and(v int, k uint32) int {
	g := x.fx.g
	v = g.resolve(v)
	switch k {
	case 0:
		return x.imm(0)
	case ^uint32(0):
		return v
	}
	if isImm(g, v) {
		return x.imm(uint64(x.immVal(v) & k))
	}
	nz := g.nonZeroBits(v, 24)
	if nz&k == 0 {
		return x.imm(0)
	}
	if nz&^k == 0 {
		return v
	}
	k &= nz
	key := uint64(uint32(v))<<32 | uint64(k)
	if r, ok := g.andMemo[key]; ok {
		return r
	}
	res := x.andUncached(v, k)
	g.andMemo[key] = res
	return res
}

func bitRuns(m uint32) []uint32 {
	if m == 0 || m == ^uint32(0) {
		return nil
	}
	var runs []uint32
	for m != 0 {
		j := bits.TrailingZeros32(m)
		shifted := m >> j
		ones := bits.TrailingZeros32(^shifted)
		var run uint32
		if ones >= 32 {
			run = ^uint32(0)
		} else {
			run = ((uint32(1) << ones) - 1) << j
		}
		runs = append(runs, run)
		m &^= run
	}
	return runs
}

func (x *blockExec) termBits(t linTerm) uint32 {
	ab := x.fx.g.nonZeroBits(t.atom, 24)
	if t.coef == 0 || ab == 0 {
		return 0
	}
	if t.coef&(t.coef-1) == 0 {
		return ab << bits.TrailingZeros32(t.coef)
	}
	tz := bits.TrailingZeros32(t.coef) + bits.TrailingZeros32(ab)
	if tz >= 32 {
		return 0
	}
	return ^uint32(0) << tz
}

func (x *blockExec) disjointLin(l linear) bool {
	if len(l.terms) == 0 || (len(l.terms) == 1 && l.k == 0) {
		return false
	}
	used := l.k
	for _, t := range l.terms {
		tb := x.termBits(t)
		if used&tb != 0 {
			return false
		}
		used |= tb
	}
	return true
}

func (x *blockExec) andUncached(v int, k uint32) int {
	g := x.fx.g
	l := x.lin(v)
	if c, ok := l.single(); ok && l.k == 0 && c.coef&(c.coef-1) == 0 && c.coef > 1 {
		s := bits.TrailingZeros32(c.coef)
		return x.node(x.lin(x.and(c.atom, k>>s)).scale(c.coef))
	}
	if x.disjointLin(l) {
		out := linear{k: l.k & k}
		for _, t := range l.terms {
			tv := x.node(linear{terms: []linTerm{t}})
			out = out.plus(x.lin(x.and(tv, k)))
		}
		return x.node(out)
	}
	if (len(l.terms) > 1 || l.k != 0) && k != 0 && (k&(k+1) == 0 || k&(k-1) == 0) && bits.Len32(k) < 32 {
		nbits := bits.Len32(k)
		lowMask := (uint32(1) << nbits) - 1
		out := linear{k: l.k & lowMask}
		for _, t := range l.terms {
			tz := bits.TrailingZeros32(t.coef)
			if tz >= nbits {
				continue
			}
			out = out.addTerm(x.demand(t.atom, nbits-tz), t.coef)
		}
		if dNode := g.resolve(x.node(out)); dNode != v {
			return x.and(dNode, k)
		}
	}
	n := g.nodes[v]
	switch {
	case n.label == "PRMT" && len(n.args) == 3 && isImm(g, g.resolve(n.args[1])) && (bits.Len32(k)+7)/8 < 4:
		if d := g.resolve(x.demand(v, bits.Len32(k))); d != v {
			return x.and(d, k)
		}
	case n.label == "or" && len(n.args) == 2:
		return x.or(x.and(n.args[0], k), x.and(n.args[1], k))
	case n.label == "P2R" && len(n.args) == 9 && isImm(g, g.resolve(n.args[1])):
		m := x.immVal(n.args[1]) & 0x7f
		switch {
		case k&m == 0:
			return x.and(n.args[0], k)
		case k&(k-1) == 0:
			b := bits.TrailingZeros32(k)
			return x.selVal(n.args[2+b], x.imm(uint64(k)), x.imm(0))
		case k&^m == 0 && (g.nodes[g.resolve(n.args[0])].label != "imm:0x0" || m != k):
			args := make([]int, 9)
			args[0] = x.imm(0)
			args[1] = x.imm(uint64(k))
			for i := range 7 {
				if k>>i&1 != 0 {
					args[2+i] = g.resolve(n.args[2+i])
				} else {
					args[2+i] = x.leaf("false")
				}
			}
			return x.add("P2R", 0, args...)
		}
	case n.label == "assume" && len(n.args) == 2:
		inner := g.resolve(n.args[0])
		mi := g.resolve(x.and(inner, k))
		rawInner := g.resolve(x.add("LOP3.LUT", 0, inner, x.imm(uint64(k)), x.imm(0), x.imm(0xc0), x.leaf("false")))
		if mi != rawInner {
			return x.add("assume", 0, mi, g.resolve(n.args[1]))
		}
	case strings.HasPrefix(n.label, "phi:") && len(n.args) >= 2 && len(n.args) <= 8 && (g.once(v) || k&(k-1) == 0):
		key := uint64(uint32(v))<<32 | uint64(k)
		if prev, ok := g.phiAndMemo[key]; ok {
			return g.resolve(prev)
		}
		p := g.fresh(x.fx.side, x.pc, n.label)
		g.andMemo[key] = p
		masked := make([]int, len(n.args))
		allSimplified := true
		for j, a := range n.args {
			aj := g.resolve(a)
			if aj == v {
				masked[j] = p
				continue
			}
			mj := g.resolve(x.and(aj, k))
			raw := g.resolve(x.add("LOP3.LUT", 0, aj, x.imm(uint64(k)), x.imm(0), x.imm(0xc0), x.leaf("false")))
			if mj == raw || g.hasUndef(mj, 6) {
				allSimplified = false
				break
			}
			masked[j] = mj
		}
		if allSimplified {
			g.phiAndMemo[key] = p
			if only, ok := g.trivialPhi(p, masked); ok {
				g.setAlias(p, only)
				return only
			}
			g.nodes[p].args = masked
			g.edges[p] = g.edges[v]
			return p
		}
		delete(g.andMemo, key)
		g.nodes[p].label = "nop"
	case n.label == "sel" && len(n.args) == 3:
		a1, a2 := g.resolve(n.args[1]), g.resolve(n.args[2])
		t1 := x.and(a1, k)
		f1 := x.and(a2, k)
		rawT := x.add("LOP3.LUT", 0, a1, x.imm(uint64(k)), x.imm(0), x.imm(0xc0), x.leaf("false"))
		rawF := x.add("LOP3.LUT", 0, a2, x.imm(uint64(k)), x.imm(0), x.imm(0xc0), x.leaf("false"))
		if g.resolve(t1) != g.resolve(rawT) || g.resolve(f1) != g.resolve(rawF) {
			return x.selVal(n.args[0], t1, f1)
		}
	case n.label == "LOP3.LUT" && len(n.args) == 5 && isImm(g, g.resolve(n.args[3])) && g.nodes[g.resolve(n.args[4])].label == "false":
		if g.nodes[g.resolve(n.args[2])].label == "imm:0x0" && isImm(g, g.resolve(n.args[1])) && x.immVal(n.args[3]) == 0xc0 {
			return x.and(n.args[0], k&x.immVal(n.args[1]))
		}
		ins := [3]int{g.resolve(n.args[0]), g.resolve(n.args[1]), g.resolve(n.args[2])}
		ins2, lut2, changed := x.specializeLOP3(ins, x.immVal(n.args[3]), k)
		switch lut2 {
		case 0x00:
			return x.imm(0)
		case 0xff:
			return x.imm(uint64(k))
		case 0xf0:
			return x.and(ins2[0], k)
		case 0xcc:
			return x.and(ins2[1], k)
		case 0xaa:
			return x.and(ins2[2], k)
		}
		if u, w, ok := x.orTerms(ins2[:], lut2); ok {
			return x.or(x.and(u, k), x.and(w, k))
		}
		if v2, k2, ok := x.mask(ins2[:], lut2); ok {
			return x.and(v2, k&k2)
		}
		if changed {
			lop := x.add("LOP3.LUT", 0, ins2[0], ins2[1], ins2[2], x.imm(uint64(lut2)), x.leaf("false"))
			return x.add("LOP3.LUT", 0, lop, x.imm(uint64(k)), x.imm(0), x.imm(0xc0), x.leaf("false"))
		}
	}
	t, s := v, uint32(0)
	if n.label == "shr.u32" && isImm(g, g.resolve(n.args[1])) {
		t, s = g.resolve(n.args[0]), x.immVal(n.args[1])
	}
	full := ^uint32(0) >> s
	if k&full == full {
		return v
	}
	if j := uint32(bits.TrailingZeros32(k & full)); k&full == full&^(1<<j-1) {
		return x.node(x.lin(x.shr(t, s+j)).scale(1 << j))
	}
	if s > 0 {
		maskT := (k & full) << s
		a := x.and(t, maskT)
		raw := x.add("LOP3.LUT", 0, t, x.imm(uint64(maskT)), x.imm(0), x.imm(0xc0), x.leaf("false"))
		if g.resolve(a) != g.resolve(raw) {
			return x.shr(a, s)
		}
	}
	return x.add("LOP3.LUT", 0, v, x.imm(uint64(k)), x.imm(0), x.imm(0xc0), x.leaf("false"))
}

// shr returns v >> s, logical, with shifts of shifts and power-of-two
// products combined.
func (x *blockExec) shr(v int, s uint32) int {
	g := x.fx.g
	v = g.resolve(v)
	n := g.nodes[v]
	switch {
	case s == 0:
		return v
	case s >= 32:
		return x.imm(0)
	case isImm(g, v):
		return x.imm(uint64(x.immVal(v) >> s))
	case g.nonZeroBits(v, 24)>>s == 0:
		return x.imm(0)
	case n.label == "shr.u32" && isImm(g, g.resolve(n.args[1])):
		return x.shr(n.args[0], x.immVal(n.args[1])+s)
	case n.label == "LOP3.LUT" && len(n.args) == 5 && g.nodes[g.resolve(n.args[2])].label == "imm:0x0" &&
		isImm(g, g.resolve(n.args[1])) && isImm(g, g.resolve(n.args[3])) && x.immVal(n.args[3]) == 0xc0:
		return x.and(x.shr(n.args[0], s), x.immVal(n.args[1])>>s)
	}
	l := x.lin(v)
	if len(l.terms) >= 1 {
		sh := 32
		if l.k != 0 {
			sh = bits.TrailingZeros32(l.k)
		}
		for _, t := range l.terms {
			sh = min(sh, bits.TrailingZeros32(t.coef))
		}
		if sh > 0 && sh < 32 {
			div := linear{k: l.k >> sh, terms: make([]linTerm, len(l.terms))}
			for i, t := range l.terms {
				div.terms[i] = linTerm{t.atom, t.coef >> sh}
			}
			u := x.node(div)
			if s >= uint32(sh) {
				return x.and(x.shr(u, s-uint32(sh)), (uint32(1)<<(32-s))-1)
			}
			return x.node(x.lin(x.and(u, (uint32(1)<<(32-uint32(sh)))-1)).scale(1 << (uint32(sh) - s)))
		}
	}
	return x.add("shr.u32", 0, v, x.imm(uint64(s)))
}

// shrS32 returns int32(v) >> s in canonical form, combining consecutive
// arithmetic right shifts.
func (x *blockExec) shrS32(v int, s uint32) int {
	g := x.fx.g
	v = g.resolve(v)
	if s == 0 {
		return v
	}
	if s > 31 {
		s = 31
	}
	if isImm(g, v) {
		return x.imm(uint64(uint32(int32(x.immVal(v)) >> s)))
	}
	if n := g.nodes[v]; n.label == "shr.s32" && len(n.args) == 2 && isImm(g, g.resolve(n.args[1])) {
		return x.shrS32(n.args[0], min(31, x.immVal(n.args[1])+s))
	}
	return x.add("shr.s32", 0, v, x.imm(uint64(s)))
}

// addx returns the high word of a multi-word add: the sum of addends,
// which commute, and the carry cin. Zero addends are dropped.
func (x *blockExec) addx(addends []int, cin int) int {
	g := x.fx.g
	cin = g.resolve(cin)
	var args []int
	for _, a := range addends {
		a = g.resolve(a)
		if g.nodes[a].label != "imm:0x0" {
			args = append(args, a)
		}
	}
	if g.nodes[cin].label == "false" {
		var sum linear
		for _, a := range args {
			sum = sum.plus(x.lin(a))
		}
		return x.node(sum)
	}
	if g.nodes[cin].label == "part:1000" {
		lowOp := g.nodes[g.resolve(g.nodes[cin].args[0])]
		if lowOp.label == "IADD3" && len(lowOp.args) == 3 {
			var lowArgs []int
			for _, a := range lowOp.args {
				a = g.resolve(a)
				if g.nodes[a].label != "imm:0x0" {
					lowArgs = append(lowArgs, a)
				}
			}
			switch len(lowArgs) {
			case 0, 1:
				var sum linear
				for _, a := range args {
					sum = sum.plus(x.lin(a))
				}
				return x.node(sum)
			case 2:
				l0, l1 := lowArgs[0], lowArgs[1]
				if len(args) == 1 || len(args) == 2 {
					for idx, hi := range args {
						sn := g.nodes[hi]
						if sn.label != "SHF.L.U64.HI" || len(sn.args) != 3 {
							continue
						}
						n, ok := x.shift(g.resolve(sn.args[1]))
						if !ok {
							continue
						}
						bhi := x.imm(0)
						if len(args) == 2 {
							bhi = args[1-idx]
						}
						aShl := g.resolve(x.node(x.lin(sn.args[0]).scale(1 << n)))
						if l0 == aShl {
							return x.part(x.shlAdd64(sn.args[0], sn.args[2], n, l1, bhi), 1)
						}
						if l1 == aShl {
							return x.part(x.shlAdd64(sn.args[0], sn.args[2], n, l0, bhi), 1)
						}
					}
				}
				var hiLin linear
				for _, a := range args {
					hiLin = hiLin.plus(x.lin(a))
				}
				zVec := g.resolve(x.vec([]int{x.imm(0), x.imm(0)}))
				for _, t := range hiLin.terms {
					if t.coef != 1 {
						continue
					}
					p1 := g.nodes[g.resolve(t.atom)]
					if p1.label != "part:1" {
						continue
					}
					M := g.resolve(p1.args[0])
					mn := g.nodes[M]
					if mn.label != "mad64.u32" && mn.label != "mad64.s32" {
						continue
					}
					mLow := g.resolve(x.part(M, 0))
					x0 := -1
					if l0 == mLow {
						x0 = l1
					} else if l1 == mLow {
						x0 = l0
					}
					if x0 < 0 {
						continue
					}
					rest := hiLin.addTerm(t.atom, ^uint32(0))
					if g.resolve(mn.args[2]) != zVec {
						w0 := x.vec([]int{x0, x.node(rest)})
						return x.part(x.add64Words([]int{M, w0}), 1)
					}
					sx := g.resolve(x.shrS32(x0, 31))
					hasSX := false
					for _, rt := range rest.terms {
						if rt.atom == sx && rt.coef == 1 {
							hasSX = true
							break
						}
					}
					if hasSX {
						extra := rest.addTerm(sx, ^uint32(0))
						mad := x.add(mn.label, 2, g.resolve(mn.args[0]), g.resolve(mn.args[1]), x.vec([]int{x0, sx}))
						x.part(mad, 0)
						return x.node(x.lin(x.part(mad, 1)).plus(extra))
					}
					mad := x.add(mn.label, 2, g.resolve(mn.args[0]), g.resolve(mn.args[1]), x.vec([]int{x0, x.node(rest)}))
					x.part(mad, 0)
					return x.part(mad, 1)
				}
			}
		}
	}
	slices.Sort(args)
	return x.add("addx", len(args), append(args, cin)...)
}

func (x *blockExec) add64Words(words []int) int {
	g := x.fx.g
	zVec := g.resolve(x.vec([]int{x.imm(0), x.imm(0)}))
	var flat []int
	var collect func(w, depth int)
	collect = func(w, depth int) {
		w = g.resolve(w)
		if w == zVec {
			return
		}
		if depth > 16 {
			flat = append(flat, w)
			return
		}
		wn := g.nodes[w]
		switch {
		case wn.label == "add64":
			for _, a := range wn.args {
				collect(a, depth+1)
			}
		case (wn.label == "mad64.u32" || wn.label == "mad64.s32") && len(wn.args) == 3 && g.resolve(wn.args[2]) != zVec:
			m0 := x.add(wn.label, 2, g.resolve(wn.args[0]), g.resolve(wn.args[1]), zVec)
			x.part(m0, 0)
			flat = append(flat, m0)
			collect(wn.args[2], depth+1)
		case wn.label == "shlAdd64" && len(wn.args) == 3 && g.resolve(wn.args[2]) != zVec:
			s0 := x.add("shlAdd64", 0, g.resolve(wn.args[0]), g.resolve(wn.args[1]), zVec)
			x.part(s0, 0)
			flat = append(flat, s0)
			collect(wn.args[2], depth+1)
		default:
			flat = append(flat, w)
		}
	}
	for _, w := range words {
		collect(w, 0)
	}
	switch len(flat) {
	case 0:
		return zVec
	case 1:
		return flat[0]
	}
	slices.Sort(flat)
	whole := x.add("add64", len(flat), flat...)
	x.part(whole, 0)
	return whole
}

func (x *blockExec) add64Three(hiArgs []int, cin1, cin2 int) (int, bool) {
	g := x.fx.g
	cin1, cin2 = g.resolve(cin1), g.resolve(cin2)
	if g.nodes[cin1].label != "part:1000" || g.nodes[cin2].label != "part:2000" {
		return 0, false
	}
	op := g.resolve(g.nodes[cin1].args[0])
	if g.resolve(g.nodes[cin2].args[0]) != op {
		return 0, false
	}
	lowOp := g.nodes[op]
	if lowOp.label != "IADD3" || len(lowOp.args) != 3 || len(hiArgs) != 3 {
		return 0, false
	}
	lo := [3]int{g.resolve(lowOp.args[0]), g.resolve(lowOp.args[1]), g.resolve(lowOp.args[2])}
	hi := [3]int{g.resolve(hiArgs[0]), g.resolve(hiArgs[1]), g.resolve(hiArgs[2])}
	usedLo := [3]bool{}
	var words []int
	for i := range 3 {
		matched := -1
		if hn := g.nodes[hi[i]]; hn.label == "part:1" {
			whole := g.resolve(hn.args[0])
			wLo := g.resolve(x.part(whole, 0))
			for j := range 3 {
				if !usedLo[j] && lo[j] == wLo {
					matched = j
					break
				}
			}
		}
		if matched < 0 {
			for j := range 3 {
				if !usedLo[j] && hi[i] == g.resolve(x.shrS32(lo[j], 31)) {
					matched = j
					break
				}
			}
		}
		if matched >= 0 {
			usedLo[matched] = true
			words = append(words, x.vec([]int{lo[matched], hi[i]}))
		} else {
			hi[i] = -1 - hi[i]
		}
	}
	for i := range 3 {
		if hi[i] < 0 {
			h := -1 - hi[i]
			for j := range 3 {
				if !usedLo[j] {
					usedLo[j] = true
					words = append(words, x.vec([]int{lo[j], h}))
					break
				}
			}
		}
	}
	return x.part(x.add64Words(words), 1), true
}

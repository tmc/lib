package sass

import (
	"fmt"
	"strings"
)

// part is register k of a multi-register value: an element of a vector
// built from separate words, or a projection of one result. The low word
// of a 64-bit multiply-add or shift-add is the 32-bit low computation,
// signed or not.
func (x *blockExec) part(v, k int) int {
	g := x.fx.g
	v = g.resolve(v)
	n := g.nodes[v]
	switch {
	case n.label == "vec" && k < len(n.args):
		return g.resolve(n.args[k])
	case k == 0 && (n.label == "mad64.u32" || n.label == "mad64.s32") && len(n.args) == 3:
		low, _ := x.integer("IMAD", []int{g.resolve(n.args[0]), g.resolve(n.args[1]), x.part(n.args[2], 0)})
		g.low[v] = low
		return low
	case k == 0 && n.label == "shlAdd64" && len(n.args) == 3:
		s := g.immVal(n.args[1])
		low := x.node(x.lin(x.part(n.args[0], 0)).scale(1 << s).plus(x.lin(x.part(n.args[2], 0))))
		g.low[v] = low
		return low
	case k == 0 && n.label == "add64" && len(n.args) >= 2:
		var sum linear
		for _, a := range n.args {
			sum = sum.plus(x.lin(x.part(a, 0)))
		}
		low := x.node(sum)
		g.low[v] = low
		return low
	}
	return x.add(fmt.Sprintf("part:%d", k), 0, v)
}

// shlAdd64 returns ({a, h} << s) + {blo, bhi} as a 64-bit value, reducing
// zero- and sign-extended 32-bit inputs to mad64.u32 and mad64.s32.
func (x *blockExec) shlAdd64(a, h int, s uint32, blo, bhi int) int {
	g := x.fx.g
	a, h, blo, bhi = g.resolve(a), g.resolve(h), g.resolve(blo), g.resolve(bhi)
	var whole int
	switch {
	case g.nodes[h].label == "imm:0x0":
		whole = x.add("mad64.u32", 2, a, x.imm(1<<s), x.vec([]int{blo, bhi}))
	case h == g.resolve(x.shrS32(a, 31)):
		whole = x.add("mad64.s32", 2, a, x.imm(1<<s), x.vec([]int{blo, bhi}))
	default:
		if hl := x.lin(h); len(hl.terms) > 1 || hl.k != 0 {
			for _, t := range hl.terms {
				if t.coef != 1 {
					continue
				}
				p1 := g.nodes[g.resolve(t.atom)]
				if p1.label != "part:1" {
					continue
				}
				wholeM := g.resolve(p1.args[0])
				if g.resolve(x.part(wholeM, 0)) == a {
					extra := hl.addTerm(t.atom, ^uint32(0))
					bhi2 := x.node(x.lin(bhi).plus(extra.scale(1 << s)))
					whole = x.add("shlAdd64", 0, wholeM, x.imm(uint64(s)), x.vec([]int{blo, bhi2}))
					x.part(whole, 0)
					return whole
				}
			}
		}
		whole = x.add("shlAdd64", 0, x.vec([]int{a, h}), x.imm(uint64(s)), x.vec([]int{blo, bhi}))
	}
	x.part(whole, 0)
	return whole
}

// vec returns a value held in consecutive registers. The registers of one
// multi-register result are that result, and a 64-bit address formed
// with LEA and LEA.HI.X is the IMAD.WIDE it computes: (ext(a) << s) + base.
func (x *blockExec) vec(parts []int) int {
	g := x.fx.g
	for i, p := range parts {
		parts[i] = g.resolve(p)
	}
	if n := g.nodes[parts[len(parts)-1]]; len(parts) > 1 && n.label == fmt.Sprintf("part:%d", len(parts)-1) {
		whole := g.resolve(n.args[0])
		for k, p := range parts {
			if g.resolve(p) != g.resolve(x.part(whole, k)) {
				whole = -1
				break
			}
		}
		if whole >= 0 {
			return whole
		}
	}
	if len(parts) == 2 {
		if v, ok := x.lea64(parts[0], parts[1]); ok {
			return v
		}
	}
	return x.add("vec", 0, parts...)
}

// lea64 recognizes lo = LEA a, blo, s (writing carry c) and hi =
// LEA.HI.X a, bhi, h, s, c where h is 0 or the sign of a (or
// LEA.HI.X.SX32 a, bhi, s, c). The LEA is found through c, as lo is its
// value in canonical form.
func (x *blockExec) lea64(lo, hi int) (int, bool) {
	g := x.fx.g
	nh := g.nodes[hi]
	c := -1
	switch {
	case nh.label == "SHF.L.U64.HI" && len(nh.args) == 3:
		n, ok := x.shift(g.resolve(nh.args[1]))
		if !ok {
			return 0, false
		}
		if g.resolve(lo) == g.resolve(x.node(x.lin(nh.args[0]).scale(1<<n))) {
			return x.shlAdd64(nh.args[0], nh.args[2], n, x.imm(0), x.imm(0)), true
		}
		return 0, false
	case nh.label == "LEA.HI.X" && len(nh.args) == 5:
		c = nh.args[4]
	case nh.label == "LEA.HI.X.SX32" && len(nh.args) == 4:
		c = nh.args[3]
	default:
		return 0, false
	}
	if g.nodes[c].label != "part:1000" {
		return 0, false
	}
	l := g.nodes[g.nodes[c].args[0]]
	if l.label != "LEA" || len(l.args) != 3 {
		return 0, false
	}
	if v, ok := x.integer("LEA", l.args); !ok || v != lo {
		return 0, false
	}
	a, blo, s := l.args[0], l.args[1], l.args[2]
	n, ok := x.shift(s)
	if !ok {
		return 0, false
	}
	switch {
	case nh.label == "LEA.HI.X" && nh.args[0] == a && nh.args[3] == s:
		return x.shlAdd64(a, nh.args[2], n, blo, nh.args[1]), true
	case nh.label == "LEA.HI.X.SX32" && nh.args[0] == a && nh.args[2] == s:
		return x.shlAdd64(a, x.shrS32(a, 31), n, blo, nh.args[1]), true
	default:
		return 0, false
	}
}

// uniform lists the uniform-datapath opcodes that compute what their
// vector namesakes do; ptxas moves work between the two freely.
var uniform = map[string]bool{
	"UIADD": true, "UIADD3": true, "UIMAD": true, "ULOP3": true, "USHF": true, "ULEA": true,
	"UISETP": true, "USEL": true, "UPRMT": true, "UFLO": true, "UPOPC": true,
	"UBREV": true, "USGXT": true, "UBMSK": true, "UIABS": true, "UIMNMX": true,
	"UVIADD": true, "UVIMNMX": true, "UVIADDMNMX": true, "UBFE": true, "UBFI": true,
	"UI2F": true, "UI2FP": true, "UI2IP": true, "UF2I": true, "UF2IP": true,
	"UF2F": true, "UF2FP": true, "UPLOP3": true,
}

// canonical returns the label an opcode's result carries.
func canonical(op, base string) string {
	if uniform[base] {
		op = op[1:]
	}
	if strings.HasPrefix(op, "VIMNMX") && (len(op) == len("VIMNMX") || op[len("VIMNMX")] == '.') {
		op = op[1:]
	}
	switch op {
	case "IMAD.WIDE.U32":
		return "mad64.u32"
	case "IMAD.WIDE":
		return "mad64.s32"
	}
	return op
}

// plop3 folds PLOP3.LUT d0, d1, a, b, c, lut, lut1 when constant inputs
// reduce d0 to one input or its negation, as ptxas uses it to copy a
// uniform predicate into a vector one.
func (x *blockExec) plop3(ops []string, guard int) bool {
	if len(ops) != 7 {
		return false
	}
	d0, d1 := parseOperand(ops[0]), parseOperand(ops[1])
	if d1.core != "PT" && d1.core != "UPT" {
		return false
	}
	lut, ok := immediate(ops[5])
	if !ok || !strings.HasPrefix(ops[5], "0x") {
		return false
	}
	in := make([]int, 3)
	known := make([]int, 3) // 0 variable, 1 true, 2 false
	var free []int
	for i := range 3 {
		in[i] = x.val(ops[2+i], 1)
		switch x.fx.g.nodes[in[i]].label {
		case "true":
			known[i] = 1
		case "false":
			known[i] = 2
		default:
			free = append(free, i)
		}
	}
	if len(free) > 1 {
		return false
	}
	eval := func(v bool) bool {
		idx := 0
		for i := range 3 {
			bit := known[i] == 1
			if known[i] == 0 {
				bit = v
			}
			if bit {
				idx |= 4 >> i
			}
		}
		return lut>>idx&1 == 1
	}
	f, t := eval(false), eval(true)
	var r int
	switch {
	case f && t:
		r = x.leaf("true")
	case !f && !t:
		r = x.leaf("false")
	case t:
		r = in[free[0]]
	default:
		r = x.not(in[free[0]])
	}
	x.write(d0.core, r, guard)
	return true
}

var mirror = map[string]string{
	"LT": "GT", "LE": "GE", "LTU": "GTU", "LEU": "GEU",
}

// comparison puts a SETP comparison in one form: a < b becomes b > a, so
// ptxas's choice of operand order does not matter, and EQ and NE commute
// and ignore signedness.
func (x *blockExec) comparison(label string, args []int, comm int) (string, int) {
	t := strings.Split(label, ".")
	switch t[0] {
	case "ISETP", "FSETP", "DSETP", "HSETP2":
	default:
		return label, comm
	}
	if len(t) < 2 || len(args) < 2 {
		return label, comm
	}
	switch c := t[1]; {
	case mirror[c] != "":
		t[1] = mirror[c]
		args[0], args[1] = args[1], args[0]
	case c == "EQ" || c == "NE" || c == "EQU" || c == "NEU" || c == "NUM" || c == "NAN":
		comm = 2
		if t[0] == "ISETP" && len(t) > 2 && t[2] == "U32" {
			t = append(t[:2], t[3:]...)
		}
	}
	return strings.Join(t, "."), comm
}

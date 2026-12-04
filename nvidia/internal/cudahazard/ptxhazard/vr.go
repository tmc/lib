package ptxhazard

import (
	"math/bits"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// The value-range rules below have no launch contract. They take ranges
// only from the kernel text: host values are unbounded 32-bit integers,
// and a grid dimension is as large as the extent the kernel compares its
// scaled block index against. A rule that cannot place a value in a range
// stays silent.

const (
	ruleScale   = "ctaid-scale"
	ruleCeilDiv = "ceil-div-wrap"
	ruleBound   = "product-bound"
	ruleLoop    = "loop-counter-wrap"
	ruleDiv     = "div-zero"
)

// values is a flow-insensitive def-use view of a function. nvcc and
// Triton write most virtual registers once, so a register with one
// definition names one value.
type values struct {
	c    *ptxCheck
	defs map[string][]int
	uses map[string][]int
	host map[string]bool // derived from a parameter or a global load
}

func newValues(c *ptxCheck) *values {
	v := &values{c: c, defs: map[string][]int{}, uses: map[string][]int{}, host: map[string]bool{}}
	var work []string
	for pc, in := range c.ins {
		defs, uses, _ := ptxpass.Access(in)
		for _, r := range defs {
			v.defs[r] = append(v.defs[r], pc)
		}
		for _, r := range uses {
			v.uses[r] = append(v.uses[r], pc)
		}
		if hostLoad(c, in) {
			for _, r := range defs {
				if !v.host[r] {
					v.host[r] = true
					work = append(work, r)
				}
			}
		}
	}
	for len(work) > 0 {
		r := work[len(work)-1]
		work = work[:len(work)-1]
		for _, pc := range v.uses[r] {
			in := v.c.ins[pc]
			if !integerOp(in) {
				continue
			}
			defs, _, _ := ptxpass.Access(in)
			for _, d := range defs {
				if !v.host[d] {
					v.host[d] = true
					work = append(work, d)
				}
			}
		}
	}
	return v
}

// hostLoad reports whether in loads a value the kernel does not compute:
// a kernel parameter, or a length read from global memory.
func hostLoad(c *ptxCheck, in *ptxast.Instr) bool {
	if in.Mnemonic != "ld" && in.Mnemonic != "ldu" {
		return false
	}
	if in.HasMod("param") || in.HasMod("param::entry") {
		return c.fn.Entry
	}
	return in.HasMod("global") && !in.HasMod("v2") && !in.HasMod("v4") && intType(in) != 0
}

// integerOp reports whether in computes an integer register from its
// inputs without touching memory.
func integerOp(in *ptxast.Instr) bool {
	switch in.Mnemonic {
	case "mov", "cvt", "add", "sub", "mul", "mad", "neg", "abs", "div", "rem",
		"shl", "shr", "shf", "and", "or", "xor", "not", "min", "max", "bfe", "selp":
		return intType(in) != 0 || in.Mnemonic == "cvt"
	}
	return false
}

// intType returns the width of an instruction's integer type modifier,
// the last one for cvt, or 0.
func intType(in *ptxast.Instr) int {
	for _, m := range in.Mods {
		switch m {
		case "s32", "u32", "b32":
			return 32
		case "s64", "u64", "b64":
			return 64
		case "s16", "u16", "b16":
			return 16
		}
	}
	return 0
}

// def returns the pc of the only instruction writing r, or -1.
func (v *values) def(r string) int {
	if d := v.defs[r]; len(d) == 1 {
		return d[0]
	}
	return -1
}

// dst returns the destination register of in, or "".
func dst(in *ptxast.Instr) string {
	if len(in.Args) == 0 {
		return ""
	}
	if r, ok := in.Args[0].(*ptxast.Reg); ok {
		return r.Base()
	}
	return ""
}

func reg(x ptxast.Operand) string {
	if r, ok := x.(*ptxast.Reg); ok {
		return r.Name
	}
	return ""
}

func imm(x ptxast.Operand) (int64, bool) {
	if i, ok := x.(*ptxast.Imm); ok {
		return i.Int()
	}
	return 0, false
}

// slice returns the instructions reached forward from the value written
// at pc through integer arithmetic. Instructions that are not integer
// arithmetic, such as setp, loads and stores, end the walk but are
// included.
func (v *values) slice(pc int) []int {
	seen := map[int]bool{pc: true}
	work := []int{pc}
	var out []int
	for len(work) > 0 {
		p := work[len(work)-1]
		work = work[:len(work)-1]
		defs, _, _ := ptxpass.Access(v.c.ins[p])
		for _, r := range defs {
			for _, u := range v.uses[r] {
				if seen[u] {
					continue
				}
				seen[u] = true
				out = append(out, u)
				if integerOp(v.c.ins[u]) {
					work = append(work, u)
				}
			}
		}
	}
	slices.Sort(out)
	return out
}

// widens reports whether in sign- or zero-extends a 32-bit value to 64
// bits.
func widens(in *ptxast.Instr) bool {
	switch in.Mnemonic {
	case "cvt":
		return len(in.Mods) >= 2 && is64(in.Mods[len(in.Mods)-2]) && is32(in.Mods[len(in.Mods)-1])
	case "mul", "mad":
		return in.HasMod("wide")
	}
	return false
}

func is32(m string) bool { return m == "s32" || m == "u32" || m == "b32" }
func is64(m string) bool { return m == "s64" || m == "u64" || m == "b64" }

// PTX ISA §10.11 (special registers): %ctaid ranges over the grid. A
// kernel that scales %ctaid by a tile T and compares the product with an
// extent E launches about E/T blocks, so %ctaid·T stays below E. A larger
// multiple T·K is a second extent folded in: E·K is unbounded, and in 32
// bits it wraps before it is widened into an address. The tile is the
// smallest multiple that reaches a 32-bit compare, or else the smallest
// multiple. If the compare is made after widening to 64 bits, the extent
// itself may pass 2^31, so even %ctaid·T wraps.
func checkScale(c *ptxCheck, v *values) {
	type origin struct {
		pc, dim int
		mult    uint64
		widened bool
		cmp32   bool
		cmp64   bool
	}
	var origins []*origin
	coef := v.ctaidCoef()
	grid := DefaultContract().Grid
	for pc, in := range c.ins {
		if !scaling(in) {
			continue
		}
		k, ok := coef[pc]
		if !ok {
			continue
		}
		for dim, m := range k {
			// %ctaid.y and %ctaid.z are below 65535: a product that
			// stays under 2^30 leaves room for the other terms.
			if hi := uint64(grid[dim].Hi); m > 1 && (dim == 0 || m*hi >= 1<<30) {
				origins = append(origins, &origin{pc: pc, dim: dim, mult: m})
			}
		}
	}
	if len(origins) == 0 {
		return
	}
	const unset = ^uint64(0)
	tile := [3]uint64{unset, unset, unset}
	guarded := [3]bool{}
	for _, o := range origins {
		for _, u := range v.slice(o.pc) {
			in := c.ins[u]
			if widens(in) {
				o.widened = true
			}
			if in.Mnemonic == "setp" {
				switch intType(in) {
				case 32:
					o.cmp32 = true
				case 64:
					o.cmp64 = true
				}
			}
		}
		switch {
		case o.cmp32 && (!guarded[o.dim] || o.mult < tile[o.dim]):
			tile[o.dim], guarded[o.dim] = o.mult, true
		case !guarded[o.dim] && o.mult < tile[o.dim]:
			tile[o.dim] = o.mult
		}
	}
	for _, o := range origins {
		if o.widened && (o.cmp64 || o.mult > tile[o.dim]) {
			c.report(o.pc, ruleScale, "possible 2^31 overflow of a scaled block index")
		}
	}
}

// scaling reports whether in multiplies a 32-bit value by a constant.
func scaling(in *ptxast.Instr) bool {
	switch {
	case in.Mnemonic == "shl" && in.HasMod("b32") && len(in.Args) == 3:
		_, ok := imm(in.Args[2])
		return ok
	case lowProduct(in) && len(in.Args) >= 3:
		_, ok := imm(in.Args[2])
		return ok
	}
	return false
}

// ctaidCoef returns, for each instruction writing a 32-bit register with
// one definition, the multiple of %ctaid.x, .y and .z in its value. Other
// terms of the value are ignored; values with unknown arithmetic on a
// block index are absent.
func (v *values) ctaidCoef() map[int]map[int]uint64 {
	memo := map[int]map[int]uint64{}
	busy := map[int]bool{}
	var at func(pc int) (map[int]uint64, bool)
	operand := func(x ptxast.Operand) (map[int]uint64, bool) {
		if r, ok := x.(*ptxast.Reg); ok {
			if i := slices.Index([]string{"%ctaid.x", "%ctaid.y", "%ctaid.z"}, r.Name); i >= 0 {
				return map[int]uint64{i: 1}, true
			}
			if strings.HasPrefix(r.Name, "%") && strings.Contains(r.Name, ".") {
				return nil, true // %tid.x and other bounded special registers
			}
			if d := v.def(r.Base()); d >= 0 {
				return at(d)
			}
			return nil, true
		}
		return nil, true
	}
	at = func(pc int) (map[int]uint64, bool) {
		if k, ok := memo[pc]; ok {
			return k, k != nil
		}
		if busy[pc] {
			return nil, false
		}
		busy[pc] = true
		defer delete(busy, pc)
		in := v.c.ins[pc]
		var k map[int]uint64
		ok := true
		sum := func(xs ...ptxast.Operand) {
			k = map[int]uint64{}
			for _, x := range xs {
				t, good := operand(x)
				ok = ok && good
				for d, m := range t {
					k[d] += m
				}
			}
		}
		scale := func(by uint64) {
			for d, m := range k {
				hi, lo := bits.Mul64(m, by)
				if hi != 0 {
					ok = false
				}
				k[d] = lo
			}
		}
		switch {
		case in.Mnemonic == "mov" && len(in.Args) == 2:
			sum(in.Args[1])
		case (in.Mnemonic == "add" || in.Mnemonic == "sub") && intType(in) == 32 && len(in.Args) == 3:
			sum(in.Args[1], in.Args[2])
		case in.Mnemonic == "shl" && intType(in) == 32 && len(in.Args) == 3:
			n, isImm := imm(in.Args[2])
			sum(in.Args[1])
			if !isImm || n < 0 || n > 31 {
				ok = ok && len(k) == 0
			} else {
				scale(1 << n)
			}
		case lowProduct(in) && len(in.Args) >= 3:
			n, isImm := imm(in.Args[2])
			sum(in.Args[1])
			if !isImm || n < 0 {
				ok = ok && len(k) == 0
			} else {
				scale(uint64(n))
			}
			if ok && in.Mnemonic == "mad" && len(in.Args) == 4 {
				t, good := operand(in.Args[3])
				ok = good
				for d, m := range t {
					k[d] += m
				}
			}
		default:
			ok = false
		}
		if !ok {
			k = nil
		}
		memo[pc] = k
		return k, ok
	}
	out := map[int]map[int]uint64{}
	for pc := range v.c.ins {
		if d := dst(v.c.ins[pc]); d != "" && v.def(d) == pc {
			if k, ok := at(pc); ok {
				out[pc] = k
			}
		}
	}
	return out
}

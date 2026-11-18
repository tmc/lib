package sass

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// An AlignedAccess is a global memory instruction whose address is a kernel
// pointer parameter plus terms that are all multiples of the access width.
// Such an access is aligned exactly when the pointer is: a pointer Width
// bytes aligned never faults on it, and any other pointer always does.
type AlignedAccess struct {
	Address      uint64 // offset of the instruction in the function
	Opcode       string // e.g. "LDG.E.128.CONSTANT"
	Width        int    // bytes accessed, and the alignment the pointer needs
	ParamOrdinal int    // the pointer parameter

	// Guard is the offset of a branch that keeps every misaligned value
	// of the pointer away from the access, and Guarded reports that there
	// is one. See [AlignedAccesses] for what counts.
	Guard   uint64
	Guarded bool
}

func (a AlignedAccess) String() string {
	s := fmt.Sprintf("%#04x %s: param %d needs %d-byte alignment", a.Address, a.Opcode, a.ParamOrdinal, a.Width)
	if a.Guarded {
		s += fmt.Sprintf(" (guarded by %#04x)", a.Guard)
	}
	return s
}

// AlignedAccesses returns the global loads, stores and atomics of fn whose
// alignment requirement falls entirely on one pointer parameter of k, in
// address order.
//
// The address of each access is traced back to an LDC of the parameter
// through IMAD.WIDE and IADD.64 steps whose immediate stride or increment is
// a multiple of the access width; a trace that leaves the access's chain of
// single-predecessor blocks, meets a predicated definition, or meets any
// other instruction ends without a result, and the access is not reported.
// It is therefore a list of accesses proven to need the alignment, not of
// every access that does.
//
// An access is Guarded when some branch on a LOP3 of the parameter makes the
// access unreachable from the entry for every misaligned value of the
// parameter's low bits, whatever the other operands hold: the shape of
// `if ((p & 15) == 0) { vector path } else { scalar path }`.
//
// k must come from the same cubin as fn; its ParamBank and Params map the
// constant bank offsets the SASS reads to parameter ordinals.
func AlignedAccesses(fn *Function, k elfinspect.Kernel) ([]AlignedAccess, error) {
	if k.ParamBank == 0 {
		return nil, fmt.Errorf("aligned accesses of %s: cubin records no parameter bank", k.Name)
	}
	g, err := NewCFG(fn)
	if err != nil {
		return nil, fmt.Errorf("aligned accesses: %w", err)
	}
	a := newAlignAnalysis(fn, g, k)
	var out []AlignedAccess
	for bi, b := range g.Blocks {
		for ii, in := range b.Instructions {
			w, base, ok := alignGlobalAccess(in)
			if !ok {
				continue
			}
			pi, ok := a.pointerParam(pos{bi, ii}, base, w)
			if !ok {
				continue
			}
			p := k.Params[pi]
			acc := AlignedAccess{Address: in.Address, Opcode: in.Opcode, Width: w, ParamOrdinal: p.Ordinal}
			acc.Guard, acc.Guarded = a.guard(bi, k.ParamBank+p.Offset, w)
			out = append(out, acc)
		}
	}
	return out, nil
}

// alignAnalysis holds what AlignedAccesses needs about one function.
type alignAnalysis struct {
	fn    *Function
	g     *CFG
	k     elfinspect.Kernel
	preds [][]int
}

// pos is an instruction's place in a CFG: block, then index in the block.
type pos struct{ b, i int }

func newAlignAnalysis(fn *Function, g *CFG, k elfinspect.Kernel) *alignAnalysis {
	a := &alignAnalysis{fn: fn, g: g, k: k, preds: make([][]int, len(g.Blocks))}
	for _, e := range g.Edges {
		a.preds[e.To] = append(a.preds[e.To], e.From)
	}
	return a
}

// prev returns the instruction before p on the only path into p's block, or
// false where there is no such single path.
func (a *alignAnalysis) prev(p pos) (pos, bool) {
	if p.i > 0 {
		return pos{p.b, p.i - 1}, true
	}
	pr := a.preds[p.b]
	if len(pr) != 1 || pr[0] == p.b {
		return pos{}, false
	}
	return pos{pr[0], len(a.g.Blocks[pr[0]].Instructions) - 1}, true
}

func (a *alignAnalysis) at(p pos) Instruction { return a.g.Blocks[p.b].Instructions[p.i] }

// def returns the nearest instruction before p that writes r.
func (a *alignAnalysis) def(p pos, r Register) (pos, bool) {
	for q, ok := a.prev(p); ok; q, ok = a.prev(q) {
		defs, _, known := DefsUses(a.at(q))
		if !known {
			return pos{}, false
		}
		for _, d := range defs {
			if d == r {
				return q, true
			}
		}
	}
	return pos{}, false
}

// pointerParam traces register r, used as an address at p by an access of
// w bytes, to the pointer parameter it holds, and reports the parameter's
// index in k.Params. Each step must keep the address congruent to the pointer
// modulo w.
func (a *alignAnalysis) pointerParam(p pos, r Register, w int) (int, bool) {
	for {
		q, ok := a.def(p, r)
		if !ok {
			return 0, false
		}
		in := a.at(q)
		if always, _ := guard(in.Predicate); !always {
			return 0, false
		}
		ops := splitOperands(in.Operands)
		switch base := BaseOpcode(in.Opcode); {
		case base == "LDC" && len(ops) == 2:
			off, ok := bankParam(ops[1])
			if !ok {
				return 0, false
			}
			return a.param(off)
		case base == "IMAD" && strings.Contains(in.Opcode, ".WIDE") && len(ops) == 4:
			// IMAD.WIDE Rd, Ra, imm, Rc: Rd = Ra*imm + Rc.
			if !multiple(ops[2], w) {
				return 0, false
			}
			if r, ok = parseRegister(ops[3]); !ok || r.Sink() {
				return 0, false
			}
		case in.Opcode == "IADD.64" && len(ops) == 3:
			if !multiple(ops[2], w) {
				return 0, false
			}
			if r, ok = parseRegister(ops[1]); !ok || r.Sink() {
				return 0, false
			}
		default:
			return 0, false
		}
		p = q
	}
}

// param returns the index in k.Params of the pointer parameter stored at a
// constant bank offset.
func (a *alignAnalysis) param(off int) (int, bool) {
	for i, p := range a.k.Params {
		if a.k.ParamBank+p.Offset == off && p.Size == 8 {
			return i, true
		}
	}
	return 0, false
}

// guard finds a branch that keeps every value of the parameter at bank
// offset off that is not w-byte aligned away from block target.
func (a *alignAnalysis) guard(target, off, w int) (uint64, bool) {
	for bi, b := range a.g.Blocks {
		last := pos{bi, len(b.Instructions) - 1}
		pred, neg, ok := branchPredicate(a.at(last))
		if !ok {
			continue
		}
		taken, ok := a.predicateWhenMisaligned(last, pred, off, w)
		if !ok {
			continue
		}
		if neg {
			taken = !taken
		}
		if !a.reachableWithout(target, bi, taken) {
			return a.at(last).Address, true
		}
	}
	return 0, false
}

// branchPredicate returns the single predicate that decides the branch
// ending a block, and whether it is negated.
func branchPredicate(in Instruction) (Register, bool, bool) {
	if BaseOpcode(in.Opcode) != "BRA" {
		return Register{}, false, false
	}
	ops := splitOperands(in.Operands)
	var tok string
	switch {
	case in.Predicate != "" && len(ops) == 1:
		tok = strings.TrimPrefix(strings.TrimSpace(in.Predicate), "@")
	case in.Predicate == "" && len(ops) == 2:
		tok = strings.TrimSpace(ops[0])
	default:
		return Register{}, false, false
	}
	r, ok := parseRegister(tok)
	if !ok || r.Sink() || (r.Class != Pred && r.Class != UPred) {
		return Register{}, false, false
	}
	return r, strings.HasPrefix(tok, "!"), true
}

// predicateWhenMisaligned reports the value predicate pred holds at the
// branch p whenever the parameter at bank offset off is not w-byte aligned,
// if pred is the flag of a LOP3 that decides it for every such value.
func (a *alignAnalysis) predicateWhenMisaligned(p pos, pred Register, off, w int) (bool, bool) {
	q, ok := a.def(p, pred)
	if !ok {
		return false, false
	}
	in := a.at(q)
	ops := splitOperands(in.Operands)
	if b := BaseOpcode(in.Opcode); (b != "LOP3" && b != "ULOP3") || len(ops) != 7 {
		return false, false
	}
	if always, _ := guard(in.Predicate); !always {
		return false, false
	}
	if r, ok := parseRegister(ops[0]); !ok || r != pred {
		return false, false
	}
	lut, err := strconv.ParseUint(ops[5], 0, 8)
	if err != nil {
		return false, false
	}
	// Each source is a constant, the parameter, or unknown.
	var src [3]operandBits
	param := false
	for i, tok := range ops[2:5] {
		src[i], ok = a.sourceBits(q, tok, off)
		if !ok {
			return false, false
		}
		param = param || src[i].param
	}
	if !param {
		return false, false
	}
	// The flag is set when the result is not zero. Try every misaligned
	// value of the parameter's low bits.
	var result bool
	for low := 1; low < w; low++ {
		set, decided := lop3NonZero(src, uint8(lut), uint32(low), uint32(w-1))
		if !decided || (low > 1 && set != result) {
			return false, false
		}
		result = set
	}
	return result, true
}

// operandBits describes one LOP3 source: a known constant, the parameter
// being tested, or a value nothing is known about.
type operandBits struct {
	known bool
	value uint32
	param bool
}

func (a *alignAnalysis) sourceBits(p pos, tok string, off int) (operandBits, bool) {
	tok = strings.TrimSpace(tok)
	if v, err := strconv.ParseInt(tok, 0, 64); err == nil {
		return operandBits{known: true, value: uint32(v)}, true
	}
	r, ok := parseRegister(tok)
	if !ok || strings.HasPrefix(tok, "!") || strings.HasPrefix(tok, "~") || strings.HasPrefix(tok, "-") {
		return operandBits{}, false
	}
	if r.Sink() {
		return operandBits{known: true}, true
	}
	q, ok := a.def(p, r)
	if !ok {
		return operandBits{}, true
	}
	in := a.at(q)
	ops := splitOperands(in.Operands)
	if b := BaseOpcode(in.Opcode); (b == "LDC" || b == "LDCU") && len(ops) == 2 {
		if o, ok := bankParam(ops[1]); ok && o == off {
			return operandBits{param: true}, true
		}
	}
	return operandBits{}, true
}

// lop3NonZero evaluates a LOP3 over 32-bit sources and reports whether its
// result is certainly non-zero (set) or certainly zero, with decided false
// when it depends on unknown bits. A parameter source has value low in the
// bits of mask and unknown bits above.
func lop3NonZero(src [3]operandBits, lut uint8, low, mask uint32) (set, decided bool) {
	allZero := true
	for bit := range 32 {
		var vals [3][]uint32
		for i, s := range src {
			switch {
			case s.known:
				vals[i] = []uint32{s.value >> bit & 1}
			case s.param && mask>>bit&1 == 1:
				vals[i] = []uint32{low >> bit & 1}
			default:
				vals[i] = []uint32{0, 1}
			}
		}
		ones, zeros := 0, 0
		for _, x := range vals[0] {
			for _, y := range vals[1] {
				for _, z := range vals[2] {
					if lut>>(x<<2|y<<1|z)&1 == 1 {
						ones++
					} else {
						zeros++
					}
				}
			}
		}
		if zeros == 0 {
			return true, true
		}
		if ones != 0 {
			allZero = false
		}
	}
	return false, allZero
}

// reachableWithout reports whether target is reachable from the entry block
// when the branch ending block br only takes its branch edge (taken) or only
// falls through (!taken).
func (a *alignAnalysis) reachableWithout(target, br int, taken bool) bool {
	seen := make([]bool, len(a.g.Blocks))
	stack := []int{0}
	seen[0] = true
	for len(stack) > 0 {
		b := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if b == target {
			return true
		}
		for _, e := range a.g.Edges {
			if e.From != b || seen[e.To] {
				continue
			}
			if b == br && (e.Kind == Taken) != taken {
				continue
			}
			seen[e.To] = true
			stack = append(stack, e.To)
		}
	}
	return false
}

var (
	bankParamRE = regexp.MustCompile(`^c\[0x0\]\[(0x[0-9a-fA-F]+)\]$`)
	addrRE      = regexp.MustCompile(`^(R\d+)\.64(?:\+(-?0x[0-9a-fA-F]+))?$`)
)

// bankParam returns the offset a c[0x0][off] operand reads.
func bankParam(tok string) (int, bool) {
	m := bankParamRE.FindStringSubmatch(strings.TrimSpace(tok))
	if m == nil {
		return 0, false
	}
	v, err := strconv.ParseInt(m[1], 0, 32)
	return int(v), err == nil
}

// multiple reports whether tok is an immediate that is a multiple of w.
func multiple(tok string, w int) bool {
	v, err := strconv.ParseInt(strings.TrimSpace(tok), 0, 64)
	return err == nil && v%int64(w) == 0
}

// alignGlobalAccess reports the width of a global load, store or atomic and the
// register holding its 64-bit address. An address with an immediate offset
// that is not a multiple of the width, or with a register offset, is not
// reported: its alignment does not rest on the base alone.
func alignGlobalAccess(in Instruction) (width int, base Register, ok bool) {
	parts := strings.Split(in.Opcode, ".")
	switch parts[0] {
	case "LDG", "STG", "ATOMG", "REDG", "RED":
	default:
		return 0, Register{}, false
	}
	width = 4
	for _, m := range parts[1:] {
		switch m {
		case "U8", "S8":
			width = 1
		case "U16", "S16":
			width = 2
		case "64":
			width = 8
		case "128":
			width = 16
		}
	}
	for _, m := range memBracketRE.FindAllStringSubmatchIndex(in.Operands, -1) {
		if strings.HasSuffix(in.Operands[:m[0]], "desc") {
			continue
		}
		am := addrRE.FindStringSubmatch(strings.TrimSpace(in.Operands[m[2]:m[3]]))
		if am == nil {
			return 0, Register{}, false
		}
		if am[2] != "" && !multiple(am[2], width) {
			return 0, Register{}, false
		}
		r, ok := parseRegister(am[1])
		return width, r, ok
	}
	return 0, Register{}, false
}

package equiv

import (
	"fmt"
	"strconv"
	"strings"
	"sync"
)

// A Kind is the kind of a Sort.
type Kind uint8

const (
	KindBool Kind = iota + 1
	KindBV        // bit vector of Sort.Width bits
	KindFP        // IEEE binary32 (Width 32) or binary64 (Width 64)
	KindMem       // byte memory: an array from 64-bit offsets to bytes
)

// A Sort is the type of a Term.
type Sort struct {
	Kind  Kind
	Width int
}

var (
	BoolSort = Sort{Kind: KindBool}
	MemSort  = Sort{Kind: KindMem}
)

// BVSort returns the sort of w-bit bit vectors.
func BVSort(w int) Sort { return Sort{Kind: KindBV, Width: w} }

// FPSort returns the sort of IEEE binary floating-point values of w bits (32 or 64).
func FPSort(w int) Sort { return Sort{Kind: KindFP, Width: w} }

func (s Sort) smt() string {
	switch s.Kind {
	case KindBool:
		return "Bool"
	case KindBV:
		return fmt.Sprintf("(_ BitVec %d)", s.Width)
	case KindFP:
		e, m := fpFormat(s.Width)
		return fmt.Sprintf("(_ FloatingPoint %d %d)", e, m)
	case KindMem:
		return "(Array (_ BitVec 64) (_ BitVec 8))"
	}
	panic("equiv: bad sort")
}

func fpFormat(w int) (exp, sig int) {
	switch w {
	case 32:
		return 8, 24
	case 64:
		return 11, 53
	}
	panic("equiv: unsupported floating-point width " + strconv.Itoa(w))
}

// An Op is a Term operator. Bit-vector, Boolean and floating-point
// operators have their SMT-LIB meaning; see the comments for the others.
type Op uint8

const (
	OpVar Op = iota + 1
	OpConst
	OpNot
	OpAnd
	OpOr
	OpIte
	OpEq
	OpBVAdd
	OpBVSub
	OpBVMul
	OpBVUDiv
	OpBVURem
	OpBVAnd
	OpBVOr
	OpBVXor
	OpBVNot
	OpBVNeg
	OpBVShl
	OpBVLShr
	OpBVAShr
	OpBVUlt
	OpBVUle
	OpBVSlt
	OpBVSle
	OpConcat
	OpExtract // aux[0]=hi, aux[1]=lo
	OpZeroExt // aux[0]=bits added
	OpSignExt // aux[0]=bits added
	OpSelect  // byte of a memory at an offset
	OpFromBits
	OpToBits // floating point to bits; every NaN becomes the canonical quiet NaN
	OpFPAdd  // aux[0]=rounding mode
	OpFPSub
	OpFPMul
	OpFPDiv
	OpFPFma
	OpFPSqrt
	OpFPNeg
	OpFPAbs
	OpFPIsNaN
	OpFPIsSubnormal
	OpFPIsNegative
	OpFPLt
	OpFPLeq
	OpFPEq // IEEE equality: false on NaN, +0 equals -0
	OpFPFromSBV
	OpFPFromUBV
)

// Rounding modes for floating-point operators.
const (
	RNE = iota // round to nearest, ties to even
	RTZ        // toward zero
	RTN        // toward negative infinity
	RTP        // toward positive infinity
)

var rmName = [...]string{RNE: "RNE", RTZ: "RTZ", RTN: "RTN", RTP: "RTP"}

// A Term is an immutable expression built by a Builder.
// Structurally equal terms from one Builder are the same pointer.
type Term struct {
	op   Op
	sort Sort
	args []*Term
	val  uint64 // OpConst bit-vector or Boolean (0/1) value
	aux  [2]int
	name string // OpVar name
	id   int
}

// Sort returns the sort of t.
func (t *Term) Sort() Sort { return t.sort }

// Op returns the operator of t.
func (t *Term) Op() Op { return t.op }

// Args returns the operands of t.
func (t *Term) Args() []*Term { return t.args }

// Const reports the value of a constant bit-vector or Boolean term.
func (t *Term) Const() (uint64, bool) { return t.val, t.op == OpConst }

// Name returns the name of a variable.
func (t *Term) Name() string { return t.name }

// A Builder interns terms so that structurally equal terms are shared.
// It is safe for concurrent use. The zero Builder is not usable; call
// NewBuilder.
type Builder struct {
	mu    sync.Mutex
	terms map[string]*Term
}

// NewBuilder returns an empty Builder.
func NewBuilder() *Builder {
	return &Builder{terms: make(map[string]*Term)}
}

func (b *Builder) intern(op Op, sort Sort, val uint64, aux [2]int, name string, args ...*Term) *Term {
	var k strings.Builder
	fmt.Fprintf(&k, "%d/%d/%d/%d/%d/%d/%s", op, sort.Kind, sort.Width, val, aux[0], aux[1], name)
	for _, a := range args {
		fmt.Fprintf(&k, ",%d", a.id)
	}
	key := k.String()
	b.mu.Lock()
	defer b.mu.Unlock()
	if t, ok := b.terms[key]; ok {
		return t
	}
	t := &Term{op: op, sort: sort, args: args, val: val, aux: aux, name: name, id: len(b.terms)}
	b.terms[key] = t
	return t
}

func mask(w int) uint64 {
	if w >= 64 {
		return ^uint64(0)
	}
	return 1<<w - 1
}

// Var returns the variable named name of sort s.
func (b *Builder) Var(name string, s Sort) *Term {
	return b.intern(OpVar, s, 0, [2]int{}, name)
}

// BV returns the w-bit constant v (truncated to w bits). Widths above 64
// are allowed only for v that fit in 64 bits.
func (b *Builder) BV(v uint64, w int) *Term {
	return b.intern(OpConst, BVSort(w), v&mask(w), [2]int{}, "")
}

// Bool returns the Boolean constant v.
func (b *Builder) Bool(v bool) *Term {
	var x uint64
	if v {
		x = 1
	}
	return b.intern(OpConst, BoolSort, x, [2]int{}, "")
}

func isTrue(t *Term) bool  { return t.op == OpConst && t.sort.Kind == KindBool && t.val == 1 }
func isFalse(t *Term) bool { return t.op == OpConst && t.sort.Kind == KindBool && t.val == 0 }

// Not returns ¬x.
func (b *Builder) Not(x *Term) *Term {
	if x.op == OpConst {
		return b.Bool(x.val == 0)
	}
	if x.op == OpNot {
		return x.args[0]
	}
	return b.intern(OpNot, BoolSort, 0, [2]int{}, "", x)
}

// And returns the conjunction of xs.
func (b *Builder) And(xs ...*Term) *Term {
	var keep []*Term
	for _, x := range xs {
		if isFalse(x) {
			return b.Bool(false)
		}
		if !isTrue(x) {
			keep = append(keep, x)
		}
	}
	switch len(keep) {
	case 0:
		return b.Bool(true)
	case 1:
		return keep[0]
	}
	return b.intern(OpAnd, BoolSort, 0, [2]int{}, "", keep...)
}

// Or returns the disjunction of xs.
func (b *Builder) Or(xs ...*Term) *Term {
	var keep []*Term
	for _, x := range xs {
		if isTrue(x) {
			return b.Bool(true)
		}
		if !isFalse(x) {
			keep = append(keep, x)
		}
	}
	switch len(keep) {
	case 0:
		return b.Bool(false)
	case 1:
		return keep[0]
	}
	return b.intern(OpOr, BoolSort, 0, [2]int{}, "", keep...)
}

// Implies returns x ⇒ y.
func (b *Builder) Implies(x, y *Term) *Term { return b.Or(b.Not(x), y) }

// Ite returns if c then x else y.
func (b *Builder) Ite(c, x, y *Term) *Term {
	if x.sort != y.sort {
		panic(fmt.Sprintf("equiv: ite sorts differ: %v %v", x.sort, y.sort))
	}
	switch {
	case isTrue(c):
		return x
	case isFalse(c):
		return y
	case x == y:
		return x
	}
	return b.intern(OpIte, x.sort, 0, [2]int{}, "", c, x, y)
}

// Eq returns x = y. On floating-point terms it is SMT-LIB equality:
// NaN equals NaN and +0 differs from -0.
func (b *Builder) Eq(x, y *Term) *Term {
	if x.sort != y.sort {
		panic(fmt.Sprintf("equiv: eq sorts differ: %v %v", x.sort, y.sort))
	}
	if x == y {
		return b.Bool(true)
	}
	if x.op == OpConst && y.op == OpConst {
		return b.Bool(x.val == y.val)
	}
	if x.id > y.id {
		x, y = y, x
	}
	return b.intern(OpEq, BoolSort, 0, [2]int{}, "", x, y)
}

func (b *Builder) bv2(op Op, x, y *Term) *Term {
	if x.sort.Kind != KindBV || x.sort != y.sort {
		panic(fmt.Sprintf("equiv: bit-vector op %d on %v, %v", op, x.sort, y.sort))
	}
	w := x.sort.Width
	if x.op == OpConst && y.op == OpConst && w <= 64 {
		return b.BV(foldBV2(op, x.val, y.val, w), w)
	}
	switch op {
	case OpBVAdd, OpBVOr, OpBVXor:
		if y.op == OpConst && y.val == 0 {
			return x
		}
		if x.op == OpConst && x.val == 0 {
			return y
		}
	case OpBVSub, OpBVShl, OpBVLShr, OpBVAShr:
		if y.op == OpConst && y.val == 0 {
			return x
		}
	case OpBVMul:
		if y.op == OpConst && y.val == 1 {
			return x
		}
		if x.op == OpConst && x.val == 1 {
			return y
		}
		if (x.op == OpConst && x.val == 0) || (y.op == OpConst && y.val == 0) {
			return b.BV(0, w)
		}
	case OpBVAnd:
		if (x.op == OpConst && x.val == 0) || (y.op == OpConst && y.val == 0) {
			return b.BV(0, w)
		}
	}
	return b.intern(op, x.sort, 0, [2]int{}, "", x, y)
}

func signed(v uint64, w int) int64 {
	if w >= 64 {
		return int64(v)
	}
	return int64(v<<(64-w)) >> (64 - w)
}

func foldBV2(op Op, x, y uint64, w int) uint64 {
	m := mask(w)
	switch op {
	case OpBVAdd:
		return (x + y) & m
	case OpBVSub:
		return (x - y) & m
	case OpBVMul:
		return (x * y) & m
	case OpBVUDiv:
		if y == 0 {
			return m
		}
		return x / y
	case OpBVURem:
		if y == 0 {
			return x
		}
		return x % y
	case OpBVAnd:
		return x & y
	case OpBVOr:
		return x | y
	case OpBVXor:
		return x ^ y
	case OpBVShl:
		if y >= uint64(w) {
			return 0
		}
		return (x << y) & m
	case OpBVLShr:
		if y >= uint64(w) {
			return 0
		}
		return x >> y
	case OpBVAShr:
		if y >= uint64(w) {
			y = uint64(w - 1)
		}
		return uint64(signed(x, w)>>y) & m
	}
	panic("equiv: bad fold op")
}

func (b *Builder) Add(x, y *Term) *Term  { return b.bv2(OpBVAdd, x, y) }
func (b *Builder) Sub(x, y *Term) *Term  { return b.bv2(OpBVSub, x, y) }
func (b *Builder) Mul(x, y *Term) *Term  { return b.bv2(OpBVMul, x, y) }
func (b *Builder) UDiv(x, y *Term) *Term { return b.bv2(OpBVUDiv, x, y) }
func (b *Builder) URem(x, y *Term) *Term { return b.bv2(OpBVURem, x, y) }
func (b *Builder) BVAnd(x, y *Term) *Term {
	return b.bv2(OpBVAnd, x, y)
}
func (b *Builder) BVOr(x, y *Term) *Term  { return b.bv2(OpBVOr, x, y) }
func (b *Builder) BVXor(x, y *Term) *Term { return b.bv2(OpBVXor, x, y) }
func (b *Builder) Shl(x, y *Term) *Term   { return b.bv2(OpBVShl, x, y) }
func (b *Builder) LShr(x, y *Term) *Term  { return b.bv2(OpBVLShr, x, y) }
func (b *Builder) AShr(x, y *Term) *Term  { return b.bv2(OpBVAShr, x, y) }

// BVNot returns the bitwise complement of x.
func (b *Builder) BVNot(x *Term) *Term {
	if x.op == OpConst && x.sort.Width <= 64 {
		return b.BV(^x.val, x.sort.Width)
	}
	return b.intern(OpBVNot, x.sort, 0, [2]int{}, "", x)
}

// Neg returns the two's complement negation of x.
func (b *Builder) Neg(x *Term) *Term {
	if x.op == OpConst && x.sort.Width <= 64 {
		return b.BV(-x.val, x.sort.Width)
	}
	return b.intern(OpBVNeg, x.sort, 0, [2]int{}, "", x)
}

func (b *Builder) cmp(op Op, x, y *Term) *Term {
	if x.sort.Kind != KindBV || x.sort != y.sort {
		panic(fmt.Sprintf("equiv: comparison on %v, %v", x.sort, y.sort))
	}
	w := x.sort.Width
	if x.op == OpConst && y.op == OpConst && w <= 64 {
		switch op {
		case OpBVUlt:
			return b.Bool(x.val < y.val)
		case OpBVUle:
			return b.Bool(x.val <= y.val)
		case OpBVSlt:
			return b.Bool(signed(x.val, w) < signed(y.val, w))
		case OpBVSle:
			return b.Bool(signed(x.val, w) <= signed(y.val, w))
		}
	}
	return b.intern(op, BoolSort, 0, [2]int{}, "", x, y)
}

func (b *Builder) Ult(x, y *Term) *Term { return b.cmp(OpBVUlt, x, y) }
func (b *Builder) Ule(x, y *Term) *Term { return b.cmp(OpBVUle, x, y) }
func (b *Builder) Slt(x, y *Term) *Term { return b.cmp(OpBVSlt, x, y) }
func (b *Builder) Sle(x, y *Term) *Term { return b.cmp(OpBVSle, x, y) }

// Concat returns hi ++ lo.
func (b *Builder) Concat(hi, lo *Term) *Term {
	w := hi.sort.Width + lo.sort.Width
	if hi.op == OpConst && lo.op == OpConst && w <= 64 {
		return b.BV(hi.val<<lo.sort.Width|lo.val, w)
	}
	return b.intern(OpConcat, BVSort(w), 0, [2]int{}, "", hi, lo)
}

// Extract returns bits hi..lo of x.
func (b *Builder) Extract(x *Term, hi, lo int) *Term {
	if lo == 0 && hi == x.sort.Width-1 {
		return x
	}
	if hi >= x.sort.Width || lo < 0 || hi < lo {
		panic(fmt.Sprintf("equiv: extract [%d:%d] of %d bits", hi, lo, x.sort.Width))
	}
	w := hi - lo + 1
	if x.op == OpConst && x.sort.Width <= 64 {
		return b.BV(x.val>>lo, w)
	}
	if (x.op == OpZeroExt || x.op == OpSignExt) && hi < x.args[0].sort.Width {
		return b.Extract(x.args[0], hi, lo)
	}
	return b.intern(OpExtract, BVSort(w), 0, [2]int{hi, lo}, "", x)
}

// ZeroExt returns x zero-extended to w bits.
func (b *Builder) ZeroExt(x *Term, w int) *Term {
	if w == x.sort.Width {
		return x
	}
	if x.op == OpConst && w <= 64 {
		return b.BV(x.val, w)
	}
	return b.intern(OpZeroExt, BVSort(w), 0, [2]int{w - x.sort.Width}, "", x)
}

// SignExt returns x sign-extended to w bits.
func (b *Builder) SignExt(x *Term, w int) *Term {
	if w == x.sort.Width {
		return x
	}
	if x.op == OpConst && w <= 64 {
		return b.BV(uint64(signed(x.val, x.sort.Width)), w)
	}
	return b.intern(OpSignExt, BVSort(w), 0, [2]int{w - x.sort.Width}, "", x)
}

// Resize truncates or extends x to w bits, sign-extending if sign is set.
func (b *Builder) Resize(x *Term, w int, sign bool) *Term {
	switch {
	case w < x.sort.Width:
		return b.Extract(x, w-1, 0)
	case sign:
		return b.SignExt(x, w)
	}
	return b.ZeroExt(x, w)
}

// Select returns the byte of mem at offset off (64 bits).
func (b *Builder) Select(mem, off *Term) *Term {
	return b.intern(OpSelect, BVSort(8), 0, [2]int{}, "", mem, off)
}

// FromBits reinterprets the bits of x as a floating-point value.
func (b *Builder) FromBits(x *Term) *Term {
	if x.op == OpToBits {
		// FromBits(ToBits(f)) is f, except that a NaN keeps no payload,
		// which FromBits does not have either.
		return x.args[0]
	}
	return b.intern(OpFromBits, FPSort(x.sort.Width), 0, [2]int{}, "", x)
}

// ToBits returns the bits of the floating-point value f. A NaN becomes
// CanonicalNaN32.
func (b *Builder) ToBits(f *Term) *Term {
	return b.intern(OpToBits, BVSort(f.sort.Width), 0, [2]int{}, "", f)
}

func (b *Builder) fp(op Op, rm int, sort Sort, args ...*Term) *Term {
	for _, a := range args {
		if a.sort.Kind != KindFP {
			panic(fmt.Sprintf("equiv: floating-point op %d on %v", op, a.sort))
		}
	}
	return b.intern(op, sort, 0, [2]int{rm}, "", args...)
}

// FAdd, FMul and FFma order their commutative operands canonically, so
// a+b and b+a are one term. IEEE 754 addition and multiplication commute
// except for NaN payloads, which are not modeled.
func (b *Builder) FAdd(rm int, x, y *Term) *Term {
	x, y = order(x, y)
	return b.fp(OpFPAdd, rm, x.sort, x, y)
}
func (b *Builder) FSub(rm int, x, y *Term) *Term { return b.fp(OpFPSub, rm, x.sort, x, y) }
func (b *Builder) FMul(rm int, x, y *Term) *Term {
	x, y = order(x, y)
	return b.fp(OpFPMul, rm, x.sort, x, y)
}
func (b *Builder) FDiv(rm int, x, y *Term) *Term { return b.fp(OpFPDiv, rm, x.sort, x, y) }
func (b *Builder) FFma(rm int, x, y, z *Term) *Term {
	x, y = order(x, y)
	return b.fp(OpFPFma, rm, x.sort, x, y, z)
}

// order orders two operands by the creation order of the bits they are
// read from, which follows the kernel's loads rather than the operand
// order an instruction happens to use.
func order(x, y *Term) (*Term, *Term) {
	if key(x) > key(y) {
		return y, x
	}
	return x, y
}

func key(t *Term) int {
	if t.op == OpFromBits {
		return t.args[0].id
	}
	return t.id
}
func (b *Builder) FSqrt(rm int, x *Term) *Term { return b.fp(OpFPSqrt, rm, x.sort, x) }
func (b *Builder) FNeg(x *Term) *Term          { return b.fp(OpFPNeg, 0, x.sort, x) }
func (b *Builder) FAbs(x *Term) *Term          { return b.fp(OpFPAbs, 0, x.sort, x) }
func (b *Builder) FIsNaN(x *Term) *Term        { return b.fp(OpFPIsNaN, 0, BoolSort, x) }
func (b *Builder) FIsSubnormal(x *Term) *Term  { return b.fp(OpFPIsSubnormal, 0, BoolSort, x) }
func (b *Builder) FIsNegative(x *Term) *Term   { return b.fp(OpFPIsNegative, 0, BoolSort, x) }
func (b *Builder) FLt(x, y *Term) *Term        { return b.fp(OpFPLt, 0, BoolSort, x, y) }
func (b *Builder) FLeq(x, y *Term) *Term       { return b.fp(OpFPLeq, 0, BoolSort, x, y) }
func (b *Builder) FEq(x, y *Term) *Term        { return b.fp(OpFPEq, 0, BoolSort, x, y) }

// FFromInt converts the bit vector x, read as signed if sign is set, to a
// floating-point value of w bits with rounding mode rm.
func (b *Builder) FFromInt(rm int, x *Term, sign bool, w int) *Term {
	op := OpFPFromUBV
	if sign {
		op = OpFPFromSBV
	}
	return b.intern(op, FPSort(w), 0, [2]int{rm}, "", x)
}

// FZero returns +0 or -0 of sort s.
func (b *Builder) FZero(s Sort, neg bool) *Term {
	v := uint64(0)
	if neg {
		v = 1 << (s.Width - 1)
	}
	return b.FromBits(b.BV(v, s.Width))
}

// Mentions reports whether t mentions any of the variables in vs.
func Mentions(t *Term, vs map[*Term]bool) bool {
	seen := make(map[*Term]bool)
	var walk func(t *Term) bool
	walk = func(t *Term) bool {
		if seen[t] {
			return false
		}
		seen[t] = true
		if t.op == OpVar && vs[t] {
			return true
		}
		for _, a := range t.args {
			if walk(a) {
				return true
			}
		}
		return false
	}
	return walk(t)
}

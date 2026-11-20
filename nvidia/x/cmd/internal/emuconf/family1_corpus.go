package emuconf

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/tmc/fuzztape"
)

// FloatClass classifies an IEEE-754 float32 bit pattern into one of five
// conformance operand classes.
type FloatClass string

const (
	ClassZero      FloatClass = "±0"
	ClassSubnormal FloatClass = "subnormal"
	ClassNormal    FloatClass = "normal"
	ClassInf       FloatClass = "±Inf"
	ClassNaN       FloatClass = "NaN"
)

// ClassifyF32 returns the operand class of a float32 bit pattern.
func ClassifyF32(u uint32) FloatClass {
	a := u & 0x7fffffff
	switch {
	case a == 0:
		return ClassZero
	case a < 0x00800000:
		return ClassSubnormal
	case a < 0x7f800000:
		return ClassNormal
	case a == 0x7f800000:
		return ClassInf
	default:
		return ClassNaN
	}
}

// ClassifyF32Pair returns the combined class for a binary f32 operation:
// NaN > ±Inf > subnormal > ±0 > normal.
func ClassifyF32Pair(a, b uint32) FloatClass {
	return worstFloatClass(ClassifyF32(a), ClassifyF32(b))
}

// ClassifyF32Triple returns the combined class for a ternary f32 operation.
func ClassifyF32Triple(a, b, c uint32) FloatClass {
	return worstFloatClass(worstFloatClass(ClassifyF32(a), ClassifyF32(b)), ClassifyF32(c))
}

func worstFloatClass(x, y FloatClass) FloatClass {
	rank := func(c FloatClass) int {
		switch c {
		case ClassNaN:
			return 4
		case ClassInf:
			return 3
		case ClassSubnormal:
			return 2
		case ClassZero:
			return 1
		default:
			return 0
		}
	}
	if rank(x) >= rank(y) {
		return x
	}
	return y
}

// ULP32 returns the ULP distance between two float32 bit patterns, or
// math.MaxUint64 if either is NaN or signs differ on non-zero values.
func ULP32(a, b uint32) uint64 {
	if a == b {
		return 0
	}
	ca, cb := ClassifyF32(a), ClassifyF32(b)
	if ca == ClassNaN || cb == ClassNaN {
		if ca == ClassNaN && cb == ClassNaN {
			return 0 // both NaN; bit-exactness is tracked separately
		}
		return math.MaxUint64
	}
	if (a&0x7fffffff) == 0 && (b&0x7fffffff) == 0 {
		return 0 // +0 vs -0; sign bit tracked by bit-exactness
	}
	toOrdered := func(u uint32) int64 {
		if u&0x80000000 != 0 {
			return -int64(u & 0x7fffffff)
		}
		return int64(u)
	}
	oa, ob := toOrdered(a), toOrdered(b)
	if oa > ob {
		return uint64(oa - ob)
	}
	return uint64(ob - oa)
}

// Family1Corpus holds a fixed, deterministic batch of operands shared
// identically by cudahostemu, detsched, and GB10 hardware runs.
type Family1Corpus struct {
	F32Unary  []uint32 // unary f32 ops & cvt f32->{bf16,f16,e4m3,int32} & transcendentals
	F32BinA   []uint32 // binary f32 ops (__fadd_rn, __fmul_rn, min/max, fminf/fmaxf, __fdividef, powf)
	F32BinB   []uint32
	F32TriA   []uint32 // ternary f32 ops (fmaf, a*b+c)
	F32TriB   []uint32
	F32TriC   []uint32
	IntA      []uint32 // integer ops (__popc, __byte_perm, eg_emu_prmt, arithmetic)
	IntB      []uint32
	IntSel    []uint32
	ShflVals  []uint32 // N*32 per-lane values for warp shuffle/vote tests
	ShflCases []ShflCase
	AtomU32A  []uint32 // initial values for atomic ops
	AtomU32B  []uint32 // operand values for atomic ops
	AtomF32A  []uint32 // initial float values for atomicAdd/Exch
	AtomF32B  []uint32
}

// ShflCase configures one 32-lane warp shuffle/vote test case.
type ShflCase struct {
	Mask     uint32 // 0xffffffff or disjoint 8-lane sub-warp masks
	Param    int32  // src lane, delta, or laneMask
	Width    int32  // 2, 4, 8, 16, or 32
	PredBits uint32 // bit l = predicate for lane l
}

// f32CornerPalette spans every IEEE-754 special value and narrow-float boundary.
var f32CornerPalette = []uint32{
	0x00000000, // +0.0
	0x80000000, // -0.0
	0x00000001, // +min subnormal f32
	0x80000001, // -min subnormal f32
	0x007fffff, // +max subnormal f32
	0x807fffff, // -max subnormal f32
	0x00800000, // +min normal f32
	0x80800000, // -min normal f32
	// F16 subnormal/normal/overflow boundaries
	0x33000000, // 2^-25 (half of min f16 subnormal -> tie to even = 0)
	0x33000001, // just above 2^-25 -> rounds to min f16 subnormal
	0x33800000, // 2^-24 (min f16 subnormal)
	0x387fffff, // just below min f16 normal 2^-14
	0x38800000, // 2^-14 (min f16 normal)
	0x477fe000, // 65504.0 (max finite f16)
	0x477fefff, // below tie 65520 -> stays 65504
	0x477ff000, // 65520.0 (exact tie -> rounds to +Inf in RN-even)
	0xc77ff000, // -65520.0
	// E4M3 subnormal/normal/saturation boundaries
	0x3a800000, // 2^-10 (half of min e4m3 subnormal -> tie to even = 0)
	0x3a800001, // just above 2^-10 -> rounds to 0x01
	0x3b000000, // 2^-9 (min e4m3 subnormal)
	0x3c7fffff, // just below min e4m3 normal 2^-6
	0x3c800000, // 2^-6 (min e4m3 normal)
	0x43d00000, // 416.0
	0x43d80000, // 432.0 (tie between 416 and 448)
	0x43e00000, // 448.0 (max finite e4m3)
	0x43f00000, // 480.0 (> 448 -> satfinite 0x7e)
	0xc3f00000, // -480.0
	// BF16 rounding ties (even vs odd mantissa LSB)
	0x3f800000, // 1.0
	0xbf800000, // -1.0
	0x3f808000, // 1.0 + 2^-8 (exact tie, even LSB -> rounds down to 0x3f80)
	0x3f808001, // just above tie -> rounds up to 0x3f81
	0x3f818000, // exact tie, odd LSB -> rounds up to 0x3f82
	0x7f7f7fff, // max finite bf16 tie below overflow
	0x7f7f8000, // bf16 overflow tie -> +Inf
	0x7f7fffff, // +max normal f32
	0xff7fffff, // -max normal f32
	// Int32 conversion ties and out-of-range
	0x3f000000, // 0.5 (tie to even -> 0)
	0xbf000000, // -0.5
	0x3fc00000, // 1.5 (tie to even -> 2)
	0xbfc00000, // -1.5
	0x40200000, // 2.5 (tie to even -> 2)
	0x40600000, // 3.5 (tie to even -> 4)
	0x4effffff, // largest f32 < 2^31 (2147483520.0)
	0x4f000000, // +2^31 (out of int32 range)
	0xcf000000, // -2^31 (exact INT_MIN)
	0xcf000001, // < INT_MIN
	// Transcendental / RoPE interesting values (incl. large angles for sin/cos range reduction)
	0x3e22f983, // 1/(2*pi)
	0x40490fdb, // pi
	0x40c90fdb, // 2*pi
	0x42c80000, // 100.0
	0x461c4000, // 10000.0 (large angle RoPE range reduction)
	0xc2b00f34, // -88.02969 (near expf underflow)
	0x42b17218, // +88.72284 (near expf overflow)
	0x3dcccccd, // 0.1
	0x40000000, // 2.0
	// Infinities and NaNs (positive/negative, quiet/signaling, payloaded)
	0x7f800000, // +Inf
	0xff800000, // -Inf
	0x7fc00000, // +qNaN canonical (host arm64)
	0xffc00000, // -qNaN
	0x7fffffff, // +qNaN canonical (sm_121a measured)
	0x7fc00001, // +qNaN payload 1
	0xffc01234, // -qNaN payload
	0x7f800001, // +sNaN
	0xff800001, // -sNaN
}

// DrawF32FromTape draws one bias-rich float32 bit pattern from a fuzztape.Tape.
func DrawF32FromTape(t *fuzztape.Tape) uint32 {
	switch t.IntN(8) {
	case 0:
		return f32CornerPalette[t.IntN(len(f32CornerPalette))]
	case 1:
		// Subnormal f32.
		sign := uint32(t.IntN(2)) << 31
		mant := uint32(t.Uint64()&0x7fffff) | 1
		return sign | mant
	case 2:
		// BF16 tie neighborhood: random exponent + low 16 bits near 0x7fff/0x8000/0x8001.
		hi := uint32(t.Uint64() & 0xffff)
		lows := [...]uint32{0x0000, 0x7fff, 0x8000, 0x8001, 0xffff}
		return (hi << 16) | lows[t.IntN(len(lows))]
	case 3:
		// F16 tie neighborhood: random upper 19 bits + low 13 bits near 0x1000.
		hi := uint32(t.Uint64() & 0x7ffff)
		lows := [...]uint32{0x0000, 0x0fff, 0x1000, 0x1001, 0x1fff}
		return (hi << 13) | lows[t.IntN(len(lows))]
	case 4:
		// E4M3 tie neighborhood: biased exp in [115, 138], low 20 bits near 0x80000.
		sign := uint32(t.IntN(2)) << 31
		exp := uint32(115+t.IntN(24)) << 23
		m3 := uint32(t.IntN(8)) << 20
		lows := [...]uint32{0x00000, 0x7ffff, 0x80000, 0x80001, 0xfffff}
		return sign | exp | m3 | lows[t.IntN(len(lows))]
	case 5:
		// Moderate normal suitable for transcendentals & arithmetic (-64..64).
		sign := uint32(t.IntN(2)) << 31
		exp := uint32(120+t.IntN(14)) << 23
		mant := uint32(t.Uint64() & 0x7fffff)
		return sign | exp | mant
	case 6:
		// Integer conversion boundary neighborhood.
		sign := uint32(t.IntN(2)) << 31
		exp := uint32(126+t.IntN(33)) << 23
		mant := uint32(t.Uint64() & 0x7fffff)
		return sign | exp | mant
	default:
		// Full arbitrary 32-bit pattern.
		return uint32(t.Uint64())
	}
}

// BuildFamily1Corpus constructs a deterministic, coverage-rich operand batch
// using fuzztape.Tape seeded from a fixed PCG stream plus every IEEE corner.
func BuildFamily1Corpus(seed uint64) *Family1Corpus {
	r := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	tapeBytes := make([]byte, 2*1024*1024)
	for i := 0; i < len(tapeBytes); i += 8 {
		binary.LittleEndian.PutUint64(tapeBytes[i:], r.Uint64())
	}
	t := fuzztape.New(tapeBytes)

	c := &Family1Corpus{}

	// 1. Unary f32: all corners + fuzztape draws (total 4096).
	c.F32Unary = append(c.F32Unary, f32CornerPalette...)
	for len(c.F32Unary) < 4096 {
		c.F32Unary = append(c.F32Unary, DrawF32FromTape(t))
	}

	// 2. Binary f32: full 17x17 IEEE special Cartesian product (289) + fuzztape draws (total 4096).
	smallCorners := []uint32{
		0x00000000, 0x80000000, 0x00000001, 0x80000001,
		0x007fffff, 0x807fffff, 0x00800000, 0x80800000,
		0x3f800000, 0xbf800000, 0x7f7fffff, 0xff7fffff,
		0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7f800001,
	}
	for _, a := range smallCorners {
		for _, b := range smallCorners {
			c.F32BinA = append(c.F32BinA, a)
			c.F32BinB = append(c.F32BinB, b)
		}
	}
	for len(c.F32BinA) < 4096 {
		c.F32BinA = append(c.F32BinA, DrawF32FromTape(t))
		c.F32BinB = append(c.F32BinB, DrawF32FromTape(t))
	}

	// 3. Ternary f32 (FMA / contraction witnesses + fuzztape draws, total 4096).
	// Exact FMA-vs-unfused cancellation witnesses: (1 + 2^-k)^2 - (1 + 2^{-(k-1)}).
	for k := 1; k <= 12; k++ {
		a := float32(1.0 + math.Ldexp(1.0, -k))
		addend := -float32(1.0 + math.Ldexp(1.0, -(k-1)))
		c.F32TriA = append(c.F32TriA, math.Float32bits(a))
		c.F32TriB = append(c.F32TriB, math.Float32bits(a))
		c.F32TriC = append(c.F32TriC, math.Float32bits(addend))
	}
	// Special-value triples: 0*Inf+1, Inf*0+NaN, subnormal*subnormal+normal, etc.
	triCorners := [][3]uint32{
		{0x00000000, 0x7f800000, 0x3f800000},
		{0x80000000, 0x7f800000, 0x80000000},
		{0x7f800000, 0x3f800000, 0xff800000},
		{0x7fc00001, 0x3f800000, 0x3f800000},
		{0x3f800000, 0xffc01234, 0x3f800000},
		{0x3f800000, 0x3f800000, 0x7f800001},
		{0x00000001, 0x3f000000, 0x00000001}, // subnormal round-to-even in FMA
		{0x7f7fffff, 0x40000000, 0xff7fffff}, // intermediate overflow rescued by FMA!
	}
	for _, tc := range triCorners {
		c.F32TriA = append(c.F32TriA, tc[0])
		c.F32TriB = append(c.F32TriB, tc[1])
		c.F32TriC = append(c.F32TriC, tc[2])
	}
	for len(c.F32TriA) < 4096 {
		c.F32TriA = append(c.F32TriA, DrawF32FromTape(t))
		c.F32TriB = append(c.F32TriB, DrawF32FromTape(t))
		c.F32TriC = append(c.F32TriC, DrawF32FromTape(t))
	}

	// 4. Integer ops (__popc, __byte_perm, eg_emu_prmt, arith; total 2048).
	intCorners := []uint32{0, 1, 2, 0x7fffffff, 0x80000000, 0xffffffff, 0x55555555, 0xaaaaaaaa, 0x01234567, 0x89abcdef}
	for _, a := range intCorners {
		for _, b := range intCorners {
			c.IntA = append(c.IntA, a)
			c.IntB = append(c.IntB, b)
			c.IntSel = append(c.IntSel, uint32(t.Uint64()&0xffff))
		}
	}
	for len(c.IntA) < 2048 {
		c.IntA = append(c.IntA, uint32(t.Uint64()))
		c.IntB = append(c.IntB, uint32(t.Uint64()))
		c.IntSel = append(c.IntSel, uint32(t.Uint64()&0xffff))
	}

	// 5. Warp shuffle & vote cases (64 cases x 32 lanes).
	// Explicitly includes full-warp, 8-lane sub-warp masks, widths {2,4,8,16,32},
	// and laneMask >= width (directly probing cudahostemu.h:1461's width handling).
	c.ShflCases = []ShflCase{
		{Mask: 0xffffffff, Param: 0, Width: 32, PredBits: 0x00000000},
		{Mask: 0xffffffff, Param: 31, Width: 32, PredBits: 0xffffffff},
		{Mask: 0xffffffff, Param: 1, Width: 32, PredBits: 0xaaaaaaaa},
		{Mask: 0xffffffff, Param: 16, Width: 32, PredBits: 0x80000000},
		{Mask: 0xffffffff, Param: 3, Width: 8, PredBits: 0x0f0f0f0f},
		{Mask: 0xffffffff, Param: 7, Width: 8, PredBits: 0x00ff00ff},
		{Mask: 0xffffffff, Param: 8, Width: 8, PredBits: 0x12345678},  // laneMask == width (key probe!)
		{Mask: 0xffffffff, Param: 16, Width: 8, PredBits: 0x87654321}, // laneMask > width (key probe!)
		{Mask: 0xffffffff, Param: 2, Width: 4, PredBits: 0x01010101},
		{Mask: 0xffffffff, Param: 4, Width: 4, PredBits: 0x00000001}, // laneMask == width
		{Mask: 0xffffffff, Param: 1, Width: 2, PredBits: 0x55555555},
		{Mask: 0xffffffff, Param: 5, Width: 16, PredBits: 0xffff0000},
		// Disjoint 8-lane sub-warp mask sentinel: Mask == 0x000000ff tells kernel
		// to run 4 disjoint groups (0xff << (8*grp)) simultaneously.
		{Mask: 0x000000ff, Param: 3, Width: 8, PredBits: 0xaa33cc55},
		{Mask: 0x000000ff, Param: 2, Width: 8, PredBits: 0xff00ff00},
		{Mask: 0x000000ff, Param: 7, Width: 8, PredBits: 0x01020408},
		{Mask: 0x000000ff, Param: 1, Width: 4, PredBits: 0x80402010},
	}
	widths := [...]int32{2, 4, 8, 16, 32}
	for len(c.ShflCases) < 64 {
		w := widths[t.IntN(len(widths))]
		mask := uint32(0xffffffff)
		if t.IntN(4) == 0 && w <= 8 {
			mask = 0x000000ff // disjoint 8-lane groups
		}
		param := int32(t.IntN(int(w)))
		if mask == 0xffffffff && t.IntN(5) == 0 {
			param = int32(t.IntN(32)) // allow param >= width on full-warp mask
		}
		c.ShflCases = append(c.ShflCases, ShflCase{
			Mask:     mask,
			Param:    param,
			Width:    w,
			PredBits: uint32(t.Uint64()),
		})
	}
	c.ShflVals = make([]uint32, len(c.ShflCases)*32)
	for i := range c.ShflVals {
		c.ShflVals[i] = uint32(t.Uint64())
	}

	// 6. Atomic single-op operands (256 u32/i32 pairs + 256 f32 pairs).
	for _, a := range intCorners {
		for _, b := range intCorners {
			c.AtomU32A = append(c.AtomU32A, a)
			c.AtomU32B = append(c.AtomU32B, b)
		}
	}
	for len(c.AtomU32A) < 256 {
		c.AtomU32A = append(c.AtomU32A, uint32(t.Uint64()))
		c.AtomU32B = append(c.AtomU32B, uint32(t.Uint64()))
	}
	for _, a := range smallCorners[:16] {
		for _, b := range smallCorners[:16] {
			c.AtomF32A = append(c.AtomF32A, a)
			c.AtomF32B = append(c.AtomF32B, b)
		}
	}

	if t.Done() {
		panic(fmt.Sprintf("BuildFamily1Corpus: fuzztape exhausted (%d/%d bytes)", t.Pos(), t.Len()))
	}
	return c
}

// MarshalBinary encodes c into a deterministic little-endian byte blob.
func (c *Family1Corpus) MarshalBinary() []byte {
	var buf bytes.Buffer
	writeU32Slice := func(s []uint32) {
		_ = binary.Write(&buf, binary.LittleEndian, uint32(len(s)))
		_ = binary.Write(&buf, binary.LittleEndian, s)
	}
	writeU32Slice(c.F32Unary)
	writeU32Slice(c.F32BinA)
	writeU32Slice(c.F32BinB)
	writeU32Slice(c.F32TriA)
	writeU32Slice(c.F32TriB)
	writeU32Slice(c.F32TriC)
	writeU32Slice(c.IntA)
	writeU32Slice(c.IntB)
	writeU32Slice(c.IntSel)
	writeU32Slice(c.ShflVals)
	_ = binary.Write(&buf, binary.LittleEndian, uint32(len(c.ShflCases)))
	for _, sc := range c.ShflCases {
		_ = binary.Write(&buf, binary.LittleEndian, sc.Mask)
		_ = binary.Write(&buf, binary.LittleEndian, sc.Param)
		_ = binary.Write(&buf, binary.LittleEndian, sc.Width)
		_ = binary.Write(&buf, binary.LittleEndian, sc.PredBits)
	}
	writeU32Slice(c.AtomU32A)
	writeU32Slice(c.AtomU32B)
	writeU32Slice(c.AtomF32A)
	writeU32Slice(c.AtomF32B)
	return buf.Bytes()
}

// SHA256 returns the hex SHA-256 digest of c's binary encoding.
func (c *Family1Corpus) SHA256() string {
	sum := sha256.Sum256(c.MarshalBinary())
	return hex.EncodeToString(sum[:])
}

// UnmarshalFamily1Corpus decodes a binary blob written by MarshalBinary.
func UnmarshalFamily1Corpus(data []byte) (*Family1Corpus, error) {
	r := bytes.NewReader(data)
	readU32Slice := func() ([]uint32, error) {
		var n uint32
		if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
			return nil, err
		}
		s := make([]uint32, n)
		if err := binary.Read(r, binary.LittleEndian, s); err != nil {
			return nil, err
		}
		return s, nil
	}
	var err error
	c := &Family1Corpus{}
	if c.F32Unary, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("f32_unary: %w", err)
	}
	if c.F32BinA, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("f32_bin_a: %w", err)
	}
	if c.F32BinB, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("f32_bin_b: %w", err)
	}
	if c.F32TriA, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("f32_tri_a: %w", err)
	}
	if c.F32TriB, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("f32_tri_b: %w", err)
	}
	if c.F32TriC, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("f32_tri_c: %w", err)
	}
	if c.IntA, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("int_a: %w", err)
	}
	if c.IntB, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("int_b: %w", err)
	}
	if c.IntSel, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("int_sel: %w", err)
	}
	if c.ShflVals, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("shfl_vals: %w", err)
	}
	var nsc uint32
	if err := binary.Read(r, binary.LittleEndian, &nsc); err != nil {
		return nil, fmt.Errorf("shfl_cases len: %w", err)
	}
	c.ShflCases = make([]ShflCase, nsc)
	for i := range c.ShflCases {
		if err := binary.Read(r, binary.LittleEndian, &c.ShflCases[i].Mask); err != nil {
			return nil, err
		}
		if err := binary.Read(r, binary.LittleEndian, &c.ShflCases[i].Param); err != nil {
			return nil, err
		}
		if err := binary.Read(r, binary.LittleEndian, &c.ShflCases[i].Width); err != nil {
			return nil, err
		}
		if err := binary.Read(r, binary.LittleEndian, &c.ShflCases[i].PredBits); err != nil {
			return nil, err
		}
	}
	if c.AtomU32A, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("atom_u32_a: %w", err)
	}
	if c.AtomU32B, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("atom_u32_b: %w", err)
	}
	if c.AtomF32A, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("atom_f32_a: %w", err)
	}
	if c.AtomF32B, err = readU32Slice(); err != nil {
		return nil, fmt.Errorf("atom_f32_b: %w", err)
	}
	return c, nil
}

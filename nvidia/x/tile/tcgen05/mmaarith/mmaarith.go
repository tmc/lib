package mmaarith

import "math/bits"

// CanonicalNaN is the exact quiet NaN bit pattern produced by Blackwell tcgen05
// F32 MMA instructions for all NaN-producing inputs and invalid operations.
const CanonicalNaN uint32 = 0x7fffffff

const (
	f32SignMask = 0x80000000
	f32ExpMask  = 0x7f800000
	f32FracMask = 0x007fffff
	f32ExpBias  = 127
	f32PosZero  = 0x00000000
	f32PosInf   = 0x7f800000
	f32NegInf   = 0xff800000

	// rawWindowFracBits is the shared 25-bit raw-exponent window width used by
	// tcgen05 kind::f16 (BF16/F16) and kind::mxf8f6f4 (scale_vec::1X) paths.
	// Do NOT use this constant for NVFP4 or MXF4/MXF4NVF4 paths.
	rawWindowFracBits = 25

	// bf16MinWindowRawExp is the lowest raw exponent used to anchor the BF16
	// accumulation window on Blackwell tcgen05 hardware.
	bf16MinWindowRawExp = -133

	// mxf8MinWindowRawExp is the lowest raw exponent used to anchor the
	// kind::mxf8f6f4 (scale_vec::1X E4M3/UE8M0) accumulation window.
	// Measured on GB300 (sm_103a) hardware via preregistered thermometer
	// probes (distinct outputs for -134/-133/-132/-131); B200 (sm_100a) is
	// untested in max_raw_exp < -133, so the absence of this floor in
	// sf-tensor/tcgen05@d96b821 is an upstream model gap until proven
	// otherwise.
	mxf8MinWindowRawExp = -133
)

type fpClass uint8

const (
	fpFinite fpClass = iota
	fpPosInf
	fpNegInf
	fpNaN
)

type decodedFP struct {
	class  fpClass
	mant   int64
	valExp int
	rawExp int
}

type rawTerm struct {
	mant   int64
	valExp int
}

// BF16Dot computes one output element of a Blackwell tcgen05 kind::f16
// BF16 x BF16 -> F32 dot-accumulate instruction (K=16):
//
//	D = dot(a, b) + c
//
// All inputs and the output are raw IEEE/BF16 bit patterns; no host floating
// point arithmetic is used.
func BF16Dot(a, b *[16]uint16, c uint32) uint32 {
	return rawWindowDot16(a, b, c, decodeBF16, rawWindowFracBits, true, bf16MinWindowRawExp)
}

// F16Dot computes one output element of a Blackwell tcgen05 kind::f16
// IEEE FP16 x FP16 -> F32 dot-accumulate instruction (K=16):
//
//	D = dot(a, b) + c
//
// Unlike [BF16Dot], FP16 does not apply the -133 minimum window raw-exponent
// clamp. All inputs and the output are raw bit patterns; no host floating point
// arithmetic is used.
func F16Dot(a, b *[16]uint16, c uint32) uint32 {
	return rawWindowDot16(a, b, c, decodeF16, rawWindowFracBits, false, 0)
}

// MXF8Dot computes one output element of a Blackwell tcgen05 kind::mxf8f6f4
// scale_vec::1X E4M3 x E4M3 -> F32 dot-accumulate instruction with UE8M0 block
// scales (K=32):
//
//	D = (scaleA * scaleB) * dot(a, b) + c
//
// E4M3 encodings 0x7f and 0xff are NaN (E4M3 has no infinities). UE8M0 encoding
// 0xff is NaN; all other byte values represent 2^(bits-127). All inputs and the
// output are raw bit patterns; no host floating point arithmetic is used.
func MXF8Dot(a, b *[32]byte, scaleA, scaleB byte, c uint32) uint32 {
	return mxf8RawWindowDot32(a, b, scaleA, scaleB, c, rawWindowFracBits)
}

func decodeBF16(bits uint16) decodedFP {
	sign := int64(1)
	if bits&0x8000 != 0 {
		sign = -1
	}
	exp := int((bits >> 7) & 0xff)
	frac := int64(bits & 0x7f)
	if exp == 0xff {
		if frac != 0 {
			return decodedFP{class: fpNaN}
		}
		if sign < 0 {
			return decodedFP{class: fpNegInf}
		}
		return decodedFP{class: fpPosInf}
	}
	var mant int64
	var rawExp int
	if exp == 0 {
		mant = frac
		rawExp = 1 - f32ExpBias
	} else {
		mant = (1 << 7) | frac
		rawExp = exp - f32ExpBias
	}
	return decodedFP{
		class:  fpFinite,
		mant:   sign * mant,
		valExp: rawExp - 7,
		rawExp: rawExp,
	}
}

func decodeF16(bits uint16) decodedFP {
	sign := int64(1)
	if bits&0x8000 != 0 {
		sign = -1
	}
	exp := int((bits >> 10) & 0x1f)
	frac := int64(bits & 0x3ff)
	if exp == 0x1f {
		if frac != 0 {
			return decodedFP{class: fpNaN}
		}
		if sign < 0 {
			return decodedFP{class: fpNegInf}
		}
		return decodedFP{class: fpPosInf}
	}
	var mant int64
	var rawExp int
	if exp == 0 {
		mant = frac
		rawExp = 1 - 15
	} else {
		mant = (1 << 10) | frac
		rawExp = exp - 15
	}
	return decodedFP{
		class:  fpFinite,
		mant:   sign * mant,
		valExp: rawExp - 10,
		rawExp: rawExp,
	}
}

func decodeE4M3(bits byte) decodedFP {
	sign := int64(1)
	if bits&0x80 != 0 {
		sign = -1
	}
	exp := int((bits >> 3) & 0x0f)
	frac := int64(bits & 0x07)
	if exp == 0x0f && frac == 0x07 {
		return decodedFP{class: fpNaN}
	}
	var mant int64
	var rawExp int
	if exp == 0 {
		mant = frac
		rawExp = 1 - 7
	} else {
		mant = (1 << 3) | frac
		rawExp = exp - 7
	}
	return decodedFP{
		class:  fpFinite,
		mant:   sign * mant,
		valExp: rawExp - 3,
		rawExp: rawExp,
	}
}

func decodeF32(bits uint32) decodedFP {
	sign := int64(1)
	if bits&f32SignMask != 0 {
		sign = -1
	}
	exp := int((bits & f32ExpMask) >> 23)
	frac := int64(bits & f32FracMask)
	if exp == 0xff {
		if frac != 0 {
			return decodedFP{class: fpNaN}
		}
		if sign < 0 {
			return decodedFP{class: fpNegInf}
		}
		return decodedFP{class: fpPosInf}
	}
	var mant int64
	var rawExp int
	if exp == 0 {
		mant = frac
		rawExp = 1 - f32ExpBias
	} else {
		mant = (1 << 23) | frac
		rawExp = exp - f32ExpBias
	}
	return decodedFP{
		class:  fpFinite,
		mant:   sign * mant,
		valExp: rawExp - 23,
		rawExp: rawExp,
	}
}

// Integer range proof for windowFracBits = 25:
//
// Every nonzero term satisfies windowExp >= termRawExp, so quantumExp >= termRawExp - 25:
//   - BF16 product: |mant| < 2^16, valExp - quantumExp <= 25 - 14 = 11 -> |term| < 2^27.
//   - F16 product:  |mant| < 2^22, valExp - quantumExp <= 25 - 20 = 5  -> |term| < 2^27.
//   - E4M3 product: |mant| < 2^8,  valExp - quantumExp <= 25 - 6  = 19 -> |term| < 2^27.
//   - F32 C term:   |mant| < 2^24, valExp - quantumExp <= 25 - 23 = 2  -> |term| < 2^26.
//
// Summing at most 32 products plus C yields |units| < 32*2^27 + 2^26 < 2^33,
// well within int64 (max 2^63-1) with over 30 bits of headroom.

func rawWindowDot16(
	a, b *[16]uint16,
	c uint32,
	decode func(uint16) decodedFP,
	windowFracBits int,
	hasMinWindow bool,
	minWindowRawExp int,
) uint32 {
	var terms [17]rawTerm
	nTerms := 0
	var hasRawExp bool
	var maxRawExp int
	var hasPosInf, hasNegInf bool

	for k := 0; k < 16; k++ {
		da := decode(a[k])
		db := decode(b[k])
		if da.class == fpNaN || db.class == fpNaN {
			return CanonicalNaN
		}
		if da.class == fpPosInf || da.class == fpNegInf || db.class == fpPosInf || db.class == fpNegInf {
			aZero := da.class == fpFinite && da.mant == 0
			bZero := db.class == fpFinite && db.mant == 0
			if aZero || bZero {
				return CanonicalNaN
			}
			aNeg := da.class == fpNegInf || (da.class == fpFinite && da.mant < 0)
			bNeg := db.class == fpNegInf || (db.class == fpFinite && db.mant < 0)
			if aNeg != bNeg {
				hasNegInf = true
			} else {
				hasPosInf = true
			}
			continue
		}
		prodMant := da.mant * db.mant
		prodValExp := da.valExp + db.valExp
		terms[nTerms] = rawTerm{mant: prodMant, valExp: prodValExp}
		nTerms++
		if prodMant != 0 {
			prodRaw := da.rawExp + db.rawExp
			if !hasRawExp || prodRaw > maxRawExp {
				maxRawExp = prodRaw
				hasRawExp = true
			}
		}
	}

	dc := decodeF32(c)
	if dc.class == fpNaN {
		return CanonicalNaN
	}
	if dc.class == fpPosInf {
		hasPosInf = true
	} else if dc.class == fpNegInf {
		hasNegInf = true
	}

	if hasPosInf && hasNegInf {
		return CanonicalNaN
	}
	if hasPosInf {
		return f32PosInf
	}
	if hasNegInf {
		return f32NegInf
	}

	terms[nTerms] = rawTerm{mant: dc.mant, valExp: dc.valExp}
	nTerms++
	if dc.mant != 0 {
		if !hasRawExp || dc.rawExp > maxRawExp {
			maxRawExp = dc.rawExp
			hasRawExp = true
		}
	}

	if !hasRawExp {
		return f32PosZero
	}

	windowExp := maxRawExp
	if hasMinWindow && windowExp < minWindowRawExp {
		windowExp = minWindowRawExp
	}
	quantumExp := windowExp - windowFracBits

	var units int64
	for i := 0; i < nTerms; i++ {
		units += truncIntToQuantum(terms[i].mant, terms[i].valExp, quantumExp)
	}
	return roundIntToF32RZ(units, quantumExp)
}

func mxf8RawWindowDot32(
	a, b *[32]byte,
	scaleA, scaleB byte,
	c uint32,
	windowFracBits int,
) uint32 {
	if scaleA == 0xff || scaleB == 0xff {
		return CanonicalNaN
	}
	scaleRaw := (int(scaleA) - 127) + (int(scaleB) - 127)

	var products [32]rawTerm
	var hasProductRaw bool
	var maxProductRaw int

	for k := 0; k < 32; k++ {
		da := decodeE4M3(a[k])
		db := decodeE4M3(b[k])
		if da.class == fpNaN || db.class == fpNaN {
			return CanonicalNaN
		}
		prodMant := da.mant * db.mant
		prodValExp := da.valExp + db.valExp + scaleRaw
		products[k] = rawTerm{mant: prodMant, valExp: prodValExp}
		if prodMant != 0 {
			prodRaw := da.rawExp + db.rawExp + scaleRaw
			if !hasProductRaw || prodRaw > maxProductRaw {
				maxProductRaw = prodRaw
				hasProductRaw = true
			}
		}
	}

	dc := decodeF32(c)
	if dc.class == fpNaN {
		return CanonicalNaN
	}
	if dc.class == fpPosInf {
		return f32PosInf
	}
	if dc.class == fpNegInf {
		return f32NegInf
	}

	if !hasProductRaw {
		if c&0x7fffffff == 0 {
			return f32PosZero
		}
		return c
	}

	windowExp := maxProductRaw
	if dc.mant != 0 && dc.rawExp > windowExp {
		windowExp = dc.rawExp
	}
	if windowExp < mxf8MinWindowRawExp {
		windowExp = mxf8MinWindowRawExp
	}
	quantumExp := windowExp - windowFracBits

	units := truncIntToQuantum(dc.mant, dc.valExp, quantumExp)
	for k := 0; k < 32; k++ {
		units += truncIntToQuantum(products[k].mant, products[k].valExp, quantumExp)
	}
	return roundIntToF32RZ(units, quantumExp)
}

// truncIntToQuantum converts mant * 2^valueExp into signed integer units of
// 2^quantumExp by truncating toward zero for both signs.
func truncIntToQuantum(mant int64, valueExp, quantumExp int) int64 {
	if mant == 0 {
		return 0
	}
	shift := valueExp - quantumExp
	if shift >= 0 {
		return mant << uint(shift)
	}
	rshift := uint(-shift)
	if rshift >= 64 {
		return 0
	}
	if mant < 0 {
		return -int64(uint64(-mant) >> rshift)
	}
	return int64(uint64(mant) >> rshift)
}

// roundIntToF32RZ converts units * 2^valueExp to an IEEE F32 bit pattern by
// rounding toward zero (truncating discarded magnitude bits).
func roundIntToF32RZ(units int64, valueExp int) uint32 {
	if units == 0 {
		return f32PosZero
	}

	var signBit uint32
	var mant uint64
	if units < 0 {
		signBit = f32SignMask
		mant = uint64(-units)
	} else {
		mant = uint64(units)
	}

	exp := bits.Len64(mant) - 1 + valueExp
	if exp > 127 {
		return signBit | f32PosInf
	}

	if exp >= -126 {
		shift := valueExp - exp + 23
		var roundedMant uint64
		if shift >= 0 {
			roundedMant = mant << uint(shift)
		} else {
			rshift := uint(-shift)
			if rshift < 64 {
				roundedMant = mant >> rshift
			}
		}
		if roundedMant >= (1 << 24) {
			exp++
			roundedMant >>= 1
			if exp > 127 {
				return signBit | f32PosInf
			}
		}
		return signBit | (uint32(exp+f32ExpBias) << 23) | uint32(roundedMant&f32FracMask)
	}

	shift := valueExp + 149
	var roundedMant uint64
	if shift >= 0 {
		roundedMant = mant << uint(shift)
	} else {
		rshift := uint(-shift)
		if rshift < 64 {
			roundedMant = mant >> rshift
		}
	}
	if roundedMant == 0 {
		return f32PosZero
	}
	if roundedMant >= (1 << 23) {
		return signBit | (1 << 23)
	}
	return signBit | uint32(roundedMant)
}

package kernelfuzz

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"

	"github.com/tmc/fuzztape"
)

// DType identifies an element floating-point representation for dtype-aware
// fuzz tensor generation and FP64 reference decoding.
type DType uint8

const (
	// DTypeF32 is IEEE-754 binary32 (1 sign, 8 exponent, 23 mantissa).
	DTypeF32 DType = iota
	// DTypeF16 is IEEE-754 binary16 (1 sign, 5 exponent, 10 mantissa; max 65504).
	DTypeF16
	// DTypeBF16 is bfloat16 (1 sign, 8 exponent, 7 mantissa; truncated binary32).
	DTypeBF16
	// DTypeFP8E4M3 is OCP FP8 E4M3FN (1 sign, 4 exponent, 3 mantissa; max 448,
	// 0x7f/0xff are NaN, no Infinity).
	DTypeFP8E4M3
	// DTypeFP8E5M2 is OCP FP8 E5M2 (1 sign, 5 exponent, 2 mantissa; max 57344,
	// 0x7c/0xfc are ±Inf, 0x7d..0x7f/0xfd..0xff are NaN).
	DTypeFP8E5M2
)

// String returns the canonical lowercase name of d.
func (d DType) String() string {
	switch d {
	case DTypeF32:
		return "f32"
	case DTypeF16:
		return "f16"
	case DTypeBF16:
		return "bf16"
	case DTypeFP8E4M3:
		return "fp8_e4m3"
	case DTypeFP8E5M2:
		return "fp8_e5m2"
	default:
		return fmt.Sprintf("DType(%d)", uint8(d))
	}
}

// ElemBytes returns the encoded size in bytes of a single element of d, or 0
// for an unrecognized DType.
func (d DType) ElemBytes() int {
	switch d {
	case DTypeF32:
		return 4
	case DTypeF16, DTypeBF16:
		return 2
	case DTypeFP8E4M3, DTypeFP8E5M2:
		return 1
	default:
		return 0
	}
}

// HasInf reports whether d has distinct ±Inf encodings. OCP E4M3FN has no Inf.
func (d DType) HasInf() bool {
	return d == DTypeF32 || d == DTypeF16 || d == DTypeBF16 || d == DTypeFP8E5M2
}

// MaxFinite returns the largest positive finite value representable in d.
func (d DType) MaxFinite() float64 {
	switch d {
	case DTypeF32:
		return math.MaxFloat32
	case DTypeF16:
		return 65504.0
	case DTypeBF16:
		return float64(BF16ToFloat32(0x7f7f))
	case DTypeFP8E4M3:
		return 448.0
	case DTypeFP8E5M2:
		return 57344.0
	default:
		return 0
	}
}

// MinNormal returns the smallest positive normal value representable in d.
func (d DType) MinNormal() float64 {
	switch d {
	case DTypeF32:
		return float64(math.Float32frombits(0x00800000))
	case DTypeF16:
		return float64(F16ToFloat32(0x0400))
	case DTypeBF16:
		return float64(BF16ToFloat32(0x0080))
	case DTypeFP8E4M3:
		return float64(FP8E4M3ToFloat32(0x08))
	case DTypeFP8E5M2:
		return float64(FP8E5M2ToFloat32(0x04))
	default:
		return 0
	}
}

// SmallestSubnormal returns the smallest positive nonzero subnormal in d.
func (d DType) SmallestSubnormal() float64 {
	switch d {
	case DTypeF32:
		return math.SmallestNonzeroFloat32
	case DTypeF16:
		return float64(F16ToFloat32(0x0001))
	case DTypeBF16:
		return float64(BF16ToFloat32(0x0001))
	case DTypeFP8E4M3:
		return float64(FP8E4M3ToFloat32(0x01))
	case DTypeFP8E5M2:
		return float64(FP8E5M2ToFloat32(0x01))
	default:
		return 0
	}
}

// Float32ToBF16 rounds f to bfloat16 using IEEE round-to-nearest-even (RNE).
// NaNs are canonicalized to quiet NaN preserving sign and high payload bits.
func Float32ToBF16(f float32) uint16 {
	bits := math.Float32bits(f)
	if bits&0x7fffffff > 0x7f800000 {
		return uint16(bits>>16) | 0x0040
	}
	if bits&0x7fffffff == 0x7f800000 {
		return uint16(bits >> 16)
	}
	roundingBias := uint32(0x7fff) + ((bits >> 16) & 1)
	return uint16((bits + roundingBias) >> 16)
}

// BF16ToFloat32 converts bfloat16 bits h to float32 exactly.
func BF16ToFloat32(h uint16) float32 {
	return math.Float32frombits(uint32(h) << 16)
}

// Float32ToF16 rounds f to IEEE-754 binary16 using RNE. Values whose magnitude
// rounds past 65504 overflow to ±Inf; NaNs are encoded as quiet NaNs.
func Float32ToF16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff)
	mant := bits & 0x7fffff

	if exp == 0xff {
		if mant == 0 {
			return sign | 0x7c00
		}
		return sign | 0x7e00 | uint16(mant>>13)
	}
	if exp == 0 {
		return sign
	}

	e := exp - 127
	if e >= -14 {
		hExp := e + 15
		hMant := mant >> 13
		rem := mant & 0x1fff
		const half = uint32(1 << 12)
		if rem > half || (rem == half && (hMant&1) != 0) {
			hMant++
			if hMant == 0x400 {
				hMant = 0
				hExp++
			}
		}
		if hExp >= 31 {
			return sign | 0x7c00
		}
		return sign | uint16(hExp<<10) | uint16(hMant)
	}
	if e < -25 {
		return sign
	}
	sig := uint32(0x800000) | mant
	shift := uint(-1 - e) // in [14, 24]
	hMant := sig >> shift
	rem := sig & ((uint32(1) << shift) - 1)
	half := uint32(1) << (shift - 1)
	if rem > half || (rem == half && (hMant&1) != 0) {
		hMant++
	}
	// If subnormal rounds up to 0x400, that bit pattern is MinNormal (exp=1, mant=0).
	return sign | uint16(hMant)
}

// F16ToFloat32 converts IEEE-754 binary16 bits h to float32 exactly.
func F16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1f)
	mant := uint32(h & 0x3ff)

	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		f32Exp := uint32(113) // 127 - 14
		for mant&0x400 == 0 {
			mant <<= 1
			f32Exp--
		}
		return math.Float32frombits(sign | (f32Exp << 23) | ((mant & 0x3ff) << 13))
	case 31:
		if mant == 0 {
			return math.Float32frombits(sign | 0x7f800000)
		}
		return math.Float32frombits(sign | 0x7fc00000 | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	}
}

// Float32ToFP8E4M3 rounds f to OCP FP8 E4M3FN using RNE. Finite magnitudes
// above 448 saturate to ±448 (0x7e/0xfe); NaN and ±Inf encode as NaN
// (0x7f/0xff) because E4M3FN has no Infinity encoding.
func Float32ToFP8E4M3(f float32) uint8 {
	bits := math.Float32bits(f)
	sign := uint8((bits >> 24) & 0x80)
	exp := int((bits >> 23) & 0xff)
	mant := bits & 0x7fffff

	if exp == 0xff {
		return sign | 0x7f
	}
	if exp == 0 {
		return sign
	}

	e := exp - 127
	if e >= -6 {
		fExp := e + 7
		fMant := mant >> 20
		rem := mant & 0xfffff
		const half = uint32(1 << 19)
		if rem > half || (rem == half && (fMant&1) != 0) {
			fMant++
			if fMant == 8 {
				fMant = 0
				fExp++
			}
		}
		if fExp > 15 || (fExp == 15 && fMant >= 7) {
			return sign | 0x7e
		}
		return sign | uint8(fExp<<3) | uint8(fMant)
	}
	if e < -10 {
		return sign
	}
	sig := uint32(0x800000) | mant
	shift := uint(14 - e) // in [21, 24]
	fMant := sig >> shift
	rem := sig & ((uint32(1) << shift) - 1)
	half := uint32(1) << (shift - 1)
	if rem > half || (rem == half && (fMant&1) != 0) {
		fMant++
	}
	// If subnormal rounds up to 0x08, that bit pattern is MinNormal (exp=1, mant=0).
	return sign | uint8(fMant)
}

// FP8E4M3ToFloat32 converts OCP FP8 E4M3FN byte v to float32 exactly.
func FP8E4M3ToFloat32(v uint8) float32 {
	sign := uint32(v>>7) << 31
	exp := uint32((v >> 3) & 0x0f)
	mant := uint32(v & 0x07)

	if exp == 15 && mant == 7 {
		return math.Float32frombits(sign | 0x7fc00000)
	}
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		f32Exp := uint32(121) // 127 - 6
		for mant&0x08 == 0 {
			mant <<= 1
			f32Exp--
		}
		return math.Float32frombits(sign | (f32Exp << 23) | ((mant & 0x07) << 20))
	}
	return math.Float32frombits(sign | ((exp + 120) << 23) | (mant << 20))
}

// Float32ToFP8E5M2 rounds f to OCP FP8 E5M2 using RNE. Magnitudes rounding
// past 57344 overflow to ±Inf (0x7c/0xfc); NaNs encode as quiet NaN (0x7e/0x7f).
func Float32ToFP8E5M2(f float32) uint8 {
	bits := math.Float32bits(f)
	sign := uint8((bits >> 24) & 0x80)
	exp := int((bits >> 23) & 0xff)
	mant := bits & 0x7fffff

	if exp == 0xff {
		if mant == 0 {
			return sign | 0x7c
		}
		return sign | 0x7e | uint8(mant>>21)
	}
	if exp == 0 {
		return sign
	}

	e := exp - 127
	if e >= -14 {
		fExp := e + 15
		fMant := mant >> 21
		rem := mant & 0x1fffff
		const half = uint32(1 << 20)
		if rem > half || (rem == half && (fMant&1) != 0) {
			fMant++
			if fMant == 4 {
				fMant = 0
				fExp++
			}
		}
		if fExp >= 31 {
			return sign | 0x7c
		}
		return sign | uint8(fExp<<2) | uint8(fMant)
	}
	if e < -17 {
		return sign
	}
	sig := uint32(0x800000) | mant
	shift := uint(7 - e) // in [22, 24]
	fMant := sig >> shift
	rem := sig & ((uint32(1) << shift) - 1)
	half := uint32(1) << (shift - 1)
	if rem > half || (rem == half && (fMant&1) != 0) {
		fMant++
	}
	// If subnormal rounds up to 0x04, that bit pattern is MinNormal (exp=1, mant=0).
	return sign | uint8(fMant)
}

// FP8E5M2ToFloat32 converts OCP FP8 E5M2 byte v to float32 exactly.
func FP8E5M2ToFloat32(v uint8) float32 {
	sign := uint32(v>>7) << 31
	exp := uint32((v >> 2) & 0x1f)
	mant := uint32(v & 0x03)

	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		f32Exp := uint32(113) // 127 - 14
		for mant&0x04 == 0 {
			mant <<= 1
			f32Exp--
		}
		return math.Float32frombits(sign | (f32Exp << 23) | ((mant & 0x03) << 21))
	case 31:
		if mant == 0 {
			return math.Float32frombits(sign | 0x7f800000)
		}
		return math.Float32frombits(sign | 0x7fc00000 | (mant << 21))
	default:
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 21))
	}
}

func u32LE(v uint32) []byte {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	return b[:]
}

func u16LE(v uint16) []byte {
	var b [2]byte
	binary.LittleEndian.PutUint16(b[:], v)
	return b[:]
}

// BoundaryValues returns canonical raw little-endian encodings of d's boundary
// values: -0.0, ±SmallestSubnormal, ±MaxSubnormal, ±MinNormal, and ±MaxFinite.
// When allowNonFinite is true, NaN (and ±Inf for dtypes with Infinity) are
// prepended.
func (d DType) BoundaryValues(allowNonFinite bool) [][]byte {
	var out [][]byte
	switch d {
	case DTypeF32:
		if allowNonFinite {
			out = append(out, u32LE(0x7fc00000), u32LE(0x7fc00042), u32LE(0x7f800000), u32LE(0xff800000))
		}
		out = append(out,
			u32LE(0x80000000), // -0.0
			u32LE(0x00000001), // +SmallestSubnormal
			u32LE(0x80000001), // -SmallestSubnormal
			u32LE(0x007fffff), // +MaxSubnormal
			u32LE(0x807fffff), // -MaxSubnormal
			u32LE(0x00800000), // +MinNormal
			u32LE(0x80800000), // -MinNormal
			u32LE(0x7f7fffff), // +MaxFinite
			u32LE(0xff7fffff), // -MaxFinite
		)
	case DTypeF16:
		if allowNonFinite {
			out = append(out, u16LE(0x7e00), u16LE(0xfe01), u16LE(0x7c00), u16LE(0xfc00))
		}
		out = append(out,
			u16LE(0x8000), // -0.0
			u16LE(0x0001), // +SmallestSubnormal (2^-24)
			u16LE(0x8001), // -SmallestSubnormal
			u16LE(0x03ff), // +MaxSubnormal
			u16LE(0x83ff), // -MaxSubnormal
			u16LE(0x0400), // +MinNormal (2^-14)
			u16LE(0x8400), // -MinNormal
			u16LE(0x7bff), // +MaxFinite (65504)
			u16LE(0xfbff), // -MaxFinite (-65504)
		)
	case DTypeBF16:
		if allowNonFinite {
			out = append(out, u16LE(0x7fc0), u16LE(0xffc1), u16LE(0x7f80), u16LE(0xff80))
		}
		out = append(out,
			u16LE(0x8000), // -0.0
			u16LE(0x0001), // +SmallestSubnormal (2^-133)
			u16LE(0x8001), // -SmallestSubnormal
			u16LE(0x007f), // +MaxSubnormal
			u16LE(0x807f), // -MaxSubnormal
			u16LE(0x0080), // +MinNormal (2^-126)
			u16LE(0x8080), // -MinNormal
			u16LE(0x7f7f), // +MaxFinite
			u16LE(0xff7f), // -MaxFinite
		)
	case DTypeFP8E4M3:
		if allowNonFinite {
			// OCP E4M3FN has only 0x7f and 0xff as NaN and no Inf encoding.
			out = append(out, []byte{0x7f}, []byte{0xff})
		}
		out = append(out,
			[]byte{0x80}, // -0.0
			[]byte{0x01}, // +SmallestSubnormal (2^-9)
			[]byte{0x81}, // -SmallestSubnormal
			[]byte{0x07}, // +MaxSubnormal (7*2^-9)
			[]byte{0x87}, // -MaxSubnormal
			[]byte{0x08}, // +MinNormal (2^-6)
			[]byte{0x88}, // -MinNormal
			[]byte{0x7e}, // +MaxFinite (448)
			[]byte{0xfe}, // -MaxFinite (-448)
		)
	case DTypeFP8E5M2:
		if allowNonFinite {
			out = append(out, []byte{0x7e}, []byte{0xff}, []byte{0x7c}, []byte{0xfc})
		}
		out = append(out,
			[]byte{0x80}, // -0.0
			[]byte{0x01}, // +SmallestSubnormal (2^-16)
			[]byte{0x81}, // -SmallestSubnormal
			[]byte{0x03}, // +MaxSubnormal (3*2^-16)
			[]byte{0x83}, // -MaxSubnormal
			[]byte{0x04}, // +MinNormal (2^-14)
			[]byte{0x84}, // -MinNormal
			[]byte{0x7b}, // +MaxFinite (57344)
			[]byte{0xfb}, // -MaxFinite (-57344)
		)
	}
	return out
}

func encodeElem(dst []byte, d DType, v float32) {
	switch d {
	case DTypeF32:
		binary.LittleEndian.PutUint32(dst, math.Float32bits(v))
	case DTypeF16:
		binary.LittleEndian.PutUint16(dst, Float32ToF16(v))
	case DTypeBF16:
		binary.LittleEndian.PutUint16(dst, Float32ToBF16(v))
	case DTypeFP8E4M3:
		dst[0] = Float32ToFP8E4M3(v)
	case DTypeFP8E5M2:
		dst[0] = Float32ToFP8E5M2(v)
	}
}

func decodeElem(src []byte, d DType) float64 {
	switch d {
	case DTypeF32:
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(src)))
	case DTypeF16:
		return float64(F16ToFloat32(binary.LittleEndian.Uint16(src)))
	case DTypeBF16:
		return float64(BF16ToFloat32(binary.LittleEndian.Uint16(src)))
	case DTypeFP8E4M3:
		return float64(FP8E4M3ToFloat32(src[0]))
	case DTypeFP8E5M2:
		return float64(FP8E5M2ToFloat32(src[0]))
	default:
		return math.NaN()
	}
}

// DecodeTensorBytes decodes packed little-endian bytes raw of element type d
// into exact float64 values for FP64 reference comparison.
func DecodeTensorBytes(d DType, raw []byte) ([]float64, error) {
	eb := d.ElemBytes()
	if eb == 0 {
		return nil, fmt.Errorf("decode tensor: unsupported dtype %v", d)
	}
	if len(raw)%eb != 0 {
		return nil, fmt.Errorf("decode tensor: byte length %d not a multiple of %s element size %d", len(raw), d, eb)
	}
	n := len(raw) / eb
	out := make([]float64, n)
	for i := range n {
		out[i] = decodeElem(raw[i*eb:(i+1)*eb], d)
	}
	return out, nil
}

func dtypeOutlierScales(d DType) []float32 {
	switch d {
	case DTypeFP8E4M3:
		return []float32{16, 64, 256}
	case DTypeF16, DTypeFP8E5M2:
		return []float32{16, 256, 4096}
	default:
		return outlierScales
	}
}

// DecodeTensor decodes n elements of dtype organized into rows of width cols
// from t. It returns packed little-endian bytes raw (len n*dtype.ElemBytes()),
// exact decoded float64 values f64 for reference evaluation, and the selected
// ValueProfile.
//
// ValuesSpecial and ValuesMixed inject dtype-specific boundary encodings
// (-0.0, subnormals, ±MinNormal, ±MaxFinite, plus NaN and ±Inf when
// allowNonFinite is true). ValuesOutlierChannel and ValuesMixed scale one
// column across rows by a dtype-appropriate power-of-two factor of median(|x|).
func DecodeTensor(t *fuzztape.Tape, dtype DType, n, cols int, allowNonFinite bool) (raw []byte, f64 []float64, profile ValueProfile) {
	eb := dtype.ElemBytes()
	if n <= 0 || eb == 0 {
		return nil, nil, ValuesNominal
	}
	if cols <= 0 {
		cols = n
	}

	mode := ValueProfile(t.Byte() % 4)
	nom := make([]float32, n)
	baseSeed := t.Byte()
	for i := range n {
		var b uint8
		if i < 16 {
			b = t.Byte()
		} else {
			b = uint8((int(baseSeed) + 37*i + 13) & 0xff)
		}
		v := (float32(b) - 127.0) / 85.0
		if v == 0 {
			v = 0.25
		}
		nom[i] = v
	}

	if mode == ValuesOutlierChannel || mode == ValuesMixed {
		med := medianAbs(nom)
		if med == 0 || math.IsNaN(float64(med)) || math.IsInf(float64(med), 0) {
			med = 1.0
		}
		ch := t.IntN(cols)
		scales := dtypeOutlierScales(dtype)
		scale := scales[t.IntN(len(scales))]
		sign := float32(1)
		if t.Bool() {
			sign = -1
		}
		val := sign * scale * med
		maxFin := float32(dtype.MaxFinite())
		if val > maxFin {
			val = maxFin
		} else if val < -maxFin {
			val = -maxFin
		}
		for idx := ch; idx < n; idx += cols {
			nom[idx] = val
		}
	}

	raw = make([]byte, n*eb)
	for i, v := range nom {
		encodeElem(raw[i*eb:(i+1)*eb], dtype, v)
	}

	if mode == ValuesSpecial || mode == ValuesMixed {
		bounds := dtype.BoundaryValues(allowNonFinite)
		if len(bounds) > 0 {
			count := 1 + t.IntN(min(4, n))
			for range count {
				pos := t.IntN(n)
				enc := bounds[t.IntN(len(bounds))]
				copy(raw[pos*eb:(pos+1)*eb], enc)
			}
		}
	}

	f64 = make([]float64, n)
	for i := range n {
		f64[i] = decodeElem(raw[i*eb:(i+1)*eb], dtype)
	}
	return raw, f64, mode
}

// AllDTypes returns all supported floating-point DTypes in canonical order.
func AllDTypes() []DType {
	return slices.Clone([]DType{DTypeF32, DTypeF16, DTypeBF16, DTypeFP8E4M3, DTypeFP8E5M2})
}

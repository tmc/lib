package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// SubBytePackType identifies a PTX ISA 9.4 (§9.7.6) 4-wide quad-packed
// sub-byte floating-point SIMD register format on Rubin (sm_107f).
type SubBytePackType string

const (
	SubBytePackE4M3x4   SubBytePackType = "e4m3x4"
	SubBytePackE5M2x4   SubBytePackType = "e5m2x4"
	SubBytePackE3M2x4   SubBytePackType = "e3m2x4"
	SubBytePackE2M3x4   SubBytePackType = "e2m3x4"
	SubBytePackE2M1x4   SubBytePackType = "e2m1x4"
	SubBytePackE2M1P4x4 SubBytePackType = "e2m1p4x4"
)

// Valid reports whether t is a supported PTX ISA 9.4 quad-packed sub-byte type.
func (t SubBytePackType) Valid() bool {
	switch t {
	case SubBytePackE4M3x4, SubBytePackE5M2x4, SubBytePackE3M2x4,
		SubBytePackE2M3x4, SubBytePackE2M1x4, SubBytePackE2M1P4x4:
		return true
	default:
		return false
	}
}

// encodeE4M3SatFinite encodes f into OCP E4M3 with round-to-nearest-even (.rn)
// and .satfinite semantics (clamping overflow and ±Inf to ±448.0 = sign|0x7e).
func encodeE4M3SatFinite(f float32) uint8 {
	bits := math.Float32bits(f)
	if bits&0x7fffffff > 0x7f800000 {
		return 0x7f
	}
	return cuda.E4M3bits(f)
}

// encodeE5M2SatFinite encodes f into FP8 E5M2 (1 sign, 5 exp bias 15, 2 mantissa)
// with .rn.satfinite saturation to ±57344.0 (sign | 0x7b).
func encodeE5M2SatFinite(f float32) uint8 {
	bits := math.Float32bits(f)
	if bits&0x7fffffff > 0x7f800000 {
		return 0x7f
	}
	sign := uint8(bits>>24) & 0x80
	a := bits & 0x7fffffff
	if a >= 0x47600000 { // >= 57344.0
		return sign | 0x7b
	}
	if a < 0x38800000 { // subnormal < 2^-14, step 2^-16
		m := uint8(math.RoundToEven(float64(math.Float32frombits(a)) * 65536.0))
		return sign | m
	}
	e := int(a>>23) - 127 + 15
	m := (a >> 21) & 0x3
	rem := a & 0x1fffff
	if rem > 0x100000 || (rem == 0x100000 && (m&1) == 1) {
		m++
		if m == 4 {
			m = 0
			e++
		}
	}
	if e > 30 {
		return sign | 0x7b
	}
	return sign | uint8(e<<2) | uint8(m)
}

// encodeE3M2SatFinite encodes f into 6-bit MXFP6 E3M2 (1 sign at bit 5, 3 exp
// bias 3, 2 mantissa, max finite ±28.0 = sign | 0x1f) with .rn.satfinite.
func encodeE3M2SatFinite(f float32) uint8 {
	bits := math.Float32bits(f)
	if bits&0x7fffffff > 0x7f800000 {
		return 0x00
	}
	var sign uint8
	if bits&0x80000000 != 0 {
		sign = 0x20
	}
	a := bits & 0x7fffffff
	if a >= 0x41e00000 { // >= 28.0
		return sign | 0x1f
	}
	if a < 0x3e800000 { // < 2^-2 (0.25): subnormal with step 2^-4 (0.0625)
		m := uint8(math.RoundToEven(float64(math.Float32frombits(a)) * 16.0))
		if m == 0 {
			return 0x00
		}
		return sign | m
	}
	e := int(a>>23) - 127 + 3
	m := (a >> 21) & 0x3
	rem := a & 0x1fffff
	if rem > 0x100000 || (rem == 0x100000 && (m&1) == 1) {
		m++
		if m == 4 {
			m = 0
			e++
		}
	}
	if e > 7 {
		return sign | 0x1f
	}
	return sign | uint8(e<<2) | uint8(m)
}

// encodeE2M3SatFinite encodes f into 6-bit MXFP6 E2M3 (1 sign at bit 5, 2 exp
// bias 1, 3 mantissa, max finite ±7.5 = sign | 0x1f) with .rn.satfinite.
func encodeE2M3SatFinite(f float32) uint8 {
	bits := math.Float32bits(f)
	if bits&0x7fffffff > 0x7f800000 {
		return 0x00
	}
	var sign uint8
	if bits&0x80000000 != 0 {
		sign = 0x20
	}
	a := bits & 0x7fffffff
	if a >= 0x40f00000 { // >= 7.5
		return sign | 0x1f
	}
	if a < 0x3f800000 { // < 1.0: subnormal with step 0.125 (2^-3)
		m := uint8(math.RoundToEven(float64(math.Float32frombits(a)) * 8.0))
		if m == 0 {
			return 0x00
		}
		return sign | m
	}
	e := int(a>>23) - 127 + 1
	m := (a >> 20) & 0x7
	rem := a & 0xfffff
	if rem > 0x80000 || (rem == 0x80000 && (m&1) == 1) {
		m++
		if m == 8 {
			m = 0
			e++
		}
	}
	if e > 3 {
		return sign | 0x1f
	}
	return sign | uint8(e<<3) | uint8(m)
}

// PackE4M3x4 quantizes 4 float32 values into a 32-bit .e4m3x4 word with
// round-to-nearest-even (.rn) and .satfinite saturation to ±448.0. Byte i
// (bits [8*i+7 : 8*i]) holds lane i.
func PackE4M3x4(v [4]float32) uint32 {
	return uint32(encodeE4M3SatFinite(v[0])) |
		(uint32(encodeE4M3SatFinite(v[1])) << 8) |
		(uint32(encodeE4M3SatFinite(v[2])) << 16) |
		(uint32(encodeE4M3SatFinite(v[3])) << 24)
}

// UnpackE4M3x4 decodes a 32-bit .e4m3x4 word into 4 float32 values.
func UnpackE4M3x4(u uint32) [4]float32 {
	return [4]float32{
		cuda.E4M3frombits(uint8(u & 0xff)),
		cuda.E4M3frombits(uint8((u >> 8) & 0xff)),
		cuda.E4M3frombits(uint8((u >> 16) & 0xff)),
		cuda.E4M3frombits(uint8((u >> 24) & 0xff)),
	}
}

// PackE2M1x4 quantizes 4 float32 values into a 32-bit .e2m1p4x4 / .e2m1x4
// container (1 byte per lane with 4-bit padding in bits 4..7: byte i holds the
// 4-bit E2M1 code in bits 0..3). Each lane rounds as
// cvt.rn.satfinite.e2m1x2.f32 does: to nearest even, saturating to ±6.0,
// with NaN as +6.0 (see [cuda.E2M1bits]).
func PackE2M1x4(v [4]float32) uint32 {
	return uint32(cuda.E2M1bits(v[0])) |
		(uint32(cuda.E2M1bits(v[1])) << 8) |
		(uint32(cuda.E2M1bits(v[2])) << 16) |
		(uint32(cuda.E2M1bits(v[3])) << 24)
}

// UnpackE2M1x4 decodes a 32-bit packed E2M1x4 / E2M1P4x4 word into 4 float32
// values. It supports the byte-strided .e2m1p4x4 container (byte i holds lane i
// in bits 0..3) as well as compact low-16-bit nibble packing when the upper 16
// bits are zero and high nibbles of the low 16 bits are populated.
func UnpackE2M1x4(u uint32) [4]float32 {
	if (u&0xffff0000) == 0 && (u&0x0000f0f0) != 0 {
		return [4]float32{
			FromE2M1(uint8(u & 0x0f)),
			FromE2M1(uint8((u >> 4) & 0x0f)),
			FromE2M1(uint8((u >> 8) & 0x0f)),
			FromE2M1(uint8((u >> 12) & 0x0f)),
		}
	}
	return [4]float32{
		FromE2M1(uint8(u & 0x0f)),
		FromE2M1(uint8((u >> 8) & 0x0f)),
		FromE2M1(uint8((u >> 16) & 0x0f)),
		FromE2M1(uint8((u >> 24) & 0x0f)),
	}
}

// EvalQuadSubByteFMA evaluates the 4-wide quad-packed sub-byte SIMD FMA
// d[i] = a[i]*b[i] + c[i] for i = 0..3 and quantizes the 4 results into
// outType using .rn.satfinite semantics.
func EvalQuadSubByteFMA(a, b, c [4]float32, outType SubBytePackType) uint32 {
	var d [4]float32
	for i := range 4 {
		d[i] = a[i]*b[i] + c[i]
	}
	switch outType {
	case SubBytePackE4M3x4:
		return PackE4M3x4(d)
	case SubBytePackE2M1x4, SubBytePackE2M1P4x4:
		return PackE2M1x4(d)
	case SubBytePackE5M2x4:
		return uint32(encodeE5M2SatFinite(d[0])) |
			(uint32(encodeE5M2SatFinite(d[1])) << 8) |
			(uint32(encodeE5M2SatFinite(d[2])) << 16) |
			(uint32(encodeE5M2SatFinite(d[3])) << 24)
	case SubBytePackE3M2x4:
		return uint32(encodeE3M2SatFinite(d[0])) |
			(uint32(encodeE3M2SatFinite(d[1])) << 8) |
			(uint32(encodeE3M2SatFinite(d[2])) << 16) |
			(uint32(encodeE3M2SatFinite(d[3])) << 24)
	case SubBytePackE2M3x4:
		return uint32(encodeE2M3SatFinite(d[0])) |
			(uint32(encodeE2M3SatFinite(d[1])) << 8) |
			(uint32(encodeE2M3SatFinite(d[2])) << 16) |
			(uint32(encodeE2M3SatFinite(d[3])) << 24)
	default:
		return PackE4M3x4(d)
	}
}

// EvalQuadSubByteAdd evaluates the 4-wide quad-packed sub-byte SIMD ADD
// d[i] = a[i] + b[i] for i = 0..3 and quantizes the 4 results into E4M3x4
// using .rn.satfinite semantics.
func EvalQuadSubByteAdd(a, b [4]float32) uint32 {
	var d [4]float32
	for i := range 4 {
		d[i] = a[i] + b[i]
	}
	return PackE4M3x4(d)
}

// f32ToF16FTZRZ implements a single lane of PTX ISA 9.4
// mul.ftz.rz.f16x2.f32x2.f32x2: flushes subnormals to zero and rounds the
// product toward zero (.rz) into IEEE binary16 bits.
func f32ToF16FTZRZ(f float32) uint16 {
	u := math.Float32bits(f)
	s := uint16((u >> 16) & 0x8000)
	a := u & 0x7fffffff
	if a > 0x7f800000 {
		return s | 0x7e00
	}
	if a == 0x7f800000 {
		return s | 0x7c00
	}
	if a >= 0x47800000 { // finite overflow >= 65536.0 truncates under .rz to max normal 65504.0 (0x7bff)
		return s | 0x7bff
	}
	if a < 0x38800000 { // < 2^-14 flushes to ±0 under .ftz.rz
		return s
	}
	e := ((a >> 23) - 112) << 10
	m := (a >> 13) & 0x3ff
	return s | uint16(e|m)
}

func f16BitsToF32(h uint16) float32 {
	s := uint32(h&0x8000) << 16
	e := uint32((h >> 10) & 0x1f)
	m := uint32(h & 0x3ff)
	if e == 0 {
		if m == 0 {
			return math.Float32frombits(s)
		}
		v := float32(math.Ldexp(float64(m), -24))
		if s != 0 {
			return -v
		}
		return v
	}
	if e == 31 {
		if m != 0 {
			return math.Float32frombits(s | 0x7fc00000)
		}
		return math.Float32frombits(s | 0x7f800000)
	}
	return math.Float32frombits(s | ((e + 112) << 23) | (m << 13))
}

func evalMulFTZRZF16x2F32x2(a0, a1, b0, b1 float32) (out0, out1 float32) {
	p0 := flushSubnormalF32(a0) * flushSubnormalF32(b0)
	p1 := flushSubnormalF32(a1) * flushSubnormalF32(b1)
	h0 := f32ToF16FTZRZ(p0)
	h1 := f32ToF16FTZRZ(p1)
	return f16BitsToF32(h0), f16BitsToF32(h1)
}

// RubinQuadSubByteSIMDEpilogue models a fused Rubin (sm_107f) PTX ISA 9.4
// (§9.7.6) sub-byte epilogue kernel operating on quad-packed .e4m3x4 and
// .e2m1p4x4 vectors plus down-converting mul.ftz.rz.f16x2.f32x2.f32x2.
type RubinQuadSubByteSIMDEpilogue struct {
	Name     string
	NumQuads int    // default 64 (256 elements)
	Target   string // default "sm_107f" (valid: "sm_107a", "sm_107f")
}

func (k RubinQuadSubByteSIMDEpilogue) norm() (RubinQuadSubByteSIMDEpilogue, error) {
	if k.Name == "" {
		k.Name = "rubin_quad_subbyte_simd_epilogue"
	}
	if !cIdent(k.Name) {
		return k, fmt.Errorf("rubin quad subbyte simd epilogue: bad name %q", k.Name)
	}
	if k.NumQuads == 0 {
		k.NumQuads = 64
	}
	if k.NumQuads < 1 || k.NumQuads > 65536 {
		return k, fmt.Errorf("rubin quad subbyte simd epilogue %s: NumQuads %d must be in 1..65536", k.Name, k.NumQuads)
	}
	if k.Target == "" {
		k.Target = "sm_107f"
	}
	if !validRubinPTX94Target(k.Target) {
		return k, fmt.Errorf("rubin quad subbyte simd epilogue %s: unsupported target %q (want sm_107a or sm_107f)", k.Name, k.Target)
	}
	return k, nil
}

// Validate checks that k has a valid kernel identifier, positive NumQuads, and
// a Rubin target ("sm_107a" or "sm_107f").
func (k RubinQuadSubByteSIMDEpilogue) Validate() error {
	_, err := k.norm()
	return err
}

func (k RubinQuadSubByteSIMDEpilogue) params() []string {
	return []string{
		"const unsigned int* __restrict__ a_e2m1x4",
		"const unsigned int* __restrict__ b_e4m3x4",
		"const unsigned int* __restrict__ c_e4m3x4",
		"unsigned int* __restrict__ out_fma_e4m3x4",
		"unsigned int* __restrict__ out_add_e4m3x4",
		"float* __restrict__ out_f32",
		"int num_quads",
	}
}

// CUDA returns the kernel source.
func (k RubinQuadSubByteSIMDEpilogue) CUDA() (string, error) {
	k, err := k.norm()
	if err != nil {
		return "", err
	}
	return tcgen05.CUDALowerPTX94SIMDOpts{
		Name: k.Name, NumQuads: k.NumQuads, Target: k.Target, Params: k.params(),
	}.CUDA()
}

// Launcher returns a host launcher function for [RubinQuadSubByteSIMDEpilogue].
func (k RubinQuadSubByteSIMDEpilogue) Launcher() (string, error) {
	k, err := k.norm()
	if err != nil {
		return "", err
	}
	params := k.params()
	names := paramNames(params)
	blocks := (k.NumQuads + 63) / 64
	if blocks < 1 {
		blocks = 1
	}
	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(%s, cudaStream_t stream = nullptr) {\n", k.Name, strings.Join(params, ", "))
	fmt.Fprintf(&b, "    const dim3 grid((num_quads + 63) / 64, 1, 1), block(64, 1, 1);\n")
	fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, 0, stream, %s);\n}\n", k.Name, strings.Join(names, ", "))
	fmt.Fprintf(&b, "inline void %s_launch(%s, cudaStream_t stream = nullptr) {\n", k.Name, strings.Join(params[:len(params)-1], ", "))
	fmt.Fprintf(&b, "    const dim3 grid(%d, 1, 1), block(64, 1, 1);\n", blocks)
	fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, 0, stream, %s, %d);\n}\n",
		k.Name, strings.Join(names[:len(names)-1], ", "), k.NumQuads)
	return b.String(), nil
}

// Source returns a complete translation unit with [Prelude], the kernel, and its launcher.
func (k RubinQuadSubByteSIMDEpilogue) Source() (string, error) {
	src, err := k.CUDA()
	if err != nil {
		return "", err
	}
	l, err := k.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + src + "\n" + l, nil
}

// Reference executes the bit-exact CPU reference for [RubinQuadSubByteSIMDEpilogue]
// over NumQuads packed .e2m1p4x4 and .e4m3x4 input words.
func (k RubinQuadSubByteSIMDEpilogue) Reference(aE2M1x4, bE4M3x4, cE4M3x4 []uint32) (outFMAE4M3x4, outAddE4M3x4 []uint32, outF32 []float32, err error) {
	k, err = k.norm()
	if err != nil {
		return nil, nil, nil, err
	}
	n := k.NumQuads
	if len(aE2M1x4) != n || len(bE4M3x4) != n || len(cE4M3x4) != n {
		return nil, nil, nil, fmt.Errorf("rubin quad subbyte simd epilogue %s reference: len(a)=%d len(b)=%d len(c)=%d, want %d",
			k.Name, len(aE2M1x4), len(bE4M3x4), len(cE4M3x4), n)
	}
	outFMAE4M3x4 = make([]uint32, n)
	outAddE4M3x4 = make([]uint32, n)
	outF32 = make([]float32, 4*n)

	for q := range n {
		av := UnpackE2M1x4(aE2M1x4[q])
		bv := UnpackE4M3x4(bE4M3x4[q])
		cv := UnpackE4M3x4(cE4M3x4[q])

		dFMA := EvalQuadSubByteFMA(av, bv, cv, SubBytePackE4M3x4)
		dAdd := EvalQuadSubByteAdd(av, bv)
		outFMAE4M3x4[q] = dFMA
		outAddE4M3x4[q] = dAdd

		fv := UnpackE4M3x4(dFMA)
		gv := UnpackE4M3x4(dAdd)
		p0, p1 := evalMulFTZRZF16x2F32x2(fv[0], fv[1], gv[0], gv[1])
		p2, p3 := evalMulFTZRZF16x2F32x2(fv[2], fv[3], gv[2], gv[3])
		base := 4 * q
		outF32[base+0] = p0
		outF32[base+1] = p1
		outF32[base+2] = p2
		outF32[base+3] = p3
	}
	return outFMAE4M3x4, outAddE4M3x4, outF32, nil
}

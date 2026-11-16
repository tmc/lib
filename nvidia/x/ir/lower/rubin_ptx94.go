package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// MaxNormalUE5M3 is the maximum finite value representable in PTX ISA 9.4's
// unsigned 8-bit UE5M3 floating-point format: (1 + 7/8) * 2^(30-15) = 61440.0
// (exponent 30 = 0x1e, mantissa 7 = 0x7, byte 0xf7).
const MaxNormalUE5M3 = 61440.0

// ToUE5M3Bits encodes v into PTX ISA 9.4's unsigned 8-bit UE5M3 format
// (0 sign bits, 5 exponent bits bits[7:3] with bias 15, 3 mantissa bits bits[2:0])
// using round-to-nearest-even (.rn) and saturating finite semantics (.satfinite):
//   - Negative values and -0.0 clamp to 0x00 (+0.0).
//   - NaN, +Inf, and finite values above 61440.0 clamp to 0xf7 (61440.0).
//   - Subnormals (exp == 0) encode (m / 8.0) * 2^-14 with step 2^-17.
//   - Normals (1 <= exp <= 30) encode (1.0 + m / 8.0) * 2^(exp - 15).
func ToUE5M3Bits(v float32) uint8 {
	bits := math.Float32bits(v)
	// NaN clamps to 0xf7 under .satfinite.
	if bits&0x7fffffff > 0x7f800000 {
		return 0xf7
	}
	// Negative values (including -Inf and -0.0) clamp to +0.0 (0x00).
	if bits&0x80000000 != 0 || bits == 0 {
		return 0x00
	}
	// +Inf or >= 61440.0 (0x47700000) clamps to max normal 0xf7.
	if bits >= 0x47700000 {
		return 0xf7
	}
	// Below 2^-14 (0x38800000): subnormal with step 2^-17 = 1/131072.
	if bits < 0x38800000 {
		m := uint8(math.RoundToEven(float64(v) * 131072.0))
		return m // m == 8 is 0x08 (exp=1, m=0 = 2^-14)
	}
	e := int((bits>>23)&0xff) - 127 + 15
	m := (bits >> 20) & 0x7
	rem := bits & 0xfffff
	if rem > 0x80000 || (rem == 0x80000 && (m&1) == 1) {
		m++
		if m == 8 {
			m = 0
			e++
		}
	}
	if e > 30 {
		return 0xf7
	}
	return uint8((e << 3) | int(m))
}

// FromUE5M3Bits decodes a PTX ISA 9.4 UE5M3 byte into float32.
// Exponent 31 (0x1f, codes 0xf8..0xff) decodes as NaN.
func FromUE5M3Bits(b uint8) float32 {
	e := int((b >> 3) & 0x1f)
	m := int(b & 0x7)
	switch {
	case e == 31:
		return float32(math.NaN())
	case e == 0:
		return float32(m) * (1.0 / 131072.0)
	default:
		return float32(math.Ldexp(1.0+float64(m)/8.0, e-15))
	}
}

// PackUE5M3x2 quantizes lo and hi to UE5M3 and packs lo into bits[7:0] and hi
// into bits[15:8].
func PackUE5M3x2(lo, hi float32) uint16 {
	return uint16(ToUE5M3Bits(lo)) | (uint16(ToUE5M3Bits(hi)) << 8)
}

// UnpackUE5M3x2 decodes a packed UE5M3x2 uint16 into (lo, hi) float32 values.
func UnpackUE5M3x2(packed uint16) (lo, hi float32) {
	return FromUE5M3Bits(uint8(packed & 0xff)), FromUE5M3Bits(uint8(packed >> 8))
}

// ToUE8M0 encodes a positive scale factor as an unsigned 8-bit exponent-only
// UE8M0 byte (bias 127) by rounding up to the next power of two (ceil_pow2).
// Non-positive inputs return 0x00 (2^-127); NaN returns 0xff.
func ToUE8M0(s float32) uint8 {
	bits := math.Float32bits(s)
	if bits&0x7fffffff > 0x7f800000 {
		return 0xff
	}
	if bits&0x80000000 != 0 || bits == 0 {
		return 0x00
	}
	if s <= float32(math.Ldexp(1.0, -127)) {
		return 0x00
	}
	exp := int((bits >> 23) & 0xff)
	mant := bits & 0x7fffff
	if exp == 0 {
		return 0x00
	}
	if exp >= 0xff {
		return 0xfe
	}
	e := exp
	if mant != 0 {
		e++
	}
	if e > 254 {
		e = 254
	}
	return uint8(e)
}

// FromUE8M0 decodes an unsigned 8-bit UE8M0 power-of-two scale byte (bias 127).
// Code 0xff decodes as NaN; codes 0..254 decode as 2^(code - 127).
func FromUE8M0(code uint8) float32 {
	if code == 0xff {
		return float32(math.NaN())
	}
	if code == 0 {
		return float32(math.Ldexp(1.0, -127))
	}
	return math.Float32frombits(uint32(code) << 23)
}

// ApplyPZO8 implements PTX ISA 9.4 §9.7.8.8 (.pzo, Positive-Zero-Only) on an
// 8-bit or 4-bit narrowing float conversion code: when code equals signBitMask
// (negative zero, e.g. 0x80 for E4M3/E5M2 or 0x08 for E2M1), it is forced to
// positive zero (0x00) while all non-zero negative encodings are preserved.
func ApplyPZO8(code uint8, signBitMask uint8) uint8 {
	if signBitMask == 0x88 {
		lo := code & 0x0f
		hi := code & 0xf0
		if lo == 0x08 {
			lo = 0x00
		}
		if hi == 0x80 {
			hi = 0x00
		}
		return lo | hi
	}
	if code == signBitMask {
		return 0x00
	}
	return code
}

func flushSubnormalF32(x float32) float32 {
	bits := math.Float32bits(x)
	if (bits&0x7f800000) == 0 && (bits&0x007fffff) != 0 {
		return 0
	}
	return x
}

// CvtScaledN1UE8M0ToUE5M3x2 implements PTX ISA 9.4:
//
//	cvt.rn.satfinite.scaled::n1::ue8m0.ue5m3x2.f32 d, a, b, scale-factor;
//
// It flushes subnormal FP32 inputs a and b to zero, divides both by
// FromUE8M0(ue8m0Scale), and converts b into d[7:0] and a into d[15:8].
func CvtScaledN1UE8M0ToUE5M3x2(a, b float32, ue8m0Scale uint8) uint16 {
	af := flushSubnormalF32(a)
	bf := flushSubnormalF32(b)
	scale := FromUE8M0(ue8m0Scale)
	lo := ToUE5M3Bits(bf / scale)
	hi := ToUE5M3Bits(af / scale)
	return uint16(lo) | (uint16(hi) << 8)
}

// CvtScaledN2UE8M0FromUE5M3x2 implements PTX ISA 9.4:
//
//	cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.ue5m3x2 d, a, scale-factor;
//
// It decodes a[7:0] and a[15:8] from UE5M3, multiplies them by the respective
// UE8M0 scales in ue8m0Pair[7:0] and ue8m0Pair[15:8], rounds each product to
// BF16 (.rn), and returns the resulting (lo, hi) values as float32.
func CvtScaledN2UE8M0FromUE5M3x2(packed uint16, ue8m0Pair uint16) (lo, hi float32) {
	vLo := FromUE5M3Bits(uint8(packed&0xff)) * FromUE8M0(uint8(ue8m0Pair&0xff))
	vHi := FromUE5M3Bits(uint8(packed>>8)) * FromUE8M0(uint8(ue8m0Pair>>8))
	lo = cuda.BF16frombits(cuda.BF16bits(vLo))
	hi = cuda.BF16frombits(cuda.BF16bits(vHi))
	return lo, hi
}

func validRubinPTX94Target(t string) bool {
	return t == "sm_107f" || t == "sm_107a"
}

// RubinUE5M3ScaledQuant configures a Rubin (sm_107f) PTX ISA 9.4 fused RMSNorm
// and block-scaled UE5M3 activation quantizer/dequantizer using
// cvt.rn.satfinite.scaled::n1::ue8m0.ue5m3x2.f32,
// cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.ue5m3x2, and .pzo.
//
// The PTX is ptxas-accepted, semantics unmeasured: ptxas 13.4 assembles it
// for sm_107f (TestRubinPTX94Assembles), but no Rubin device has run it, so
// the Go encoders here are the only check on its numbers.
type RubinUE5M3ScaledQuant struct {
	Name   string
	Rows   int
	Cols   int // multiple of 32
	Eps    float32
	UsePZO bool   // rewrite -0 to +0 before quantizing (the .pzo rule, in C)
	Target string // "sm_107f"
}

func (k RubinUE5M3ScaledQuant) norm() (RubinUE5M3ScaledQuant, error) {
	if k.Name == "" {
		k.Name = "rubin_ue5m3_scaled_quant"
	}
	if !cIdent(k.Name) {
		return k, fmt.Errorf("rubin ue5m3 scaled quant: bad name %q", k.Name)
	}
	if k.Rows == 0 {
		k.Rows = 4
	}
	if k.Rows < 1 {
		return k, fmt.Errorf("rubin ue5m3 scaled quant %s: Rows %d must be >= 1", k.Name, k.Rows)
	}
	if k.Cols == 0 {
		k.Cols = 64
	}
	if k.Cols < 32 || k.Cols > 65536 || k.Cols%32 != 0 {
		return k, fmt.Errorf("rubin ue5m3 scaled quant %s: Cols %d must be a multiple of 32 in 32..65536", k.Name, k.Cols)
	}
	if k.Eps <= 0 {
		k.Eps = 1e-5
	}
	if k.Target == "" {
		k.Target = "sm_107f"
	}
	if !validRubinPTX94Target(k.Target) {
		return k, fmt.Errorf("rubin ue5m3 scaled quant %s: unsupported target %q (want sm_107f)", k.Name, k.Target)
	}
	return k, nil
}

func (k RubinUE5M3ScaledQuant) params() []string {
	return []string{
		"const float* __restrict__ x",
		"const float* __restrict__ w",
		"uint8_t* __restrict__ out_ue5m3",
		"uint8_t* __restrict__ out_scales",
		"float* __restrict__ out_dequant",
	}
}

// CUDA returns the kernel source.
func (k RubinUE5M3ScaledQuant) CUDA() (string, error) {
	k, err := k.norm()
	if err != nil {
		return "", err
	}
	return tcgen05.CUDALowerRubinUE5M3Opts{
		Name: k.Name, Rows: k.Rows, Cols: k.Cols, Eps: k.Eps,
		UsePZO: k.UsePZO, Target: k.Target, Params: k.params(),
	}.CUDA()
}

// Launcher returns a host launcher function for [RubinUE5M3ScaledQuant].
func (k RubinUE5M3ScaledQuant) Launcher() (string, error) {
	k, err := k.norm()
	if err != nil {
		return "", err
	}
	params := k.params()
	names := paramNames(params)
	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(%s, cudaStream_t stream) {\n", k.Name, strings.Join(params, ", "))
	fmt.Fprintf(&b, "    const dim3 grid(%d, 1, 1), block(32, 1, 1);\n", k.Rows)
	fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, 0, stream, %s);\n}\n", k.Name, strings.Join(names, ", "))
	return b.String(), nil
}

// Source returns a complete translation unit with [Prelude], the kernel, and its launcher.
func (k RubinUE5M3ScaledQuant) Source() (string, error) {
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

// Reference executes the CPU reference for [RubinUE5M3ScaledQuant] over
// [Rows, Cols] inputs x and [Cols] weights w.
func (k RubinUE5M3ScaledQuant) Reference(x, w []float32) (quant []uint8, scales []uint8, dequant []float32, err error) {
	k, err = k.norm()
	if err != nil {
		return nil, nil, nil, err
	}
	if len(x) != k.Rows*k.Cols {
		return nil, nil, nil, fmt.Errorf("rubin ue5m3 scaled quant %s reference: len(x)=%d, want %d", k.Name, len(x), k.Rows*k.Cols)
	}
	if len(w) != k.Cols {
		return nil, nil, nil, fmt.Errorf("rubin ue5m3 scaled quant %s reference: len(w)=%d, want %d", k.Name, len(w), k.Cols)
	}
	rows, cols := k.Rows, k.Cols
	blocks := cols / 32
	quant = make([]uint8, rows*cols)
	scales = make([]uint8, rows*blocks)
	dequant = make([]float32, rows*cols)

	for r := range rows {
		rowOff := r * cols
		var laneSums [32]float32
		for l := range 32 {
			var sq float32
			for c := l; c < cols; c += 32 {
				xv := x[rowOff+c]
				sq += xv * xv
			}
			laneSums[l] = sq
		}
		for mask := 16; mask > 0; mask >>= 1 {
			var next [32]float32
			for l := range 32 {
				next[l] = laneSums[l] + laneSums[l^mask]
			}
			laneSums = next
		}
		invRMS := float32(1.0 / math.Sqrt(float64(laneSums[0]*(1.0/float32(cols))+k.Eps)))

		normRow := make([]float32, cols)
		for c := range cols {
			normRow[c] = (x[rowOff+c] * invRMS) * w[c]
		}

		for kb := range blocks {
			base := kb * 32
			var amax float32
			for t := range 32 {
				if a := float32(math.Abs(float64(normRow[base+t]))); a > amax {
					amax = a
				}
			}
			scaleU8 := ToUE8M0(amax * (1.0 / MaxNormalUE5M3))
			scales[r*blocks+kb] = scaleU8
			scalePair := uint16(scaleU8) | (uint16(scaleU8) << 8)
			for i := range 16 {
				y0 := normRow[base+2*i]
				y1 := normRow[base+2*i+1]
				qPair := CvtScaledN1UE8M0ToUE5M3x2(y1, y0, scaleU8)
				quant[rowOff+base+2*i] = uint8(qPair & 0xff)
				quant[rowOff+base+2*i+1] = uint8(qPair >> 8)
				dq0, dq1 := CvtScaledN2UE8M0FromUE5M3x2(qPair, scalePair)
				dequant[rowOff+base+2*i] = dq0
				dequant[rowOff+base+2*i+1] = dq1
			}
		}
	}
	return quant, scales, dequant, nil
}

// RubinPackedF32x2ResidualRMSNorm configures a Rubin (sm_107f) PTX ISA 9.4
// kernel that fuses 2-wide r = x + residual and y = (r * rsqrt(mean(r^2) + eps)) * weight
// using packed 64-bit add.rn.f32x2 and fma.rn.f32x2 instructions.
//
// The PTX is ptxas-accepted, semantics unmeasured: ptxas 13.4 assembles it
// for sm_107f (TestRubinPTX94Assembles), but no Rubin device has run it.
type RubinPackedF32x2ResidualRMSNorm struct {
	Name   string
	Rows   int
	Cols   int // even, multiple of 2
	Eps    float32
	Target string // "sm_107f"
}

func (k RubinPackedF32x2ResidualRMSNorm) norm() (RubinPackedF32x2ResidualRMSNorm, error) {
	if k.Name == "" {
		k.Name = "rubin_f32x2_residual_rmsnorm"
	}
	if !cIdent(k.Name) {
		return k, fmt.Errorf("rubin packed f32x2 residual rmsnorm: bad name %q", k.Name)
	}
	if k.Rows == 0 {
		k.Rows = 4
	}
	if k.Rows < 1 {
		return k, fmt.Errorf("rubin packed f32x2 residual rmsnorm %s: Rows %d must be >= 1", k.Name, k.Rows)
	}
	if k.Cols == 0 {
		k.Cols = 64
	}
	if k.Cols < 2 || k.Cols > 65536 || k.Cols%2 != 0 {
		return k, fmt.Errorf("rubin packed f32x2 residual rmsnorm %s: Cols %d must be an even integer in 2..65536", k.Name, k.Cols)
	}
	if k.Eps <= 0 {
		k.Eps = 1e-5
	}
	if k.Target == "" {
		k.Target = "sm_107f"
	}
	if !validRubinPTX94Target(k.Target) {
		return k, fmt.Errorf("rubin packed f32x2 residual rmsnorm %s: unsupported target %q (want sm_107f)", k.Name, k.Target)
	}
	return k, nil
}

func (k RubinPackedF32x2ResidualRMSNorm) params() []string {
	return []string{
		"const float* __restrict__ x",
		"const float* __restrict__ residual",
		"const float* __restrict__ weight",
		"float* __restrict__ r_out",
		"float* __restrict__ y_out",
	}
}

// CUDA returns the kernel source.
func (k RubinPackedF32x2ResidualRMSNorm) CUDA() (string, error) {
	k, err := k.norm()
	if err != nil {
		return "", err
	}
	return tcgen05.CUDALowerRubinF32x2NormOpts{
		Name: k.Name, Rows: k.Rows, Cols: k.Cols, Eps: k.Eps,
		Target: k.Target, Params: k.params(),
	}.CUDA()
}

// Launcher returns a host launcher function for [RubinPackedF32x2ResidualRMSNorm].
func (k RubinPackedF32x2ResidualRMSNorm) Launcher() (string, error) {
	k, err := k.norm()
	if err != nil {
		return "", err
	}
	params := k.params()
	names := paramNames(params)
	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(%s, cudaStream_t stream) {\n", k.Name, strings.Join(params, ", "))
	fmt.Fprintf(&b, "    const dim3 grid(%d, 1, 1), block(32, 1, 1);\n", k.Rows)
	fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, 0, stream, %s);\n}\n", k.Name, strings.Join(names, ", "))
	return b.String(), nil
}

// Source returns a complete translation unit with [Prelude], the kernel, and its launcher.
func (k RubinPackedF32x2ResidualRMSNorm) Source() (string, error) {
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

// Reference executes the CPU reference for [RubinPackedF32x2ResidualRMSNorm]
// over [Rows, Cols] inputs x and residual and [Cols] weight.
func (k RubinPackedF32x2ResidualRMSNorm) Reference(x, residual, weight []float32) (rOut, yOut []float32, err error) {
	k, err = k.norm()
	if err != nil {
		return nil, nil, err
	}
	if len(x) != k.Rows*k.Cols || len(residual) != k.Rows*k.Cols {
		return nil, nil, fmt.Errorf("rubin packed f32x2 residual rmsnorm %s reference: len(x)=%d len(residual)=%d, want %d",
			k.Name, len(x), len(residual), k.Rows*k.Cols)
	}
	if len(weight) != k.Cols {
		return nil, nil, fmt.Errorf("rubin packed f32x2 residual rmsnorm %s reference: len(weight)=%d, want %d",
			k.Name, len(weight), k.Cols)
	}
	rows, cols := k.Rows, k.Cols
	pairs := cols / 2
	rOut = make([]float32, rows*cols)
	yOut = make([]float32, rows*cols)

	for r := range rows {
		rowOff := r * cols
		var laneSums [32]float32
		for l := range 32 {
			var sqX, sqY float32
			for p := l; p < pairs; p += 32 {
				c := 2 * p
				hx := x[rowOff+c] + residual[rowOff+c]
				hy := x[rowOff+c+1] + residual[rowOff+c+1]
				rOut[rowOff+c] = hx
				rOut[rowOff+c+1] = hy
				sqX += hx * hx
				sqY += hy * hy
			}
			laneSums[l] = sqX + sqY
		}
		for mask := 16; mask > 0; mask >>= 1 {
			var next [32]float32
			for l := range 32 {
				next[l] = laneSums[l] + laneSums[l^mask]
			}
			laneSums = next
		}
		invRMS := float32(1.0 / math.Sqrt(float64(laneSums[0]*(1.0/float32(cols))+k.Eps)))
		for c := range cols {
			yOut[rowOff+c] = (rOut[rowOff+c] * invRMS) * weight[c]
		}
	}
	return rOut, yOut, nil
}

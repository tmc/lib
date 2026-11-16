package gemmrate

import (
	"fmt"
	"math"
)

// pattern returns n deterministic integers in [-r, r], as float32. For r
// up to 2 every value is exact in BF16, FP8 E4M3 and FP4 E2M1, and every
// product of two is at most r*r in magnitude, so a K-term dot product is an
// integer of magnitude at most r*r*K: exact in FP32 for r*r*K < 1<<24.
func pattern(n int, seed uint32, r int32) []float32 {
	xs := make([]float32, n)
	state := seed*2654435761 + 1
	for i := range xs {
		state = state*1664525 + 1013904223
		xs[i] = float32(int32(state>>24)%(2*r+1) - r)
	}
	return xs
}

// refRow returns row i of D = op(A)*B, where A is stored K by M
// column-major (op(A) = A^T), B is K by N column-major, and the dot
// products are accumulated in float64.
func refRow(a, b []float32, n, k, i int) []float32 {
	row := make([]float32, n)
	ai := a[i*k : (i+1)*k]
	for j := range row {
		bj := b[j*k : (j+1)*k]
		var sum float64
		for p := range k {
			sum += float64(ai[p]) * float64(bj[p])
		}
		row[j] = float32(sum)
	}
	return row
}

// bf16ULP returns the spacing of BF16 values at the magnitude of x, taken
// as at least 1. BF16 keeps 8 significant bits.
func bf16ULP(x float32) float64 {
	_, exp := math.Frexp(math.Max(math.Abs(float64(x)), 1))
	return math.Ldexp(1, exp-8)
}

// compare reports the first element of got that differs from want by more
// than ulps BF16 units in the last place of want. ulps 0 requires equality.
func compare(got, want []float32, ulps int) error {
	if len(got) != len(want) {
		return fmt.Errorf("got %d values, want %d", len(got), len(want))
	}
	for i := range want {
		tol := float64(ulps) * bf16ULP(want[i])
		if d := math.Abs(float64(got[i]) - float64(want[i])); !(d <= tol) {
			return fmt.Errorf("element %d is %v, want %v within %d bf16 ulp", i, got[i], want[i], ulps)
		}
	}
	return nil
}

// e4m3 holds the FP8 E4M3 encoding of each value it can represent.
var e4m3 = func() map[float32]uint8 {
	m := make(map[float32]uint8)
	for b := range 256 {
		x := decodeE4M3(uint8(b))
		if math.IsNaN(float64(x)) {
			continue
		}
		if _, ok := m[x]; !ok { // keep +0 for 0
			m[x] = uint8(b)
		}
	}
	return m
}()

// decodeE4M3 returns the value of FP8 E4M3 encoding b: 1 sign bit, 4
// exponent bits biased by 7, 3 mantissa bits, no infinities, and NaN where
// the exponent and mantissa bits are all ones.
func decodeE4M3(b uint8) float32 {
	sign := float32(1)
	if b&0x80 != 0 {
		sign = -1
	}
	exp, man := int(b>>3&0xf), float64(b&7)
	switch {
	case exp == 0xf && man == 7:
		return float32(math.NaN())
	case exp == 0:
		return sign * float32(math.Ldexp(man/8, -6))
	}
	return sign * float32(math.Ldexp(1+man/8, exp-7))
}

func decodeBF16(b uint16) float32 { return math.Float32frombits(uint32(b) << 16) }

// e2m1 holds the magnitudes of FP4 E2M1 codes 0 through 7: 1 sign bit
// above 2 exponent bits biased by 1 and 1 mantissa bit.
var e2m1 = [8]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6}

// decodeE2M1 returns the value of the FP4 E2M1 code in the low 4 bits of c.
func decodeE2M1(c uint8) float32 {
	x := e2m1[c&7]
	if c&8 != 0 {
		return -x
	}
	return x
}

// encodeE2M1 returns the FP4 E2M1 code of x, +0 for zero, and reports
// whether x is exact in E2M1.
func encodeE2M1(x float32) (uint8, bool) {
	var sign uint8
	if x < 0 {
		sign, x = 8, -x
	}
	for c, v := range e2m1 {
		if v == x {
			if c == 0 {
				return 0, true
			}
			return sign | uint8(c), true
		}
	}
	return 0, false
}

// scaleBytes returns the size of the VEC16 UE4M3 block scales of a
// rows by k operand (k along the packed dimension): one byte per 16
// elements of k, in tiles of 128 rows by 4 scales, rows and scale
// columns padded to whole tiles.
func scaleBytes(rows, k int) int {
	return roundUp(rows, 128) * roundUp((k+15)/16, 4)
}

func roundUp(x, m int) int { return (x + m - 1) / m * m }

// ue4m3One is the UE4M3 encoding of 1.0: exponent 7 (bias 7), mantissa 0.
const ue4m3One = 0x38

// encode returns xs in the input format of precision, little-endian. It
// returns an error if a value is not exact in that format.
//
// NVFP4 packs two values per byte, the first in the low 4 bits. CUDA 13.4
// cuda_fp4.hpp, __nv_cvt_fp4x2_to_bf162raw, decodes .x from the low 4 bits
// and .y from x >> 4U; its float2 to fp4x2 conversion,
// cvt.rn.satfinite.e2m1x2.f32 with x.y as the first source and x.x as the
// second, also puts .x in the low 4 bits. Read from the headers on the
// GB10 host on 2026-11-16. A GEMM cannot check this order: A and B are
// both packed along K, so swapping it permutes K alike in both operands
// and leaves every dot product unchanged.
func encode(precision string, xs []float32) ([]byte, error) {
	switch precision {
	case FP8:
		out := make([]byte, len(xs))
		for i, x := range xs {
			b, ok := e4m3[x]
			if !ok {
				return nil, fmt.Errorf("%v not exact in fp8 e4m3", x)
			}
			out[i] = b
		}
		return out, nil
	case NVFP4:
		if len(xs)%2 != 0 {
			return nil, fmt.Errorf("odd count %d of fp4 values", len(xs))
		}
		out := make([]byte, len(xs)/2)
		for i, x := range xs {
			c, ok := encodeE2M1(x)
			if !ok {
				return nil, fmt.Errorf("%v not exact in fp4 e2m1", x)
			}
			out[i/2] |= c << (4 * (i % 2))
		}
		return out, nil
	case BF16:
		out := make([]byte, 2*len(xs))
		for i, x := range xs {
			bits := math.Float32bits(x)
			if bits&0xffff != 0 {
				return nil, fmt.Errorf("%v not exact in bf16", x)
			}
			out[2*i] = byte(bits >> 16)
			out[2*i+1] = byte(bits >> 24)
		}
		return out, nil
	}
	return nil, fmt.Errorf("unknown precision %q", precision)
}

// decodeBF16s returns the values of little-endian BF16 data.
func decodeBF16s(data []byte) []float32 {
	xs := make([]float32, len(data)/2)
	for i := range xs {
		xs[i] = decodeBF16(uint16(data[2*i]) | uint16(data[2*i+1])<<8)
	}
	return xs
}

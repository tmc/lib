package gemmrate

import (
	"fmt"
	"math"
)

// pattern returns n deterministic integers in [-2, 2], as float32.
// Every value is exact in BF16 and in FP8 E4M3, and every product of two is
// at most 4 in magnitude, so a K-term dot product is an integer of
// magnitude at most 4K: exact in FP32 for K < 1<<22, and exact in BF16
// output for K <= 64.
func pattern(n int, seed uint32) []float32 {
	xs := make([]float32, n)
	state := seed*2654435761 + 1
	for i := range xs {
		state = state*1664525 + 1013904223
		xs[i] = float32(int32(state>>24)%5 - 2)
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

// refGEMM returns D = op(A)*B as refRow does, M by N column-major.
func refGEMM(a, b []float32, m, n, k int) []float32 {
	d := make([]float32, m*n)
	for i := range m {
		for j, v := range refRow(a, b, n, k, i) {
			d[i+j*m] = v
		}
	}
	return d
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

// encode returns xs in the input format of precision, little-endian. It
// returns an error if a value is not exact in that format.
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

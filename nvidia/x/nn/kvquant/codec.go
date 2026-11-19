// SPDX-License-Identifier: Apache-2.0

package kvquant

import (
	"fmt"
	"math"
	"sort"
)

// Format selects a 4-bit microscaling format.
type Format uint8

const (
	// NVFP4 uses 16-element E2M1 blocks with 8-bit FP8 E4M3 scales.
	NVFP4 Format = iota
	// MXFP4 uses 32-element E2M1 blocks with 8-bit E8M0 power-of-two scales.
	MXFP4
)

// String returns the canonical name of f.
func (f Format) String() string {
	switch f {
	case NVFP4:
		return "nvfp4"
	case MXFP4:
		return "mxfp4"
	default:
		return fmt.Sprintf("Format(%d)", uint8(f))
	}
}

// BlockSize returns the number of E2M1 elements per scale block (16 for NVFP4,
// 32 for MXFP4), or 0 for an unknown format.
func (f Format) BlockSize() int {
	switch f {
	case NVFP4:
		return 16
	case MXFP4:
		return 32
	default:
		return 0
	}
}

// Block holds microscaled E2M1 data and its per-block scale bytes.
//
// Packed stores two 4-bit E2M1 nibbles per byte: the low nibble holds the even
// element (2*i) and the high nibble holds the odd element (2*i + 1).
// Scales holds one FP8 E4M3 byte per 16 elements for NVFP4, or one E8M0 byte
// per 32 elements for MXFP4.
type Block struct {
	Format Format
	Len    int
	Packed []byte
	Scales []uint8
}

const (
	e2m1MaxMag     = 6.0
	e4m3MaxVal     = 448.0
	e8m0MinExp     = -127
	e8m0MaxExp     = 127
	e8m0Bias       = 127
	e8m0NaNCode    = 0xFF
	e4m3NaNMagCode = 0x7F
)

// e2m1Table maps each 4-bit E2M1 code (sign in bit 3, magnitude index in bits 0..2)
// to its exact float32 value.
var e2m1Table = [16]float32{
	0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
	math.Float32frombits(0x80000000), -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
}

// e4m3PosTable maps each non-negative finite FP8 E4M3FN code (0..126) to its
// exact float64 value. Code 127 (0x7F) is NaN and excluded.
var e4m3PosTable = func() [127]float64 {
	var t [127]float64
	for code := 0; code < 127; code++ {
		exp := (code >> 3) & 0x0F
		mant := code & 0x07
		if exp == 0 {
			t[code] = float64(mant) * (1.0 / 512.0)
		} else {
			t[code] = math.Ldexp(1.0+float64(mant)/8.0, exp-7)
		}
	}
	return t
}()

// EncodeE2M1 encodes x to a 4-bit E2M1 code using round-to-nearest-even with
// saturation at +/-6 (matching PTX cvt.rn.satfinite.e2m1x2.f32).
//
// Bit 3 is the sign bit; bits 0..2 index the magnitude grid
// {0, 0.5, 1, 1.5, 2, 3, 4, 6}. Midpoints between adjacent codes break ties
// toward the even code (0.25 -> 0, 0.75 -> 1, 1.25 -> 1, 1.75 -> 2, 2.5 -> 2,
// 3.5 -> 4, 5.0 -> 4). NaN maps to 0.
func EncodeE2M1(x float32) uint8 {
	if math.IsNaN(float64(x)) {
		return 0
	}
	var sign uint8
	if math.Signbit(float64(x)) {
		sign = 0x8
	}
	a := float32(math.Abs(float64(x)))
	var mag uint8
	switch {
	case a <= 0.25:
		mag = 0 // 0.0 (even)
	case a < 0.75:
		mag = 1 // 0.5 (odd)
	case a <= 1.25:
		mag = 2 // 1.0 (even)
	case a < 1.75:
		mag = 3 // 1.5 (odd)
	case a <= 2.5:
		mag = 4 // 2.0 (even)
	case a < 3.5:
		mag = 5 // 3.0 (odd)
	case a <= 5.0:
		mag = 6 // 4.0 (even)
	default:
		mag = 7 // 6.0 (odd, saturated)
	}
	return sign | mag
}

// DecodeE2M1 decodes the low 4 bits of code to its exact float32 value.
func DecodeE2M1(code uint8) float32 {
	return e2m1Table[code&0x0F]
}

// EncodeE4M3Scale encodes a non-negative block scale to an unsigned FP8 E4M3FN
// byte using round-to-nearest-even with saturation at 448 (matching
// cvt.rn.satfinite.e4m3x2.f32).
//
// Values at or below 2^-10 (half the smallest subnormal 2^-9) round to 0x00.
// Non-positive values and NaN return 0x00.
func EncodeE4M3Scale(x float32) uint8 {
	v := float64(x)
	if math.IsNaN(v) || v <= 0 {
		return 0x00
	}
	if v >= e4m3MaxVal {
		return 0x7E
	}
	hi := sort.Search(len(e4m3PosTable), func(i int) bool {
		return e4m3PosTable[i] >= v
	})
	if hi == 0 {
		return 0x00
	}
	lo := hi - 1
	dl := v - e4m3PosTable[lo]
	du := e4m3PosTable[hi] - v
	if dl < du || (dl == du && lo%2 == 0) {
		return uint8(lo)
	}
	return uint8(hi)
}

// DecodeE4M3Scale decodes an unsigned FP8 E4M3FN scale byte.
// It rejects NaN (0x7F, 0xFF) and negative non-zero scale bytes.
func DecodeE4M3Scale(code uint8) (float32, error) {
	mag := code & 0x7F
	if mag == e4m3NaNMagCode {
		return 0, fmt.Errorf("kvquant: NaN E4M3 scale code %#02x", code)
	}
	if code&0x80 != 0 && mag != 0 {
		return 0, fmt.Errorf("kvquant: negative E4M3 scale code %#02x", code)
	}
	return float32(e4m3PosTable[mag]), nil
}

// EncodeE8M0Scale encodes a power-of-two exponent exp (representing 2^exp) as
// an OCP E8M0 byte (exp + 127), saturating exp to [-127, 127].
func EncodeE8M0Scale(exp int) uint8 {
	if exp < e8m0MinExp {
		exp = e8m0MinExp
	} else if exp > e8m0MaxExp {
		exp = e8m0MaxExp
	}
	return uint8(exp + e8m0Bias)
}

// DecodeE8M0Scale decodes an OCP E8M0 scale byte to 2^(code-127).
// Code 0xFF is the E8M0 NaN sentinel and returns an error.
func DecodeE8M0Scale(code uint8) (float32, error) {
	if code == e8m0NaNCode {
		return 0, fmt.Errorf("kvquant: NaN E8M0 scale code %#02x", code)
	}
	return float32(math.Ldexp(1.0, int(code)-e8m0Bias)), nil
}

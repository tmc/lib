package cuda

import "math"

// BF16bits returns the bfloat16 encoding of f, rounded to nearest even
// as cvt.rn.bf16.f32 does. NaN encodes as 0x7fc0 with f's sign.
func BF16bits(f float32) uint16 {
	u := math.Float32bits(f)
	if u&0x7fffffff > 0x7f800000 {
		return 0x7fc0 | uint16(u>>16)&0x8000
	}
	u += 0x7fff + (u>>16)&1
	return uint16(u >> 16)
}

// BF16frombits returns the value of the bfloat16 encoding b.
// It is exact, and a NaN keeps its payload.
func BF16frombits(b uint16) float32 { return math.Float32frombits(uint32(b) << 16) }

// F16bits returns the IEEE binary16 encoding of f, rounded to nearest even
// as cvt.rn.f16.f32 does. Finite values that round past 65504 encode as
// infinity. NaN encodes as 0x7e00 with f's sign.
func F16bits(f float32) uint16 {
	u := math.Float32bits(f)
	s, a := uint16(u>>16)&0x8000, u&0x7fffffff
	switch {
	case a > 0x7f800000:
		return s | 0x7e00
	case a >= 0x477ff000:
		return s | 0x7c00
	case a < 0x38800000:
		return s | uint16(math.RoundToEven(float64(math.Float32frombits(a))*(1<<24)))
	}
	r := ((a>>23)-112)<<10 | (a>>13)&0x3ff
	if rem := a & 0x1fff; rem > 0x1000 || rem == 0x1000 && r&1 == 1 {
		r++
	}
	return s | uint16(r)
}

// F16frombits returns the value of the IEEE binary16 encoding h.
// It is exact, and a NaN keeps its payload.
func F16frombits(h uint16) float32 {
	s := uint32(h&0x8000) << 16
	e := uint32(h>>10) & 31
	m := uint32(h & 0x3ff)
	switch {
	case e == 0:
		v := float32(m) / (1 << 24)
		if s != 0 {
			return -v
		}
		return v
	case e == 31:
		return math.Float32frombits(s | 0x7f800000 | m<<13)
	}
	return math.Float32frombits(s | (e+112)<<23 | m<<13)
}

// E4M3bits returns the float8_e4m3fn encoding of f, rounded to nearest even
// and saturating finite values and infinities to ±448, as
// cvt.rn.satfinite.e4m3x2.f32 and cuda_tile.ftof do. Every NaN (positive or
// negative, quiet or signaling) encodes as canonical 0x7f.
// PyTorch's .to(torch.float8_e4m3fn) differs above 464 in magnitude (where it
// returns NaN) and on negative NaN (0xff).
//
// Measured exhaustively over all 2^32 float32 inputs on NVIDIA GB10 (sm_121a,
// driver 580.173.02 / 13050, CUDA 13.5 V13.5.37; x/nn/quant
// TestNativeCvtSweep, x/isa/tileir TestFP8DeviceAndAssembler and
// TestFP8CrossPairsAndE5M2Device): hardware PTX cvt.rn.satfinite.e4m3x2.f32
// and Tile IR ftof saturate finite values >448 and ±Inf to ±448 (0x7e/0xfe)
// and map all 8,388,607 positive NaNs and all 8,388,607 negative NaNs to 0x7f.
func E4M3bits(f float32) uint8 {
	bits := math.Float32bits(f)
	sign := uint8(bits>>24) & 0x80
	a := bits & 0x7fffffff
	if a > 0x7f800000 {
		return 0x7f
	}
	if a >= 0x43e00000 { // 448
		return sign | 0x7e
	}
	if a < 0x3c800000 { // below 2^-6: subnormal, step 2^-9
		m := uint8(math.RoundToEven(float64(math.Float32frombits(a)) * 512))
		return sign | m // m == 8 is 2^-6, the smallest normal
	}
	e := int(a>>23) - 127 + 7
	m := (a >> 20) & 7
	rem := a & 0xfffff
	if rem > 0x80000 || rem == 0x80000 && m&1 == 1 {
		m++
		if m == 8 {
			m = 0
			e++
		}
	}
	if e > 15 || e == 15 && m == 7 {
		return sign | 0x7e
	}
	return sign | uint8(e<<3) | uint8(m)
}

// E4M3frombits returns the value of the float8_e4m3fn encoding b.
// 0x7f and 0xff are NaN; every other encoding is finite.
//
// E4M3frombits preserves the sign bit of 0xff (-NaN, 0xffc00000); measured
// NVIDIA GB10 (sm_121a, driver 580.173.02 / 13050, CUDA 13.5 V13.5.37;
// x/isa/tileir TestFP8DeviceAndAssembler) Tile IR ftof f8E4M3FN -> f32 decodes
// both 0x7f and 0xff to positive canonical quiet NaN (0x7fffffff).
func E4M3frombits(b uint8) float32 {
	e, m := int(b>>3)&15, int(b&7)
	var v float32
	switch {
	case e == 15 && m == 7:
		v = float32(math.NaN())
	case e == 0:
		v = float32(m) / 512
	default:
		v = float32(math.Ldexp(1+float64(m)/8, e-7))
	}
	if b&0x80 != 0 {
		return -v
	}
	return v
}

// E5M2bits returns the float8_e5m2 encoding of f, rounded to nearest even and
// saturating finite values at or above 61440 and infinities to ±57344
// (0x7b or 0xfb), as cvt.rn.satfinite.e5m2x2.f32, cuda_tile.ftof, and
// cuda_tile.itof do. Every NaN encodes as canonical 0x7f.
//
// Measured exhaustively over all 2^32 float32 inputs on NVIDIA GB10 (sm_121a,
// driver 580.173.02 / 13050, CUDA 13.5 V13.5.37; x/nn/quant
// TestNativeCvtSweep, x/isa/tileir TestFP8CrossPairsAndE5M2Device and
// TestFP8ItofDevice).
func E5M2bits(f float32) uint8 {
	u := math.Float32bits(f)
	s, a := uint8(u>>24)&0x80, u&0x7fffffff
	switch {
	case a > 0x7f800000:
		return 0x7f
	case a >= 0x47600000: // >= 57344 (including 61440 tie and +Inf): saturates to 57344
		return s | 0x7b
	case a < 0x38800000: // below 2^-14: subnormal, step 2^-16
		return s | uint8(math.RoundToEven(float64(math.Float32frombits(a))*(1<<16)))
	}
	r := ((a>>23)-112)<<2 | (a>>21)&3
	if rem := a & 0x1fffff; rem > 0x100000 || rem == 0x100000 && r&1 == 1 {
		r++
	}
	if r >= 0x7c {
		return s | 0x7b
	}
	return s | uint8(r)
}

// E5M2frombits returns the value of the float8_e5m2 encoding b.
// It is exact, and Inf/NaN preserve sign and payload bits.
func E5M2frombits(b uint8) float32 {
	s := uint32(b&0x80) << 24
	e := uint32(b>>2) & 31
	m := uint32(b & 3)
	switch {
	case e == 0:
		v := float32(m) / (1 << 16)
		if s != 0 {
			return -v
		}
		return v
	case e == 31:
		return math.Float32frombits(s | 0x7f800000 | m<<21)
	}
	return math.Float32frombits(s | (e+112)<<23 | m<<21)
}

// E8M0bits returns the float8_e8m0fnu encoding of |f| rounded toward positive
// infinity (ceiling power of two), saturating |f| <= 2^-127 (including ±0) to
// 0x00 and |f| >= 2^127 (including ±Inf) to 0xfe, as
// cvt.rp.satfinite.ue8m0x2.f32 and cuda_tile.ftof (rounding_mode =
// positive_inf) do. NaN encodes as 0xff.
//
// Measured exhaustively over all 2^32 float32 inputs without fabsf on NVIDIA
// GB10 (sm_121a, driver 580.173.02 / 13050, CUDA 13.5 V13.5.37; x/nn/quant
// TestNativeCvtSweep, x/isa/tileir TestFP8CrossPairsAndE5M2Device).
func E8M0bits(f float32) uint8 {
	a := math.Float32bits(f) & 0x7fffffff
	if a > 0x7f800000 {
		return 0xff
	}
	if a <= 0x00400000 {
		return 0x00
	}
	if a <= 0x00800000 {
		return 0x01
	}
	exp := (a >> 23) & 0xff
	if a&0x7fffff != 0 && exp < 0xfe {
		exp++
	}
	if exp > 0xfe {
		return 0xfe
	}
	return uint8(exp)
}

// E8M0bitsZero returns the float8_e8m0fnu encoding of |f| rounded toward zero
// (floor power of two), saturating |f| < 2^-126 (including ±0) to 0x00 and
// |f| >= 2^127 (including ±Inf) to 0xfe, as cvt.rz.satfinite.ue8m0x2.f32 and
// cuda_tile.ftof (rounding_mode = zero) do. NaN encodes as 0xff.
//
// Measured exhaustively over all 2^32 float32 inputs without fabsf on NVIDIA
// GB10 (sm_121a, driver 580.173.02 / 13050, CUDA 13.5 V13.5.37; x/nn/quant
// TestNativeCvtSweep, x/isa/tileir TestFP8CrossPairsAndE5M2Device).
func E8M0bitsZero(f float32) uint8 {
	a := math.Float32bits(f) & 0x7fffffff
	if a > 0x7f800000 {
		return 0xff
	}
	if a < 0x00800000 {
		return 0x00
	}
	exp := (a >> 23) & 0xff
	if exp > 0xfe {
		return 0xfe
	}
	return uint8(exp)
}

// E8M0frombits returns the value of the unsigned exponent-only float8_e8m0fnu
// encoding b: 2^(int(b)-127) for 0..0xfe, or NaN for 0xff.
func E8M0frombits(b uint8) float32 {
	switch b {
	case 0:
		return math.Float32frombits(0x00400000)
	case 0xff:
		return math.Float32frombits(0x7fc00000)
	default:
		return math.Float32frombits(uint32(b) << 23)
	}
}

// roundE2M1 rounds f to the nearest float4_e2m1fn value, ties to even,
// saturating to ±6. The grid is ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}: steps of
// 0.5 below 2, 1 below 4, and 2 above. E2M1 has no NaN; NaN becomes +6,
// as cvt.rn.satfinite.e2m1x2.f32 makes it.
func roundE2M1(f float32) float32 {
	a := math.Abs(float64(f))
	switch {
	case a != a:
		return 6
	case a < 2:
		a = math.RoundToEven(a*2) / 2
	case a < 4:
		a = math.RoundToEven(a)
	default:
		a = min(2*math.RoundToEven(a/2), 6)
	}
	return float32(math.Copysign(a, float64(f)))
}

// E2M1bits returns the 4-bit float4_e2m1fn encoding of f in the low bits
// of the result, rounded to nearest even and saturating finite values and
// infinities to ±6, as cvt.rn.satfinite.e2m1x2.f32 does. Bit 3 is the
// sign, which a value rounding to zero keeps. NaN encodes as +6 (0x7).
func E2M1bits(f float32) uint8 {
	r := roundE2M1(f)
	var b uint8
	if math.Signbit(float64(r)) {
		b = 8
		r = -r
	}
	switch r {
	case 3:
		return b | 5
	case 4:
		return b | 6
	case 6:
		return b | 7
	}
	return b | uint8(r*2) // 0, 0.5, 1, 1.5, 2
}

// E2M1frombits returns the value of the float4_e2m1fn encoding in the low
// 4 bits of b. Every encoding is finite; 0x8 is -0.
func E2M1frombits(b uint8) float32 {
	v := [8]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6}[b&7]
	if b&8 != 0 {
		return -v
	}
	return v
}

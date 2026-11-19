package cuda

import "fmt"

// A DType is the storage element type of a tensor in device memory.
// The zero DType means no type.
type DType uint8

// The values are stable; append new ones before numDTypes.
const (
	F32  DType = iota + 1 // IEEE binary32
	BF16                  // bfloat16, round to nearest even
	E4M3                  // float8_e4m3fn, saturating to ±448
	E2M1                  // float4_e2m1fn, two codes per byte, element 2i in the low nibble
	U8
	I32
	I64
	F16  // IEEE binary16, round to nearest even
	F64  // IEEE binary64
	E5M2 // float8_e5m2, saturating to ±57344 on encode, ±inf and NaN on decode
	E8M0 // float8_e8m0fnu, unsigned 2^(b-127) of |x| with 0xff NaN

	numDTypes
)

var names = [numDTypes]string{
	F32:  "f32",
	BF16: "bf16",
	E4M3: "e4m3",
	E2M1: "e2m1",
	U8:   "u8",
	I32:  "i32",
	I64:  "i64",
	F16:  "f16",
	F64:  "f64",
	E5M2: "e5m2",
	E8M0: "e8m0",
}

func (d DType) String() string {
	if d < numDTypes && names[d] != "" {
		return names[d]
	}
	return fmt.Sprintf("DType(%d)", uint8(d))
}

// Parse returns the DType named s, as printed by [DType.String].
func ParseDType(s string) (DType, error) {
	for d, name := range names {
		if name != "" && name == s {
			return DType(d), nil
		}
	}
	return 0, fmt.Errorf("unknown dtype %q", s)
}

// Bits reports the storage size of one element in bits,
// or 0 if d is not a DType.
func (d DType) Bits() int {
	switch d {
	case F64, I64:
		return 64
	case F32, I32:
		return 32
	case BF16, F16:
		return 16
	case E4M3, E5M2, E8M0, U8:
		return 8
	case E2M1:
		return 4
	}
	return 0
}

// CType returns the C type a kernel uses to address d in memory,
// or "" if d is not a DType. Low-precision floats are carried as raw bits
// so emitted code needs no CUDA headers.
func (d DType) CType() string {
	switch d {
	case F32:
		return "float"
	case F64:
		return "double"
	case BF16, F16:
		return "uint16_t"
	case E4M3, E5M2, E8M0, E2M1, U8:
		return "uint8_t"
	case I32:
		return "int32_t"
	case I64:
		return "int64_t"
	}
	return ""
}

// Round returns f rounded to d, as the matching CUDA conversion does:
// cvt.rn.bf16.f32 for BF16, cvt.rn.f16.f32 for F16,
// cvt.rn.satfinite.e4m3x2.f32 for E4M3, and cvt.rn.satfinite.e2m1x2.f32
// for E2M1. E2M1 rounding ignores block scales: callers divide by the
// scale first. Other types return f unchanged.
func (d DType) Round(f float32) float32 {
	switch d {
	case BF16:
		return BF16frombits(BF16bits(f))
	case F16:
		return F16frombits(F16bits(f))
	case E4M3:
		return E4M3frombits(E4M3bits(f))
	case E5M2:
		return E5M2frombits(E5M2bits(f))
	case E8M0:
		return E8M0frombits(E8M0bits(f))
	case E2M1:
		return roundE2M1(f)
	}
	return f
}

// MarshalText returns d's name. The zero DType marshals as the empty string.
func (d DType) MarshalText() ([]byte, error) {
	if d == 0 {
		return nil, nil
	}
	if d >= numDTypes || names[d] == "" {
		return nil, fmt.Errorf("marshal dtype: invalid value %d", uint8(d))
	}
	return []byte(names[d]), nil
}

// UnmarshalText sets d to the DType named b. The empty string is the zero DType.
func (d *DType) UnmarshalText(b []byte) error {
	if len(b) == 0 {
		*d = 0
		return nil
	}
	v, err := ParseDType(string(b))
	if err != nil {
		return err
	}
	*d = v
	return nil
}

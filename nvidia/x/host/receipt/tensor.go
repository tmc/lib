package receipt

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// A DType names the element type of a logical tensor. Names are lowercase
// and vendor-neutral, and each has a normative bit-level decoding (see
// [DecodeF64]).
type DType string

const (
	DTypeF64    DType = "f64"
	DTypeF32    DType = "f32"
	DTypeF16    DType = "f16"
	DTypeBF16   DType = "bf16"
	DTypeF8E4M3 DType = "f8e4m3"
	DTypeF8E5M2 DType = "f8e5m2"
	DTypeF4E2M1 DType = "f4e2m1"
	DTypeI64    DType = "i64"
	DTypeI32    DType = "i32"
	DTypeI16    DType = "i16"
	DTypeI8     DType = "i8"
	DTypeU64    DType = "u64"
	DTypeU32    DType = "u32"
	DTypeU16    DType = "u16"
	DTypeU8     DType = "u8"
	DTypeBool   DType = "bool"
)

// Bits returns the storage width of one element of d in bits, or 0 if d is
// not a defined dtype.
func (d DType) Bits() int {
	switch d {
	case DTypeF64, DTypeI64, DTypeU64:
		return 64
	case DTypeF32, DTypeI32, DTypeU32:
		return 32
	case DTypeF16, DTypeBF16, DTypeI16, DTypeU16:
		return 16
	case DTypeF8E4M3, DTypeF8E5M2, DTypeI8, DTypeU8, DTypeBool:
		return 8
	case DTypeF4E2M1:
		return 4
	}
	return 0
}

// Valid reports whether d is a defined dtype.
func (d DType) Valid() bool { return d.Bits() != 0 }

// A TensorRecord is the wire form of a logical tensor: its name, dtype,
// shape, and the digest of its raw bytes. The bytes are dense, row-major,
// little-endian elements with no header; sub-byte elements are packed
// low nibble first.
type TensorRecord struct {
	Name   string  `json:"name"`
	DType  DType   `json:"dtype"`
	Shape  []int64 `json:"shape"`
	SHA256 string  `json:"sha256"`
}

// A Tensor is a logical tensor held in memory.
type Tensor struct {
	Name  string
	DType DType
	Shape []int64
	Data  []byte
}

// Record returns the wire record of t, digesting its bytes.
func (t Tensor) Record() TensorRecord {
	return TensorRecord{Name: t.Name, DType: t.DType, Shape: t.Shape, SHA256: DigestBytes(t.Data)}
}

// NumElements returns the product of shape, or an error if a dimension is
// negative or the product overflows.
func NumElements(shape []int64) (int64, error) {
	n := int64(1)
	for _, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("negative dimension %d", d)
		}
		if d != 0 && n > math.MaxInt64/d {
			return 0, errors.New("element count overflows int64")
		}
		n *= d
	}
	return n, nil
}

// ByteSize returns the number of bytes a dense tensor of dtype d and the
// given shape occupies.
func ByteSize(d DType, shape []int64) (int64, error) {
	bits := d.Bits()
	if bits == 0 {
		return 0, fmt.Errorf("unknown dtype %q", d)
	}
	n, err := NumElements(shape)
	if err != nil {
		return 0, err
	}
	if n > math.MaxInt64/int64(bits) {
		return 0, errors.New("byte size overflows int64")
	}
	return (n*int64(bits) + 7) / 8, nil
}

// DecodeF64 decodes the dense little-endian elements of data, of dtype d,
// to float64. Floating-point dtypes decode exactly, including ±0, ±Inf and
// NaN. Integers decode by conversion, which is exact up to 2^53; bool is 0
// or 1, and any other byte is an error.
func DecodeF64(d DType, data []byte, n int64) ([]float64, error) {
	size, err := ByteSize(d, []int64{n})
	if err != nil {
		return nil, err
	}
	if int64(len(data)) != size {
		return nil, fmt.Errorf("decode %s: %d bytes, want %d for %d elements", d, len(data), size, n)
	}
	out := make([]float64, n)
	le := binary.LittleEndian
	switch d {
	case DTypeF64:
		for i := range out {
			out[i] = math.Float64frombits(le.Uint64(data[8*i:]))
		}
	case DTypeF32:
		for i := range out {
			out[i] = float64(math.Float32frombits(le.Uint32(data[4*i:])))
		}
	case DTypeBF16:
		for i := range out {
			out[i] = float64(math.Float32frombits(uint32(le.Uint16(data[2*i:])) << 16))
		}
	case DTypeF16:
		for i := range out {
			out[i] = decodeMinifloat(uint32(le.Uint16(data[2*i:])), 5, 10, true)
		}
	case DTypeF8E4M3:
		for i := range out {
			out[i] = decodeMinifloat(uint32(data[i]), 4, 3, false)
		}
	case DTypeF8E5M2:
		for i := range out {
			out[i] = decodeMinifloat(uint32(data[i]), 5, 2, true)
		}
	case DTypeF4E2M1:
		for i := range out {
			b := data[i/2]
			if i%2 == 1 {
				b >>= 4
			}
			out[i] = decodeMinifloat(uint32(b&0xf), 2, 1, false)
		}
	case DTypeI64:
		for i := range out {
			out[i] = float64(int64(le.Uint64(data[8*i:])))
		}
	case DTypeI32:
		for i := range out {
			out[i] = float64(int32(le.Uint32(data[4*i:])))
		}
	case DTypeI16:
		for i := range out {
			out[i] = float64(int16(le.Uint16(data[2*i:])))
		}
	case DTypeI8:
		for i := range out {
			out[i] = float64(int8(data[i]))
		}
	case DTypeU64:
		for i := range out {
			out[i] = float64(le.Uint64(data[8*i:]))
		}
	case DTypeU32:
		for i := range out {
			out[i] = float64(le.Uint32(data[4*i:]))
		}
	case DTypeU16:
		for i := range out {
			out[i] = float64(le.Uint16(data[2*i:]))
		}
	case DTypeU8:
		for i := range out {
			out[i] = float64(data[i])
		}
	case DTypeBool:
		for i := range out {
			switch data[i] {
			case 0:
			case 1:
				out[i] = 1
			default:
				return nil, fmt.Errorf("decode bool: byte %d at element %d", data[i], i)
			}
		}
	}
	return out, nil
}

// decodeMinifloat decodes a sign-magnitude binary float with ebits exponent
// bits, mbits mantissa bits and bias 2^(ebits-1)-1. With ieee, an all-ones
// exponent is Inf or NaN; without it (the OCP e4m3 and e2m1 formats), the
// all-ones exponent holds normal values, except that e4m3's all-ones
// pattern S.1111.111 is NaN.
func decodeMinifloat(bits uint32, ebits, mbits uint, ieee bool) float64 {
	sign := 1.0
	if bits>>(ebits+mbits)&1 != 0 {
		sign = -1
	}
	emax := uint32(1)<<ebits - 1
	e := bits >> mbits & emax
	m := bits & (1<<mbits - 1)
	bias := int(1)<<(ebits-1) - 1
	switch {
	case ieee && e == emax && m == 0:
		return math.Inf(int(sign))
	case ieee && e == emax:
		return math.NaN()
	case !ieee && ebits == 4 && mbits == 3 && e == emax && m == 1<<mbits-1:
		return math.NaN()
	case e == 0:
		return sign * math.Ldexp(float64(m), 1-bias-int(mbits))
	}
	return sign * math.Ldexp(float64(m|1<<mbits), int(e)-bias-int(mbits))
}

// RoundTo rounds x once to dtype d, round to nearest even, and returns the
// rounded value as a float64. Overflow gives ±Inf. Only f64, f32, f16 and
// bf16 are supported.
func RoundTo(d DType, x float64) (float64, error) {
	switch d {
	case DTypeF64:
		return x, nil
	case DTypeF32:
		return float64(float32(x)), nil
	case DTypeBF16:
		return roundBinary(x, 8, 7), nil
	case DTypeF16:
		return roundBinary(x, 5, 10), nil
	}
	return 0, fmt.Errorf("round to %s: unsupported dtype", d)
}

// roundBinary rounds x to the nearest IEEE binary format value with ebits
// exponent bits and mbits stored mantissa bits, ties to even, in one step.
// Scaling by a power of two and RoundToEven are exact in float64, so the
// only rounding is the final one.
func roundBinary(x float64, ebits, mbits int) float64 {
	if x == 0 || math.IsNaN(x) || math.IsInf(x, 0) {
		return x
	}
	bias := 1<<(ebits-1) - 1
	emin := 1 - bias
	_, e := math.Frexp(x) // |x| in [2^(e-1), 2^e)
	e--
	if e < emin {
		e = emin
	}
	q := math.Ldexp(1, e-mbits)
	r := math.RoundToEven(x/q) * q
	maxFinite := math.Ldexp(2-math.Ldexp(1, -mbits), bias)
	if math.Abs(r) > maxFinite {
		return math.Copysign(math.Inf(1), x)
	}
	return r
}

// EncodeF64 encodes values as dense little-endian elements of dtype d,
// rounding each once to d. Only f64, f32, f16 and bf16 are supported.
func EncodeF64(d DType, values []float64) ([]byte, error) {
	le := binary.LittleEndian
	switch d {
	case DTypeF64:
		out := make([]byte, 8*len(values))
		for i, v := range values {
			le.PutUint64(out[8*i:], math.Float64bits(v))
		}
		return out, nil
	case DTypeF32:
		out := make([]byte, 4*len(values))
		for i, v := range values {
			le.PutUint32(out[4*i:], math.Float32bits(float32(v)))
		}
		return out, nil
	case DTypeBF16:
		out := make([]byte, 2*len(values))
		for i, v := range values {
			le.PutUint16(out[2*i:], bf16Bits(v))
		}
		return out, nil
	case DTypeF16:
		out := make([]byte, 2*len(values))
		for i, v := range values {
			le.PutUint16(out[2*i:], f16Bits(v))
		}
		return out, nil
	}
	return nil, fmt.Errorf("encode %s: unsupported dtype", d)
}

// bf16Bits returns the bf16 encoding of x rounded once to bf16. A rounded
// bf16 value is exactly representable in f32, whose top 16 bits are its
// encoding. NaN encodes as the canonical quiet NaN.
func bf16Bits(x float64) uint16 {
	if math.IsNaN(x) {
		return 0x7fc0
	}
	return uint16(math.Float32bits(float32(roundBinary(x, 8, 7))) >> 16)
}

// f16Bits returns the IEEE binary16 encoding of x rounded once to f16.
func f16Bits(x float64) uint16 {
	if math.IsNaN(x) {
		return 0x7e00
	}
	r := roundBinary(x, 5, 10)
	var sign uint16
	if math.Signbit(r) {
		sign = 0x8000
		r = -r
	}
	switch {
	case math.IsInf(r, 0):
		return sign | 0x7c00
	case r == 0:
		return sign
	}
	_, e := math.Frexp(r)
	e-- // r in [2^e, 2^(e+1))
	if e < -14 {
		return sign | uint16(r*(1<<24)) // subnormal: r = m * 2^-24
	}
	m := uint16(math.Ldexp(r, 10-e)) - 1<<10
	return sign | uint16(e+15)<<10 | m
}

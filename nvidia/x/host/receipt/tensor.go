package receipt

import (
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

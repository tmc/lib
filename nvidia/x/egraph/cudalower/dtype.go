package cudalower

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudadtype"
)

// A DType is the element type of a tensor in memory.
// Values in registers are always FP32; a DType says how they are stored.
type DType uint8

const (
	F32  DType = iota + 1
	BF16       // bfloat16, round to nearest even
	E4M3       // float8_e4m3fn, saturating to ±448
	E2M1       // float4_e2m1fn, two codes per byte, element 2i in the low nibble
	U8
	I32
	I64
	F16 // IEEE binary16 (half precision), round to nearest even

	FP16  = F16
	FP32  = F32
	NVFP4 = E2M1
)

var dtypeNames = [...]string{F32: "f32", BF16: "bf16", E4M3: "e4m3", E2M1: "e2m1", U8: "u8", I32: "i32", I64: "i64", F16: "f16"}

func (d DType) String() string {
	if int(d) < len(dtypeNames) && dtypeNames[d] != "" {
		return dtypeNames[d]
	}
	return fmt.Sprintf("DType(%d)", uint8(d))
}

// ParseDType returns the DType named s, as printed by [DType.String].
func ParseDType(s string) (DType, error) {
	for d, name := range dtypeNames {
		if name != "" && name == s {
			return DType(d), nil
		}
	}
	return 0, fmt.Errorf("unknown dtype %q", s)
}

// Bits reports the storage size of one element in bits.
func (d DType) Bits() int {
	switch d {
	case F32, I32:
		return 32
	case BF16, F16:
		return 16
	case E4M3, U8:
		return 8
	case E2M1:
		return 4
	case I64:
		return 64
	}
	return 0
}

// cType is the C type a kernel uses to address d in memory. Low-precision
// floats are carried as raw bits so emitted code needs no CUDA headers.
func (d DType) cType() string {
	switch d {
	case F32:
		return "float"
	case BF16:
		return "uint16_t"
	case E4M3, E2M1, U8:
		return "uint8_t"
	case I32:
		return "int32_t"
	case I64:
		return "int64_t"
	}
	return ""
}

// Round returns f rounded to d, as the matching CUDA conversion does.
// Integer and packed types return f unchanged.
func (d DType) Round(f float32) float32 {
	switch d {
	case BF16:
		return cudadtype.BF16frombits(cudadtype.BF16bits(f))
	case E4M3:
		return cudadtype.E4M3frombits(cudadtype.E4M3bits(f))
	}
	return f
}

// SplitBF16 splits f into hi + lo, both bfloat16, with hi = bf16(f) and
// lo = bf16(f - hi). The pair carries 16 significant bits, so
// x·hi + x·lo with FP32 accumulation reproduces an FP32 weight to about
// 2^-17 relative error (moe8_bf16_proj/reference.py:28-29).
func SplitBF16(f float32) (hi, lo uint16) {
	hi = cudadtype.BF16bits(f)
	lo = cudadtype.BF16bits(f - cudadtype.BF16frombits(hi))
	return hi, lo
}

// e2m1 magnitudes by 3-bit code (moe8_moe_w4a16/nvfp4.py:24).
var e2m1Grid = [8]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6}

// FromE2M1 decodes a 4-bit E2M1 code; bit 3 is the sign
// (moe8_moe_w4a16/nvfp4.py:40-47).
func FromE2M1(code uint8) float32 {
	v := e2m1Grid[code&7]
	if code&8 != 0 {
		return -v
	}
	return v
}

// NVFP4Block is the number of values sharing one E4M3 block scale.
const NVFP4Block = 16

// DequantNVFP4 decodes one NVFP4 row of k values: packed holds k/2 bytes
// (element 2i in the low nibble), scales k/16 E4M3 block scales, and global
// the FP32 tensor scale. Each value is e2m1 * (scale * global), computed in
// FP32 as moe8_moe_w4a16/nvfp4.py:90-97 does.
func DequantNVFP4(dst []float32, packed, scales []uint8, global float32) error {
	k := len(dst)
	if k%NVFP4Block != 0 || len(packed) != k/2 || len(scales) != k/NVFP4Block {
		return fmt.Errorf("dequant nvfp4: %d values need %d packed bytes and %d scales, have %d and %d",
			k, k/2, k/NVFP4Block, len(packed), len(scales))
	}
	for i := range dst {
		code := packed[i/2] >> (4 * (i & 1)) & 15
		dst[i] = FromE2M1(code) * (cudadtype.E4M3frombits(scales[i/NVFP4Block]) * global)
	}
	return nil
}

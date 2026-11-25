package lower

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// A DType is the element type of a tensor in memory.
// Values in registers are always FP32; a DType says how they are stored.
type DType uint8

const (
	F32  DType = iota + 1
	BF16       // bfloat16, round to nearest even
	E4M3       // float8_e4m3fn signed data, saturating to ±448
	E2M1       // float4_e2m1fn, two codes per byte, element 2i in the low nibble
	U8
	I32
	I64
	F16   // IEEE binary16 (half precision), round to nearest even
	E5M2  // float8_e5m2 signed data
	UE8M0 // unsigned 8-bit exponent-only scale, bias 127; OOB pad byte = 0x7F (1.0), never 0x00
	UE4M3 // unsigned float8_e4m3fn scale for NVFP4 (OOB pad byte = 0x38), distinct from signed data E4M3

	FP16  = F16
	FP32  = F32
	NVFP4 = E2M1
)

var dtypeNames = [...]string{
	F32:   "f32",
	BF16:  "bf16",
	E4M3:  "e4m3",
	E2M1:  "e2m1",
	U8:    "u8",
	I32:   "i32",
	I64:   "i64",
	F16:   "f16",
	E5M2:  "e5m2",
	UE8M0: "ue8m0",
	UE4M3: "ue4m3",
}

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
	case E4M3, E5M2, UE8M0, UE4M3, U8:
		return 8
	case E2M1:
		return 4
	case I64:
		return 64
	}
	return 0
}

// IsUnsignedScale reports whether d is an unsigned block-scale dtype
// (UE8M0 or UE4M3) rather than a signed data or integer dtype.
func (d DType) IsUnsignedScale() bool {
	return d == UE8M0 || d == UE4M3
}

// OOBPadByte returns the out-of-bounds padding byte for d.
// For UE8M0 this is 0x7F (1.0, never 0x00); for UE4M3 it is 0x38 (1.0);
// for data and integer types it is 0x00.
func (d DType) OOBPadByte() byte {
	switch d {
	case UE8M0:
		return 0x7F
	case UE4M3:
		return 0x38
	default:
		return 0x00
	}
}

// TileIRType returns the Tile IR primitive element type corresponding to d.
func (d DType) TileIRType() (tileir.Type, bool) {
	switch d {
	case F32:
		return tileir.Float32, true
	case BF16:
		return tileir.BFloat16, true
	case F16:
		return tileir.Float16, true
	case E4M3, UE4M3:
		return tileir.Float8E4M3, true
	case E5M2:
		return tileir.Float8E5M2, true
	case UE8M0:
		return tileir.Float8E8M0, true
	case E2M1:
		return tileir.Float4E2M1, true
	case U8:
		return tileir.Int8, true
	case I32:
		return tileir.Int32, true
	case I64:
		return tileir.Int64, true
	default:
		return nil, false
	}
}

// ToEGraphDType converts d to the corresponding [egraph.DType].
func (d DType) ToEGraphDType() egraph.DType {
	switch d {
	case F32:
		return egraph.DTypeF32
	case BF16:
		return egraph.DTypeBF16
	case F16:
		return egraph.DTypeF16
	case E4M3:
		return egraph.DTypeE4M3
	case E5M2:
		return egraph.DTypeE5M2
	case E2M1:
		return egraph.DTypeE2M1
	case UE8M0:
		return egraph.DTypeUE8M0
	case UE4M3:
		return egraph.DTypeUE4M3
	case U8:
		return egraph.DTypeU8
	case I32:
		return egraph.DTypeI32
	case I64:
		return egraph.DTypeI64
	default:
		return egraph.DTypeUnknown
	}
}

// FromEGraphDType converts an [egraph.DType] to the corresponding [DType].
func FromEGraphDType(d egraph.DType) DType {
	switch d {
	case egraph.DTypeF32:
		return F32
	case egraph.DTypeBF16:
		return BF16
	case egraph.DTypeF16:
		return F16
	case egraph.DTypeE4M3:
		return E4M3
	case egraph.DTypeE5M2:
		return E5M2
	case egraph.DTypeE2M1:
		return E2M1
	case egraph.DTypeUE8M0:
		return UE8M0
	case egraph.DTypeUE4M3:
		return UE4M3
	case egraph.DTypeU8:
		return U8
	case egraph.DTypeI32:
		return I32
	case egraph.DTypeI64:
		return I64
	default:
		return 0
	}
}

// cType is the C type a kernel uses to address d in memory. Low-precision
// floats are carried as raw bits so emitted code needs no CUDA headers.
func (d DType) cType() string {
	switch d {
	case F32:
		return "float"
	case BF16, F16:
		return "uint16_t"
	case E4M3, E5M2, UE8M0, UE4M3, E2M1, U8:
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
		return cuda.BF16frombits(cuda.BF16bits(f))
	case E4M3:
		return cuda.E4M3frombits(cuda.E4M3bits(f))
	case E5M2:
		return cuda.E5M2frombits(cuda.E5M2bits(f))
	case UE8M0:
		return cuda.E8M0frombits(cuda.E8M0bits(f))
	case UE4M3:
		if f <= 0 {
			return 0
		}
		return cuda.E4M3frombits(cuda.E4M3bits(f))
	}
	return f
}

// SplitBF16 splits f into hi + lo, both bfloat16, with hi = bf16(f) and
// lo = bf16(f - hi). The pair carries 16 significant bits, so
// x·hi + x·lo with FP32 accumulation reproduces an FP32 weight to about
// 2^-17 relative error (moe8_bf16_proj/reference.py:28-29).
func SplitBF16(f float32) (hi, lo uint16) {
	hi = cuda.BF16bits(f)
	lo = cuda.BF16bits(f - cuda.BF16frombits(hi))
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
		dst[i] = FromE2M1(code) * (cuda.E4M3frombits(scales[i/NVFP4Block]) * global)
	}
	return nil
}

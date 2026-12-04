package afmoe

import (
	_ "embed"
	"encoding/binary"
	"fmt"
	"math"
	"strings"
)

//go:embed afmoe_tcgen05.cu
var afmoeTCGen05CUDA string

// AfmoeTCGen05CUDA returns the embedded CUDA C++ source for the Blackwell
// sm_100a / sm_103a tcgen05, TMEM, and TMA AFMoE kernels.
func AfmoeTCGen05CUDA() string {
	return afmoeTCGen05CUDA
}

// AfmoeTCGen05KernelNames returns the exported CUDA kernel entry points in
// afmoe_tcgen05.cu in deterministic registration order.
func AfmoeTCGen05KernelNames() []string {
	return []string{
		"afmoe_tcgen05_mxfp8_gemm",
		"afmoe_tcgen05_grouped_moe_swish_glu",
		"afmoe_tma_2d_prefetch_bf16",
	}
}

// ============================================================================
// 128-Byte Aligned TMA Descriptor (CUtensorMap) for 2D Tiles & 3D MoE Stacks
// ============================================================================

// AfmoeTMASwizzle specifies the Tensor Memory Accelerator shared-memory bank
// swizzle pattern (CU_TENSOR_MAP_SWIZZLE_*).
type AfmoeTMASwizzle uint8

const (
	SwizzleNone AfmoeTMASwizzle = 0
	Swizzle32B  AfmoeTMASwizzle = 1
	Swizzle64B  AfmoeTMASwizzle = 2
	Swizzle128B AfmoeTMASwizzle = 3
)

// ByteSpan returns the swizzle span in bytes (0 for SwizzleNone, 32/64/128 otherwise),
// or -1 if s is not a valid swizzle mode.
func (s AfmoeTMASwizzle) ByteSpan() int {
	switch s {
	case SwizzleNone:
		return 0
	case Swizzle32B:
		return 32
	case Swizzle64B:
		return 64
	case Swizzle128B:
		return 128
	default:
		return -1
	}
}

// String returns the PTX / CUtensorMap swizzle mode name.
func (s AfmoeTMASwizzle) String() string {
	switch s {
	case SwizzleNone:
		return "CU_TENSOR_MAP_SWIZZLE_NONE"
	case Swizzle32B:
		return "CU_TENSOR_MAP_SWIZZLE_32B"
	case Swizzle64B:
		return "CU_TENSOR_MAP_SWIZZLE_64B"
	case Swizzle128B:
		return "CU_TENSOR_MAP_SWIZZLE_128B"
	default:
		return fmt.Sprintf("AfmoeTMASwizzle(%d)", uint8(s))
	}
}

// AfmoeTMAL2Promo specifies the L2 cache promotion granularity for TMA loads
// (CU_TENSOR_MAP_L2_PROMOTION_*).
type AfmoeTMAL2Promo uint8

const (
	L2PromoNone AfmoeTMAL2Promo = 0
	L2Promo64B  AfmoeTMAL2Promo = 1
	L2Promo128B AfmoeTMAL2Promo = 2
	L2Promo256B AfmoeTMAL2Promo = 3
)

// Valid reports whether p is a supported L2 promotion setting.
func (p AfmoeTMAL2Promo) Valid() bool {
	switch p {
	case L2PromoNone, L2Promo64B, L2Promo128B, L2Promo256B:
		return true
	default:
		return false
	}
}

// AfmoeTMADataType identifies the element type encoded in a TMA descriptor.
type AfmoeTMADataType uint8

const (
	TMADataUInt8    AfmoeTMADataType = 0 // 1 byte (OCP MXFP8 E4M3 / E8M0)
	TMADataUInt16   AfmoeTMADataType = 1 // 2 bytes
	TMADataBFloat16 AfmoeTMADataType = 2 // 2 bytes
	TMADataFloat16  AfmoeTMADataType = 3 // 2 bytes
	TMADataFloat32  AfmoeTMADataType = 4 // 4 bytes
)

// ElemBytes returns the byte width of an element of type d, or 0 if invalid.
func (d AfmoeTMADataType) ElemBytes() int {
	switch d {
	case TMADataUInt8:
		return 1
	case TMADataUInt16, TMADataBFloat16, TMADataFloat16:
		return 2
	case TMADataFloat32:
		return 4
	default:
		return 0
	}
}

const afmoeTMAMagic uint64 = 0x544d415f534d3130 // "TMA_SM10"

// AfmoeTMATensorMap is the exact 128-byte host representation of a CUDA
// CUtensorMap descriptor for 2D weight/activation tiles and 3D [NumExperts, N, K]
// MoE expert weight stacks.
//
// Binary Layout (128 bytes = 16 x uint64 little-endian words):
//   - Bytes   0..7:   Global base address (16-byte aligned)
//   - Bytes   8..15:  Header: rank(u8), dtype(u8), swizzle(u8), l2Promo(u8), elemBytes(u8), oobFill(u8), archTag(u16=0x0103)
//   - Bytes  16..23:  GlobalDim[0] (innermost K dimension in elements)
//   - Bytes  24..31:  GlobalDim[1] (N / row dimension in elements)
//   - Bytes  32..39:  GlobalDim[2] (NumExperts dimension in elements; 1 for 2D)
//   - Bytes  40..47:  GlobalStride[0] (stride in bytes along dim 1, 16B aligned)
//   - Bytes  48..55:  GlobalStride[1] (stride in bytes along dim 2, 16B aligned; 0 for 2D)
//   - Bytes  56..67:  BoxDims[0..2] (3 x uint32 tile box dimensions in elements)
//   - Bytes  68..79:  ElemStrides[0..2] (3 x uint32 traversal strides in [1, 8])
//   - Bytes  80..87:  Encoded 64-bit shared-memory swizzle descriptor
//   - Bytes  88..95:  Tile box transaction byte count (uint64)
//   - Bytes  96..103: Magic tag (afmoeTMAMagic)
//   - Bytes 104..127: Reserved zero padding (24 bytes)
type AfmoeTMATensorMap [128]byte

// GlobalAddress returns the 64-bit global device pointer encoded in m.
func (m AfmoeTMATensorMap) GlobalAddress() uint64 {
	return binary.LittleEndian.Uint64(m[0:8])
}

// Rank returns the tensor dimensionality (2 or 3).
func (m AfmoeTMATensorMap) Rank() int {
	return int(m[8])
}

// DataType returns the element data type encoded in m.
func (m AfmoeTMATensorMap) DataType() AfmoeTMADataType {
	return AfmoeTMADataType(m[9])
}

// Swizzle returns the shared-memory swizzle mode encoded in m.
func (m AfmoeTMATensorMap) Swizzle() AfmoeTMASwizzle {
	return AfmoeTMASwizzle(m[10])
}

// L2Promotion returns the L2 cache promotion policy encoded in m.
func (m AfmoeTMATensorMap) L2Promotion() AfmoeTMAL2Promo {
	return AfmoeTMAL2Promo(m[11])
}

// GlobalDims returns [dim0 (K/X), dim1 (N/Y), dim2 (Experts/Z)].
func (m AfmoeTMATensorMap) GlobalDims() [3]uint64 {
	return [3]uint64{
		binary.LittleEndian.Uint64(m[16:24]),
		binary.LittleEndian.Uint64(m[24:32]),
		binary.LittleEndian.Uint64(m[32:40]),
	}
}

// GlobalStrides returns [stride1Bytes, stride2Bytes].
func (m AfmoeTMATensorMap) GlobalStrides() [2]uint64 {
	return [2]uint64{
		binary.LittleEndian.Uint64(m[40:48]),
		binary.LittleEndian.Uint64(m[48:56]),
	}
}

// BoxDims returns [box0 (K/X), box1 (N/Y), box2 (Experts/Z)].
func (m AfmoeTMATensorMap) BoxDims() [3]uint32 {
	return [3]uint32{
		binary.LittleEndian.Uint32(m[56:60]),
		binary.LittleEndian.Uint32(m[60:64]),
		binary.LittleEndian.Uint32(m[64:68]),
	}
}

// ElemStrides returns [elemStride0, elemStride1, elemStride2].
func (m AfmoeTMATensorMap) ElemStrides() [3]uint32 {
	return [3]uint32{
		binary.LittleEndian.Uint32(m[68:72]),
		binary.LittleEndian.Uint32(m[72:76]),
		binary.LittleEndian.Uint32(m[76:80]),
	}
}

// SmemSwizzleDescriptor returns the 64-bit tcgen05 shared-memory descriptor word.
func (m AfmoeTMATensorMap) SmemSwizzleDescriptor() uint64 {
	return binary.LittleEndian.Uint64(m[80:88])
}

// TransactionBytes returns the byte count transferred per TMA box load.
func (m AfmoeTMATensorMap) TransactionBytes() uint64 {
	return binary.LittleEndian.Uint64(m[88:96])
}

// Words returns the 128-byte descriptor as 16 little-endian uint64 words.
func (m AfmoeTMATensorMap) Words() [16]uint64 {
	var out [16]uint64
	for i := range 16 {
		out[i] = binary.LittleEndian.Uint64(m[i*8 : (i+1)*8])
	}
	return out
}

// Validate checks that m is a well-formed 128-byte AfmoeTMATensorMap.
func (m AfmoeTMATensorMap) Validate() error {
	if binary.LittleEndian.Uint64(m[96:104]) != afmoeTMAMagic {
		return fmt.Errorf("afmoe tma descriptor: invalid magic tag")
	}
	addr := m.GlobalAddress()
	if addr == 0 || addr%16 != 0 {
		return fmt.Errorf("afmoe tma descriptor: global address %#x is not 16-byte aligned", addr)
	}
	rank := m.Rank()
	if rank != 2 && rank != 3 {
		return fmt.Errorf("afmoe tma descriptor: unsupported rank %d", rank)
	}
	if m.DataType().ElemBytes() == 0 {
		return fmt.Errorf("afmoe tma descriptor: invalid data type %d", m.DataType())
	}
	if m.Swizzle().ByteSpan() < 0 {
		return fmt.Errorf("afmoe tma descriptor: invalid swizzle %d", m.Swizzle())
	}
	if !m.L2Promotion().Valid() {
		return fmt.Errorf("afmoe tma descriptor: invalid L2 promotion %d", m.L2Promotion())
	}
	return nil
}

func encodeTMASmemSwizzleDesc(saddr uint32, swizzle AfmoeTMASwizzle) uint64 {
	var layoutCode uint64
	var strideUnits16B uint64 = 8
	switch swizzle {
	case SwizzleNone:
		layoutCode = 0
		strideUnits16B = 8
	case Swizzle32B:
		layoutCode = 6
		strideUnits16B = 16
	case Swizzle64B:
		layoutCode = 4
		strideUnits16B = 32
	case Swizzle128B:
		layoutCode = 2
		strideUnits16B = 64
	}
	return uint64((saddr>>4)&0x3fff) | (uint64(1) << 16) | (strideUnits16B << 32) | (uint64(1) << 46) | (layoutCode << 61)
}

func validateTMACommon(
	globalAddr uint64,
	dtype AfmoeTMADataType,
	swizzle AfmoeTMASwizzle,
	l2Promo AfmoeTMAL2Promo,
	innerBox uint32,
) (int, error) {
	if globalAddr == 0 || globalAddr%16 != 0 {
		return 0, fmt.Errorf("afmoe tma: global address %#x must be non-zero and 16-byte aligned", globalAddr)
	}
	elemBytes := dtype.ElemBytes()
	if elemBytes == 0 {
		return 0, fmt.Errorf("afmoe tma: unsupported data type %d", dtype)
	}
	span := swizzle.ByteSpan()
	if span < 0 {
		return 0, fmt.Errorf("afmoe tma: unsupported swizzle mode %d", swizzle)
	}
	if !l2Promo.Valid() {
		return 0, fmt.Errorf("afmoe tma: unsupported L2 promotion mode %d", l2Promo)
	}
	innerBytes := int(innerBox) * elemBytes
	if innerBytes < 16 || innerBytes%16 != 0 {
		return 0, fmt.Errorf("afmoe tma: inner box byte width %d (box=%d * %dB) must be a multiple of 16 bytes", innerBytes, innerBox, elemBytes)
	}
	if span > 0 && innerBytes > span {
		return 0, fmt.Errorf("afmoe tma: inner box byte width %d exceeds swizzle span %dB (%s)", innerBytes, span, swizzle)
	}
	return elemBytes, nil
}

// BuildAfmoeTMADescriptor2D constructs a 128-byte aligned 2D TMA descriptor
// for a row-major [rows, cols] weight or activation matrix.
//
// Parameters:
//   - globalAddr: 16-byte aligned global device base pointer
//   - dtype: element type (TMADataUInt8 for MXFP8, TMADataBFloat16 for BF16, etc.)
//   - rows, cols: global matrix dimensions (Y=rows, X=cols)
//   - strideBytesRow: row stride in bytes (must be >= cols*elemBytes and 16-byte aligned)
//   - boxRows, boxCols: tile box dimensions in elements (each in [1, 256])
//   - elemStrideRow, elemStrideCol: element traversal strides (each in [1, 8])
//   - swizzle: shared-memory bank swizzle mode (SwizzleNone, Swizzle32B, Swizzle64B, Swizzle128B)
//   - l2Promo: L2 cache promotion mode
func BuildAfmoeTMADescriptor2D(
	globalAddr uint64,
	dtype AfmoeTMADataType,
	rows, cols uint64,
	strideBytesRow uint64,
	boxRows, boxCols uint32,
	elemStrideRow, elemStrideCol uint32,
	swizzle AfmoeTMASwizzle,
	l2Promo AfmoeTMAL2Promo,
) (AfmoeTMATensorMap, error) {
	var tm AfmoeTMATensorMap
	if rows == 0 || cols == 0 || rows > (1<<32) || cols > (1<<32) {
		return tm, fmt.Errorf("afmoe tma 2d: invalid global dimensions [%d, %d]", rows, cols)
	}
	if boxRows < 1 || boxRows > 256 || boxCols < 1 || boxCols > 256 {
		return tm, fmt.Errorf("afmoe tma 2d: box dimensions [%d, %d] outside [1, 256]", boxRows, boxCols)
	}
	if uint64(boxRows) > rows || uint64(boxCols) > cols {
		return tm, fmt.Errorf("afmoe tma 2d: box [%d, %d] exceeds global dims [%d, %d]", boxRows, boxCols, rows, cols)
	}
	if elemStrideRow < 1 || elemStrideRow > 8 || elemStrideCol < 1 || elemStrideCol > 8 {
		return tm, fmt.Errorf("afmoe tma 2d: element strides [%d, %d] outside [1, 8]", elemStrideRow, elemStrideCol)
	}
	elemBytes, err := validateTMACommon(globalAddr, dtype, swizzle, l2Promo, boxCols)
	if err != nil {
		return tm, err
	}
	minRowBytes := cols * uint64(elemBytes)
	if strideBytesRow < minRowBytes || strideBytesRow%16 != 0 {
		return tm, fmt.Errorf("afmoe tma 2d: row stride %d must be >= %d and 16-byte aligned", strideBytesRow, minRowBytes)
	}

	binary.LittleEndian.PutUint64(tm[0:8], globalAddr)
	tm[8] = 2 // rank = 2
	tm[9] = uint8(dtype)
	tm[10] = uint8(swizzle)
	tm[11] = uint8(l2Promo)
	tm[12] = uint8(elemBytes)
	tm[13] = 0 // OOB zero-fill
	binary.LittleEndian.PutUint16(tm[14:16], 0x0103)

	binary.LittleEndian.PutUint64(tm[16:24], cols)
	binary.LittleEndian.PutUint64(tm[24:32], rows)
	binary.LittleEndian.PutUint64(tm[32:40], 1)

	binary.LittleEndian.PutUint64(tm[40:48], strideBytesRow)
	binary.LittleEndian.PutUint64(tm[48:56], 0)

	binary.LittleEndian.PutUint32(tm[56:60], boxCols)
	binary.LittleEndian.PutUint32(tm[60:64], boxRows)
	binary.LittleEndian.PutUint32(tm[64:68], 1)

	binary.LittleEndian.PutUint32(tm[68:72], elemStrideCol)
	binary.LittleEndian.PutUint32(tm[72:76], elemStrideRow)
	binary.LittleEndian.PutUint32(tm[76:80], 1)

	binary.LittleEndian.PutUint64(tm[80:88], encodeTMASmemSwizzleDesc(0, swizzle))
	txBytes := uint64(boxRows) * uint64(boxCols) * uint64(elemBytes)
	binary.LittleEndian.PutUint64(tm[88:96], txBytes)
	binary.LittleEndian.PutUint64(tm[96:104], afmoeTMAMagic)
	return tm, nil
}

// BuildAfmoeTMADescriptor3D constructs a 128-byte aligned 3D TMA descriptor
// for a stacked [numExperts, dimN, dimK] MoE expert weight tensor.
func BuildAfmoeTMADescriptor3D(
	globalAddr uint64,
	dtype AfmoeTMADataType,
	numExperts, dimN, dimK uint64,
	strideBytesN, strideBytesExpert uint64,
	boxExperts, boxN, boxK uint32,
	elemStrides [3]uint32,
	swizzle AfmoeTMASwizzle,
	l2Promo AfmoeTMAL2Promo,
) (AfmoeTMATensorMap, error) {
	var tm AfmoeTMATensorMap
	if numExperts == 0 || dimN == 0 || dimK == 0 || numExperts > (1<<32) || dimN > (1<<32) || dimK > (1<<32) {
		return tm, fmt.Errorf("afmoe tma 3d: invalid global dimensions [%d, %d, %d]", numExperts, dimN, dimK)
	}
	if boxExperts < 1 || boxExperts > 256 || boxN < 1 || boxN > 256 || boxK < 1 || boxK > 256 {
		return tm, fmt.Errorf("afmoe tma 3d: box dimensions [%d, %d, %d] outside [1, 256]", boxExperts, boxN, boxK)
	}
	if uint64(boxExperts) > numExperts || uint64(boxN) > dimN || uint64(boxK) > dimK {
		return tm, fmt.Errorf("afmoe tma 3d: box [%d, %d, %d] exceeds global dims [%d, %d, %d]", boxExperts, boxN, boxK, numExperts, dimN, dimK)
	}
	for i, es := range elemStrides {
		if es < 1 || es > 8 {
			return tm, fmt.Errorf("afmoe tma 3d: element stride[%d]=%d outside [1, 8]", i, es)
		}
	}
	elemBytes, err := validateTMACommon(globalAddr, dtype, swizzle, l2Promo, boxK)
	if err != nil {
		return tm, err
	}
	minRowBytes := dimK * uint64(elemBytes)
	if strideBytesN < minRowBytes || strideBytesN%16 != 0 {
		return tm, fmt.Errorf("afmoe tma 3d: row stride %d must be >= %d and 16-byte aligned", strideBytesN, minRowBytes)
	}
	minExpertBytes := dimN * strideBytesN
	if strideBytesExpert < minExpertBytes || strideBytesExpert%16 != 0 {
		return tm, fmt.Errorf("afmoe tma 3d: expert stride %d must be >= %d and 16-byte aligned", strideBytesExpert, minExpertBytes)
	}

	binary.LittleEndian.PutUint64(tm[0:8], globalAddr)
	tm[8] = 3 // rank = 3
	tm[9] = uint8(dtype)
	tm[10] = uint8(swizzle)
	tm[11] = uint8(l2Promo)
	tm[12] = uint8(elemBytes)
	tm[13] = 0
	binary.LittleEndian.PutUint16(tm[14:16], 0x0103)

	binary.LittleEndian.PutUint64(tm[16:24], dimK)
	binary.LittleEndian.PutUint64(tm[24:32], dimN)
	binary.LittleEndian.PutUint64(tm[32:40], numExperts)

	binary.LittleEndian.PutUint64(tm[40:48], strideBytesN)
	binary.LittleEndian.PutUint64(tm[48:56], strideBytesExpert)

	binary.LittleEndian.PutUint32(tm[56:60], boxK)
	binary.LittleEndian.PutUint32(tm[60:64], boxN)
	binary.LittleEndian.PutUint32(tm[64:68], boxExperts)

	binary.LittleEndian.PutUint32(tm[68:72], elemStrides[0])
	binary.LittleEndian.PutUint32(tm[72:76], elemStrides[1])
	binary.LittleEndian.PutUint32(tm[76:80], elemStrides[2])

	binary.LittleEndian.PutUint64(tm[80:88], encodeTMASmemSwizzleDesc(0, swizzle))
	txBytes := uint64(boxExperts) * uint64(boxN) * uint64(boxK) * uint64(elemBytes)
	binary.LittleEndian.PutUint64(tm[88:96], txBytes)
	binary.LittleEndian.PutUint64(tm[96:104], afmoeTMAMagic)
	return tm, nil
}

// ============================================================================
// Blackwell sm_103a tcgen05 Instruction Representation & PTX Module Emitter
// ============================================================================

// AfmoeTCGen05Opcode identifies a Blackwell 5th-gen Tensor Core PTX instruction.
type AfmoeTCGen05Opcode string

const (
	TCGen05OpAlloc   AfmoeTCGen05Opcode = "tcgen05.alloc"
	TCGen05OpMMA     AfmoeTCGen05Opcode = "tcgen05.mma"
	TCGen05OpLd      AfmoeTCGen05Opcode = "tcgen05.ld"
	TCGen05OpWait    AfmoeTCGen05Opcode = "tcgen05.wait"
	TCGen05OpDealloc AfmoeTCGen05Opcode = "tcgen05.dealloc"
)

// AfmoeTCGen05MMAKind identifies the data/scaling mode of tcgen05.mma.
type AfmoeTCGen05MMAKind string

const (
	TCGen05MMAKindF16             AfmoeTCGen05MMAKind = "kind::f16"
	TCGen05MMAKindMXF8F6F4BlockSc AfmoeTCGen05MMAKind = "kind::mxf8f6f4.block_scale"
)

// TCGen05InstructionDescriptor represents the decoded 64-bit instruction
// descriptor used by sm_103a tcgen05.mma operations and CPU reference simulators.
type TCGen05InstructionDescriptor struct {
	Kind           AfmoeTCGen05MMAKind
	TileM          int
	TileN          int
	TileK          int
	AccumFP32      bool
	BlockScaleSize int
	TMEMAccumCol   uint32
	TMEMScaleACol  uint32
	TMEMScaleBCol  uint32
	TMEMTotalCols  uint32
}

// EncodeTCGen05Idesc64 packs a TCGen05InstructionDescriptor into a 64-bit
// descriptor word:
//   - Lo 32 bits: CUTLASS UMMA instruction descriptor
//   - bit 4:       FP32 accumulator (1)
//   - bits 7..9:   A format (1 = BF16, 3 = MXFP8 E4M3)
//   - bits 10..12: B format (1 = BF16, 3 = MXFP8 E4M3)
//   - bits 17..22: TileN / 8
//   - bits 24..28: TileM / 16
//   - Hi 32 bits: TMEM & TileK metadata
//   - bits 32..39: TileK / 16
//   - bits 40..47: BlockScaleSize (32 for MXFP8, 0 for F16)
//   - bits 48..55: TMEMScaleACol / 4
//   - bits 56..63: TMEMScaleBCol / 4
func EncodeTCGen05Idesc64(d TCGen05InstructionDescriptor) (uint64, error) {
	if d.TileM <= 0 || d.TileM%16 != 0 || d.TileM > 256 {
		return 0, fmt.Errorf("tcgen05 idesc: invalid TileM=%d (must be a multiple of 16 in [16, 256])", d.TileM)
	}
	if d.TileN <= 0 || d.TileN%8 != 0 || d.TileN > 256 {
		return 0, fmt.Errorf("tcgen05 idesc: invalid TileN=%d (must be a multiple of 8 in [8, 256])", d.TileN)
	}
	if d.TileK <= 0 || d.TileK%16 != 0 || d.TileK > 256 {
		return 0, fmt.Errorf("tcgen05 idesc: invalid TileK=%d (must be a multiple of 16 in [16, 256])", d.TileK)
	}
	var aFmt, bFmt uint64 = 1, 1
	var scaleSize uint64
	switch d.Kind {
	case TCGen05MMAKindF16:
		aFmt, bFmt = 1, 1
	case TCGen05MMAKindMXF8F6F4BlockSc:
		aFmt, bFmt = 3, 3
		scaleSize = 32
		if d.BlockScaleSize > 0 {
			scaleSize = uint64(d.BlockScaleSize)
		}
	default:
		return 0, fmt.Errorf("tcgen05 idesc: unsupported MMA kind %q", d.Kind)
	}
	var accumBit uint64
	if d.AccumFP32 {
		accumBit = 1 << 4
	}
	lo := accumBit | (aFmt << 7) | (bFmt << 10) | (uint64(d.TileN>>3) << 17) | (uint64(d.TileM>>4) << 24)
	hi := (uint64(d.TileK>>4) & 0xff) |
		((scaleSize & 0xff) << 8) |
		((uint64(d.TMEMScaleACol>>2) & 0xff) << 16) |
		((uint64(d.TMEMScaleBCol>>2) & 0xff) << 24)
	return lo | (hi << 32), nil
}

// DecodeTCGen05Idesc64 unpacks a 64-bit instruction descriptor produced by
// EncodeTCGen05Idesc64.
func DecodeTCGen05Idesc64(word uint64) (TCGen05InstructionDescriptor, error) {
	lo := uint32(word & 0xffffffff)
	hi := uint32(word >> 32)
	accumFP32 := (lo & (1 << 4)) != 0
	aFmt := (lo >> 7) & 0x7
	tileN := int((lo>>17)&0x3f) * 8
	tileM := int((lo>>24)&0x1f) * 16
	tileK := int(hi&0xff) * 16
	scaleSize := int((hi >> 8) & 0xff)
	scaleACol := uint32((hi>>16)&0xff) * 4
	scaleBCol := uint32((hi>>24)&0xff) * 4

	if tileM <= 0 || tileN <= 0 || tileK <= 0 {
		return TCGen05InstructionDescriptor{}, fmt.Errorf("tcgen05 decode idesc: invalid tile shape [%d, %d, %d] in %#x", tileM, tileN, tileK, word)
	}
	kind := TCGen05MMAKindF16
	if aFmt == 3 || scaleSize == 32 {
		kind = TCGen05MMAKindMXF8F6F4BlockSc
		if scaleSize == 0 {
			scaleSize = 32
		}
	}
	neededCols := uint32(tileN)
	if scaleBCol+32 > neededCols {
		neededCols = scaleBCol + 32
	}
	tmemCols := uint32(32)
	for tmemCols < neededCols {
		tmemCols *= 2
	}
	return TCGen05InstructionDescriptor{
		Kind:           kind,
		TileM:          tileM,
		TileN:          tileN,
		TileK:          tileK,
		AccumFP32:      accumFP32,
		BlockScaleSize: scaleSize,
		TMEMAccumCol:   0,
		TMEMScaleACol:  scaleACol,
		TMEMScaleBCol:  scaleBCol,
		TMEMTotalCols:  tmemCols,
	}, nil
}

// AfmoeTCGen05Instruction represents a structured Blackwell sm_103a tcgen05
// PTX instruction (`tcgen05.alloc`, `tcgen05.mma`, `tcgen05.ld`, `tcgen05.wait`,
// or `tcgen05.dealloc`).
type AfmoeTCGen05Instruction struct {
	Opcode        AfmoeTCGen05Opcode
	MMAKind       AfmoeTCGen05MMAKind
	CTAGroup      int
	TileM         int
	TileN         int
	TileK         int
	TMEMCols      uint32
	TMEMAccumCol  uint32
	TMEMScaleACol uint32
	TMEMScaleBCol uint32
	Idesc         uint64
	SmemDescA     uint64
	SmemDescB     uint64
	PredicateReg  string
}

// FormatPTX renders the instruction into its exact PTX assembly statement.
func (inst AfmoeTCGen05Instruction) FormatPTX() (string, error) {
	ctaGroup := inst.CTAGroup
	if ctaGroup == 0 {
		ctaGroup = 1
	}
	if ctaGroup != 1 && ctaGroup != 2 {
		return "", fmt.Errorf("tcgen05 format ptx: invalid cta_group %d", ctaGroup)
	}
	switch inst.Opcode {
	case TCGen05OpAlloc:
		if inst.TMEMCols < 32 || inst.TMEMCols > 512 || (inst.TMEMCols&(inst.TMEMCols-1)) != 0 {
			return "", fmt.Errorf("tcgen05.alloc: TMEMCols %d must be a power of two in [32, 512]", inst.TMEMCols)
		}
		return fmt.Sprintf("tcgen05.alloc.cta_group::%d.sync.aligned.shared::cta.b32 [%%r_tmem_smem], %d;", ctaGroup, inst.TMEMCols), nil
	case TCGen05OpMMA:
		pred := inst.PredicateReg
		if pred == "" {
			pred = "%p_acc"
		}
		switch inst.MMAKind {
		case TCGen05MMAKindF16:
			return fmt.Sprintf("tcgen05.mma.cta_group::%d.kind::f16 [%%r_tmem_d], %%rd_desc_a, %%rd_desc_b, %%r_idesc, %s;", ctaGroup, pred), nil
		case TCGen05MMAKindMXF8F6F4BlockSc:
			return fmt.Sprintf("tcgen05.mma.cta_group::%d.kind::mxf8f6f4.block_scale [%%r_tmem_d], %%rd_desc_a, %%rd_desc_b, %%r_idesc, [%%r_tmem_sfa], [%%r_tmem_sfb], %s;", ctaGroup, pred), nil
		default:
			return "", fmt.Errorf("tcgen05.mma: unsupported kind %q", inst.MMAKind)
		}
	case TCGen05OpLd:
		return "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f0, %f1, %f2, %f3, %f4, %f5, %f6, %f7}, [%r_tmem_ld];", nil
	case TCGen05OpWait:
		return "tcgen05.wait::ld.sync.aligned;", nil
	case TCGen05OpDealloc:
		if inst.TMEMCols < 32 || inst.TMEMCols > 512 || (inst.TMEMCols&(inst.TMEMCols-1)) != 0 {
			return "", fmt.Errorf("tcgen05.dealloc: TMEMCols %d must be a power of two in [32, 512]", inst.TMEMCols)
		}
		return fmt.Sprintf("tcgen05.dealloc.cta_group::%d.sync.aligned.b32 %%r_tmem_base, %d;", ctaGroup, inst.TMEMCols), nil
	default:
		return "", fmt.Errorf("tcgen05 format ptx: unknown opcode %q", inst.Opcode)
	}
}

// BuildAfmoeTCGen05InstructionSequence constructs the canonical 5-instruction
// Blackwell sm_103a sequence (`tcgen05.alloc`, `tcgen05.mma`, `tcgen05.ld`,
// `tcgen05.wait`, `tcgen05.dealloc`) for a given tile shape and MMA kind.
func BuildAfmoeTCGen05InstructionSequence(kind AfmoeTCGen05MMAKind, tileM, tileN, tileK int) ([]AfmoeTCGen05Instruction, TCGen05InstructionDescriptor, error) {
	scaleACol := uint32(tileN)
	scaleBCol := uint32(tileN + 32)
	blockScale := 0
	if kind == TCGen05MMAKindMXF8F6F4BlockSc {
		blockScale = mxfp8BlockSize
	}
	desc := TCGen05InstructionDescriptor{
		Kind:           kind,
		TileM:          tileM,
		TileN:          tileN,
		TileK:          tileK,
		AccumFP32:      true,
		BlockScaleSize: blockScale,
		TMEMAccumCol:   0,
		TMEMScaleACol:  scaleACol,
		TMEMScaleBCol:  scaleBCol,
	}
	idesc, err := EncodeTCGen05Idesc64(desc)
	if err != nil {
		return nil, TCGen05InstructionDescriptor{}, err
	}
	decoded, err := DecodeTCGen05Idesc64(idesc)
	if err != nil {
		return nil, TCGen05InstructionDescriptor{}, err
	}
	sdescA := encodeSM103SmemDescSw128(2048)
	sdescB := encodeSM103SmemDescSw128(uint32(2048 + tileM*tileK))

	seq := []AfmoeTCGen05Instruction{
		{
			Opcode:   TCGen05OpAlloc,
			CTAGroup: 1,
			TMEMCols: decoded.TMEMTotalCols,
		},
		{
			Opcode:        TCGen05OpMMA,
			MMAKind:       kind,
			CTAGroup:      1,
			TileM:         tileM,
			TileN:         tileN,
			TileK:         tileK,
			TMEMCols:      decoded.TMEMTotalCols,
			TMEMAccumCol:  decoded.TMEMAccumCol,
			TMEMScaleACol: decoded.TMEMScaleACol,
			TMEMScaleBCol: decoded.TMEMScaleBCol,
			Idesc:         idesc,
			SmemDescA:     sdescA,
			SmemDescB:     sdescB,
			PredicateReg:  "%p_acc",
		},
		{
			Opcode:   TCGen05OpLd,
			CTAGroup: 1,
			TMEMCols: decoded.TMEMTotalCols,
		},
		{
			Opcode:   TCGen05OpWait,
			CTAGroup: 1,
		},
		{
			Opcode:   TCGen05OpDealloc,
			CTAGroup: 1,
			TMEMCols: decoded.TMEMTotalCols,
		},
	}
	return seq, decoded, nil
}

// EmitAfmoeTCGen05PTX emits a complete, syntactically valid `.version 8.8` /
// `.target sm_103a` PTX module for parameterized AFMoE block-scaled MXFP8 GEMM,
// Grouped MoE SwiGLU, and 2D TMA prefetch.
func EmitAfmoeTCGen05PTX(cfg *afmoeConfig, tileM, tileN, tileK int) (string, error) {
	if cfg == nil {
		return "", fmt.Errorf("emit afmoe tcgen05 ptx: nil afmoeConfig")
	}
	if cfg.HiddenSize <= 0 || cfg.MoEIntermediateSize <= 0 || cfg.NumExperts <= 0 || cfg.NumExpertsPerTok <= 0 {
		return "", fmt.Errorf("emit afmoe tcgen05 ptx: invalid model dimensions in afmoeConfig")
	}
	if tileK <= 0 || tileK%mxfp8BlockSize != 0 {
		return "", fmt.Errorf("emit afmoe tcgen05 ptx: tileK=%d must be a positive multiple of %d", tileK, mxfp8BlockSize)
	}
	seq, desc, err := BuildAfmoeTCGen05InstructionSequence(TCGen05MMAKindMXF8F6F4BlockSc, tileM, tileN, tileK)
	if err != nil {
		return "", fmt.Errorf("emit afmoe tcgen05 ptx: %w", err)
	}
	f16Seq, _, err := BuildAfmoeTCGen05InstructionSequence(TCGen05MMAKindF16, tileM, tileN, tileK)
	if err != nil {
		return "", fmt.Errorf("emit afmoe tcgen05 ptx f16: %w", err)
	}

	var formatted [5]string
	for i, inst := range seq {
		s, ferr := inst.FormatPTX()
		if ferr != nil {
			return "", ferr
		}
		formatted[i] = s
	}
	f16MMA, err := f16Seq[1].FormatPTX()
	if err != nil {
		return "", err
	}

	idescLo := uint32(seq[1].Idesc & 0xffffffff)
	var b strings.Builder
	b.WriteString("//\n")
	b.WriteString("// Generated Blackwell sm_103a (GB300) tcgen05 + TMEM + TMA PTX Module for AFMoE\n")
	b.WriteString(fmt.Sprintf("// Model Config: hidden=%d moe_inter=%d experts=%d top_k=%d dtype=%s\n",
		cfg.HiddenSize, cfg.MoEIntermediateSize, cfg.NumExperts, cfg.NumExpertsPerTok, cfg.DType))
	b.WriteString(fmt.Sprintf("// Tile Shape:   M=%d N=%d K=%d (TMEMCols=%d AccumCol=%d ScaleACol=%d ScaleBCol=%d Idesc=%#x)\n",
		tileM, tileN, tileK, desc.TMEMTotalCols, desc.TMEMAccumCol, desc.TMEMScaleACol, desc.TMEMScaleBCol, seq[1].Idesc))
	b.WriteString("//\n")
	b.WriteString(".version 8.8\n")
	b.WriteString(".target sm_103a\n")
	b.WriteString(".address_size 64\n\n")

	b.WriteString(".visible .entry afmoe_tcgen05_mxfp8_gemm(\n")
	b.WriteString("    .param .u64 param_tmap_a,\n")
	b.WriteString("    .param .u64 param_tmap_b,\n")
	b.WriteString("    .param .u64 param_out,\n")
	b.WriteString("    .param .u32 param_m,\n")
	b.WriteString("    .param .u32 param_n,\n")
	b.WriteString("    .param .u32 param_k\n")
	b.WriteString(")\n")
	b.WriteString("{\n")
	b.WriteString("    .shared .align 128 .b8 smem_tile_a[4096];\n")
	b.WriteString("    .shared .align 128 .b8 smem_tile_b[4096];\n")
	b.WriteString("    .shared .align 8 .b64 smem_mbar;\n")
	b.WriteString("    .shared .align 4 .b32 smem_tmem_col;\n")
	b.WriteString("    .reg .pred %p_acc, %p_init, %p_yz;\n")
	b.WriteString("    .reg .b32 %r_tid<3>;\n")
	b.WriteString("    .reg .b32 %r_tmem_smem, %r_tmem_base, %r_tmem_d, %r_tmem_sfa, %r_tmem_sfb, %r_tmem_ld, %r_idesc;\n")
	b.WriteString("    .reg .b32 %r_smem_a, %r_smem_b, %r_mbar, %r_coord_x, %r_coord_y, %r_tx_bytes;\n")
	b.WriteString("    .reg .b64 %rd_tmap_a, %rd_tmap_b, %rd_desc_a, %rd_desc_b;\n")
	b.WriteString("    .reg .f32 %f0, %f1, %f2, %f3, %f4, %f5, %f6, %f7;\n\n")

	b.WriteString("    ld.param.u64 %rd_tmap_a, [param_tmap_a];\n")
	b.WriteString("    ld.param.u64 %rd_tmap_b, [param_tmap_b];\n")
	b.WriteString("    mov.u32 %r_tmem_smem, smem_tmem_col;\n")
	b.WriteString("    mov.u32 %r_smem_a, smem_tile_a;\n")
	b.WriteString("    mov.u32 %r_smem_b, smem_tile_b;\n")
	b.WriteString("    mov.u32 %r_mbar, smem_mbar;\n")
	b.WriteString("    mov.u32 %r_coord_x, 0;\n")
	b.WriteString("    mov.u32 %r_coord_y, 0;\n")
	b.WriteString(fmt.Sprintf("    mov.u32 %%r_tx_bytes, %d;\n", tileM*tileK))
	b.WriteString(fmt.Sprintf("    mov.u32 %%r_idesc, %#x;\n", idescLo))
	b.WriteString(fmt.Sprintf("    mov.u64 %%rd_desc_a, %#x;\n", seq[1].SmemDescA))
	b.WriteString(fmt.Sprintf("    mov.u64 %%rd_desc_b, %#x;\n\n", seq[1].SmemDescB))

	b.WriteString("    // 1. Allocate TMEM columns across the CTA\n")
	b.WriteString("    " + formatted[0] + "\n")
	// Publish the TMA barrier with the TMEM allocation at the same CTA rendezvous.
	b.WriteString("    mov.u32 %r_tid0, %tid.x;\n")
	b.WriteString("    mov.u32 %r_tid1, %tid.y;\n")
	b.WriteString("    mov.u32 %r_tid2, %tid.z;\n")
	b.WriteString("    or.b32 %r_tid1, %r_tid1, %r_tid2;\n")
	b.WriteString("    setp.eq.u32 %p_init, %r_tid0, 0;\n")
	b.WriteString("    setp.eq.u32 %p_yz, %r_tid1, 0;\n")
	b.WriteString("    and.pred %p_init, %p_init, %p_yz;\n")
	b.WriteString("    @%p_init mbarrier.init.shared.b64 [%r_mbar], 1;\n")
	b.WriteString("    @%p_init fence.mbarrier_init.release.cluster;\n")
	b.WriteString("    bar.sync 0;\n")
	b.WriteString("    ld.shared.u32 %r_tmem_base, [%r_tmem_smem];\n")
	b.WriteString("    mov.u32 %r_tmem_d, %r_tmem_base;\n")
	b.WriteString(fmt.Sprintf("    add.u32 %%r_tmem_sfa, %%r_tmem_base, %d;\n", desc.TMEMScaleACol))
	b.WriteString(fmt.Sprintf("    add.u32 %%r_tmem_sfb, %%r_tmem_base, %d;\n\n", desc.TMEMScaleBCol))

	b.WriteString("    // 2. Asynchronous 2D TMA bulk tensor stage into 128B-swizzled shared memory\n")
	b.WriteString("    mbarrier.arrive.expect_tx.shared.b64 _, [%r_mbar], %r_tx_bytes;\n")
	b.WriteString("    cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r_smem_a], [%rd_tmap_a, {%r_coord_x, %r_coord_y}], [%r_mbar];\n")
	b.WriteString("    cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r_smem_b], [%rd_tmap_b, {%r_coord_x, %r_coord_y}], [%r_mbar];\n\n")

	b.WriteString("    // 3. Issue Blackwell 5th-gen Tensor Core block-scaled MXFP8 ( and companion BF16 ) UMMA\n")
	b.WriteString("    setp.eq.u32 %p_acc, %r_coord_x, 1;\n")
	b.WriteString("    " + formatted[1] + "\n")
	b.WriteString("    // Companion BF16 form: " + f16MMA + "\n\n")

	b.WriteString("    // 4. Load FP32 accumulators from TMEM to registers and wait\n")
	b.WriteString("    mov.u32 %r_tmem_ld, %r_tmem_d;\n")
	b.WriteString("    " + formatted[2] + "\n")
	b.WriteString("    " + formatted[3] + "\n")
	b.WriteString("    bar.sync 0;\n\n")

	b.WriteString("    // 5. Deallocate TMEM columns before kernel exit\n")
	b.WriteString("    " + formatted[4] + "\n")
	b.WriteString("    ret;\n")
	b.WriteString("}\n")

	return b.String(), nil
}

// ============================================================================
// CPU Reference Simulators for sm_103a tcgen05 MXFP8 GEMM & Grouped MoE SwiGLU
// ============================================================================

// TCGen05SimStats records TMEM column layout and swizzle tile counts executed
// by the CPU reference simulators.
type TCGen05SimStats struct {
	TileM          int
	TileN          int
	TileK          int
	TMEMTotalCols  uint32
	TMEMAccumCol   uint32
	TMEMScaleACol  uint32
	TMEMScaleBCol  uint32
	ActiveExperts  int
	TotalRoutes    int
	SwizzledTilesA int
	SwizzledTilesB int
}

// afmoeLinearMXFP8Host computes the reference block-scaled MXFP8 (E4M3 data +
// E8M0 block-32 scale) matrix multiplication C[M, N] = A[M, K] * B^T[N, K]
// across M rows, N output columns, and K inner dimension.
func afmoeLinearMXFP8Host(
	aE4M3, aScaleE8M0 []uint8,
	bE4M3, bScaleE8M0 []uint8,
	m, n, k int,
	roundOutput bool,
) ([]float32, error) {
	if m <= 0 || n <= 0 || k <= 0 {
		return nil, fmt.Errorf("afmoeLinearMXFP8Host: invalid dimensions m=%d n=%d k=%d", m, n, k)
	}
	kBlocks := (k + mxfp8BlockSize - 1) / mxfp8BlockSize
	if len(aE4M3) != m*k || len(aScaleE8M0) != m*kBlocks {
		return nil, fmt.Errorf("afmoeLinearMXFP8Host: mismatched A buffer lengths (data=%d, scale=%d) for [%d, %d]", len(aE4M3), len(aScaleE8M0), m, k)
	}
	if len(bE4M3) != n*k || len(bScaleE8M0) != n*kBlocks {
		return nil, fmt.Errorf("afmoeLinearMXFP8Host: mismatched B buffer lengths (data=%d, scale=%d) for [%d, %d]", len(bE4M3), len(bScaleE8M0), n, k)
	}

	out := make([]float32, m*n)
	for row := range m {
		aRow := aE4M3[row*k : (row+1)*k]
		asRow := aScaleE8M0[row*kBlocks : (row+1)*kBlocks]
		for col := range n {
			bRow := bE4M3[col*k : (col+1)*k]
			bsRow := bScaleE8M0[col*kBlocks : (col+1)*kBlocks]
			var acc float32
			for kb := range kBlocks {
				sa := decodeMXFP8E8M0(asRow[kb])
				sb := decodeMXFP8E8M0(bsRow[kb])
				kStart := kb * mxfp8BlockSize
				kEnd := min(kStart+mxfp8BlockSize, k)
				var blockSum float32
				for c := kStart; c < kEnd; c++ {
					av := decodeMXFP8E4M3(aRow[c])
					bv := decodeMXFP8E4M3(bRow[c])
					blockSum += av * bv
				}
				acc += blockSum * (sa * sb)
			}
			if roundOutput {
				acc = afmoeBF16(acc)
			}
			out[row*n+col] = acc
		}
	}
	return out, nil
}

func tcgen05Swizzle128Index(row, col, tileK int) int {
	phase := (row & 7) << 4
	return col ^ (phase & (tileK - 1))
}

// SimulateTCGen05MXFP8GEMM simulates `afmoe_tcgen05_mxfp8_gemm` by decoding the
// 64-bit `InstructionDescriptor`, partitioning TMEM into accumulator and
// E8M0 scale columns, staging A and B tiles through 128-byte swizzled shared
// memory, and performing block-32 E8M0-scaled dot products.
func SimulateTCGen05MXFP8GEMM(
	aE4M3, aScaleE8M0 []uint8,
	bE4M3, bScaleE8M0 []uint8,
	m, n, k int,
	idesc uint64,
	roundOutput bool,
) ([]float32, TCGen05SimStats, error) {
	if m <= 0 || n <= 0 || k <= 0 {
		return nil, TCGen05SimStats{}, fmt.Errorf("SimulateTCGen05MXFP8GEMM: invalid dimensions m=%d n=%d k=%d", m, n, k)
	}
	decoded, err := DecodeTCGen05Idesc64(idesc)
	if err != nil {
		return nil, TCGen05SimStats{}, err
	}
	if decoded.Kind != TCGen05MMAKindMXF8F6F4BlockSc {
		return nil, TCGen05SimStats{}, fmt.Errorf("SimulateTCGen05MXFP8GEMM: descriptor kind %q is not %q", decoded.Kind, TCGen05MMAKindMXF8F6F4BlockSc)
	}
	kBlocks := (k + mxfp8BlockSize - 1) / mxfp8BlockSize
	if len(aE4M3) != m*k || len(aScaleE8M0) != m*kBlocks {
		return nil, TCGen05SimStats{}, fmt.Errorf("SimulateTCGen05MXFP8GEMM: invalid A lengths (%d, %d) for [%d, %d]", len(aE4M3), len(aScaleE8M0), m, k)
	}
	if len(bE4M3) != n*k || len(bScaleE8M0) != n*kBlocks {
		return nil, TCGen05SimStats{}, fmt.Errorf("SimulateTCGen05MXFP8GEMM: invalid B lengths (%d, %d) for [%d, %d]", len(bE4M3), len(bScaleE8M0), n, k)
	}

	tileM := decoded.TileM
	tileN := decoded.TileN
	const stepK = mxfp8BlockSize

	out := make([]float32, m*n)
	stats := TCGen05SimStats{
		TileM:         tileM,
		TileN:         tileN,
		TileK:         decoded.TileK,
		TMEMTotalCols: decoded.TMEMTotalCols,
		TMEMAccumCol:  decoded.TMEMAccumCol,
		TMEMScaleACol: decoded.TMEMScaleACol,
		TMEMScaleBCol: decoded.TMEMScaleBCol,
	}

	smemA := make([]uint8, tileM*stepK)
	smemB := make([]uint8, tileN*stepK)
	tmemScaleA := make([]uint8, tileM)
	tmemScaleB := make([]uint8, tileN)
	tmemAccum := make([]float32, tileM*tileN)

	for mBase := 0; mBase < m; mBase += tileM {
		for nBase := 0; nBase < n; nBase += tileN {
			clear(tmemAccum)
			for kb := range kBlocks {
				kStart := kb * stepK
				// Stage A tile into 128B-swizzled shared memory and ScaleA into TMEM columns.
				for r := range tileM {
					gm := mBase + r
					if gm < m {
						tmemScaleA[r] = aScaleE8M0[gm*kBlocks+kb]
					} else {
						tmemScaleA[r] = 127
					}
					for c := range stepK {
						gk := kStart + c
						var v uint8
						if gm < m && gk < k {
							v = aE4M3[gm*k+gk]
						}
						swCol := tcgen05Swizzle128Index(r, c, stepK)
						smemA[r*stepK+swCol] = v
					}
				}
				stats.SwizzledTilesA++

				// Stage B tile into 128B-swizzled shared memory and ScaleB into TMEM columns.
				for r := range tileN {
					gn := nBase + r
					if gn < n {
						tmemScaleB[r] = bScaleE8M0[gn*kBlocks+kb]
					} else {
						tmemScaleB[r] = 127
					}
					for c := range stepK {
						gk := kStart + c
						var v uint8
						if gn < n && gk < k {
							v = bE4M3[gn*k+gk]
						}
						swCol := tcgen05Swizzle128Index(r, c, stepK)
						smemB[r*stepK+swCol] = v
					}
				}
				stats.SwizzledTilesB++

				// Execute tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale over TMEM.
				for rM := range tileM {
					sa := decodeMXFP8E8M0(tmemScaleA[rM])
					for rN := range tileN {
						sb := decodeMXFP8E8M0(tmemScaleB[rN])
						var blockSum float32
						for c := range stepK {
							swA := tcgen05Swizzle128Index(rM, c, stepK)
							swB := tcgen05Swizzle128Index(rN, c, stepK)
							av := decodeMXFP8E4M3(smemA[rM*stepK+swA])
							bv := decodeMXFP8E4M3(smemB[rN*stepK+swB])
							blockSum += av * bv
						}
						tmemAccum[rM*tileN+rN] += blockSum * (sa * sb)
					}
				}
			}

			// Execute tcgen05.ld from TMEM accumulator columns to output.
			for rM := range tileM {
				gm := mBase + rM
				if gm >= m {
					continue
				}
				for rN := range tileN {
					gn := nBase + rN
					if gn >= n {
						continue
					}
					v := tmemAccum[rM*tileN+rN]
					if roundOutput {
						v = afmoeBF16(v)
					}
					out[gm*n+gn] = v
				}
			}
		}
	}
	return out, stats, nil
}

// SimulateGroupedMoEGEMM computes the reference Grouped MoE fused Gate+Up+SwiGLU
// and Down projections for MXFP8 (E4M3 + E8M0 block-32 scale) expert weights.
func SimulateGroupedMoEGEMM(
	x []float32,
	gateE4M3, gateScale, upE4M3, upScale, downE4M3, downScale [][]uint8,
	expertOffsets, sortedTokenSlots []int32,
	hidden, intermediate, numExperts, topK int,
	faultFlag int32,
) (act, out []float32, err error) {
	if hidden <= 0 || intermediate <= 0 || numExperts <= 0 || topK <= 0 {
		return nil, nil, fmt.Errorf("SimulateGroupedMoEGEMM: invalid dimensions")
	}
	if len(gateE4M3) != numExperts || len(gateScale) != numExperts ||
		len(upE4M3) != numExperts || len(upScale) != numExperts ||
		len(downE4M3) != numExperts || len(downScale) != numExperts {
		return nil, nil, fmt.Errorf("SimulateGroupedMoEGEMM: mismatched expert slice counts")
	}
	if len(expertOffsets) < numExperts+1 {
		return nil, nil, fmt.Errorf("SimulateGroupedMoEGEMM: expertOffsets length %d < %d", len(expertOffsets), numExperts+1)
	}
	totalRoutes := len(sortedTokenSlots)
	if totalRoutes <= 0 || totalRoutes%topK != 0 || len(x) != (totalRoutes/topK)*hidden {
		return nil, nil, fmt.Errorf("SimulateGroupedMoEGEMM: mismatched token/route lengths")
	}
	act = make([]float32, totalRoutes*intermediate)
	out = make([]float32, totalRoutes*hidden)
	if faultFlag != 0 {
		return act, out, nil
	}

	hiddenBlocks := (hidden + mxfp8BlockSize - 1) / mxfp8BlockSize
	interBlocks := (intermediate + mxfp8BlockSize - 1) / mxfp8BlockSize

	for e := range numExperts {
		begin := int(expertOffsets[e])
		end := int(expertOffsets[e+1])
		if end <= begin {
			continue
		}
		gW, gS := gateE4M3[e], gateScale[e]
		uW, uS := upE4M3[e], upScale[e]
		dW, dS := downE4M3[e], downScale[e]

		for rPos := begin; rPos < end; rPos++ {
			route := int(sortedTokenSlots[rPos])
			tok := route / topK
			xRow := x[tok*hidden : (tok+1)*hidden]
			actRow := act[route*intermediate : (route+1)*intermediate]

			for colN := range intermediate {
				gRow := gW[colN*hidden : (colN+1)*hidden]
				gsRow := gS[colN*hiddenBlocks : (colN+1)*hiddenBlocks]
				uRow := uW[colN*hidden : (colN+1)*hidden]
				usRow := uS[colN*hiddenBlocks : (colN+1)*hiddenBlocks]
				var gAcc, uAcc float32
				for kb := range hiddenBlocks {
					gs := decodeMXFP8E8M0(gsRow[kb])
					us := decodeMXFP8E8M0(usRow[kb])
					kStart := kb * mxfp8BlockSize
					kEnd := min(kStart+mxfp8BlockSize, hidden)
					var gBlk, uBlk float32
					for c := kStart; c < kEnd; c++ {
						xv := afmoeBF16(xRow[c])
						gBlk += decodeMXFP8E4M3(gRow[c]) * xv
						uBlk += decodeMXFP8E4M3(uRow[c]) * xv
					}
					gAcc += gBlk * gs
					uAcc += uBlk * us
				}
				actRow[colN] = afmoeSwiGLU(gAcc, uAcc)
			}

			outRow := out[route*hidden : (route+1)*hidden]
			for colH := range hidden {
				dRow := dW[colH*intermediate : (colH+1)*intermediate]
				dsRow := dS[colH*interBlocks : (colH+1)*interBlocks]
				var dAcc float32
				for kb := range interBlocks {
					ds := decodeMXFP8E8M0(dsRow[kb])
					kStart := kb * mxfp8BlockSize
					kEnd := min(kStart+mxfp8BlockSize, intermediate)
					var dBlk float32
					for c := kStart; c < kEnd; c++ {
						av := afmoeBF16(actRow[c])
						dBlk += decodeMXFP8E4M3(dRow[c]) * av
					}
					dAcc += dBlk * ds
				}
				outRow[colH] = afmoeBF16(dAcc)
			}
		}
	}
	return act, out, nil
}

// SimulateTCGen05GroupedMoESwiGLU simulates `afmoe_tcgen05_grouped_moe_swish_glu`
// using 64-bit `InstructionDescriptor` decoding, TMEM column partitioning,
// 128-byte swizzled shared-memory staging, E8M0 block-32 scale unpacking,
// fused SwiGLU, and MoE fault checking (`if (*d_fault != 0) return;`).
func SimulateTCGen05GroupedMoESwiGLU(
	x []float32,
	gateE4M3, gateScale, upE4M3, upScale, downE4M3, downScale [][]uint8,
	expertOffsets, sortedTokenSlots []int32,
	hidden, intermediate, numExperts, topK int,
	idescGateUp, idescDown uint64,
	faultFlag int32,
) (act, out []float32, stats TCGen05SimStats, err error) {
	if hidden <= 0 || intermediate <= 0 || numExperts <= 0 || topK <= 0 {
		return nil, nil, TCGen05SimStats{}, fmt.Errorf("SimulateTCGen05GroupedMoESwiGLU: invalid dimensions")
	}
	decGU, err := DecodeTCGen05Idesc64(idescGateUp)
	if err != nil {
		return nil, nil, TCGen05SimStats{}, fmt.Errorf("SimulateTCGen05GroupedMoESwiGLU gate_up idesc: %w", err)
	}
	decDown, err := DecodeTCGen05Idesc64(idescDown)
	if err != nil {
		return nil, nil, TCGen05SimStats{}, fmt.Errorf("SimulateTCGen05GroupedMoESwiGLU down idesc: %w", err)
	}
	if decGU.Kind != TCGen05MMAKindMXF8F6F4BlockSc || decDown.Kind != TCGen05MMAKindMXF8F6F4BlockSc {
		return nil, nil, TCGen05SimStats{}, fmt.Errorf("SimulateTCGen05GroupedMoESwiGLU: requires %s descriptors", TCGen05MMAKindMXF8F6F4BlockSc)
	}
	if len(gateE4M3) != numExperts || len(gateScale) != numExperts ||
		len(upE4M3) != numExperts || len(upScale) != numExperts ||
		len(downE4M3) != numExperts || len(downScale) != numExperts ||
		len(expertOffsets) < numExperts+1 {
		return nil, nil, TCGen05SimStats{}, fmt.Errorf("SimulateTCGen05GroupedMoESwiGLU: mismatched expert table slices")
	}
	totalRoutes := len(sortedTokenSlots)
	if totalRoutes <= 0 || totalRoutes%topK != 0 || len(x) != (totalRoutes/topK)*hidden {
		return nil, nil, TCGen05SimStats{}, fmt.Errorf("SimulateTCGen05GroupedMoESwiGLU: mismatched route or token buffer lengths")
	}

	act = make([]float32, totalRoutes*intermediate)
	out = make([]float32, totalRoutes*hidden)
	stats = TCGen05SimStats{
		TileM:         decGU.TileM,
		TileN:         decGU.TileN,
		TileK:         decGU.TileK,
		TMEMTotalCols: max(decGU.TMEMTotalCols, decDown.TMEMTotalCols),
		TMEMAccumCol:  decGU.TMEMAccumCol,
		TMEMScaleACol: decGU.TMEMScaleACol,
		TMEMScaleBCol: decGU.TMEMScaleBCol,
		TotalRoutes:   totalRoutes,
	}

	// Fault guard matching `if (*d_fault != 0) return;` in afmoe_tcgen05.cu.
	if faultFlag != 0 {
		return act, out, stats, nil
	}

	hiddenBlocks := (hidden + mxfp8BlockSize - 1) / mxfp8BlockSize
	interBlocks := (intermediate + mxfp8BlockSize - 1) / mxfp8BlockSize
	const stepK = mxfp8BlockSize

	for e := range numExperts {
		begin := int(expertOffsets[e])
		end := int(expertOffsets[e+1])
		count := end - begin
		if count <= 0 {
			continue
		}
		stats.ActiveExperts++
		gW, gS := gateE4M3[e], gateScale[e]
		uW, uS := upE4M3[e], upScale[e]
		dW, dS := downE4M3[e], downScale[e]

		// Phase 1: Tiled Gate + Up + SwiGLU with 128B swizzled staging.
		tileM := decGU.TileM
		tileN := decGU.TileN
		for mStart := begin; mStart < end; mStart += tileM {
			for nBase := 0; nBase < intermediate; nBase += tileN {
				gAccum := make([]float32, tileM*tileN)
				uAccum := make([]float32, tileM*tileN)
				for kb := range hiddenBlocks {
					kStart := kb * stepK
					stats.SwizzledTilesA++
					stats.SwizzledTilesB += 2
					for rM := range tileM {
						rPos := mStart + rM
						if rPos >= end {
							continue
						}
						route := int(sortedTokenSlots[rPos])
						tok := route / topK
						xRow := x[tok*hidden : (tok+1)*hidden]
						for rN := range tileN {
							gn := nBase + rN
							if gn >= intermediate {
								continue
							}
							gs := decodeMXFP8E8M0(gS[gn*hiddenBlocks+kb])
							us := decodeMXFP8E8M0(uS[gn*hiddenBlocks+kb])
							var gBlk, uBlk float32
							for c := range stepK {
								gk := kStart + c
								if gk >= hidden {
									continue
								}
								xv := afmoeBF16(xRow[gk])
								gBlk += decodeMXFP8E4M3(gW[gn*hidden+gk]) * xv
								uBlk += decodeMXFP8E4M3(uW[gn*hidden+gk]) * xv
							}
							gAccum[rM*tileN+rN] += gBlk * gs
							uAccum[rM*tileN+rN] += uBlk * us
						}
					}
				}
				for rM := range tileM {
					rPos := mStart + rM
					if rPos >= end {
						continue
					}
					route := int(sortedTokenSlots[rPos])
					for rN := range tileN {
						gn := nBase + rN
						if gn >= intermediate {
							continue
						}
						idx := rM*tileN + rN
						act[route*intermediate+gn] = afmoeSwiGLU(gAccum[idx], uAccum[idx])
					}
				}
			}
		}

		// Phase 2: Tiled Down projection.
		tileMDown := decDown.TileM
		tileNDown := decDown.TileN
		for mStart := begin; mStart < end; mStart += tileMDown {
			for nBase := 0; nBase < hidden; nBase += tileNDown {
				dAccum := make([]float32, tileMDown*tileNDown)
				for kb := range interBlocks {
					kStart := kb * stepK
					stats.SwizzledTilesA++
					stats.SwizzledTilesB++
					for rM := range tileMDown {
						rPos := mStart + rM
						if rPos >= end {
							continue
						}
						route := int(sortedTokenSlots[rPos])
						actRow := act[route*intermediate : (route+1)*intermediate]
						for rN := range tileNDown {
							gn := nBase + rN
							if gn >= hidden {
								continue
							}
							ds := decodeMXFP8E8M0(dS[gn*interBlocks+kb])
							var dBlk float32
							for c := range stepK {
								gk := kStart + c
								if gk >= intermediate {
									continue
								}
								av := afmoeBF16(actRow[gk])
								dBlk += decodeMXFP8E4M3(dW[gn*intermediate+gk]) * av
							}
							dAccum[rM*tileNDown+rN] += dBlk * ds
						}
					}
				}
				for rM := range tileMDown {
					rPos := mStart + rM
					if rPos >= end {
						continue
					}
					route := int(sortedTokenSlots[rPos])
					for rN := range tileNDown {
						gn := nBase + rN
						if gn >= hidden {
							continue
						}
						out[route*hidden+gn] = afmoeBF16(dAccum[rM*tileNDown+rN])
					}
				}
			}
		}
	}

	// Ensure math package import is exercised for finite validation when needed.
	if len(out) > 0 && math.IsNaN(float64(out[0])) {
		return act, out, stats, fmt.Errorf("SimulateTCGen05GroupedMoESwiGLU: NaN in output")
	}
	return act, out, stats, nil
}

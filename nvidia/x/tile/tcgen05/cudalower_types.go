package tcgen05

import (
	"fmt"
	"strconv"
	"strings"
)

// CUDALowerDType mirrors the cudalower DType enum for extracted kernel emitters.
type CUDALowerDType uint8

const (
	clF32 CUDALowerDType = iota + 1
	clBF16
	clE4M3
	clE2M1
	clU8
	clI32
	clI64
	clF16
)

func (d CUDALowerDType) String() string {
	switch d {
	case clF32:
		return "f32"
	case clBF16:
		return "bf16"
	case clE4M3:
		return "e4m3"
	case clE2M1:
		return "e2m1"
	case clU8:
		return "u8"
	case clI32:
		return "i32"
	case clI64:
		return "i64"
	case clF16:
		return "f16"
	}
	return fmt.Sprintf("DType(%d)", uint8(d))
}

func (d CUDALowerDType) cType() string {
	switch d {
	case clF32:
		return "float"
	case clBF16:
		return "uint16_t"
	case clE4M3, clE2M1, clU8:
		return "uint8_t"
	case clI32:
		return "int32_t"
	case clI64:
		return "int64_t"
	}
	return ""
}

// CUDALowerWeight mirrors the cudalower WeightFormat enum.
type CUDALowerWeight uint8

const (
	clWeightBF16 CUDALowerWeight = iota + 1
	clWeightBF16HiLo
	clWeightNVFP4
	clWeightE4M3
)

func (f CUDALowerWeight) String() string {
	switch f {
	case clWeightBF16:
		return "bf16"
	case clWeightBF16HiLo:
		return "bf16hilo"
	case clWeightNVFP4:
		return "nvfp4"
	case clWeightE4M3:
		return "e4m3"
	}
	return fmt.Sprintf("WeightFormat(%d)", uint8(f))
}

func (f CUDALowerWeight) chunk() int {
	if f == clWeightNVFP4 {
		return 32
	}
	return 8
}

// CUDALowerBroadcast mirrors the cudalower Broadcast enum.
type CUDALowerBroadcast uint8

const (
	clPerCol CUDALowerBroadcast = iota + 1
	clPerRow
	clFull
)

// CUDALowerOperand mirrors the cudalower epilogue extra Operand.
type CUDALowerOperand struct {
	Name      string
	DType     CUDALowerDType
	Broadcast CUDALowerBroadcast
}

func (o CUDALowerOperand) index(m, n, cols string) string {
	switch o.Broadcast {
	case clPerCol:
		return n
	case clPerRow:
		return m
	}
	return m + " * " + cols + " + " + n
}

func (o CUDALowerOperand) load(m, n, cols string) string {
	e := o.Name + "[" + o.index(m, n, cols) + "]"
	if o.DType == clBF16 {
		return "eg_bf16_to_f32(" + e + ")"
	}
	return e
}

// CUDALowerStore mirrors the cudalower GEMMStore enum.
type CUDALowerStore uint8

const (
	clStoreWrite CUDALowerStore = iota
	clStoreReduceAdd
	clStoreMultimemReduceAdd
)

// CUDALowerTileEpilogue mirrors the cudalower TileEpilogue enum.
type CUDALowerTileEpilogue uint8

const (
	clTileLinear CUDALowerTileEpilogue = iota
	clTileSiLU
	clTileGLU
)

func (e CUDALowerTileEpilogue) String() string {
	switch e {
	case clTileLinear:
		return "linear"
	case clTileSiLU:
		return "silu"
	case clTileGLU:
		return "glu"
	}
	return fmt.Sprintf("TileEpilogue(%d)", uint8(e))
}

// CUDALowerScaleLayout mirrors the cudalower ScaleLayout enum.
type CUDALowerScaleLayout uint8

const (
	clScaleLayoutRowMajor CUDALowerScaleLayout = iota
	clScaleLayoutTCGen05Swizzled
)

func (l CUDALowerScaleLayout) String() string {
	switch l {
	case clScaleLayoutRowMajor:
		return "row_major"
	case clScaleLayoutTCGen05Swizzled:
		return "tcgen05_swizzled"
	}
	return fmt.Sprintf("ScaleLayout(%d)", uint8(l))
}

const (
	clTargetSM90A  = "sm_90a"
	clTargetSM100A = "sm_100a"
	clTargetSM103A = "sm_103a"
	clTargetSM107A = "sm_107a"
	clTargetSM107F = "sm_107f"
	clTargetSM120A = "sm_120a"
	clTargetSM121A = "sm_121a"
)

const clHeadDim = 64

func clFloatLiteral(v float32) string {
	s := strconv.FormatFloat(float64(v), 'g', -1, 32)
	if !strings.ContainsAny(s, ".eE") {
		s += ".0"
	}
	return s + "f"
}

func clParamName(decl string) string {
	f := strings.Fields(decl)
	return f[len(f)-1]
}

func clScalarLoad(d CUDALowerDType, e string) string {
	switch d {
	case clBF16:
		return "eg_bf16_to_f32(" + e + ")"
	case clE4M3:
		return "eg_e4m3_to_f32(" + e + ")"
	}
	return "(float)" + e
}

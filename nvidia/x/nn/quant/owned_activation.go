// SPDX-License-Identifier: Apache-2.0

package quant

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"
)

// ActivationFormat identifies an activation tensor quantization and storage format.
type ActivationFormat string

const (
	// ActFormatBF16 stores each activation element as a 16-bit bfloat16 value
	// in little-endian byte order without auxiliary scale factors.
	ActFormatBF16 ActivationFormat = "bf16"
	// ActFormatFP8PerToken quantizes each activation row into FP8 E4M3 elements
	// accompanied by one IEEE-754 binary32 scale per token row.
	ActFormatFP8PerToken ActivationFormat = "fp8_e4m3_pertoken"
	// ActFormatMXFP8Block32 quantizes each 32-element horizontal activation block
	// into OCP MXFP8 E4M3 elements accompanied by one UE8M0 power-of-two scale per block.
	ActFormatMXFP8Block32 ActivationFormat = "mxfp8_e4m3_ue8m0_b32"
)

// RoundingContract specifies the mantissa rounding rule used when quantizing
// float32 activations into [ActFormatBF16], [ActFormatFP8PerToken], or
// [ActFormatMXFP8Block32].
type RoundingContract uint8

const (
	// RoundNearestEven rounds ties to the nearest representable value with an
	// even least-significant mantissa bit.
	RoundNearestEven RoundingContract = iota + 1
	// RoundTowardZero truncates magnitudes toward zero.
	RoundTowardZero
)

// String returns the canonical name of r.
func (r RoundingContract) String() string {
	switch r {
	case RoundNearestEven:
		return "round_nearest_even"
	case RoundTowardZero:
		return "round_toward_zero"
	default:
		return fmt.Sprintf("RoundingContract(%d)", uint8(r))
	}
}

// ActivationLayout describes the format, logical dimensions, 32-byte aligned
// row stride, scale granularity, scale row stride, and rounding contract of an
// [OwnedActivation].
type ActivationLayout struct {
	Format         ActivationFormat
	Rows           int
	Cols           int
	RowStrideBytes int
	ScaleBlockSize int
	ScaleStride    int
	Rounding       RoundingContract
}

// NewActivationLayout constructs and validates an [ActivationLayout] with a
// 32-byte aligned RowStrideBytes computed via [AlignedOutputStride].
func NewActivationLayout(format ActivationFormat, rows, cols int, rounding RoundingContract) (ActivationLayout, error) {
	if rows <= 0 || cols <= 0 || rows > math.MaxInt/cols {
		return ActivationLayout{}, fmt.Errorf("cudaquant: invalid activation dimensions rows=%d cols=%d", rows, cols)
	}
	if rounding != RoundNearestEven && rounding != RoundTowardZero {
		return ActivationLayout{}, fmt.Errorf("cudaquant: invalid rounding contract %v", rounding)
	}

	layout := ActivationLayout{
		Format:   format,
		Rows:     rows,
		Cols:     cols,
		Rounding: rounding,
	}

	switch format {
	case ActFormatBF16:
		elemStride, err := AlignedOutputStride(cols, 2, 32)
		if err != nil {
			return ActivationLayout{}, err
		}
		if elemStride > math.MaxInt/2 {
			return ActivationLayout{}, fmt.Errorf("cudaquant: bf16 row stride overflow for cols=%d", cols)
		}
		layout.RowStrideBytes = elemStride * 2
		layout.ScaleBlockSize = 0
		layout.ScaleStride = 0
	case ActFormatFP8PerToken:
		rowStride, err := AlignedOutputStride(cols, 1, 32)
		if err != nil {
			return ActivationLayout{}, err
		}
		layout.RowStrideBytes = rowStride
		layout.ScaleBlockSize = cols
		layout.ScaleStride = 1
	case ActFormatMXFP8Block32:
		if cols%32 != 0 {
			return ActivationLayout{}, fmt.Errorf("cudaquant: cols (%d) must be a multiple of 32 for %s", cols, format)
		}
		rowStride, err := AlignedOutputStride(cols, 1, 32)
		if err != nil {
			return ActivationLayout{}, err
		}
		layout.RowStrideBytes = rowStride
		layout.ScaleBlockSize = 32
		layout.ScaleStride = cols / 32
	default:
		return ActivationLayout{}, fmt.Errorf("cudaquant: unsupported activation format %q", format)
	}

	if err := layout.Validate(); err != nil {
		return ActivationLayout{}, err
	}
	return layout, nil
}

// Validate checks that l satisfies all dimension, 32-byte row stride alignment,
// block divisibility, scale stride, and rounding invariants.
func (l ActivationLayout) Validate() error {
	if l.Rows <= 0 || l.Cols <= 0 || l.Rows > math.MaxInt/l.Cols {
		return fmt.Errorf("cudaquant: invalid activation dimensions rows=%d cols=%d", l.Rows, l.Cols)
	}
	if l.Rounding != RoundNearestEven && l.Rounding != RoundTowardZero {
		return fmt.Errorf("cudaquant: invalid rounding contract %v", l.Rounding)
	}
	if l.RowStrideBytes <= 0 || l.RowStrideBytes%32 != 0 {
		return fmt.Errorf("cudaquant: RowStrideBytes (%d) must be a positive multiple of 32", l.RowStrideBytes)
	}
	if l.Rows > math.MaxInt/l.RowStrideBytes {
		return fmt.Errorf("cudaquant: activation buffer size overflow for rows=%d rowStrideBytes=%d", l.Rows, l.RowStrideBytes)
	}

	switch l.Format {
	case ActFormatBF16:
		if l.Cols > math.MaxInt/2 || l.RowStrideBytes < l.Cols*2 {
			return fmt.Errorf("cudaquant: bf16 RowStrideBytes (%d) must be at least cols*2 (%d)", l.RowStrideBytes, l.Cols*2)
		}
		if l.ScaleBlockSize != 0 || l.ScaleStride != 0 {
			return fmt.Errorf("cudaquant: bf16 layout must have zero ScaleBlockSize (%d) and ScaleStride (%d)", l.ScaleBlockSize, l.ScaleStride)
		}
	case ActFormatFP8PerToken:
		if l.RowStrideBytes < l.Cols {
			return fmt.Errorf("cudaquant: fp8 per-token RowStrideBytes (%d) must be at least cols (%d)", l.RowStrideBytes, l.Cols)
		}
		if l.ScaleBlockSize != l.Cols {
			return fmt.Errorf("cudaquant: fp8 per-token ScaleBlockSize (%d) must equal cols (%d)", l.ScaleBlockSize, l.Cols)
		}
		if l.ScaleStride < 1 || l.Rows > math.MaxInt/l.ScaleStride {
			return fmt.Errorf("cudaquant: invalid fp8 per-token ScaleStride (%d)", l.ScaleStride)
		}
	case ActFormatMXFP8Block32:
		if l.Cols%32 != 0 {
			return fmt.Errorf("cudaquant: cols (%d) must be a multiple of 32 for %s", l.Cols, l.Format)
		}
		if l.RowStrideBytes < l.Cols {
			return fmt.Errorf("cudaquant: mxfp8 RowStrideBytes (%d) must be at least cols (%d)", l.RowStrideBytes, l.Cols)
		}
		if l.ScaleBlockSize != 32 {
			return fmt.Errorf("cudaquant: mxfp8 ScaleBlockSize (%d) must be 32", l.ScaleBlockSize)
		}
		blocksPerRow := l.Cols / 32
		if l.ScaleStride < blocksPerRow || l.Rows > math.MaxInt/l.ScaleStride {
			return fmt.Errorf("cudaquant: mxfp8 ScaleStride (%d) must be at least cols/32 (%d)", l.ScaleStride, blocksPerRow)
		}
	default:
		return fmt.Errorf("cudaquant: unsupported activation format %q", l.Format)
	}
	return nil
}

// OwnedActivation holds quantized activation values, companion scale factors,
// layout metadata, and explicit lifetime state. Callers must not use an
// OwnedActivation after calling [OwnedActivation.Release].
type OwnedActivation struct {
	Values      []byte
	UE8M0Scales []uint8
	FP32Scales  []float32
	Layout      ActivationLayout
	released    bool
}

// QuantizeActivation quantizes a contiguous [layout.Rows, layout.Cols] float32
// activation tensor into a newly allocated [OwnedActivation] honoring
// layout.Format, layout.Rounding, and layout.RowStrideBytes.
func QuantizeActivation(input []float32, layout ActivationLayout) (*OwnedActivation, error) {
	if err := layout.Validate(); err != nil {
		return nil, err
	}
	if len(input) != layout.Rows*layout.Cols {
		return nil, fmt.Errorf("cudaquant: activation input length %d does not match rows*cols (%d)", len(input), layout.Rows*layout.Cols)
	}
	for i, v := range input {
		if !finite(v) {
			return nil, fmt.Errorf("cudaquant: non-finite activation input at index %d: %v", i, v)
		}
	}

	act := &OwnedActivation{
		Values: make([]byte, layout.Rows*layout.RowStrideBytes),
		Layout: layout,
	}

	switch layout.Format {
	case ActFormatBF16:
		for r := 0; r < layout.Rows; r++ {
			inBase := r * layout.Cols
			outBase := r * layout.RowStrideBytes
			for c := 0; c < layout.Cols; c++ {
				bf16 := float32ToBF16WithRounding(input[inBase+c], layout.Rounding)
				binary.LittleEndian.PutUint16(act.Values[outBase+c*2:outBase+c*2+2], bf16)
			}
		}

	case ActFormatFP8PerToken:
		act.FP32Scales = make([]float32, layout.Rows*layout.ScaleStride)
		for r := 0; r < layout.Rows; r++ {
			inBase := r * layout.Cols
			outBase := r * layout.RowStrideBytes
			amax := float32(0)
			for c := 0; c < layout.Cols; c++ {
				av := float32(math.Abs(float64(input[inBase+c])))
				if av > amax {
					amax = av
				}
			}
			scale := amax / fp8E4M3Max
			act.FP32Scales[r*layout.ScaleStride] = scale
			var invScale float32
			if scale > 0 {
				invScale = 1.0 / scale
			}
			for c := 0; c < layout.Cols; c++ {
				act.Values[outBase+c] = float32ToFP8E4M3WithRounding(input[inBase+c]*invScale, layout.Rounding)
			}
		}

	case ActFormatMXFP8Block32:
		act.UE8M0Scales = make([]uint8, layout.Rows*layout.ScaleStride)
		blocksPerRow := layout.Cols / 32
		for r := 0; r < layout.Rows; r++ {
			inBase := r * layout.Cols
			outBase := r * layout.RowStrideBytes
			scaleBase := r * layout.ScaleStride
			for b := 0; b < blocksPerRow; b++ {
				colBase := b * 32
				amax := float32(0)
				for i := 0; i < 32; i++ {
					av := float32(math.Abs(float64(input[inBase+colBase+i])))
					if av > amax {
						amax = av
					}
				}
				exp := QuantizeScaleUE8M0(amax, fp8E4M3Max)
				act.UE8M0Scales[scaleBase+b] = exp
				scale := DequantizeScaleUE8M0(exp)
				var invScale float32
				if scale > 0 {
					invScale = 1.0 / scale
				}
				for i := 0; i < 32; i++ {
					act.Values[outBase+colBase+i] = float32ToFP8E4M3WithRounding(input[inBase+colBase+i]*invScale, layout.Rounding)
				}
			}
		}
	}

	return act, nil
}

// DequantizeFloat32 reconstructs the contiguous [Rows * Cols] float32 activation
// tensor from a's quantized values and scales. It returns an error if a is nil,
// has been released via [OwnedActivation.Release], or contains malformed data.
func (a *OwnedActivation) DequantizeFloat32() ([]float32, error) {
	if a == nil {
		return nil, fmt.Errorf("cudaquant: nil owned activation")
	}
	if a.released {
		return nil, fmt.Errorf("cudaquant: owned activation has been released")
	}
	if err := a.Layout.Validate(); err != nil {
		return nil, err
	}
	wantBytes := a.Layout.Rows * a.Layout.RowStrideBytes
	if len(a.Values) != wantBytes {
		return nil, fmt.Errorf("cudaquant: activation values length %d, want %d", len(a.Values), wantBytes)
	}

	out := make([]float32, a.Layout.Rows*a.Layout.Cols)

	switch a.Layout.Format {
	case ActFormatBF16:
		for r := 0; r < a.Layout.Rows; r++ {
			inBase := r * a.Layout.RowStrideBytes
			outBase := r * a.Layout.Cols
			for c := 0; c < a.Layout.Cols; c++ {
				bits := binary.LittleEndian.Uint16(a.Values[inBase+c*2 : inBase+c*2+2])
				val := bf16ToFloat32(bits)
				if !finite(val) {
					return nil, fmt.Errorf("cudaquant: non-finite bf16 activation at row %d col %d", r, c)
				}
				out[outBase+c] = val
			}
		}

	case ActFormatFP8PerToken:
		wantScales := a.Layout.Rows * a.Layout.ScaleStride
		if len(a.FP32Scales) != wantScales {
			return nil, fmt.Errorf("cudaquant: fp32 scales length %d, want %d", len(a.FP32Scales), wantScales)
		}
		for r := 0; r < a.Layout.Rows; r++ {
			inBase := r * a.Layout.RowStrideBytes
			outBase := r * a.Layout.Cols
			scale := a.FP32Scales[r*a.Layout.ScaleStride]
			if !finite(scale) {
				return nil, fmt.Errorf("cudaquant: non-finite fp32 scale at row %d", r)
			}
			for c := 0; c < a.Layout.Cols; c++ {
				val, ok := fp8E4M3ToFloat32(a.Values[inBase+c])
				if !ok {
					return nil, fmt.Errorf("cudaquant: NaN FP8 E4M3 code %#02x at row %d col %d", a.Values[inBase+c], r, c)
				}
				out[outBase+c] = val * scale
			}
		}

	case ActFormatMXFP8Block32:
		wantScales := a.Layout.Rows * a.Layout.ScaleStride
		if len(a.UE8M0Scales) != wantScales {
			return nil, fmt.Errorf("cudaquant: ue8m0 scales length %d, want %d", len(a.UE8M0Scales), wantScales)
		}
		blocksPerRow := a.Layout.Cols / 32
		for r := 0; r < a.Layout.Rows; r++ {
			inBase := r * a.Layout.RowStrideBytes
			outBase := r * a.Layout.Cols
			scaleBase := r * a.Layout.ScaleStride
			for b := 0; b < blocksPerRow; b++ {
				exp := a.UE8M0Scales[scaleBase+b]
				if exp == 0xFF {
					return nil, fmt.Errorf("cudaquant: invalid NaN UE8M0 exponent 0xff at row %d block %d", r, b)
				}
				scale := DequantizeScaleUE8M0(exp)
				colBase := b * 32
				for i := 0; i < 32; i++ {
					code := a.Values[inBase+colBase+i]
					val, ok := fp8E4M3ToFloat32(code)
					if !ok {
						return nil, fmt.Errorf("cudaquant: NaN FP8 E4M3 code %#02x at row %d col %d", code, r, colBase+i)
					}
					out[outBase+colBase+i] = val * scale
				}
			}
		}
	}

	return out, nil
}

// Release zeros the backing storage of Values, UE8M0Scales, and FP32Scales and
// marks a as released. Subsequent calls to Release are no-ops returning nil.
func (a *OwnedActivation) Release() error {
	if a == nil || a.released {
		return nil
	}
	clear(a.Values)
	clear(a.UE8M0Scales)
	clear(a.FP32Scales)
	a.released = true
	return nil
}

// Released reports whether a is nil or has been released via [OwnedActivation.Release].
func (a *OwnedActivation) Released() bool {
	return a == nil || a.released
}

func float32ToBF16WithRounding(x float32, rounding RoundingContract) uint16 {
	bits := math.Float32bits(x)
	if (bits & 0x7fffffff) > 0x7f800000 {
		return uint16((bits >> 16) | 0x0040)
	}
	if rounding == RoundTowardZero {
		return uint16(bits >> 16)
	}
	roundBias := uint32(0x7fff) + ((bits >> 16) & 1)
	return uint16((bits + roundBias) >> 16)
}

func bf16ToFloat32(u uint16) float32 {
	return math.Float32frombits(uint32(u) << 16)
}

// float32ToFP8E4M3WithRounding encodes x into FP8 E4M3FN under rounding.
// RoundNearestEven delegates to [cuda.E4M3bits] (matching hardware
// cvt.rn.satfinite.e4m3x2.f32, as emitted by OwnedActivationKernelSource).
// RoundTowardZero stays local on fp8E4M3PosTable as a host-only software
// truncation mode: nvidia/x/cuda has no round-toward-zero E4M3 encoder, and PTX
// cvt to e4m3x2 defines only .rn (no hardware .rz E4M3 instruction exists).
//
// The branch stays round-toward-zero because RoundTowardZero is a value of
// [ActivationLayout.Rounding] that the caller selects (examples/mk maps its
// QuantRoundTowardZero to it), documented as truncating magnitudes. The one
// round to nearest even codec serves RoundNearestEven; rounding this branch
// to nearest even would change the bytes of every RoundTowardZero layout.
// The kernels of [OwnedActivationKernelSource] always round to nearest even,
// so a RoundTowardZero layout gives different bytes on the host and on a
// device.
func float32ToFP8E4M3WithRounding(x float32, rounding RoundingContract) uint8 {
	if rounding != RoundTowardZero {
		return float32ToFP8E4M3(x)
	}
	sign := uint8(0)
	v := float64(x)
	if math.Signbit(v) {
		sign = 0x80
		v = -v
	}
	if math.IsNaN(v) {
		return sign | 0x7F
	}
	if v >= fp8E4M3Max {
		return sign | 0x7E
	}
	if v == 0 {
		return sign
	}
	hi := sort.Search(len(fp8E4M3PosTable), func(i int) bool {
		return fp8E4M3PosTable[i] > v
	})
	if hi == 0 {
		return sign
	}
	return sign | uint8(hi-1)
}

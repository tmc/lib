package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strings"

	cudamoe "github.com/tmc/lib/nvidia/x/nn/moe"
	cudaquant "github.com/tmc/lib/nvidia/x/nn/quant"
)

// ActivationQuantFormat identifies the dynamic GPU activation quantization format.
type ActivationQuantFormat string

const (
	// ActQuantBF16 stores unquantized BF16 activation elements (2 bytes per element).
	ActQuantBF16 ActivationQuantFormat = "bf16"
	// ActQuantMXFP8Block32 quantizes activations into OCP MXFP8 (E4M3 elements + 1 UE8M0 power-of-two scale per 32 elements).
	ActQuantMXFP8Block32 ActivationQuantFormat = "mxfp8_block32"
	// ActQuantFP8PerToken quantizes activations into FP8 E4M3 elements + 1 float32 scale per token row.
	ActQuantFP8PerToken ActivationQuantFormat = "fp8_per_token"
)

// QuantRoundingMode specifies the rounding contract for activation quantization.
type QuantRoundingMode int

const (
	// QuantRoundNearestEven rounds FP8 E4M3 mantissas to nearest-even and UE8M0 block scales to power-of-two ceiling.
	QuantRoundNearestEven QuantRoundingMode = 0
	// QuantRoundTowardZero truncates FP8 E4M3 mantissas toward zero and rounds UE8M0 block scales to power-of-two ceiling.
	QuantRoundTowardZero QuantRoundingMode = 1

	// RoundingModeNearestEven is an alias for QuantRoundNearestEven.
	RoundingModeNearestEven = QuantRoundNearestEven
	// RoundingModeTowardZero is an alias for QuantRoundTowardZero.
	RoundingModeTowardZero = QuantRoundTowardZero
)

// String returns the canonical rounding mode name.
func (m QuantRoundingMode) String() string {
	switch m {
	case QuantRoundNearestEven:
		return "rne_scale_pow2_ceil"
	case QuantRoundTowardZero:
		return "rtz_scale_pow2_ceil"
	default:
		return "unknown_rounding"
	}
}

// ActivationQuantLayout defines the shape, block granularity, memory strides,
// and rounding contract of an OwnedQuantizedActivation buffer.
type ActivationQuantLayout struct {
	Format         ActivationQuantFormat `json:"format"`
	Rounding       QuantRoundingMode     `json:"rounding"`
	BatchM         int                   `json:"batch_m"`
	ColsK          int                   `json:"cols_k"`
	BlockSize      int                   `json:"block_size"`
	InputRowStride int                   `json:"input_row_stride"`
	ValueRowStride int                   `json:"value_row_stride"`
	ScaleRowStride int                   `json:"scale_row_stride"`
}

// DefaultMXFP8ActivationLayout returns a contiguous (or stride-aligned) layout
// for block-32 MXFP8 dynamic activation quantization over [batchM, colsK].
func DefaultMXFP8ActivationLayout(batchM, colsK int, rounding QuantRoundingMode) ActivationQuantLayout {
	blocksPerRow := colsK / 32
	return ActivationQuantLayout{
		Format:         ActQuantMXFP8Block32,
		Rounding:       rounding,
		BatchM:         batchM,
		ColsK:          colsK,
		BlockSize:      32,
		InputRowStride: colsK,
		ValueRowStride: colsK,
		ScaleRowStride: blocksPerRow,
	}
}

// DefaultFP8PerTokenActivationLayout returns a contiguous layout for per-token
// FP8 E4M3 dynamic activation quantization over [batchM, colsK].
func DefaultFP8PerTokenActivationLayout(batchM, colsK int, rounding QuantRoundingMode) ActivationQuantLayout {
	return ActivationQuantLayout{
		Format:         ActQuantFP8PerToken,
		Rounding:       rounding,
		BatchM:         batchM,
		ColsK:          colsK,
		BlockSize:      colsK,
		InputRowStride: colsK,
		ValueRowStride: colsK,
		ScaleRowStride: 1,
	}
}

// Validate checks structural, block-alignment, and stride invariants on ActivationQuantLayout.
func (l ActivationQuantLayout) Validate() error {
	if l.BatchM <= 0 || l.ColsK <= 0 {
		return fmt.Errorf("activation quant layout: invalid dimensions [%d, %d]", l.BatchM, l.ColsK)
	}
	if l.Rounding != QuantRoundNearestEven && l.Rounding != QuantRoundTowardZero {
		return fmt.Errorf("activation quant layout: unsupported rounding mode %d", l.Rounding)
	}
	if l.InputRowStride < l.ColsK {
		return fmt.Errorf("activation quant layout: InputRowStride (%d) < ColsK (%d)", l.InputRowStride, l.ColsK)
	}
	if l.ValueRowStride < l.ColsK {
		return fmt.Errorf("activation quant layout: ValueRowStride (%d) < ColsK (%d)", l.ValueRowStride, l.ColsK)
	}
	switch l.Format {
	case ActQuantBF16:
		return nil
	case ActQuantMXFP8Block32:
		if l.ColsK%32 != 0 {
			return fmt.Errorf("activation quant layout: ColsK (%d) must be a multiple of 32 for %s", l.ColsK, l.Format)
		}
		if l.BlockSize != 0 && l.BlockSize != 32 {
			return fmt.Errorf("activation quant layout: BlockSize (%d) must be 32 for %s", l.BlockSize, l.Format)
		}
		blocks := l.ColsK / 32
		if l.ScaleRowStride < blocks {
			return fmt.Errorf("activation quant layout: ScaleRowStride (%d) < blocksPerRow (%d)", l.ScaleRowStride, blocks)
		}
	case ActQuantFP8PerToken:
		if l.ScaleRowStride < 1 {
			return fmt.Errorf("activation quant layout: ScaleRowStride (%d) must be >= 1 for %s", l.ScaleRowStride, l.Format)
		}
	default:
		return fmt.Errorf("activation quant layout: unsupported format %q", l.Format)
	}
	return nil
}

// OwnedQuantizedActivation holds owned quantized activation values and scales
// with explicit layout, strides, rounding contract, and deterministic lifetime
// management (Release / Close).
type OwnedQuantizedActivation struct {
	Layout       ActivationQuantLayout `json:"layout"`
	Values       []uint8               `json:"values,omitempty"`
	ScalesE8M0   []uint8               `json:"scales_e8m0,omitempty"`
	ScalesF32    []float32             `json:"scales_f32,omitempty"`
	DeviceValues uint64                `json:"device_values,omitempty"`
	DeviceScales uint64                `json:"device_scales,omitempty"`
	FaultWord    int32                 `json:"fault_word"`
	core         *cudaquant.OwnedActivation
	freeDeviceFn func() error
	released     bool
}

// NewOwnedQuantizedActivation allocates an OwnedQuantizedActivation buffer for layout.
func NewOwnedQuantizedActivation(layout ActivationQuantLayout) (*OwnedQuantizedActivation, error) {
	if layout.Format == ActQuantMXFP8Block32 && layout.BlockSize == 0 {
		layout.BlockSize = 32
	}
	if layout.Format == ActQuantFP8PerToken && layout.BlockSize == 0 {
		layout.BlockSize = layout.ColsK
	}
	if layout.Format == ActQuantBF16 && layout.BlockSize == 0 {
		layout.BlockSize = 1
	}
	if err := layout.Validate(); err != nil {
		return nil, err
	}

	valLen := layout.BatchM * layout.ValueRowStride
	if layout.Format == ActQuantBF16 && layout.ValueRowStride < layout.ColsK*2 {
		valLen = layout.BatchM * layout.ColsK * 2
	}
	scaleLen := layout.BatchM * layout.ScaleRowStride
	act := &OwnedQuantizedActivation{
		Layout: layout,
		Values: make([]uint8, valLen),
	}
	switch layout.Format {
	case ActQuantMXFP8Block32:
		act.ScalesE8M0 = make([]uint8, scaleLen)
	case ActQuantFP8PerToken:
		act.ScalesF32 = make([]float32, scaleLen)
	}
	return act, nil
}

// Released reports whether the activation buffer's lifetime has ended.
func (a *OwnedQuantizedActivation) Released() bool {
	return a == nil || a.released
}

// VerifyLive checks that the OwnedQuantizedActivation has not been released and
// that its backing slices match the declared stride contracts.
func (a *OwnedQuantizedActivation) VerifyLive() error {
	if a == nil {
		return errors.New("owned quantized activation: nil receiver")
	}
	if a.released {
		return errors.New("owned quantized activation: use after Release")
	}
	if err := a.Layout.Validate(); err != nil {
		return err
	}
	wantVals := a.Layout.BatchM * a.Layout.ValueRowStride
	if a.Layout.Format == ActQuantBF16 && a.Layout.ValueRowStride < a.Layout.ColsK*2 {
		wantVals = a.Layout.BatchM * a.Layout.ColsK * 2
	}
	if len(a.Values) != wantVals {
		return fmt.Errorf("owned quantized activation: len(Values)=%d, want %d", len(a.Values), wantVals)
	}
	wantScales := a.Layout.BatchM * a.Layout.ScaleRowStride
	switch a.Layout.Format {
	case ActQuantMXFP8Block32:
		if len(a.ScalesE8M0) != wantScales {
			return fmt.Errorf("owned quantized activation: len(ScalesE8M0)=%d, want %d", len(a.ScalesE8M0), wantScales)
		}
	case ActQuantFP8PerToken:
		if len(a.ScalesF32) != wantScales {
			return fmt.Errorf("owned quantized activation: len(ScalesF32)=%d, want %d", len(a.ScalesF32), wantScales)
		}
	}
	return nil
}

// Release deterministically frees any attached device memory and invalidates
// the owned host buffers so use-after-release is caught immediately.
func (a *OwnedQuantizedActivation) Release() error {
	if a == nil || a.released {
		return nil
	}
	a.released = true
	for i := range a.Values {
		a.Values[i] = 0
	}
	for i := range a.ScalesE8M0 {
		a.ScalesE8M0[i] = 0
	}
	for i := range a.ScalesF32 {
		a.ScalesF32[i] = 0
	}
	a.Values = nil
	a.ScalesE8M0 = nil
	a.ScalesF32 = nil
	a.DeviceValues = 0
	a.DeviceScales = 0
	var coreErr error
	if a.core != nil {
		coreErr = a.core.Release()
		a.core = nil
	}
	if a.freeDeviceFn != nil {
		fn := a.freeDeviceFn
		a.freeDeviceFn = nil
		return errors.Join(coreErr, fn())
	}
	return coreErr
}

// Close is an alias for Release implementing io.Closer.
func (a *OwnedQuantizedActivation) Close() error {
	return a.Release()
}

// EncodeFP8E4M3WithRounding encodes a float32 value into an OCP FP8 E4M3 byte
// honoring the specified QuantRoundingMode (bit-exact with mk_device::float_to_fp8_e4m3).
func EncodeFP8E4M3WithRounding(v float32, mode QuantRoundingMode) uint8 {
	if mode == QuantRoundNearestEven {
		return EncodeFP8E4M3(v)
	}
	bits := math.Float32bits(v)
	sign := uint8((bits >> 24) & 0x80)
	absBits := bits & 0x7FFFFFFF

	if absBits > 0x7F800000 {
		return sign | 0x7F
	}
	if absBits == 0 {
		return sign
	}
	if absBits == 0x7F800000 {
		return sign | 0x7E
	}

	absVal := math.Float32frombits(absBits)
	if absVal >= 448.0 {
		return sign | 0x7E
	}
	if absVal < 0.015625 {
		mant := int(absVal * 512.0)
		if mant <= 0 {
			return sign
		}
		if mant >= 8 {
			return sign | 0x08
		}
		return sign | uint8(mant)
	}

	fExp := int((absBits>>23)&0xFF) - 127
	e4 := fExp + 7
	fMant := absBits & 0x7FFFFF
	trunc := fMant >> 20
	if e4 > 15 || (e4 == 15 && trunc >= 7) {
		return sign | 0x7E
	}
	if e4 <= 0 {
		return sign
	}
	return sign | uint8(e4<<3) | uint8(trunc&0x07)
}

func mapQuantFormatToCUDAQuant(format ActivationQuantFormat) (cudaquant.ActivationFormat, error) {
	switch format {
	case ActQuantBF16:
		return cudaquant.ActFormatBF16, nil
	case ActQuantFP8PerToken:
		return cudaquant.ActFormatFP8PerToken, nil
	case ActQuantMXFP8Block32:
		return cudaquant.ActFormatMXFP8Block32, nil
	default:
		return "", fmt.Errorf("unsupported activation quant format %q", format)
	}
}

func mapRoundingModeToCUDAQuant(mode QuantRoundingMode) cudaquant.RoundingContract {
	if mode == QuantRoundTowardZero {
		return cudaquant.RoundTowardZero
	}
	return cudaquant.RoundNearestEven
}

// QuantizeActivationOwned quantizes a strided BF16 activation tensor [BatchM, InputRowStride]
// into a newly allocated OwnedQuantizedActivation honoring layout's strides and rounding contract
// by delegating core quantization to cudaquant.QuantizeActivation.
func QuantizeActivationOwned(srcBF16 []uint16, layout ActivationQuantLayout) (*OwnedQuantizedActivation, error) {
	act, err := NewOwnedQuantizedActivation(layout)
	if err != nil {
		return nil, err
	}
	minInLen := (layout.BatchM-1)*layout.InputRowStride + layout.ColsK
	if len(srcBF16) < minInLen {
		relErr := act.Release()
		return nil, errors.Join(
			fmt.Errorf("quantize activation owned: len(srcBF16)=%d < required %d", len(srcBF16), minInLen),
			relErr,
		)
	}

	cqFormat, err := mapQuantFormatToCUDAQuant(act.Layout.Format)
	if err != nil {
		relErr := act.Release()
		return nil, errors.Join(err, relErr)
	}
	cqRound := mapRoundingModeToCUDAQuant(act.Layout.Rounding)

	contigF32 := make([]float32, act.Layout.BatchM*act.Layout.ColsK)
	hasNonFinite := false
	for m := 0; m < act.Layout.BatchM; m++ {
		inRowBase := m * act.Layout.InputRowStride
		outRowBase := m * act.Layout.ColsK
		for k := 0; k < act.Layout.ColsK; k++ {
			fv := DecodeBF16(srcBF16[inRowBase+k])
			if math.IsNaN(float64(fv)) || math.IsInf(float64(fv), 0) {
				hasNonFinite = true
			}
			contigF32[outRowBase+k] = fv
		}
	}

	if !hasNonFinite {
		cqLayout, lerr := cudaquant.NewActivationLayout(cqFormat, act.Layout.BatchM, act.Layout.ColsK, cqRound)
		if lerr != nil {
			relErr := act.Release()
			return nil, errors.Join(lerr, relErr)
		}
		cqAct, qerr := cudaquant.QuantizeActivation(contigF32, cqLayout)
		if qerr != nil {
			relErr := act.Release()
			return nil, errors.Join(qerr, relErr)
		}
		act.core = cqAct
		for m := 0; m < act.Layout.BatchM; m++ {
			switch act.Layout.Format {
			case ActQuantBF16:
				srcValBase := m * cqLayout.RowStrideBytes
				dstValBase := m * act.Layout.ValueRowStride
				if act.Layout.ValueRowStride < act.Layout.ColsK*2 {
					dstValBase = m * act.Layout.ColsK * 2
				}
				copy(act.Values[dstValBase:dstValBase+act.Layout.ColsK*2], cqAct.Values[srcValBase:srcValBase+act.Layout.ColsK*2])
			case ActQuantMXFP8Block32:
				srcValBase := m * cqLayout.RowStrideBytes
				dstValBase := m * act.Layout.ValueRowStride
				copy(act.Values[dstValBase:dstValBase+act.Layout.ColsK], cqAct.Values[srcValBase:srcValBase+act.Layout.ColsK])
				blocksPerRow := act.Layout.ColsK / 32
				srcScaleBase := m * cqLayout.ScaleStride
				dstScaleBase := m * act.Layout.ScaleRowStride
				copy(act.ScalesE8M0[dstScaleBase:dstScaleBase+blocksPerRow], cqAct.UE8M0Scales[srcScaleBase:srcScaleBase+blocksPerRow])
			case ActQuantFP8PerToken:
				srcValBase := m * cqLayout.RowStrideBytes
				dstValBase := m * act.Layout.ValueRowStride
				copy(act.Values[dstValBase:dstValBase+act.Layout.ColsK], cqAct.Values[srcValBase:srcValBase+act.Layout.ColsK])
				srcScaleBase := m * cqLayout.ScaleStride
				dstScaleBase := m * act.Layout.ScaleRowStride
				act.ScalesF32[dstScaleBase] = cqAct.FP32Scales[srcScaleBase]
			}
		}
		return act, nil
	}

	switch act.Layout.Format {
	case ActQuantMXFP8Block32:
		blocksPerRow := act.Layout.ColsK / 32
		for m := 0; m < act.Layout.BatchM; m++ {
			inRowBase := m * act.Layout.InputRowStride
			valRowBase := m * act.Layout.ValueRowStride
			scaleRowBase := m * act.Layout.ScaleRowStride
			for b := 0; b < blocksPerRow; b++ {
				colBase := b * 32
				var maxAbs float32
				hasBad := false
				for i := 0; i < 32; i++ {
					fv := DecodeBF16(srcBF16[inRowBase+colBase+i])
					if math.IsNaN(float64(fv)) || math.IsInf(float64(fv), 0) {
						hasBad = true
						break
					}
					av := float32(math.Abs(float64(fv)))
					if av > maxAbs {
						maxAbs = av
					}
				}
				if hasBad {
					act.FaultWord = 1
					act.ScalesE8M0[scaleRowBase+b] = 0xFF
					for i := 0; i < 32; i++ {
						act.Values[valRowBase+colBase+i] = 0x7F
					}
					continue
				}
				scExp := EncodeE8M0Scale(maxAbs)
				act.ScalesE8M0[scaleRowBase+b] = scExp
				invScale := float32(math.Ldexp(1.0, 127-int(scExp)))
				for i := 0; i < 32; i++ {
					fv := DecodeBF16(srcBF16[inRowBase+colBase+i])
					act.Values[valRowBase+colBase+i] = EncodeFP8E4M3WithRounding(fv*invScale, act.Layout.Rounding)
				}
			}
		}

	case ActQuantFP8PerToken:
		for m := 0; m < act.Layout.BatchM; m++ {
			inRowBase := m * act.Layout.InputRowStride
			valRowBase := m * act.Layout.ValueRowStride
			scaleRowBase := m * act.Layout.ScaleRowStride

			var maxAbs float32
			hasBad := false
			for k := 0; k < act.Layout.ColsK; k++ {
				fv := DecodeBF16(srcBF16[inRowBase+k])
				if math.IsNaN(float64(fv)) || math.IsInf(float64(fv), 0) {
					hasBad = true
					break
				}
				av := float32(math.Abs(float64(fv)))
				if av > maxAbs {
					maxAbs = av
				}
			}
			if hasBad {
				act.FaultWord = 1
				continue
			}
			scale := float32(1.0)
			if maxAbs > 0 {
				scale = maxAbs * (1.0 / 448.0)
			}
			invScale := 1.0 / scale
			act.ScalesF32[scaleRowBase] = scale
			for k := 0; k < act.Layout.ColsK; k++ {
				fv := DecodeBF16(srcBF16[inRowBase+k])
				act.Values[valRowBase+k] = EncodeFP8E4M3WithRounding(fv*invScale, act.Layout.Rounding)
			}
		}
	}

	return act, nil
}

// DequantizeRow reconstructs the float32 values of batch row m from an OwnedQuantizedActivation.
func (a *OwnedQuantizedActivation) DequantizeRow(m int) ([]float32, error) {
	if err := a.VerifyLive(); err != nil {
		return nil, err
	}
	if m < 0 || m >= a.Layout.BatchM {
		return nil, fmt.Errorf("dequantize row: row %d out of range [0, %d)", m, a.Layout.BatchM)
	}
	if a.core != nil {
		all, err := a.core.DequantizeFloat32()
		if err != nil {
			return nil, err
		}
		out := make([]float32, a.Layout.ColsK)
		copy(out, all[m*a.Layout.ColsK:(m+1)*a.Layout.ColsK])
		return out, nil
	}
	out := make([]float32, a.Layout.ColsK)
	valBase := m * a.Layout.ValueRowStride
	scaleBase := m * a.Layout.ScaleRowStride

	switch a.Layout.Format {
	case ActQuantBF16:
		if a.Layout.ValueRowStride < a.Layout.ColsK*2 {
			valBase = m * a.Layout.ColsK * 2
		}
		for k := 0; k < a.Layout.ColsK; k++ {
			bits := binary.LittleEndian.Uint16(a.Values[valBase+k*2 : valBase+k*2+2])
			out[k] = DecodeBF16(bits)
		}
	case ActQuantMXFP8Block32:
		blocks := a.Layout.ColsK / 32
		for b := 0; b < blocks; b++ {
			sc := DecodeE8M0Scale(a.ScalesE8M0[scaleBase+b])
			colBase := b * 32
			for i := 0; i < 32; i++ {
				out[colBase+i] = DecodeFP8E4M3(a.Values[valBase+colBase+i]) * sc
			}
		}
	case ActQuantFP8PerToken:
		sc := a.ScalesF32[scaleBase]
		for k := 0; k < a.Layout.ColsK; k++ {
			out[k] = DecodeFP8E4M3(a.Values[valBase+k]) * sc
		}
	}
	return out, nil
}

// DequantizeAll reconstructs the contiguous [BatchM, ColsK] float32 matrix from an OwnedQuantizedActivation.
func (a *OwnedQuantizedActivation) DequantizeAll() ([]float32, error) {
	if err := a.VerifyLive(); err != nil {
		return nil, err
	}
	if a.core != nil {
		return a.core.DequantizeFloat32()
	}
	out := make([]float32, a.Layout.BatchM*a.Layout.ColsK)
	for m := 0; m < a.Layout.BatchM; m++ {
		row, err := a.DequantizeRow(m)
		if err != nil {
			return nil, err
		}
		copy(out[m*a.Layout.ColsK:(m+1)*a.Layout.ColsK], row)
	}
	return out, nil
}

// DequantizeToFloat32 reconstructs the contiguous [BatchM, ColsK] float32 matrix from an OwnedQuantizedActivation.
func (a *OwnedQuantizedActivation) DequantizeToFloat32() ([]float32, error) {
	return a.DequantizeAll()
}

// SimulateGroupedSharedQKVBF16 executes the bit-accurate CPU reference for
// mk_grouped_shared_qkv_bf16 over batch size mRows in 1..16.
func SimulateGroupedSharedQKVBF16(
	xBF16, rmsWeightBF16, wQBF16, wKBF16, wVBF16 []uint16,
	mRows, qDim, kvDim, kCols int,
	rmsEps float32,
) (qOut, kOut, vOut []uint16, err error) {
	if mRows <= 0 || mRows > 16 || qDim <= 0 || kvDim <= 0 || kCols <= 0 {
		return nil, nil, nil, fmt.Errorf("simulate grouped shared qkv: invalid dims m=%d q=%d kv=%d k=%d",
			mRows, qDim, kvDim, kCols)
	}
	if len(xBF16) != mRows*kCols {
		return nil, nil, nil, fmt.Errorf("simulate grouped shared qkv: len(x)=%d, want %d", len(xBF16), mRows*kCols)
	}
	if len(rmsWeightBF16) != 0 && len(rmsWeightBF16) != kCols {
		return nil, nil, nil, fmt.Errorf("simulate grouped shared qkv: len(rmsWeight)=%d, want 0 or %d", len(rmsWeightBF16), kCols)
	}
	if len(wQBF16) != qDim*kCols || len(wKBF16) != kvDim*kCols || len(wVBF16) != kvDim*kCols {
		return nil, nil, nil, errors.New("simulate grouped shared qkv: weight slice length mismatch")
	}
	if rmsEps <= 0 {
		rmsEps = 1e-5
	}

	invRMS := make([]float32, mRows)
	for m := 0; m < mRows; m++ {
		row := xBF16[m*kCols : (m+1)*kCols]
		sumSq := ctaReduceSum128ForRow(row, nil, kCols)
		invRMS[m] = float32(1.0 / math.Sqrt(float64(sumSq/float32(kCols)+rmsEps)))
	}

	projectMat := func(wBF16 []uint16, outDim int) []uint16 {
		out := make([]uint16, mRows*outDim)
		for col := 0; col < outDim; col++ {
			wRow := wBF16[col*kCols : (col+1)*kCols]
			for m := 0; m < mRows; m++ {
				xRow := xBF16[m*kCols : (m+1)*kCols]
				dot := ctaWeightedVec8Dot128(wRow, rmsWeightBF16, xRow, kCols)
				out[m*outDim+col] = EncodeBF16(dot * invRMS[m])
			}
		}
		return out
	}

	return projectMat(wQBF16, qDim), projectMat(wKBF16, kvDim), projectMat(wVBF16, kvDim), nil
}

// SimulateSharedInputMultiProjVec8BF16 executes a shared-input multi-projection
// kernel over batch size mRows in 1..16, computing the RMSNorm reduction once per
// token row and delegating the multi-projection to cudamoe.SharedInputMultiProjBF16.
func SimulateSharedInputMultiProjVec8BF16(
	xBF16, rmsWeightBF16 []uint16,
	projWeightsBF16 [][]uint16,
	projOutDims []int,
	mRows, kCols int,
	rmsEps float32,
) ([][]uint16, error) {
	if mRows <= 0 || mRows > 16 || kCols <= 0 || len(projWeightsBF16) == 0 || len(projWeightsBF16) != len(projOutDims) {
		return nil, fmt.Errorf("simulate shared input multi-proj vec8 bf16: invalid dims m=%d k=%d projs=%d",
			mRows, kCols, len(projWeightsBF16))
	}
	if len(xBF16) != mRows*kCols {
		return nil, fmt.Errorf("simulate shared input multi-proj vec8 bf16: len(x)=%d, want %d", len(xBF16), mRows*kCols)
	}
	if len(rmsWeightBF16) != 0 && len(rmsWeightBF16) != kCols {
		return nil, fmt.Errorf("simulate shared input multi-proj vec8 bf16: len(rmsWeight)=%d, want 0 or %d", len(rmsWeightBF16), kCols)
	}
	for pIdx, outDim := range projOutDims {
		if outDim <= 0 || len(projWeightsBF16[pIdx]) != outDim*kCols {
			return nil, fmt.Errorf("simulate shared input multi-proj vec8 bf16: proj %d weight length %d != %d",
				pIdx, len(projWeightsBF16[pIdx]), outDim*kCols)
		}
	}
	if rmsEps <= 0 {
		rmsEps = 1e-5
	}

	xNormBF16 := make([]uint16, mRows*kCols)
	for m := 0; m < mRows; m++ {
		row := xBF16[m*kCols : (m+1)*kCols]
		sumSq := ctaReduceSum128ForRow(row, nil, kCols)
		invRMS := float32(1.0 / math.Sqrt(float64(sumSq/float32(kCols)+rmsEps)))
		for k := 0; k < kCols; k++ {
			v := DecodeBF16(row[k]) * invRMS
			if len(rmsWeightBF16) == kCols {
				v *= DecodeBF16(rmsWeightBF16[k])
			}
			xNormBF16[m*kCols+k] = cudamoe.EncodeBF16(v)
		}
	}

	f32Outs, err := cudamoe.SharedInputMultiProjBF16(xNormBF16, projWeightsBF16, projOutDims, mRows, kCols)
	if err != nil {
		return nil, err
	}

	outputs := make([][]uint16, len(f32Outs))
	for pIdx, f32Out := range f32Outs {
		out := make([]uint16, len(f32Out))
		for i, v := range f32Out {
			out[i] = cudamoe.EncodeBF16(v)
		}
		outputs[pIdx] = out
	}
	return outputs, nil
}

// SimulateGroupedSharedGateUpSwiGLUBF16 executes the bit-accurate CPU reference for
// mk_grouped_shared_gate_up_swiglu_bf16 over batch size mRows in 1..16.
func SimulateGroupedSharedGateUpSwiGLUBF16(
	xBF16, rmsWeightBF16, wGateBF16, wUpBF16 []uint16,
	mRows, interDim, kCols int,
	rmsEps float32,
) ([]uint16, error) {
	if mRows <= 0 || mRows > 16 || interDim <= 0 || kCols <= 0 {
		return nil, fmt.Errorf("simulate grouped shared gate/up swiglu bf16: invalid dims m=%d inter=%d k=%d",
			mRows, interDim, kCols)
	}
	if len(xBF16) != mRows*kCols || len(wGateBF16) != interDim*kCols || len(wUpBF16) != interDim*kCols {
		return nil, errors.New("simulate grouped shared gate/up swiglu bf16: slice length mismatch")
	}
	if len(rmsWeightBF16) != 0 && len(rmsWeightBF16) != kCols {
		return nil, fmt.Errorf("simulate grouped shared gate/up swiglu bf16: len(rmsWeight)=%d, want 0 or %d", len(rmsWeightBF16), kCols)
	}
	if rmsEps <= 0 {
		rmsEps = 1e-5
	}

	invRMS := make([]float32, mRows)
	for m := 0; m < mRows; m++ {
		row := xBF16[m*kCols : (m+1)*kCols]
		sumSq := ctaReduceSum128ForRow(row, nil, kCols)
		invRMS[m] = float32(1.0 / math.Sqrt(float64(sumSq/float32(kCols)+rmsEps)))
	}

	out := make([]uint16, mRows*interDim)
	for col := 0; col < interDim; col++ {
		wgRow := wGateBF16[col*kCols : (col+1)*kCols]
		wuRow := wUpBF16[col*kCols : (col+1)*kCols]
		for m := 0; m < mRows; m++ {
			xRow := xBF16[m*kCols : (m+1)*kCols]
			gTot := ctaWeightedVec8Dot128(wgRow, rmsWeightBF16, xRow, kCols) * invRMS[m]
			uTot := ctaWeightedVec8Dot128(wuRow, rmsWeightBF16, xRow, kCols) * invRMS[m]
			silu := gTot / float32(1.0+math.Exp(float64(-gTot)))
			out[m*interDim+col] = EncodeBF16(silu * uTot)
		}
	}
	return out, nil
}

// SimulateGroupedSharedGateUpSwiGLUMXFP8 executes the bit-accurate CPU reference for
// mk_grouped_shared_gate_up_swiglu_mxfp8 consuming an OwnedQuantizedActivation.
func SimulateGroupedSharedGateUpSwiGLUMXFP8(
	xQuant *OwnedQuantizedActivation,
	wGateFP8, wGateScaleE8M0, wUpFP8, wUpScaleE8M0 []uint8,
	interDim int,
) ([]uint16, error) {
	if err := xQuant.VerifyLive(); err != nil {
		return nil, err
	}
	if xQuant.Layout.Format != ActQuantMXFP8Block32 {
		return nil, fmt.Errorf("simulate grouped shared gate/up mxfp8: activation format %q != %q",
			xQuant.Layout.Format, ActQuantMXFP8Block32)
	}
	mRows := xQuant.Layout.BatchM
	kCols := xQuant.Layout.ColsK
	scaleBlocks := kCols / 32
	if interDim <= 0 || mRows <= 0 || mRows > 16 {
		return nil, fmt.Errorf("simulate grouped shared gate/up mxfp8: invalid dims m=%d inter=%d", mRows, interDim)
	}
	if len(wGateFP8) != interDim*kCols || len(wUpFP8) != interDim*kCols {
		return nil, errors.New("simulate grouped shared gate/up mxfp8: weight FP8 length mismatch")
	}
	if len(wGateScaleE8M0) != interDim*scaleBlocks || len(wUpScaleE8M0) != interDim*scaleBlocks {
		return nil, errors.New("simulate grouped shared gate/up mxfp8: weight scale length mismatch")
	}

	out := make([]uint16, mRows*interDim)
	for col := 0; col < interDim; col++ {
		wgRow := wGateFP8[col*kCols : (col+1)*kCols]
		wuRow := wUpFP8[col*kCols : (col+1)*kCols]
		sgRow := wGateScaleE8M0[col*scaleBlocks : (col+1)*scaleBlocks]
		suRow := wUpScaleE8M0[col*scaleBlocks : (col+1)*scaleBlocks]

		for m := 0; m < mRows; m++ {
			xValRow := xQuant.Values[m*xQuant.Layout.ValueRowStride : m*xQuant.Layout.ValueRowStride+kCols]
			xScRow := xQuant.ScalesE8M0[m*xQuant.Layout.ScaleRowStride : m*xQuant.Layout.ScaleRowStride+scaleBlocks]
			gTot := ctaBlock32MXFP8Dot128(wgRow, sgRow, xValRow, xScRow, scaleBlocks)
			uTot := ctaBlock32MXFP8Dot128(wuRow, suRow, xValRow, xScRow, scaleBlocks)
			silu := gTot / float32(1.0+math.Exp(float64(-gTot)))
			out[m*interDim+col] = EncodeBF16(silu * uTot)
		}
	}
	return out, nil
}

// SimulateBatchedGEMMSmallMBF16 executes the bit-accurate CPU reference for
// mk_batched_gemm_small_m_bf16 over batch size mRows in 1..16.
func SimulateBatchedGEMMSmallMBF16(wBF16, xBF16 []uint16, mRows, nRows, kCols int) ([]uint16, error) {
	if mRows <= 0 || mRows > 16 || nRows <= 0 || kCols <= 0 {
		return nil, fmt.Errorf("simulate batched gemm small-M bf16: invalid dims [%d, %d, %d]", mRows, nRows, kCols)
	}
	if len(wBF16) != nRows*kCols || len(xBF16) != mRows*kCols {
		return nil, errors.New("simulate batched gemm small-M bf16: slice length mismatch")
	}
	out := make([]uint16, mRows*nRows)
	for m := 0; m < mRows; m++ {
		rowOut, err := SimulateVec8GEMV(wBF16, xBF16[m*kCols:(m+1)*kCols], nRows, kCols)
		if err != nil {
			return nil, err
		}
		copy(out[m*nRows:(m+1)*nRows], rowOut)
	}
	return out, nil
}

// SimulateBatchedGEMMSmallMMXFP8 executes the bit-accurate CPU reference for
// mk_batched_gemm_small_m_mxfp8 consuming an OwnedQuantizedActivation.
func SimulateBatchedGEMMSmallMMXFP8(
	wFP8, wScaleE8M0 []uint8,
	xQuant *OwnedQuantizedActivation,
	nRows int,
) ([]uint16, error) {
	if err := xQuant.VerifyLive(); err != nil {
		return nil, err
	}
	if xQuant.Layout.Format != ActQuantMXFP8Block32 {
		return nil, fmt.Errorf("simulate batched gemm small-M mxfp8: activation format %q != %q",
			xQuant.Layout.Format, ActQuantMXFP8Block32)
	}
	mRows := xQuant.Layout.BatchM
	kCols := xQuant.Layout.ColsK
	scaleBlocks := kCols / 32
	if nRows <= 0 || mRows <= 0 || mRows > 16 {
		return nil, fmt.Errorf("simulate batched gemm small-M mxfp8: invalid dims m=%d n=%d", mRows, nRows)
	}
	if len(wFP8) != nRows*kCols || len(wScaleE8M0) != nRows*scaleBlocks {
		return nil, errors.New("simulate batched gemm small-M mxfp8: weight slice length mismatch")
	}

	out := make([]uint16, mRows*nRows)
	for col := 0; col < nRows; col++ {
		wRow := wFP8[col*kCols : (col+1)*kCols]
		swRow := wScaleE8M0[col*scaleBlocks : (col+1)*scaleBlocks]
		for m := 0; m < mRows; m++ {
			xValRow := xQuant.Values[m*xQuant.Layout.ValueRowStride : m*xQuant.Layout.ValueRowStride+kCols]
			xScRow := xQuant.ScalesE8M0[m*xQuant.Layout.ScaleRowStride : m*xQuant.Layout.ScaleRowStride+scaleBlocks]
			tot := ctaBlock32MXFP8Dot128(wRow, swRow, xValRow, xScRow, scaleBlocks)
			out[m*nRows+col] = EncodeBF16(tot)
		}
	}
	return out, nil
}

// SimulateSmallMMatMulBF16 executes the bit-accurate small-M BF16 matrix projection
// over batch size mRows in 1..16 by delegating to cudamoe.SmallMMatMulBF16.
func SimulateSmallMMatMulBF16(wBF16, xBF16 []uint16, mRows, nRows, kCols int) ([]uint16, error) {
	if mRows <= 0 || mRows > 16 || nRows <= 0 || kCols <= 0 {
		return nil, fmt.Errorf("simulate small-M matmul bf16: invalid dims [%d, %d, %d]", mRows, nRows, kCols)
	}
	if len(wBF16) != nRows*kCols || len(xBF16) != mRows*kCols {
		return nil, errors.New("simulate small-M matmul bf16: slice length mismatch")
	}
	f32Out, err := cudamoe.SmallMMatMulBF16(xBF16, wBF16, mRows, nRows, kCols)
	if err != nil {
		return nil, err
	}
	out := make([]uint16, len(f32Out))
	for i, v := range f32Out {
		out[i] = cudamoe.EncodeBF16(v)
	}
	return out, nil
}

// SimulateSmallMMatMulMXFP8 executes the bit-accurate small-M MXFP8 matrix projection
// consuming an OwnedQuantizedActivation over batch size mRows in 1..16.
func SimulateSmallMMatMulMXFP8(
	wFP8, wScaleE8M0 []uint8,
	xQuant *OwnedQuantizedActivation,
	nRows int,
) ([]uint16, error) {
	return SimulateBatchedGEMMSmallMMXFP8(wFP8, wScaleE8M0, xQuant, nRows)
}

// CompactMoEWorklist holds the compacted active expert list, token offsets,
// and balanced CTA tile descriptors produced by BuildCompactMoEWorklist /
// mk_moe_build_compact_worklist.
type CompactMoEWorklist struct {
	NumExperts             int           `json:"num_experts"`
	ActiveExpertCount      int           `json:"active_expert_count"`
	SkippedInactiveExperts int           `json:"skipped_inactive_experts"`
	TotalRoutedTokens      int           `json:"total_routed_tokens"`
	MaxExpertTokens        int           `json:"max_expert_tokens"`
	ActiveExpertIDs        []int32       `json:"active_expert_ids"`
	ExpertTokenCounts      []int32       `json:"expert_token_counts"`
	ExpertTokenOffsets     []int32       `json:"expert_token_offsets"`
	Worklist               []MoETileWork `json:"worklist"`
	NumWorkItems           int           `json:"num_work_items"`
	TileM                  int           `json:"tile_m"`
	TileN                  int           `json:"tile_n"`
	NDim                   int           `json:"n_dim"`
	KDim                   int           `json:"k_dim"`
	PersistentCTAs         int           `json:"persistent_ctas"`
}

// BuildCompactMoEWorklist constructs a CompactMoEWorklist from per-expert token counts
// by delegating active-expert compaction to cudamoe.BuildCompactWorklist and
// partitioning hot experts into balanced (tileM, tileN) CTA work items.
func BuildCompactMoEWorklist(expertTokenCounts []int, nDim, kDim, tileM, tileN, numSMs int) (*CompactMoEWorklist, error) {
	if len(expertTokenCounts) == 0 {
		return nil, errors.New("build compact moe worklist: empty expertTokenCounts")
	}
	if nDim <= 0 || kDim <= 0 || tileM <= 0 || tileN <= 0 || numSMs <= 0 {
		return nil, fmt.Errorf("build compact moe worklist: invalid parameters n=%d k=%d tile=[%d,%d] sms=%d",
			nDim, kDim, tileM, tileN, numSMs)
	}

	numExperts := len(expertTokenCounts)
	counts32 := make([]int32, numExperts)
	offsets32 := make([]int32, numExperts)
	var activeIDs []int32
	var worklist []MoETileWork

	totalTokens := 0
	maxTokens := 0
	for e, c := range expertTokenCounts {
		if c < 0 {
			return nil, fmt.Errorf("build compact moe worklist: negative token count %d for expert %d", c, e)
		}
		counts32[e] = int32(c)
		offsets32[e] = int32(totalTokens)
		if c == 0 {
			continue
		}
		activeIDs = append(activeIDs, int32(e))
		if c > maxTokens {
			maxTokens = c
		}
		totalTokens += c
	}

	if totalTokens > 0 && numExperts <= cudamoe.MaxSupportedExperts {
		routeIDs := make([]int32, 0, totalTokens)
		for e, c := range expertTokenCounts {
			for i := 0; i < c; i++ {
				routeIDs = append(routeIDs, int32(e))
			}
		}
		coreWL, err := cudamoe.BuildCompactWorklist(routeIDs, totalTokens, 1, numExperts, tileM)
		if err != nil {
			return nil, err
		}
		activeIDs = coreWL.ActiveExperts
		offsets32 = coreWL.ExpertOffsets[:numExperts]
		for e := 0; e < numExperts; e++ {
			counts32[e] = coreWL.ExpertOffsets[e+1] - coreWL.ExpertOffsets[e]
		}
		maxTokens = coreWL.MaxExpertLoad
	}

	for _, e32 := range activeIDs {
		e := int(e32)
		c := int(counts32[e])
		tokOff := int(offsets32[e])
		for mBase := 0; mBase < c; mBase += tileM {
			for nBase := 0; nBase < nDim; nBase += tileN {
				worklist = append(worklist, MoETileWork{
					ExpertID:    e,
					TokenOffset: tokOff,
					TokenCount:  c,
					TileM:       mBase,
					TileN:       nBase,
				})
			}
		}
	}

	persistentCTAs := numSMs
	if len(worklist) > 0 && len(worklist) < persistentCTAs {
		persistentCTAs = len(worklist)
	}

	return &CompactMoEWorklist{
		NumExperts:             numExperts,
		ActiveExpertCount:      len(activeIDs),
		SkippedInactiveExperts: numExperts - len(activeIDs),
		TotalRoutedTokens:      totalTokens,
		MaxExpertTokens:        maxTokens,
		ActiveExpertIDs:        activeIDs,
		ExpertTokenCounts:      counts32,
		ExpertTokenOffsets:     offsets32,
		Worklist:               worklist,
		NumWorkItems:           len(worklist),
		TileM:                  tileM,
		TileN:                  tileN,
		NDim:                   nDim,
		KDim:                   kDim,
		PersistentCTAs:         persistentCTAs,
	}, nil
}

// SimulateGroupedMoEBalancedBF16 executes the bit-accurate CPU reference for
// mk_grouped_moe_balanced_bf16 over a CompactMoEWorklist.
func SimulateGroupedMoEBalancedBF16(
	tokensInBF16 []uint16,
	expertWeightsBF16 []uint16,
	routingWeights []float32,
	compact *CompactMoEWorklist,
) ([]uint16, error) {
	if compact == nil {
		return nil, errors.New("simulate grouped moe balanced bf16: nil worklist")
	}
	sched := GroupedMoESchedule{
		TotalRoutedTokens: compact.TotalRoutedTokens,
		ActiveExperts:     compact.ActiveExpertCount,
		TileM:             compact.TileM,
		TileN:             compact.TileN,
		PersistentCTAs:    compact.PersistentCTAs,
		Worklist:          compact.Worklist,
	}
	return SimulateGroupedMoEGEMM(
		tokensInBF16,
		expertWeightsBF16,
		routingWeights,
		sched,
		compact.NumExperts,
		compact.NDim,
		compact.KDim,
	)
}

// SimulateGroupedMoEBalancedMXFP8 executes the bit-accurate CPU reference for
// mk_grouped_moe_balanced_mxfp8 over a CompactMoEWorklist and MXFP8 tokens/weights.
func SimulateGroupedMoEBalancedMXFP8(
	tokensQuant *OwnedQuantizedActivation,
	expertWeightsFP8 []uint8,
	expertScalesE8M0 []uint8,
	routingWeights []float32,
	compact *CompactMoEWorklist,
) ([]uint16, error) {
	if compact == nil {
		return nil, errors.New("simulate grouped moe balanced mxfp8: nil worklist")
	}
	if err := tokensQuant.VerifyLive(); err != nil {
		return nil, err
	}
	if tokensQuant.Layout.Format != ActQuantMXFP8Block32 {
		return nil, fmt.Errorf("simulate grouped moe balanced mxfp8: activation format %q != %q",
			tokensQuant.Layout.Format, ActQuantMXFP8Block32)
	}
	totalTokens := compact.TotalRoutedTokens
	nDim := compact.NDim
	kDim := compact.KDim
	scaleBlocks := kDim / 32

	if tokensQuant.Layout.BatchM != totalTokens || tokensQuant.Layout.ColsK != kDim {
		return nil, fmt.Errorf("simulate grouped moe balanced mxfp8: activation shape [%d, %d] != [%d, %d]",
			tokensQuant.Layout.BatchM, tokensQuant.Layout.ColsK, totalTokens, kDim)
	}
	if len(expertWeightsFP8) != compact.NumExperts*nDim*kDim {
		return nil, fmt.Errorf("simulate grouped moe balanced mxfp8: weight length %d != %d",
			len(expertWeightsFP8), compact.NumExperts*nDim*kDim)
	}
	if len(expertScalesE8M0) != compact.NumExperts*nDim*scaleBlocks {
		return nil, fmt.Errorf("simulate grouped moe balanced mxfp8: scale length %d != %d",
			len(expertScalesE8M0), compact.NumExperts*nDim*scaleBlocks)
	}

	out := make([]uint16, totalTokens*nDim)
	for _, item := range compact.Worklist {
		for mLocal := item.TileM; mLocal < item.TileM+compact.TileM && mLocal < item.TokenCount; mLocal++ {
			tokenRow := item.TokenOffset + mLocal
			rw := float32(1.0)
			if len(routingWeights) > 0 {
				rw = routingWeights[tokenRow]
			}
			xRow := tokensQuant.Values[tokenRow*tokensQuant.Layout.ValueRowStride : tokenRow*tokensQuant.Layout.ValueRowStride+kDim]
			sxRow := tokensQuant.ScalesE8M0[tokenRow*tokensQuant.Layout.ScaleRowStride : tokenRow*tokensQuant.Layout.ScaleRowStride+scaleBlocks]

			for nCol := item.TileN; nCol < item.TileN+compact.TileN && nCol < nDim; nCol++ {
				expRowIdx := item.ExpertID*nDim + nCol
				wRow := expertWeightsFP8[expRowIdx*kDim : (expRowIdx+1)*kDim]
				swRow := expertScalesE8M0[expRowIdx*scaleBlocks : (expRowIdx+1)*scaleBlocks]

				var acc float32
				for sb := 0; sb < scaleBlocks; sb++ {
					sc := DecodeE8M0Scale(sxRow[sb]) * DecodeE8M0Scale(swRow[sb])
					kBase := sb * 32
					var blk float32
					for i := 0; i < 32; i++ {
						xv := DecodeFP8E4M3(xRow[kBase+i])
						wv := DecodeFP8E4M3(wRow[kBase+i])
						blk = float32(math.FMA(float64(xv), float64(wv), float64(blk)))
					}
					acc = float32(math.FMA(float64(blk), float64(sc), float64(acc)))
				}
				out[tokenRow*nDim+nCol] = EncodeBF16(acc * rw)
			}
		}
	}
	return out, nil
}

// SimulateProjArgmaxEpilogueBF16 executes the bit-accurate CPU reference for
// mk_proj_argmax_epilogue_bf16 by delegating to cudamoe.ProjArgmaxEpilogueBF16.
func SimulateProjArgmaxEpilogueBF16(
	wVocabBF16, xBF16 []uint16,
	mRows, vocabSize, kCols int,
) (tokenIDs []int32, maxVals []float32, err error) {
	if mRows <= 0 || vocabSize <= 0 || kCols <= 0 {
		return nil, nil, fmt.Errorf("simulate proj argmax epilogue: invalid dims m=%d vocab=%d k=%d",
			mRows, vocabSize, kCols)
	}
	if len(wVocabBF16) != vocabSize*kCols || len(xBF16) != mRows*kCols {
		return nil, nil, errors.New("simulate proj argmax epilogue: slice length mismatch")
	}
	return cudamoe.ProjArgmaxEpilogueBF16(xBF16, wVocabBF16, mRows, vocabSize, kCols)
}

// SimulateProjTopKEpilogueBF16 executes the bit-accurate CPU reference for
// mk_proj_topk_epilogue_bf16 by delegating to cudamoe.ProjTopKEpilogueBF16.
func SimulateProjTopKEpilogueBF16(
	wVocabBF16, xBF16 []uint16,
	mRows, vocabSize, kCols, topK int,
) (topKTokenIDs []int32, topKVals []float32, err error) {
	if mRows <= 0 || vocabSize <= 0 || kCols <= 0 || topK <= 0 || topK > 8 || topK > vocabSize {
		return nil, nil, fmt.Errorf("simulate proj topk epilogue: invalid dims m=%d vocab=%d k=%d topK=%d",
			mRows, vocabSize, kCols, topK)
	}
	if len(wVocabBF16) != vocabSize*kCols || len(xBF16) != mRows*kCols {
		return nil, nil, errors.New("simulate proj topk epilogue: slice length mismatch")
	}

	results, err := cudamoe.ProjTopKEpilogueBF16(xBF16, wVocabBF16, mRows, vocabSize, kCols, topK)
	if err != nil {
		return nil, nil, err
	}

	topKTokenIDs = make([]int32, mRows*topK)
	topKVals = make([]float32, mRows*topK)
	for m, res := range results {
		copy(topKTokenIDs[m*topK:(m+1)*topK], res.TokenIDs)
		copy(topKVals[m*topK:(m+1)*topK], res.Values)
	}
	return topKTokenIDs, topKVals, nil
}

func ctaReduceSum128ForRow(rowBF16, weightBF16 []uint16, kCols int) float32 {
	const ctaThreads = 128
	var threadSums [ctaThreads]float32
	for k := 0; k < kCols; k++ {
		tid := k % ctaThreads
		xv := DecodeBF16(rowBF16[k])
		if weightBF16 == nil {
			threadSums[tid] = float32(math.FMA(float64(xv), float64(xv), float64(threadSums[tid])))
		} else {
			wv := DecodeBF16(weightBF16[k])
			threadSums[tid] = float32(math.FMA(float64(wv), float64(xv), float64(threadSums[tid])))
		}
	}
	return ctaTreeReduce128(threadSums)
}

func ctaWeightedVec8Dot128(wRowBF16, rmsWeightBF16, xRowBF16 []uint16, kCols int) float32 {
	const ctaThreads = 128
	var threadSums [ctaThreads]float32
	kVec8 := kCols / 8
	for idx := 0; idx < kVec8; idx++ {
		tid := idx % ctaThreads
		base := idx * 8
		var dot float32
		for i := 0; i < 8; i++ {
			wf := DecodeBF16(wRowBF16[base+i])
			if len(rmsWeightBF16) == kCols {
				wf *= DecodeBF16(rmsWeightBF16[base+i])
			}
			xf := DecodeBF16(xRowBF16[base+i])
			dot = float32(math.FMA(float64(wf), float64(xf), float64(dot)))
		}
		threadSums[tid] += dot
	}
	remStart := kVec8 * 8
	for k := remStart; k < kCols; k++ {
		tid := (k - remStart) % ctaThreads
		wf := DecodeBF16(wRowBF16[k])
		if len(rmsWeightBF16) == kCols {
			wf *= DecodeBF16(rmsWeightBF16[k])
		}
		xf := DecodeBF16(xRowBF16[k])
		threadSums[tid] = float32(math.FMA(float64(wf), float64(xf), float64(threadSums[tid])))
	}
	return ctaTreeReduce128(threadSums)
}

func ctaBlock32MXFP8Dot128(wFP8, wScaleE8M0, xFP8, xScaleE8M0 []uint8, scaleBlocks int) float32 {
	const ctaThreads = 128
	var threadSums [ctaThreads]float32
	for sb := 0; sb < scaleBlocks; sb++ {
		tid := sb % ctaThreads
		sw := DecodeE8M0Scale(wScaleE8M0[sb])
		sx := DecodeE8M0Scale(xScaleE8M0[sb])
		kBase := sb * 32
		var blk float32
		for i := 0; i < 32; i++ {
			wf := DecodeFP8E4M3(wFP8[kBase+i])
			xf := DecodeFP8E4M3(xFP8[kBase+i])
			blk = float32(math.FMA(float64(wf), float64(xf), float64(blk)))
		}
		threadSums[tid] = float32(math.FMA(float64(blk), float64(sw*sx), float64(threadSums[tid])))
	}
	return ctaTreeReduce128(threadSums)
}

func ctaTreeReduce128(threadSums [128]float32) float32 {
	var smemRed [4]float32
	for w := 0; w < 4; w++ {
		var warpLanes [32]float32
		for l := 0; l < 32; l++ {
			warpLanes[l] = threadSums[w*32+l]
		}
		for offset := 16; offset > 0; offset >>= 1 {
			for l := 0; l < offset; l++ {
				warpLanes[l] += warpLanes[l+offset]
			}
		}
		smemRed[w] = warpLanes[0]
	}
	var finalWarp [32]float32
	for l := 0; l < 4; l++ {
		finalWarp[l] = smemRed[l]
	}
	for offset := 16; offset > 0; offset >>= 1 {
		for l := 0; l < offset; l++ {
			finalWarp[l] += finalWarp[l+offset]
		}
	}
	return finalWarp[0]
}

func quantizeAndDequantizeBF16(srcBF16 []uint16, rows, cols int, format ActivationQuantFormat) (outBF16 []uint16, retErr error) {
	var layout ActivationQuantLayout
	if format == ActQuantFP8PerToken {
		layout = DefaultFP8PerTokenActivationLayout(rows, cols, QuantRoundNearestEven)
	} else {
		layout = DefaultMXFP8ActivationLayout(rows, cols, QuantRoundNearestEven)
	}
	actQ, err := QuantizeActivationOwned(srcBF16, layout)
	if err != nil {
		return nil, err
	}
	defer func() {
		if rerr := actQ.Release(); rerr != nil {
			retErr = errors.Join(retErr, rerr)
		}
	}()
	if err := actQ.VerifyLive(); err != nil {
		return nil, err
	}
	deqF32, err := actQ.DequantizeAll()
	if err != nil {
		return nil, err
	}
	outBF16 = make([]uint16, len(deqF32))
	for i, v := range deqF32 {
		outBF16[i] = EncodeBF16(v)
	}
	return outBF16, nil
}

// ExecuteStatefulKernelCandidate dispatches and runs both the reference baseline and
// the candidate implementation for the requested kernel kind, fusion, and activation
// quantization format (supporting BF16, ActQuantMXFP8Block32, and ActQuantFP8PerToken
// via QuantizeActivationOwned with deterministic Release). It returns the candidate
// output slice, baseline reference output slice, greedy token ID for row 0, and any error.
func ExecuteStatefulKernelCandidate(
	kind, fusion, quantFormat string,
	batchSize, hiddenDim, interDim, vocabSize int,
) (candOut []float32, refOut []float32, greedyTokenID int32, retErr error) {
	evalM := batchSize
	if evalM <= 0 {
		evalM = 1
	} else if evalM > 16 {
		evalM = 16
	}
	evalH := hiddenDim
	if evalH <= 0 || evalH > 64 {
		evalH = 64
	}
	if evalH < 32 {
		evalH = 32
	} else if evalH%32 != 0 {
		evalH = ((evalH + 31) / 32) * 32
		if evalH > 64 {
			evalH = 64
		}
	}
	evalInter := interDim
	if evalInter <= 0 || evalInter > 48 {
		evalInter = 48
	}
	if evalInter < 6 {
		evalInter = 6
	} else if evalInter%3 != 0 {
		evalInter = (evalInter / 3) * 3
	}
	evalVocab := vocabSize
	if evalVocab <= 0 || evalVocab > 128 {
		evalVocab = 64
	}
	if evalVocab < 8 {
		evalVocab = 8
	}

	qf := strings.ToLower(strings.TrimSpace(quantFormat))
	useMXFP8 := qf == string(ActQuantMXFP8Block32) || qf == "mxfp8" ||
		kind == "small_m_gemm_mxfp8" || fusion == "small_m_gemm_mxfp8" || fusion == "tcgen05_mxfp8"
	useFP8PerToken := qf == string(ActQuantFP8PerToken) || qf == "fp8_e4m3" || fusion == "paged_kv_fp8"

	xInBF16 := make([]uint16, evalM*evalH)
	for i := range xInBF16 {
		v := float32(math.Sin(float64(i+1)*0.23)*2.35 + math.Cos(float64(i+3)*0.17)*0.85)
		xInBF16[i] = EncodeBF16(v)
	}

	wNormBF16 := make([]uint16, evalH)
	for k := 0; k < evalH; k++ {
		v := float32(0.85 + 0.30*math.Cos(float64(k)*0.19))
		wNormBF16[k] = EncodeBF16(v)
	}

	xNormBF16 := make([]uint16, evalM*evalH)
	for m := 0; m < evalM; m++ {
		rowIn := xInBF16[m*evalH : (m+1)*evalH]
		var ss float32
		for k := 0; k < evalH; k++ {
			xv := DecodeBF16(rowIn[k])
			ss += xv * xv
		}
		invRMS := float32(1.0 / math.Sqrt(float64(ss/float32(evalH)+1e-5)))
		for k := 0; k < evalH; k++ {
			xn := DecodeBF16(rowIn[k]) * invRMS * DecodeBF16(wNormBF16[k])
			xNormBF16[m*evalH+k] = EncodeBF16(xn)
		}
	}

	peakCol := 3 % evalInter
	setPeakRow := func(w []uint16, rowIdx, cols int) {
		base := rowIdx * cols
		for k := 0; k < cols; k++ {
			sign := float32(1.0)
			if DecodeBF16(xNormBF16[k]) < 0 {
				sign = -1.0
			}
			// 0.03125 (2^-5) is exact in BF16, FP8 E4M3, and UE8M0 block scale.
			w[base+k] = EncodeBF16(sign * 0.03125)
		}
	}

	effectiveOp := kind
	switch fusion {
	case "shared_input_qkv_proj", "fused_rmsnorm_qkv":
		if effectiveOp == "" || effectiveOp == "rmsnorm_qkv_proj" {
			effectiveOp = "shared_input_qkv_proj"
		}
	case "shared_input_gate_up_swiglu", "fused_gate_up_swiglu":
		if effectiveOp == "" || effectiveOp == "gate_up_swiglu_ffn" {
			effectiveOp = "shared_input_gate_up_swiglu"
		}
	case "grouped_moe_compact", "dual_stream_moe":
		if effectiveOp == "" {
			effectiveOp = "grouped_moe_compact"
		}
	case "proj_argmax_epilogue":
		effectiveOp = "proj_argmax_epilogue"
	case "proj_topk_epilogue":
		effectiveOp = "proj_topk_epilogue"
	case "small_m_gemm_mxfp8":
		if effectiveOp == "" {
			effectiveOp = "small_m_gemm_mxfp8"
		}
	}

	switch effectiveOp {
	case "proj_argmax_epilogue", "proj_topk_epilogue":
		topK := 1
		if effectiveOp == "proj_topk_epilogue" || fusion == "proj_topk_epilogue" {
			topK = 4
			if topK > evalVocab {
				topK = evalVocab
			}
		}
		wVocabBF16 := make([]uint16, evalVocab*evalH)
		for i := range wVocabBF16 {
			vp := float32(math.Cos(float64(i+3)*0.19) * 0.22)
			wVocabBF16[i] = EncodeBF16(vp)
		}
		peakVocabID := 11 % evalVocab
		setPeakRow(wVocabBF16, peakVocabID, evalH)

		// Baseline reference: dense small-M BF16 matmul + deterministic lowest-ID top-K reduction.
		denseLogitsBF16, err := SimulateSmallMMatMulBF16(wVocabBF16, xNormBF16, evalM, evalVocab, evalH)
		if err != nil {
			return nil, nil, 0, err
		}
		refOut = make([]float32, evalM*topK)
		for m := 0; m < evalM; m++ {
			rowScores := make([]float32, evalVocab)
			for v := 0; v < evalVocab; v++ {
				rowScores[v] = DecodeBF16(denseLogitsBF16[m*evalVocab+v])
			}
			ids, terr := DeterministicTopKTieBreak(rowScores, topK, TieBreakLowestID)
			if terr != nil {
				return nil, nil, 0, terr
			}
			for pick, id := range ids {
				refOut[m*topK+pick] = rowScores[id]
			}
		}

		xExecBF16 := xNormBF16
		if useMXFP8 {
			qBF16, qerr := quantizeAndDequantizeBF16(xNormBF16, evalM, evalH, ActQuantMXFP8Block32)
			if qerr != nil {
				return nil, nil, 0, qerr
			}
			xExecBF16 = qBF16
		} else if useFP8PerToken {
			qBF16, qerr := quantizeAndDequantizeBF16(xNormBF16, evalM, evalH, ActQuantFP8PerToken)
			if qerr != nil {
				return nil, nil, 0, qerr
			}
			xExecBF16 = qBF16
		}

		var gotIDs []int32
		var gotVals []float32
		if topK == 1 {
			gotIDs, gotVals, err = SimulateProjArgmaxEpilogueBF16(wVocabBF16, xExecBF16, evalM, evalVocab, evalH)
		} else {
			gotIDs, gotVals, err = SimulateProjTopKEpilogueBF16(wVocabBF16, xExecBF16, evalM, evalVocab, evalH, topK)
		}
		if err != nil {
			return nil, nil, 0, err
		}
		candOut = make([]float32, len(gotVals))
		for i, v := range gotVals {
			candOut[i] = DecodeBF16(EncodeBF16(v))
		}
		if len(gotIDs) > 0 {
			greedyTokenID = gotIDs[0]
		}
		return candOut, refOut, greedyTokenID, nil

	case "grouped_moe_compact", "dual_stream_moe":
		const numExperts = 4
		expertCounts := []int{evalM, 0, 0, 0}
		if evalM >= 4 {
			c0 := evalM / 2
			c2 := evalM - c0
			expertCounts = []int{c0, 0, c2, 0}
		}
		wl, err := BuildCompactMoEWorklist(expertCounts, evalInter, evalH, 4, 8, 8)
		if err != nil {
			return nil, nil, 0, err
		}
		routingWeights := make([]float32, evalM)
		for m := 0; m < evalM; m++ {
			routingWeights[m] = 1.0
		}
		expertWeightsBF16 := make([]uint16, numExperts*evalInter*evalH)
		for e := 0; e < numExperts; e++ {
			for i := 0; i < evalInter*evalH; i++ {
				vp := float32(math.Sin(float64(i+1)*0.15) * 0.24)
				expertWeightsBF16[e*evalInter*evalH+i] = EncodeBF16(vp)
			}
			setPeakRow(expertWeightsBF16[e*evalInter*evalH:(e+1)*evalInter*evalH], peakCol, evalH)
		}

		rawRef, err := SimulateGroupedMoEBalancedBF16(xNormBF16, expertWeightsBF16, routingWeights, wl)
		if err != nil {
			return nil, nil, 0, err
		}
		refOut = make([]float32, len(rawRef))
		for i, bits := range rawRef {
			refOut[i] = DecodeBF16(bits)
		}

		var rawCand []uint16
		if useMXFP8 {
			actQ, qerr := QuantizeActivationOwned(xNormBF16, DefaultMXFP8ActivationLayout(evalM, evalH, QuantRoundNearestEven))
			if qerr != nil {
				return nil, nil, 0, qerr
			}
			defer func() {
				if rerr := actQ.Release(); rerr != nil {
					retErr = errors.Join(retErr, rerr)
				}
			}()
			expWQ, qerr := QuantizeActivationOwned(expertWeightsBF16, DefaultMXFP8ActivationLayout(numExperts*evalInter, evalH, QuantRoundNearestEven))
			if qerr != nil {
				return nil, nil, 0, qerr
			}
			defer func() {
				if rerr := expWQ.Release(); rerr != nil {
					retErr = errors.Join(retErr, rerr)
				}
			}()
			rawCand, err = SimulateGroupedMoEBalancedMXFP8(actQ, expWQ.Values, expWQ.ScalesE8M0, routingWeights, wl)
			if err != nil {
				return nil, nil, 0, err
			}
		} else if useFP8PerToken {
			xQuantBF16, qerr := quantizeAndDequantizeBF16(xNormBF16, evalM, evalH, ActQuantFP8PerToken)
			if qerr != nil {
				return nil, nil, 0, qerr
			}
			rawCand, err = SimulateGroupedMoEBalancedBF16(xQuantBF16, expertWeightsBF16, routingWeights, wl)
			if err != nil {
				return nil, nil, 0, err
			}
		} else {
			rawCand, err = SimulateGroupedMoEBalancedBF16(xNormBF16, expertWeightsBF16, routingWeights, wl)
			if err != nil {
				return nil, nil, 0, err
			}
		}

		candOut = make([]float32, len(rawCand))
		for i, bits := range rawCand {
			candOut[i] = DecodeBF16(bits)
		}
		ids, terr := DeterministicTopKTieBreak(candOut[:evalInter], 1, TieBreakLowestID)
		if terr != nil {
			return nil, nil, 0, terr
		}
		return candOut, refOut, ids[0], nil

	case "gate_up_swiglu_ffn", "shared_input_gate_up_swiglu":
		wGateBF16 := make([]uint16, evalInter*evalH)
		wUpBF16 := make([]uint16, evalInter*evalH)
		for i := 0; i < evalInter*evalH; i++ {
			vg := float32(math.Sin(float64(i+1)*0.13) * 0.22)
			vu := float32(math.Cos(float64(i+2)*0.11) * 0.22)
			wGateBF16[i] = EncodeBF16(vg)
			wUpBF16[i] = EncodeBF16(vu)
		}
		setPeakRow(wGateBF16, peakCol, evalH)
		setPeakRow(wUpBF16, peakCol, evalH)

		rawRef, err := SimulateGroupedSharedGateUpSwiGLUBF16(xInBF16, wNormBF16, wGateBF16, wUpBF16, evalM, evalInter, evalH, 1e-5)
		if err != nil {
			return nil, nil, 0, err
		}
		refOut = make([]float32, len(rawRef))
		for i, bits := range rawRef {
			refOut[i] = DecodeBF16(bits)
		}

		var rawCand []uint16
		if useMXFP8 {
			actQ, qerr := QuantizeActivationOwned(xNormBF16, DefaultMXFP8ActivationLayout(evalM, evalH, QuantRoundNearestEven))
			if qerr != nil {
				return nil, nil, 0, qerr
			}
			defer func() {
				if rerr := actQ.Release(); rerr != nil {
					retErr = errors.Join(retErr, rerr)
				}
			}()
			wGateQ, qerr := QuantizeActivationOwned(wGateBF16, DefaultMXFP8ActivationLayout(evalInter, evalH, QuantRoundNearestEven))
			if qerr != nil {
				return nil, nil, 0, qerr
			}
			defer func() {
				if rerr := wGateQ.Release(); rerr != nil {
					retErr = errors.Join(retErr, rerr)
				}
			}()
			wUpQ, qerr := QuantizeActivationOwned(wUpBF16, DefaultMXFP8ActivationLayout(evalInter, evalH, QuantRoundNearestEven))
			if qerr != nil {
				return nil, nil, 0, qerr
			}
			defer func() {
				if rerr := wUpQ.Release(); rerr != nil {
					retErr = errors.Join(retErr, rerr)
				}
			}()
			rawCand, err = SimulateGroupedSharedGateUpSwiGLUMXFP8(actQ, wGateQ.Values, wGateQ.ScalesE8M0, wUpQ.Values, wUpQ.ScalesE8M0, evalInter)
			if err != nil {
				return nil, nil, 0, err
			}
		} else {
			xExec := xInBF16
			wNormExec := wNormBF16
			if useFP8PerToken {
				qBF16, qerr := quantizeAndDequantizeBF16(xNormBF16, evalM, evalH, ActQuantFP8PerToken)
				if qerr != nil {
					return nil, nil, 0, qerr
				}
				if qf == string(ActQuantFP8PerToken) || qf == "fp8_e4m3" {
					xExec = qBF16
					wNormExec = nil
				}
			}
			projs, perr := SimulateSharedInputMultiProjVec8BF16(
				xExec, wNormExec,
				[][]uint16{wGateBF16, wUpBF16},
				[]int{evalInter, evalInter},
				evalM, evalH, 1e-5,
			)
			if perr != nil {
				return nil, nil, 0, perr
			}
			if useFP8PerToken && wNormExec == nil {
				// Already normalized prior to FP8 per-token quantization; apply SwiGLU directly on small-M matmuls.
				gOut, gerr := SimulateSmallMMatMulBF16(wGateBF16, xExec, evalM, evalInter, evalH)
				if gerr != nil {
					return nil, nil, 0, gerr
				}
				uOut, uerr := SimulateSmallMMatMulBF16(wUpBF16, xExec, evalM, evalInter, evalH)
				if uerr != nil {
					return nil, nil, 0, uerr
				}
				projs = [][]uint16{gOut, uOut}
			}
			rawCand = make([]uint16, evalM*evalInter)
			for i := 0; i < evalM*evalInter; i++ {
				gTot := DecodeBF16(projs[0][i])
				uTot := DecodeBF16(projs[1][i])
				silu := gTot / float32(1.0+math.Exp(float64(-gTot)))
				rawCand[i] = EncodeBF16(silu * uTot)
			}
		}

		candOut = make([]float32, len(rawCand))
		for i, bits := range rawCand {
			candOut[i] = DecodeBF16(bits)
		}
		ids, terr := DeterministicTopKTieBreak(candOut[:evalInter], 1, TieBreakLowestID)
		if terr != nil {
			return nil, nil, 0, terr
		}
		return candOut, refOut, ids[0], nil

	default:
		wProjBF16 := make([]uint16, evalInter*evalH)
		for i := 0; i < evalInter*evalH; i++ {
			vp := float32(math.Sin(float64(i+1)*0.15) * 0.24)
			wProjBF16[i] = EncodeBF16(vp)
		}
		setPeakRow(wProjBF16, peakCol, evalH)

		rawRef, err := SimulateSmallMMatMulBF16(wProjBF16, xNormBF16, evalM, evalInter, evalH)
		if err != nil {
			return nil, nil, 0, err
		}
		refOut = make([]float32, len(rawRef))
		for i, bits := range rawRef {
			refOut[i] = DecodeBF16(bits)
		}

		var rawCand []uint16
		if useMXFP8 {
			actQ, qerr := QuantizeActivationOwned(xNormBF16, DefaultMXFP8ActivationLayout(evalM, evalH, QuantRoundNearestEven))
			if qerr != nil {
				return nil, nil, 0, qerr
			}
			defer func() {
				if rerr := actQ.Release(); rerr != nil {
					retErr = errors.Join(retErr, rerr)
				}
			}()
			wProjQ, qerr := QuantizeActivationOwned(wProjBF16, DefaultMXFP8ActivationLayout(evalInter, evalH, QuantRoundNearestEven))
			if qerr != nil {
				return nil, nil, 0, qerr
			}
			defer func() {
				if rerr := wProjQ.Release(); rerr != nil {
					retErr = errors.Join(retErr, rerr)
				}
			}()
			rawCand, err = SimulateSmallMMatMulMXFP8(wProjQ.Values, wProjQ.ScalesE8M0, actQ, evalInter)
			if err != nil {
				return nil, nil, 0, err
			}
		} else if effectiveOp == "shared_input_qkv_proj" || effectiveOp == "rmsnorm_qkv_proj" {
			if useFP8PerToken {
				qBF16, qerr := quantizeAndDequantizeBF16(xNormBF16, evalM, evalH, ActQuantFP8PerToken)
				if qerr != nil {
					return nil, nil, 0, qerr
				}
				if qf == string(ActQuantFP8PerToken) || qf == "fp8_e4m3" {
					rawCand, err = SimulateSmallMMatMulBF16(wProjBF16, qBF16, evalM, evalInter, evalH)
					if err != nil {
						return nil, nil, 0, err
					}
				}
			}
			if rawCand == nil {
				partDim := evalInter / 3
				wQ := wProjBF16[0 : partDim*evalH]
				wK := wProjBF16[partDim*evalH : 2*partDim*evalH]
				wV := wProjBF16[2*partDim*evalH : 3*partDim*evalH]
				projs, perr := SimulateSharedInputMultiProjVec8BF16(
					xInBF16, wNormBF16,
					[][]uint16{wQ, wK, wV},
					[]int{partDim, partDim, partDim},
					evalM, evalH, 1e-5,
				)
				if perr != nil {
					return nil, nil, 0, perr
				}
				rawCand = make([]uint16, evalM*evalInter)
				for m := 0; m < evalM; m++ {
					copy(rawCand[m*evalInter:m*evalInter+partDim], projs[0][m*partDim:(m+1)*partDim])
					copy(rawCand[m*evalInter+partDim:m*evalInter+2*partDim], projs[1][m*partDim:(m+1)*partDim])
					copy(rawCand[m*evalInter+2*partDim:(m+1)*evalInter], projs[2][m*partDim:(m+1)*partDim])
				}
			}
		} else if useFP8PerToken {
			qBF16, qerr := quantizeAndDequantizeBF16(xNormBF16, evalM, evalH, ActQuantFP8PerToken)
			if qerr != nil {
				return nil, nil, 0, qerr
			}
			execX := xNormBF16
			if qf == string(ActQuantFP8PerToken) || qf == "fp8_e4m3" {
				execX = qBF16
			}
			rawCand, err = SimulateSmallMMatMulBF16(wProjBF16, execX, evalM, evalInter, evalH)
			if err != nil {
				return nil, nil, 0, err
			}
		} else {
			rawCand, err = SimulateSmallMMatMulBF16(wProjBF16, xNormBF16, evalM, evalInter, evalH)
			if err != nil {
				return nil, nil, 0, err
			}
		}

		candOut = make([]float32, len(rawCand))
		for i, bits := range rawCand {
			candOut[i] = DecodeBF16(bits)
		}
		ids, terr := DeterministicTopKTieBreak(candOut[:evalInter], 1, TieBreakLowestID)
		if terr != nil {
			return nil, nil, 0, terr
		}
		return candOut, refOut, ids[0], nil
	}
}

// StatefulKernelCUDASource returns the reusable CUDA C++ source and entry
// point from cudamoe for the requested stateful matrix/epilogue kernel kind.
func StatefulKernelCUDASource(kind string) (source string, entry string, err error) {
	switch strings.ToLower(strings.TrimSpace(kind)) {
	case "shared_input_qkv_proj", "rmsnorm_qkv_proj", "shared_input_gate_up_swiglu", "gate_up_swiglu_ffn":
		src, ent := cudamoe.SharedInputMultiProjBF16Source()
		return src, ent, nil
	case "small_m_gemm_bf16", "small_m_matmul_bf16":
		src, ent := cudamoe.SmallMMatMulBF16Source()
		return src, ent, nil
	case "proj_argmax_epilogue":
		src, ent := cudamoe.ProjArgmaxEpilogueBF16Source()
		return src, ent, nil
	case "proj_topk_epilogue":
		src, ent := cudamoe.ProjTopKEpilogueBF16Source()
		return src, ent, nil
	default:
		return "", "", fmt.Errorf("stateful kernel cuda source: unsupported kind %q", kind)
	}
}

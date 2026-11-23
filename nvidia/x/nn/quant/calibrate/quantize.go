// SPDX-License-Identifier: Apache-2.0

package calibrate

import (
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nn/quant"
)

// Method selects the post-training quantization calibration algorithm.
type Method string

const (
	// MethodAbsMax uses per-block or per-group maximum absolute scaling.
	MethodAbsMax Method = "absmax"
	// MethodMSE applies Four-Over-Six (4/6) and clip-ratio grid search to
	// minimize per-block quantization error.
	MethodMSE Method = "mse"
	// MethodAWQ searches per-channel scaling s_j = rms(x_j)^alpha over
	// alpha in [0, 1] to minimize activation-weighted output error.
	MethodAWQ Method = "awq"
	// MethodSmoothQuant migrates activation outliers into weights using
	// s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha).
	MethodSmoothQuant Method = "smoothquant"
)

// Valid reports whether m is a supported calibration method.
func (m Method) Valid() bool {
	switch m {
	case MethodAbsMax, MethodMSE, MethodAWQ, MethodSmoothQuant:
		return true
	}
	return false
}

// ParseMethod parses a calibration method name (case-insensitive).
func ParseMethod(s string) (Method, error) {
	m := Method(strings.ToLower(strings.TrimSpace(s)))
	if !m.Valid() {
		return "", fmt.Errorf("calibrate: unknown method %q (want absmax, mse, awq, or smoothquant)", s)
	}
	return m, nil
}

// Format selects the quantized weight representation.
type Format string

const (
	// FormatNVFP4 encodes weights as two-level NVFP4 (E2M1 nibbles, unsigned
	// FP8 E4M3 scale per 16 elements, and an FP32 tensor scale).
	FormatNVFP4 Format = "nvfp4"
	// FormatINT4 encodes weights as symmetric group-wise signed 4-bit integers
	// in [-7, +7] with per-group FP32 scales.
	FormatINT4 Format = "int4"
)

// Valid reports whether f is a supported quantized weight format.
func (f Format) Valid() bool {
	return f == FormatNVFP4 || f == FormatINT4
}

// ParseFormat parses a quantized format name (case-insensitive).
func ParseFormat(s string) (Format, error) {
	f := Format(strings.ToLower(strings.TrimSpace(s)))
	if !f.Valid() {
		return "", fmt.Errorf("calibrate: unknown format %q (want nvfp4 or int4)", s)
	}
	return f, nil
}

const (
	nvfp4E2M1Max       = 6.0
	nvfp4FourOverSix   = 4.0
	nvfp4E4M3Max       = 448.0
	int4MaxMag         = 7.0
	defaultGridSteps   = 20
	defaultSmoothAlpha = 0.5
	defaultINT4Group   = 32
)

// Config configures [CalibrateLinear].
type Config struct {
	// Method selects the calibration algorithm. Empty defaults to [MethodAbsMax].
	Method Method

	// Format selects the quantized weight format. Empty defaults to [FormatNVFP4].
	Format Format

	// GroupSize sets the per-group scale width for [FormatINT4]. When zero,
	// CalibrateLinear uses 32 if inFeatures is divisible by 32, otherwise 16.
	// Ignored for [FormatNVFP4], which always uses 16-element blocks.
	GroupSize int

	// RequireMMAAlign requires inFeatures to be a multiple of 64 (the K tile
	// of Blackwell m16n8k64 NVFP4 MMA and [ckpt.ReadNVFP4Linear]).
	RequireMMAAlign bool

	// GridSteps sets the number of grid-search steps for [MethodMSE] clip
	// ratios and [MethodAWQ] alpha search. Non-positive defaults to 20.
	GridSteps int

	// SmoothAlpha sets the migration exponent alpha in [0, 1] for
	// [MethodSmoothQuant]. Zero defaults to 0.5.
	SmoothAlpha float64

	// QuantizeActs makes [CalibratedLinear.Forward] quantize activations after
	// applying InputScale (W4A4 simulation).
	QuantizeActs bool
}

// INT4Weight holds a linear-layer weight quantized to symmetric group-wise
// signed 4-bit integers in [-7, +7]. Packed stores two 4-bit two's-complement
// nibbles per byte, low nibble first (even column in bits 0..3, odd column in
// bits 4..7). Scales holds one FP32 scale per GroupSize contiguous elements.
type INT4Weight struct {
	Rows      int
	Cols      int
	GroupSize int
	Packed    []byte
	Scales    []float32
}

func (q *INT4Weight) check() error {
	if q == nil {
		return errors.New("calibrate: nil INT4Weight")
	}
	if q.Rows <= 0 || q.Cols <= 0 || q.GroupSize <= 0 || q.GroupSize%2 != 0 || q.Cols%q.GroupSize != 0 {
		return fmt.Errorf("calibrate: invalid INT4 weight shape %d x %d (group_size=%d)", q.Rows, q.Cols, q.GroupSize)
	}
	if want := q.Rows * q.Cols / 2; len(q.Packed) != want {
		return fmt.Errorf("calibrate: INT4 Packed has %d bytes, want %d", len(q.Packed), want)
	}
	if want := q.Rows * (q.Cols / q.GroupSize); len(q.Scales) != want {
		return fmt.Errorf("calibrate: INT4 Scales has %d elements, want %d", len(q.Scales), want)
	}
	return nil
}

// Dequantize unpacks q into a row-major [Rows, Cols] float32 weight matrix.
func (q *INT4Weight) Dequantize() ([]float32, error) {
	if err := q.check(); err != nil {
		return nil, err
	}
	out := make([]float32, q.Rows*q.Cols)
	halfGroup := q.GroupSize / 2
	for g, scale := range q.Scales {
		if f := float64(scale); math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("calibrate: INT4 Scales[%d] is %v: must be finite", g, scale)
		}
		pBase := g * halfGroup
		dBase := g * q.GroupSize
		for i := range halfGroup {
			b := q.Packed[pBase+i]
			v0 := float32(int8(b<<4) >> 4)
			v1 := float32(int8(b) >> 4)
			out[dBase+2*i] = v0 * scale
			out[dBase+2*i+1] = v1 * scale
		}
	}
	return out, nil
}

// GEMV computes y = W x for the dequantized INT4 weight W, accumulating in
// float64.
func (q *INT4Weight) GEMV(x []float32) ([]float32, error) {
	if err := q.check(); err != nil {
		return nil, err
	}
	if len(x) != q.Cols {
		return nil, fmt.Errorf("calibrate: x has %d elements, want %d", len(x), q.Cols)
	}
	for i, v := range x {
		if f := float64(v); math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("calibrate: x[%d] is %v: must be finite", i, v)
		}
	}
	return q.gemvChecked(x)
}

func (q *INT4Weight) gemvChecked(x []float32) ([]float32, error) {
	y := make([]float32, q.Rows)
	groupsPerRow := q.Cols / q.GroupSize
	halfGroup := q.GroupSize / 2
	for r := range q.Rows {
		var acc float64
		gBase := r * groupsPerRow
		for gr := range groupsPerRow {
			g := gBase + gr
			scale := q.Scales[g]
			if f := float64(scale); math.IsNaN(f) || math.IsInf(f, 0) {
				return nil, fmt.Errorf("calibrate: INT4 Scales[%d] is %v: must be finite", g, scale)
			}
			pBase := g * halfGroup
			cBase := gr * q.GroupSize
			for i := range halfGroup {
				b := q.Packed[pBase+i]
				w0 := float32(int8(b<<4)>>4) * scale
				w1 := float32(int8(b)>>4) * scale
				acc += float64(w0) * float64(x[cBase+2*i])
				acc += float64(w1) * float64(x[cBase+2*i+1])
			}
		}
		y[r] = float32(acc)
	}
	return y, nil
}

// CalibratedLinear holds a calibrated quantized linear layer together with its
// channel scaling, accuracy diagnostics, and byte accounting.
type CalibratedLinear struct {
	Method             Method
	Format             Format
	OutFeatures        int
	InFeatures         int
	InputScale         []float32          // optional per-channel s_j (len == InFeatures) for AWQ/SmoothQuant
	ActGlobalScale     float32            // static global activation scale (> 0) for ModelOpt export
	NVFP4              *quant.NVFP4Weight // non-nil when Format == FormatNVFP4
	INT4               *INT4Weight        // non-nil when Format == FormatINT4
	Alpha              float64            // chosen alpha for AWQ or SmoothQuant
	QuantizeActs       bool               // whether Forward quantizes activations (W4A4)
	ReconstructionRMSE float64            // RMSE(W, W_eff) in original weight space
	WeightedOutputRMSE float64            // RMSE(W X, Q(W) X) over sampleActivations or stats surrogate
	BaseBF16Bytes      int64              // OutFeatures * InFeatures * 2
	QuantPayloadBytes  int64              // packed 4-bit weight bytes
	QuantScaleBytes    int64              // scale storage bytes (block/group + tensor scales)
	CompressionRatio   float64            // BaseBF16Bytes / (QuantPayloadBytes + QuantScaleBytes)
}

// CalibrateLinear calibrates a row-major [outFeatures, inFeatures] float32
// weight matrix into NVFP4 or INT4 using the configured method.
//
// inFeatures must be a positive multiple of 16 (and a multiple of 64 when
// cfg.RequireMMAAlign is set). [MethodAWQ] and [MethodSmoothQuant] require
// non-nil stats with at least one observed sample. sampleActivations is an
// optional row-major [batch, inFeatures] activation matrix used by [MethodAWQ]
// for exact output-error grid search and to measure WeightedOutputRMSE.
func CalibrateLinear(weights []float32, outFeatures, inFeatures int, stats *ActStats, sampleActivations []float32, cfg Config) (*CalibratedLinear, error) {
	if outFeatures <= 0 {
		return nil, fmt.Errorf("calibrate: outFeatures (%d) must be positive", outFeatures)
	}
	if inFeatures <= 0 {
		return nil, fmt.Errorf("calibrate: inFeatures (%d) must be positive", inFeatures)
	}
	if inFeatures%quant.NVFP4BlockElements != 0 {
		return nil, fmt.Errorf("calibrate: inFeatures (%d) must be a multiple of %d", inFeatures, quant.NVFP4BlockElements)
	}
	if cfg.RequireMMAAlign && inFeatures%64 != 0 {
		return nil, fmt.Errorf("calibrate: inFeatures (%d) must be a multiple of 64 for NVFP4 MMA alignment", inFeatures)
	}
	if len(weights) != outFeatures*inFeatures {
		return nil, fmt.Errorf("calibrate: weights length (%d) does not match %d x %d", len(weights), outFeatures, inFeatures)
	}
	for i, v := range weights {
		if f := float64(v); math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("calibrate: weights[%d] is %v: non-finite values are not allowed", i, v)
		}
	}

	method := cfg.Method
	if method == "" {
		method = MethodAbsMax
	}
	if !method.Valid() {
		return nil, fmt.Errorf("calibrate: unknown method %q", method)
	}
	format := cfg.Format
	if format == "" {
		format = FormatNVFP4
	}
	if !format.Valid() {
		return nil, fmt.Errorf("calibrate: unknown format %q", format)
	}

	groupSize := cfg.GroupSize
	if format == FormatNVFP4 {
		groupSize = quant.NVFP4BlockElements
	} else {
		if groupSize == 0 {
			if inFeatures%defaultINT4Group == 0 {
				groupSize = defaultINT4Group
			} else {
				groupSize = quant.NVFP4BlockElements
			}
		}
		if groupSize <= 0 || groupSize%quant.NVFP4BlockElements != 0 || inFeatures%groupSize != 0 {
			return nil, fmt.Errorf("calibrate: INT4 GroupSize (%d) must be a positive multiple of %d dividing inFeatures (%d)", groupSize, quant.NVFP4BlockElements, inFeatures)
		}
	}

	gridSteps := cfg.GridSteps
	if gridSteps <= 0 {
		gridSteps = defaultGridSteps
	}
	if math.IsNaN(cfg.SmoothAlpha) || math.IsInf(cfg.SmoothAlpha, 0) || cfg.SmoothAlpha < 0 || cfg.SmoothAlpha > 1 {
		return nil, fmt.Errorf("calibrate: SmoothAlpha (%v) must lie in [0, 1]", cfg.SmoothAlpha)
	}

	if stats != nil {
		if stats.InFeatures() != inFeatures {
			return nil, fmt.Errorf("calibrate: ActStats inFeatures (%d) does not match layer inFeatures (%d)", stats.InFeatures(), inFeatures)
		}
	}
	if method == MethodAWQ || method == MethodSmoothQuant {
		if stats == nil || stats.Samples() == 0 {
			return nil, fmt.Errorf("calibrate: method %s requires non-empty ActStats", method)
		}
	}

	if len(sampleActivations) > 0 {
		if len(sampleActivations)%inFeatures != 0 {
			return nil, fmt.Errorf("calibrate: sampleActivations length (%d) is not a multiple of inFeatures (%d)", len(sampleActivations), inFeatures)
		}
		for i, v := range sampleActivations {
			if f := float64(v); math.IsNaN(f) || math.IsInf(f, 0) {
				return nil, fmt.Errorf("calibrate: sampleActivations[%d] is %v: non-finite values are not allowed", i, v)
			}
		}
	}

	cl := &CalibratedLinear{
		Method:       method,
		Format:       format,
		OutFeatures:  outFeatures,
		InFeatures:   inFeatures,
		QuantizeActs: cfg.QuantizeActs,
	}

	var meanSq []float64
	if stats != nil && stats.Samples() > 0 {
		meanSq = stats.MeanSq()
	}

	switch method {
	case MethodAbsMax:
		if format == FormatNVFP4 {
			cl.NVFP4 = quantizeNVFP4AbsMax(weights, outFeatures, inFeatures)
		} else {
			cl.INT4 = quantizeINT4AbsMax(weights, outFeatures, inFeatures, groupSize)
		}
	case MethodMSE:
		if format == FormatNVFP4 {
			cl.NVFP4 = quantizeNVFP4MSE(weights, outFeatures, inFeatures, meanSq, gridSteps)
		} else {
			cl.INT4 = quantizeINT4MSE(weights, outFeatures, inFeatures, groupSize, meanSq, gridSteps)
		}
	case MethodAWQ:
		if err := calibrateAWQ(cl, weights, stats, sampleActivations, groupSize, gridSteps); err != nil {
			return nil, err
		}
	case MethodSmoothQuant:
		alpha := cfg.SmoothAlpha
		if alpha == 0 {
			alpha = defaultSmoothAlpha
		}
		calibrateSmoothQuant(cl, weights, stats, groupSize, alpha)
	}

	cl.ActGlobalScale = computeActGlobalScale(stats, sampleActivations, cl.InputScale)
	cl.BaseBF16Bytes = int64(outFeatures) * int64(inFeatures) * 2
	if format == FormatNVFP4 {
		cl.QuantPayloadBytes = int64(len(cl.NVFP4.Packed))
		cl.QuantScaleBytes = int64(len(cl.NVFP4.Scales)) + 4
	} else {
		cl.QuantPayloadBytes = int64(len(cl.INT4.Packed))
		cl.QuantScaleBytes = int64(len(cl.INT4.Scales)) * 4
	}
	totalQuant := cl.QuantPayloadBytes + cl.QuantScaleBytes
	if totalQuant > 0 {
		cl.CompressionRatio = float64(cl.BaseBF16Bytes) / float64(totalQuant)
	}

	eff, err := cl.EffectiveWeights()
	if err != nil {
		return nil, err
	}
	cl.ReconstructionRMSE = rmseFloat32(weights, eff)
	wRMSE, err := computeWeightedOutputRMSE(weights, eff, cl, stats, sampleActivations)
	if err != nil {
		return nil, err
	}
	cl.WeightedOutputRMSE = wRMSE
	return cl, nil
}

// EffectiveWeights returns the dequantized [OutFeatures, InFeatures] weight
// matrix folded back into the original (unscaled) input coordinate system.
func (cl *CalibratedLinear) EffectiveWeights() ([]float32, error) {
	if cl == nil {
		return nil, errors.New("calibrate: nil CalibratedLinear")
	}
	var w []float32
	var err error
	switch cl.Format {
	case FormatNVFP4:
		w, err = dequantizeNVFP4(cl.NVFP4)
	case FormatINT4:
		w, err = cl.INT4.Dequantize()
	default:
		return nil, fmt.Errorf("calibrate: unsupported format %q", cl.Format)
	}
	if err != nil {
		return nil, err
	}
	if len(cl.InputScale) == 0 {
		return w, nil
	}
	if len(cl.InputScale) != cl.InFeatures {
		return nil, fmt.Errorf("calibrate: InputScale length (%d) != InFeatures (%d)", len(cl.InputScale), cl.InFeatures)
	}
	for r := range cl.OutFeatures {
		row := w[r*cl.InFeatures : (r+1)*cl.InFeatures]
		for c, s := range cl.InputScale {
			row[c] /= s
		}
	}
	return w, nil
}

// Forward computes y = Q(W * diag(s)) * Q_act(diag(s^-1) * x) for a single
// input vector x of length InFeatures, accumulating dot products in float64.
// When QuantizeActs is false, activations remain in float32 (W4A16).
func (cl *CalibratedLinear) Forward(x []float32) ([]float32, error) {
	if cl == nil {
		return nil, errors.New("calibrate: nil CalibratedLinear")
	}
	if len(x) != cl.InFeatures {
		return nil, fmt.Errorf("calibrate: x length (%d) != InFeatures (%d)", len(x), cl.InFeatures)
	}
	for i, v := range x {
		if f := float64(v); math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("calibrate: x[%d] is %v: must be finite", i, v)
		}
	}
	xIn := x
	if len(cl.InputScale) > 0 {
		if len(cl.InputScale) != cl.InFeatures {
			return nil, fmt.Errorf("calibrate: InputScale length (%d) != InFeatures (%d)", len(cl.InputScale), cl.InFeatures)
		}
		xIn = make([]float32, cl.InFeatures)
		for c, s := range cl.InputScale {
			xIn[c] = x[c] / s
		}
	}
	if cl.QuantizeActs {
		var err error
		xIn, err = cl.quantizeActivation(xIn)
		if err != nil {
			return nil, err
		}
	}
	switch cl.Format {
	case FormatNVFP4:
		return gemvNVFP4(cl.NVFP4, xIn)
	case FormatINT4:
		if err := cl.INT4.check(); err != nil {
			return nil, err
		}
		return cl.INT4.gemvChecked(xIn)
	default:
		return nil, fmt.Errorf("calibrate: unsupported format %q", cl.Format)
	}
}

// ForwardBatch evaluates [CalibratedLinear.Forward] on every row of a flat
// row-major [batch, InFeatures] slice, returning [batch, OutFeatures].
func (cl *CalibratedLinear) ForwardBatch(xs []float32) ([]float32, error) {
	if cl == nil {
		return nil, errors.New("calibrate: nil CalibratedLinear")
	}
	if len(xs) == 0 || len(xs)%cl.InFeatures != 0 {
		return nil, fmt.Errorf("calibrate: xs length (%d) must be a positive multiple of InFeatures (%d)", len(xs), cl.InFeatures)
	}
	for i, v := range xs {
		if f := float64(v); math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("calibrate: xs[%d] is %v: must be finite", i, v)
		}
	}
	if len(cl.InputScale) > 0 && len(cl.InputScale) != cl.InFeatures {
		return nil, fmt.Errorf("calibrate: InputScale length (%d) != InFeatures (%d)", len(cl.InputScale), cl.InFeatures)
	}
	var w []float32
	var err error
	batch := len(xs) / cl.InFeatures
	// Dequantize once across the batch when batch > 1 to amortize nibble decoding.
	if batch > 1 {
		switch cl.Format {
		case FormatNVFP4:
			w, err = dequantizeNVFP4(cl.NVFP4)
		case FormatINT4:
			w, err = cl.INT4.Dequantize()
		default:
			return nil, fmt.Errorf("calibrate: unsupported format %q", cl.Format)
		}
		if err != nil {
			return nil, err
		}
	}
	out := make([]float32, batch*cl.OutFeatures)
	buf := make([]float32, cl.InFeatures)
	for b := range batch {
		xRow := xs[b*cl.InFeatures : (b+1)*cl.InFeatures]
		xIn := xRow
		if len(cl.InputScale) > 0 {
			for c, s := range cl.InputScale {
				buf[c] = xRow[c] / s
			}
			xIn = buf
		}
		if cl.QuantizeActs {
			xIn, err = cl.quantizeActivation(xIn)
			if err != nil {
				return nil, err
			}
		}
		var y []float32
		if w != nil {
			y = matvecFloat64(w, xIn, cl.OutFeatures, cl.InFeatures)
		} else if cl.Format == FormatNVFP4 {
			y, err = gemvNVFP4(cl.NVFP4, xIn)
		} else if cl.Format == FormatINT4 {
			if err = cl.INT4.check(); err == nil {
				y, err = cl.INT4.gemvChecked(xIn)
			}
		} else {
			err = fmt.Errorf("calibrate: unsupported format %q", cl.Format)
		}
		if err != nil {
			return nil, err
		}
		copy(out[b*cl.OutFeatures:], y)
	}
	return out, nil
}

func gemvNVFP4(q *quant.NVFP4Weight, x []float32) ([]float32, error) {
	if q == nil {
		return nil, errors.New("calibrate: nil NVFP4Weight")
	}
	if q.Rows <= 0 || q.Cols <= 0 || q.Cols%quant.NVFP4BlockElements != 0 {
		return nil, fmt.Errorf("calibrate: invalid NVFP4 weight shape %d x %d", q.Rows, q.Cols)
	}
	if want := q.Rows * q.Cols / 2; len(q.Packed) != want {
		return nil, fmt.Errorf("calibrate: NVFP4 Packed has %d bytes, want %d", len(q.Packed), want)
	}
	blocksPerRow := q.Cols / quant.NVFP4BlockElements
	if want := q.Rows * blocksPerRow; len(q.Scales) != want {
		return nil, fmt.Errorf("calibrate: NVFP4 Scales has %d bytes, want %d", len(q.Scales), want)
	}
	y := make([]float32, q.Rows)
	for r := range q.Rows {
		var acc float64
		bBase := r * blocksPerRow
		for br := range blocksPerRow {
			b := bBase + br
			code := q.Scales[b]
			if code&0x7f == 0x7f {
				return nil, fmt.Errorf("calibrate: NVFP4 block %d has NaN E4M3 scale %#02x", b, code)
			}
			if code&0x80 != 0 && code != 0x80 {
				return nil, fmt.Errorf("calibrate: NVFP4 block %d has negative E4M3 scale %#02x", b, code)
			}
			var bScale float32
			if code != 0x80 {
				bScale = cuda.E4M3frombits(code)
			}
			pBase := b * quant.NVFP4PackedBytes
			cBase := br * quant.NVFP4BlockElements
			for i := range quant.NVFP4PackedBytes {
				pb := q.Packed[pBase+i]
				w0 := (quant.E2M1Table[pb&0x0F] * bScale) * q.TensorScale
				w1 := (quant.E2M1Table[(pb>>4)&0x0F] * bScale) * q.TensorScale
				acc += float64(w0) * float64(x[cBase+2*i])
				acc += float64(w1) * float64(x[cBase+2*i+1])
			}
		}
		y[r] = float32(acc)
	}
	return y, nil
}

func (cl *CalibratedLinear) quantizeActivation(x []float32) ([]float32, error) {
	switch cl.Format {
	case FormatNVFP4:
		packed, scales, err := quant.PackE2M1WithE4M3Scale(x)
		if err != nil {
			return nil, fmt.Errorf("calibrate: quantize NVFP4 activations: %w", err)
		}
		return quant.UnpackE2M1WithE4M3Scale(packed, scales, len(x))
	case FormatINT4:
		groupSize := quant.NVFP4BlockElements
		if cl.INT4 != nil && cl.INT4.GroupSize > 0 {
			groupSize = cl.INT4.GroupSize
		}
		qx := quantizeINT4AbsMax(x, 1, len(x), groupSize)
		return qx.Dequantize()
	default:
		return nil, fmt.Errorf("calibrate: unsupported format %q", cl.Format)
	}
}

func dequantizeNVFP4(q *quant.NVFP4Weight) ([]float32, error) {
	if q == nil {
		return nil, errors.New("calibrate: nil NVFP4Weight")
	}
	if q.Rows <= 0 || q.Cols <= 0 || q.Cols%quant.NVFP4BlockElements != 0 {
		return nil, fmt.Errorf("calibrate: invalid NVFP4 weight shape %d x %d", q.Rows, q.Cols)
	}
	out, err := quant.UnpackE2M1WithE4M3Scale(q.Packed, q.Scales, q.Rows*q.Cols)
	if err != nil {
		return nil, fmt.Errorf("calibrate: dequantize NVFP4: %w", err)
	}
	for i := range out {
		out[i] *= q.TensorScale
	}
	return out, nil
}

func encodeE4M3Scale(scale float32) uint8 {
	if scale <= 0 {
		return 0x00
	}
	b := cuda.E4M3bits(scale)
	if b == 0x00 {
		return 0x01
	}
	return b
}

func quantizeNVFP4AbsMax(w []float32, rows, cols int) *quant.NVFP4Weight {
	q := &quant.NVFP4Weight{
		Rows:        rows,
		Cols:        cols,
		Packed:      make([]byte, rows*cols/2),
		Scales:      make([]uint8, rows*cols/quant.NVFP4BlockElements),
		TensorScale: 1.0,
	}
	var amax float32
	for _, v := range w {
		if a := float32(math.Abs(float64(v))); a > amax {
			amax = a
		}
	}
	if amax == 0 {
		return q
	}
	q.TensorScale = amax / (nvfp4E2M1Max * nvfp4E4M3Max)
	for b := range q.Scales {
		block := w[b*quant.NVFP4BlockElements : (b+1)*quant.NVFP4BlockElements]
		var bmax float32
		for _, v := range block {
			if a := float32(math.Abs(float64(v))); a > bmax {
				bmax = a
			}
		}
		if bmax == 0 {
			continue
		}
		code := encodeE4M3Scale(bmax / (nvfp4E2M1Max * q.TensorScale))
		q.Scales[b] = code
		s := cuda.E4M3frombits(code) * q.TensorScale
		packNVFP4Block(q.Packed[b*quant.NVFP4PackedBytes:], block, s)
	}
	return q
}

func quantizeNVFP4MSE(w []float32, rows, cols int, channelWeights []float64, gridSteps int) *quant.NVFP4Weight {
	q := &quant.NVFP4Weight{
		Rows:        rows,
		Cols:        cols,
		Packed:      make([]byte, rows*cols/2),
		Scales:      make([]uint8, rows*cols/quant.NVFP4BlockElements),
		TensorScale: 1.0,
	}
	var amax float32
	for _, v := range w {
		if a := float32(math.Abs(float64(v))); a > amax {
			amax = a
		}
	}
	if amax == 0 {
		return q
	}
	q.TensorScale = amax / (nvfp4E2M1Max * nvfp4E4M3Max)
	blocksPerRow := cols / quant.NVFP4BlockElements

	for b := range q.Scales {
		block := w[b*quant.NVFP4BlockElements : (b+1)*quant.NVFP4BlockElements]
		var bmax float32
		for _, v := range block {
			if a := float32(math.Abs(float64(v))); a > bmax {
				bmax = a
			}
		}
		if bmax == 0 {
			continue
		}
		col0 := (b % blocksPerRow) * quant.NVFP4BlockElements
		var weightsSlice []float64
		if len(channelWeights) == cols {
			weightsSlice = channelWeights[col0 : col0+quant.NVFP4BlockElements]
		}

		// Candidate 0 is exact AbsMax, so MSE never degrades relative to AbsMax.
		absMaxCode := encodeE4M3Scale(bmax / (nvfp4E2M1Max * q.TensorScale))
		bestCode := absMaxCode
		bestErr := nvfp4BlockError(block, cuda.E4M3frombits(bestCode)*q.TensorScale, weightsSlice)

		var tested [128]bool
		tested[bestCode&0x7f] = true
		tryCode := func(code uint8) {
			if code == 0 || code >= 0x7f {
				return
			}
			if tested[code] {
				return
			}
			tested[code] = true
			err := nvfp4BlockError(block, cuda.E4M3frombits(code)*q.TensorScale, weightsSlice)
			if err < bestErr {
				bestErr = err
				bestCode = code
			}
		}

		// Four-Over-Six (scale max to 4.0 instead of 6.0) plus clip-ratio grid search.
		tryCode(encodeE4M3Scale(bmax / (nvfp4FourOverSix * q.TensorScale)))
		for step := 1; step <= gridSteps; step++ {
			ratio := float32(0.5 + 0.5*float64(step)/float64(gridSteps))
			tryCode(encodeE4M3Scale((ratio * bmax) / (nvfp4E2M1Max * q.TensorScale)))
			tryCode(encodeE4M3Scale((ratio * bmax) / (nvfp4FourOverSix * q.TensorScale)))
		}
		// Local refinement on discrete E4M3 neighbor codes around the best code.
		center := int(bestCode)
		for delta := -2; delta <= 2; delta++ {
			c := center + delta
			if c >= 1 && c <= 0x7e {
				tryCode(uint8(c))
			}
		}

		q.Scales[b] = bestCode
		s := cuda.E4M3frombits(bestCode) * q.TensorScale
		packNVFP4Block(q.Packed[b*quant.NVFP4PackedBytes:], block, s)
	}
	return q
}

func nvfp4BlockError(block []float32, scale float32, weights []float64) float64 {
	inv := float32(1.0) / scale
	var sse float64
	for i, v := range block {
		q := quant.E2M1Table[cuda.E2M1bits(v*inv)] * scale
		d := float64(v) - float64(q)
		wt := 1.0
		if weights != nil {
			wt = weights[i]
		}
		sse += wt * d * d
	}
	return sse
}

func packNVFP4Block(dst []byte, block []float32, scale float32) {
	inv := float32(1.0) / scale
	for i := 0; i < quant.NVFP4BlockElements; i += 2 {
		n0 := cuda.E2M1bits(block[i] * inv)
		n1 := cuda.E2M1bits(block[i+1] * inv)
		dst[i/2] = n0 | (n1 << 4)
	}
}

func quantizeINT4AbsMax(w []float32, rows, cols, groupSize int) *INT4Weight {
	numGroups := rows * (cols / groupSize)
	q := &INT4Weight{
		Rows:      rows,
		Cols:      cols,
		GroupSize: groupSize,
		Packed:    make([]byte, rows*cols/2),
		Scales:    make([]float32, numGroups),
	}
	halfGroup := groupSize / 2
	for g := range numGroups {
		grp := w[g*groupSize : (g+1)*groupSize]
		var gmax float32
		for _, v := range grp {
			if a := float32(math.Abs(float64(v))); a > gmax {
				gmax = a
			}
		}
		if gmax == 0 {
			continue
		}
		scale := gmax / int4MaxMag
		q.Scales[g] = scale
		packINT4Group(q.Packed[g*halfGroup:], grp, scale)
	}
	return q
}

func quantizeINT4MSE(w []float32, rows, cols, groupSize int, channelWeights []float64, gridSteps int) *INT4Weight {
	numGroups := rows * (cols / groupSize)
	groupsPerRow := cols / groupSize
	q := &INT4Weight{
		Rows:      rows,
		Cols:      cols,
		GroupSize: groupSize,
		Packed:    make([]byte, rows*cols/2),
		Scales:    make([]float32, numGroups),
	}
	halfGroup := groupSize / 2
	for g := range numGroups {
		grp := w[g*groupSize : (g+1)*groupSize]
		var gmax float32
		for _, v := range grp {
			if a := float32(math.Abs(float64(v))); a > gmax {
				gmax = a
			}
		}
		if gmax == 0 {
			continue
		}
		col0 := (g % groupsPerRow) * groupSize
		var weightsSlice []float64
		if len(channelWeights) == cols {
			weightsSlice = channelWeights[col0 : col0+groupSize]
		}
		bestScale := gmax / int4MaxMag
		bestErr := int4GroupError(grp, bestScale, weightsSlice)
		for step := 1; step < gridSteps; step++ {
			ratio := float32(0.5 + 0.5*float64(step)/float64(gridSteps))
			cand := (ratio * gmax) / int4MaxMag
			if cand <= 0 {
				continue
			}
			err := int4GroupError(grp, cand, weightsSlice)
			if err < bestErr {
				bestErr = err
				bestScale = cand
			}
		}
		q.Scales[g] = bestScale
		packINT4Group(q.Packed[g*halfGroup:], grp, bestScale)
	}
	return q
}

func roundINT4(v float32) int8 {
	r := math.RoundToEven(float64(v))
	if r > int4MaxMag {
		return int8(int4MaxMag)
	}
	if r < -int4MaxMag {
		return -int8(int4MaxMag)
	}
	return int8(r)
}

func int4GroupError(grp []float32, scale float32, weights []float64) float64 {
	inv := float32(1.0) / scale
	var sse float64
	for i, v := range grp {
		q := float32(roundINT4(v*inv)) * scale
		d := float64(v) - float64(q)
		wt := 1.0
		if weights != nil {
			wt = weights[i]
		}
		sse += wt * d * d
	}
	return sse
}

func packINT4Group(dst []byte, grp []float32, scale float32) {
	inv := float32(1.0) / scale
	for i := 0; i < len(grp); i += 2 {
		n0 := uint8(roundINT4(grp[i]*inv)) & 0x0F
		n1 := uint8(roundINT4(grp[i+1]*inv)) & 0x0F
		dst[i/2] = n0 | (n1 << 4)
	}
}

func calibrateAWQ(cl *CalibratedLinear, weights []float32, stats *ActStats, sampleActivations []float32, groupSize, gridSteps int) error {
	rms := stats.RMS()
	meanSq := stats.MeanSq()
	xNorm := normalizePositiveScales(rms)

	var refOut []float32
	if len(sampleActivations) > 0 {
		batch := len(sampleActivations) / cl.InFeatures
		refOut = make([]float32, batch*cl.OutFeatures)
		for b := range batch {
			x := sampleActivations[b*cl.InFeatures : (b+1)*cl.InFeatures]
			copy(refOut[b*cl.OutFeatures:], matvecFloat64(weights, x, cl.OutFeatures, cl.InFeatures))
		}
	}

	scaledW := make([]float32, len(weights))
	scales := make([]float32, cl.InFeatures)

	bestErr := math.Inf(1)
	var bestAlpha float64
	var bestScales []float32
	var bestNVFP4 *quant.NVFP4Weight
	var bestINT4 *INT4Weight

	for step := 0; step <= gridSteps; step++ {
		alpha := float64(step) / float64(gridSteps)
		var candScales []float32
		if step == 0 {
			copy(scaledW, weights)
		} else {
			for c, xn := range xNorm {
				s := clampScale(math.Pow(xn, alpha))
				scales[c] = float32(s)
			}
			for r := range cl.OutFeatures {
				srcRow := weights[r*cl.InFeatures : (r+1)*cl.InFeatures]
				dstRow := scaledW[r*cl.InFeatures : (r+1)*cl.InFeatures]
				for c, v := range srcRow {
					dstRow[c] = v * scales[c]
				}
			}
			candScales = scales
		}

		cand := &CalibratedLinear{
			Method:       MethodAWQ,
			Format:       cl.Format,
			OutFeatures:  cl.OutFeatures,
			InFeatures:   cl.InFeatures,
			InputScale:   candScales,
			QuantizeActs: cl.QuantizeActs,
		}
		if cl.Format == FormatNVFP4 {
			cand.NVFP4 = quantizeNVFP4AbsMax(scaledW, cl.OutFeatures, cl.InFeatures)
		} else {
			cand.INT4 = quantizeINT4AbsMax(scaledW, cl.OutFeatures, cl.InFeatures, groupSize)
		}

		var loss float64
		if len(sampleActivations) > 0 {
			gotOut, err := cand.ForwardBatch(sampleActivations)
			if err != nil {
				return err
			}
			loss = sseFloat32(refOut, gotOut)
		} else {
			eff, err := cand.EffectiveWeights()
			if err != nil {
				return err
			}
			loss = weightedWeightSSE(weights, eff, cl.OutFeatures, cl.InFeatures, meanSq)
		}

		if loss < bestErr {
			bestErr = loss
			bestAlpha = alpha
			if candScales != nil {
				bestScales = make([]float32, len(candScales))
				copy(bestScales, candScales)
			} else {
				bestScales = nil
			}
			bestNVFP4 = cand.NVFP4
			bestINT4 = cand.INT4
		}
	}

	cl.Alpha = bestAlpha
	cl.InputScale = bestScales
	cl.NVFP4 = bestNVFP4
	cl.INT4 = bestINT4
	return nil
}

func calibrateSmoothQuant(cl *CalibratedLinear, weights []float32, stats *ActStats, groupSize int, alpha float64) {
	actMax := stats.MaxAbs()
	wMax := make([]float64, cl.InFeatures)
	for r := range cl.OutFeatures {
		row := weights[r*cl.InFeatures : (r+1)*cl.InFeatures]
		for c, v := range row {
			if a := math.Abs(float64(v)); a > wMax[c] {
				wMax[c] = a
			}
		}
	}

	const eps = 1e-5
	raw := make([]float64, cl.InFeatures)
	var logSum float64
	for c := range cl.InFeatures {
		a := max(actMax[c], eps)
		w := max(wMax[c], eps)
		s := math.Pow(a, alpha) / math.Pow(w, 1.0-alpha)
		raw[c] = s
		logSum += math.Log(s)
	}
	geoMean := math.Exp(logSum / float64(cl.InFeatures))
	if geoMean <= 0 || math.IsNaN(geoMean) || math.IsInf(geoMean, 0) {
		geoMean = 1.0
	}

	scales := make([]float32, cl.InFeatures)
	scaledW := make([]float32, len(weights))
	for c, r := range raw {
		scales[c] = float32(clampScale(r / geoMean))
	}
	for r := range cl.OutFeatures {
		srcRow := weights[r*cl.InFeatures : (r+1)*cl.InFeatures]
		dstRow := scaledW[r*cl.InFeatures : (r+1)*cl.InFeatures]
		for c, v := range srcRow {
			dstRow[c] = v * scales[c]
		}
	}

	cl.Alpha = alpha
	cl.InputScale = scales
	if cl.Format == FormatNVFP4 {
		cl.NVFP4 = quantizeNVFP4AbsMax(scaledW, cl.OutFeatures, cl.InFeatures)
	} else {
		cl.INT4 = quantizeINT4AbsMax(scaledW, cl.OutFeatures, cl.InFeatures, groupSize)
	}
}

func normalizePositiveScales(vals []float64) []float64 {
	const eps = 1e-6
	out := make([]float64, len(vals))
	var logSum float64
	for i, v := range vals {
		p := max(v, eps)
		out[i] = p
		logSum += math.Log(p)
	}
	geoMean := math.Exp(logSum / float64(len(out)))
	if geoMean <= 0 || math.IsNaN(geoMean) || math.IsInf(geoMean, 0) {
		geoMean = 1.0
	}
	for i := range out {
		out[i] /= geoMean
	}
	return out
}

func clampScale(s float64) float64 {
	if math.IsNaN(s) || math.IsInf(s, 0) || s <= 0 {
		return 1.0
	}
	if s < 1e-2 {
		return 1e-2
	}
	if s > 1e2 {
		return 1e2
	}
	return s
}

func computeActGlobalScale(stats *ActStats, sampleActivations []float32, inputScale []float32) float32 {
	var amax float64
	if stats != nil && stats.Samples() > 0 {
		for c, m := range stats.MaxAbs() {
			if len(inputScale) > c && inputScale[c] > 0 {
				m /= float64(inputScale[c])
			}
			if m > amax {
				amax = m
			}
		}
	} else if len(sampleActivations) > 0 {
		cols := len(inputScale)
		for i, v := range sampleActivations {
			m := math.Abs(float64(v))
			if cols > 0 {
				c := i % cols
				if inputScale[c] > 0 {
					m /= float64(inputScale[c])
				}
			}
			if m > amax {
				amax = m
			}
		}
	}
	if amax <= 0 {
		return 1.0
	}
	s := float32(amax / (nvfp4E2M1Max * nvfp4E4M3Max))
	if !(s > 0) || math.IsInf(float64(s), 0) {
		return 1.0
	}
	return s
}

func computeWeightedOutputRMSE(weights, eff []float32, cl *CalibratedLinear, stats *ActStats, sampleActivations []float32) (float64, error) {
	if len(sampleActivations) > 0 {
		batch := len(sampleActivations) / cl.InFeatures
		refOut := make([]float32, batch*cl.OutFeatures)
		for b := range batch {
			x := sampleActivations[b*cl.InFeatures : (b+1)*cl.InFeatures]
			copy(refOut[b*cl.OutFeatures:], matvecFloat64(weights, x, cl.OutFeatures, cl.InFeatures))
		}
		gotOut, err := cl.ForwardBatch(sampleActivations)
		if err != nil {
			return 0, err
		}
		return rmseFloat32(refOut, gotOut), nil
	}
	if stats != nil && stats.Samples() > 0 {
		sse := weightedWeightSSE(weights, eff, cl.OutFeatures, cl.InFeatures, stats.MeanSq())
		return math.Sqrt(sse / float64(cl.OutFeatures)), nil
	}
	return rmseFloat32(weights, eff) * math.Sqrt(float64(cl.InFeatures)), nil
}

func matvecFloat64(w, x []float32, rows, cols int) []float32 {
	y := make([]float32, rows)
	for r := range rows {
		var acc float64
		row := w[r*cols : (r+1)*cols]
		for c, v := range row {
			acc += float64(v) * float64(x[c])
		}
		y[r] = float32(acc)
	}
	return y
}

func sseFloat32(a, b []float32) float64 {
	var sse float64
	for i := range a {
		d := float64(a[i]) - float64(b[i])
		sse += d * d
	}
	return sse
}

func rmseFloat32(a, b []float32) float64 {
	if len(a) == 0 {
		return 0
	}
	return math.Sqrt(sseFloat32(a, b) / float64(len(a)))
}

func weightedWeightSSE(ref, got []float32, rows, cols int, channelWeights []float64) float64 {
	var sse float64
	for r := range rows {
		off := r * cols
		for c := range cols {
			d := float64(ref[off+c]) - float64(got[off+c])
			sse += channelWeights[c] * d * d
		}
	}
	return sse
}

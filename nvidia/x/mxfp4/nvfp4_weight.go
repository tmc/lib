// SPDX-License-Identifier: Apache-2.0

package mxfp4

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cudadtype"
)

// NVFP4Weight is a linear-layer weight quantized to two-level NVFP4: E2M1
// elements, one unsigned E4M3 scale per 16-element block along a row, and one
// float32 scale for the whole tensor. Element (r, c) dequantizes to
//
//	E2M1(nibble) * E4M3(Scales[r*Cols/16 + c/16]) * TensorScale
//
// Packed holds Rows*Cols/2 bytes, row-major, low nibble first. Scales holds
// Rows*Cols/16 bytes, row-major. Both are the layouts the m16n8k64
// kind::mxf4nvf4 scale_vec::4X fragments read directly: with the weight as
// the row-major A operand, each lane loads its A registers and its scale-a
// word with single aligned 32-bit loads (see [EmitNVFP4GEMV]).
//
// TensorScale is amax/(6*448), so the largest block scale lands at the top of
// the E4M3 range; it is zero for an all-zero tensor.
type NVFP4Weight struct {
	Rows        int // output features
	Cols        int // input features, a multiple of 64
	Packed      []byte
	Scales      []uint8
	TensorScale float32
}

// PackNVFP4Weight quantizes the row-major [rows, cols] weight w (the layout of
// a Hugging Face nn.Linear weight: one row per output feature) into NVFP4.
// cols must be a positive multiple of 64, the K of one m16n8k64 step.
//
// Elements round as cvt.rn.satfinite.e2m1x2.f32 does; block scales round to
// nearest E4M3, so a block whose maximum rounds its scale down saturates at ±6.
func PackNVFP4Weight(w []float32, rows, cols int) (*NVFP4Weight, error) {
	if rows <= 0 {
		return nil, fmt.Errorf("mxfp4: rows (%d) must be positive", rows)
	}
	if cols <= 0 || cols%64 != 0 {
		return nil, fmt.Errorf("mxfp4: cols (%d) must be a positive multiple of 64", cols)
	}
	if len(w) != rows*cols {
		return nil, fmt.Errorf("mxfp4: weight has %d elements, want %d (%d x %d)", len(w), rows*cols, rows, cols)
	}
	var amax float32
	for i, v := range w {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("mxfp4: weight[%d] is %v: NVFP4 cannot represent non-finite values", i, v)
		}
		amax = max(amax, float32(math.Abs(float64(v))))
	}
	q := &NVFP4Weight{
		Rows:   rows,
		Cols:   cols,
		Packed: make([]byte, rows*cols/2),
		Scales: make([]uint8, rows*cols/NVFP4BlockElements),
	}
	if amax == 0 {
		return q, nil
	}
	q.TensorScale = amax / (e2m1MaxMagnitude * nvfp4E4M3Max)
	for b := range q.Scales {
		block := w[b*NVFP4BlockElements : (b+1)*NVFP4BlockElements]
		var bmax float32
		for _, v := range block {
			bmax = max(bmax, float32(math.Abs(float64(v))))
		}
		if bmax == 0 {
			continue
		}
		code := encodeE4M3Scale(bmax / (e2m1MaxMagnitude * q.TensorScale))
		q.Scales[b] = code
		s := float32(nvfp4E4M3PosTable[code]) * q.TensorScale
		dst := q.Packed[b*NVFP4PackedBytes:]
		for i := 0; i < NVFP4BlockElements; i += 2 {
			dst[i/2] = cudadtype.E2M1bits(block[i]/s) | cudadtype.E2M1bits(block[i+1]/s)<<4
		}
	}
	return q, nil
}

func (q *NVFP4Weight) check() error {
	if q.Rows <= 0 || q.Cols <= 0 || q.Cols%64 != 0 {
		return fmt.Errorf("mxfp4: invalid NVFP4 weight shape %d x %d", q.Rows, q.Cols)
	}
	if len(q.Packed) != q.Rows*q.Cols/2 {
		return fmt.Errorf("mxfp4: Packed has %d bytes, want %d", len(q.Packed), q.Rows*q.Cols/2)
	}
	if len(q.Scales) != q.Rows*q.Cols/NVFP4BlockElements {
		return fmt.Errorf("mxfp4: Scales has %d bytes, want %d", len(q.Scales), q.Rows*q.Cols/NVFP4BlockElements)
	}
	return nil
}

// Dequantize returns the row-major [Rows, Cols] float32 weight q encodes.
func (q *NVFP4Weight) Dequantize() ([]float32, error) {
	if err := q.check(); err != nil {
		return nil, err
	}
	out, err := UnpackE2M1WithE4M3Scale(q.Packed, q.Scales, q.Rows*q.Cols)
	if err != nil {
		return nil, fmt.Errorf("mxfp4: dequantize nvfp4 weight: %w", err)
	}
	for i := range out {
		out[i] *= q.TensorScale
	}
	return out, nil
}

// GEMV returns y = W x for the dequantized weight W, accumulating in float64.
// It is the host oracle for NVFP4 GEMV kernels: pass x through
// [PackE2M1WithE4M3Scale] and [UnpackE2M1WithE4M3Scale] first to model a
// kernel that also quantizes its activations (W4A4).
func (q *NVFP4Weight) GEMV(x []float32) ([]float32, error) {
	if len(x) != q.Cols {
		return nil, fmt.Errorf("mxfp4: x has %d elements, want %d", len(x), q.Cols)
	}
	w, err := q.Dequantize()
	if err != nil {
		return nil, err
	}
	y := make([]float32, q.Rows)
	for r := range y {
		var acc float64
		for c, v := range w[r*q.Cols : (r+1)*q.Cols] {
			acc += float64(v) * float64(x[c])
		}
		y[r] = float32(acc)
	}
	return y, nil
}

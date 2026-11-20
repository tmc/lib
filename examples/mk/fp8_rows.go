package main

import (
	"fmt"
	"math"
)

// e4m3Max is the largest finite float8_e4m3fn value.
const e4m3Max = 448

// The online fp8 scheme for linear layers quantizes weights to e4m3 with
// one float32 scale per output channel, at load, and activations with one
// per token, as they are produced. Both scales are the row's largest
// magnitude over 448, so the largest value maps to ±448, and a value q
// dequantizes as DecodeFP8E4M3(q) * scale. The arithmetic is spelled out
// operation by operation because forms that look equal differ in the last
// bit: SGLang's online fp8 computes them this way, and the device kernels
// and the parity reference must agree with it byte for byte.

// QuantizeWeightRowsE4M3 quantizes rows rows of k float32 weights to e4m3
// with one scale per row. With amax the row's largest magnitude, floored
// at 1e-10, the scale is amax * (1/448) and each weight w is stored as
// EncodeFP8E4M3(w * (448/amax)), the product clamped to ±448: the
// multiplier and the scale are separate float32 values, not reciprocals
// bit for bit. EncodeFP8E4M3 rounds to nearest even and saturates to ±448,
// so clamping below as well as above, where SGLang clamps only above,
// changes no byte. It returns an error if a weight is not finite.
func QuantizeWeightRowsE4M3(x []float32, rows, k int) (q []uint8, scale []float32, err error) {
	return quantizeRowsE4M3("weight", x, rows, k, func(amax float32) (scale, mul float32) {
		amax = max(amax, 1e-10)
		return amax * (1.0 / e4m3Max), e4m3Max / amax
	})
}

// QuantizeWeightRowsBF16E4M3 is QuantizeWeightRowsE4M3 for bfloat16
// weights, given as their bits.
func QuantizeWeightRowsBF16E4M3(w []uint16, rows, k int) (q []uint8, scale []float32, err error) {
	x := make([]float32, len(w))
	for i, b := range w {
		x[i] = math.Float32frombits(uint32(b) << 16)
	}
	return QuantizeWeightRowsE4M3(x, rows, k)
}

// QuantizeActivationRowsE4M3 quantizes rows rows of k float32 activations
// to e4m3 with one scale per row, as the device step's ServeQuantRowsFP8
// does. With amax the row's largest magnitude, the scale is amax/448 and
// each value x is stored as EncodeFP8E4M3(x * (1/scale)), the product
// clamped to ±448. Two cases deviate from SGLang's per-token kernel, which
// gives NaN outputs for the first and -448 for the second: an all-zero row
// has scale 0 and stores zeros, and a zero in a row whose scale is so
// small that 1/scale is infinite stores 0. It returns an error if a value
// is not finite.
func QuantizeActivationRowsE4M3(x []float32, rows, k int) (q []uint8, scale []float32, err error) {
	return quantizeRowsE4M3("activation", x, rows, k, func(amax float32) (scale, mul float32) {
		scale = amax / e4m3Max
		if scale == 0 {
			return 0, 0
		}
		return scale, 1 / scale
	})
}

// quantizeRowsE4M3 quantizes each row with the scale and multiplier
// rowScale gives for its largest magnitude.
func quantizeRowsE4M3(what string, x []float32, rows, k int, rowScale func(amax float32) (scale, mul float32)) (q []uint8, scale []float32, err error) {
	if rows < 0 || k < 0 || len(x) != rows*k {
		return nil, nil, fmt.Errorf("quantize %s rows e4m3: %d values, want %d rows of %d", what, len(x), rows, k)
	}
	q = make([]uint8, len(x))
	scale = make([]float32, rows)
	for r := range rows {
		row := x[r*k : (r+1)*k]
		var amax float32
		for i, v := range row {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, nil, fmt.Errorf("quantize %s rows e4m3: row %d value %d is %v", what, r, i, v)
			}
			amax = max(amax, float32(math.Abs(float64(v))))
		}
		s, mul := rowScale(amax)
		scale[r] = s
		for i, v := range row {
			p := v * mul
			if p != p {
				q[r*k+i] = 0 // 0 times an infinite multiplier
				continue
			}
			q[r*k+i] = EncodeFP8E4M3(min(max(p, -e4m3Max), e4m3Max))
		}
	}
	return q, scale, nil
}

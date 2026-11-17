package ref

import (
	"fmt"
	"math"
)

// Q8_0Block represents a 32-element symmetric 8-bit quantized block with an
// IEEE 754 binary16 scale factor.
type Q8_0Block struct {
	Scale  uint16
	Quants [32]int8
}

// Q8_1Block represents a 32-element 8-bit quantized block carrying an IEEE 754
// binary16 scale D and block sum S.
type Q8_1Block struct {
	D      uint16
	S      uint16
	Quants [32]int8
}

// Float32ToFloat16Bits converts an IEEE 754 binary32 value to binary16 using
// round-to-nearest-even.
func Float32ToFloat16Bits(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16((b >> 16) & 0x8000)
	exp := int32((b>>23)&0xff) - 127 + 15
	mant := b & 0x7fffff
	if exp >= 0x1f {
		if (b>>23)&0xff == 0xff && mant != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint32(14 - exp)
		h := sign | uint16(mant>>shift)
		halfWay := uint32(1) << (shift - 1)
		mask := (uint32(1) << shift) - 1
		rest := mant & mask
		if rest > halfWay || (rest == halfWay && (h&1) != 0) {
			h++
		}
		return h
	}
	h := sign | (uint16(exp) << 10) | uint16(mant>>13)
	rest := mant & 0x1fff
	if rest > 0x1000 || (rest == 0x1000 && (h&1) != 0) {
		h++
	}
	return h
}

// Float16BitsToFloat32 converts an IEEE 754 binary16 bit pattern to float32.
func Float16BitsToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h & 0x3ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		for (mant & 0x400) == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= ^uint32(0x400)
		return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
	case 0x1f:
		if mant == 0 {
			return math.Float32frombits(sign | 0x7f800000)
		}
		return math.Float32frombits(sign | 0x7fc00000 | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
	}
}

// RMSNormFloat64 computes row-wise Root Mean Square normalization in float64
// over rows of width cols: y[r,c] = x[r,c] * weight[c] / sqrt(mean(x[r]^2)+eps).
// If weight is nil, unit weights are used.
func RMSNormFloat64(x, weight []float64, cols int, eps float64) []float64 {
	if cols <= 0 || len(x) == 0 {
		return nil
	}
	rows := len(x) / cols
	out := make([]float64, rows*cols)
	for r := range rows {
		row := x[r*cols : (r+1)*cols]
		var sq float64
		for _, v := range row {
			sq += v * v
		}
		scale := 1.0 / math.Sqrt(sq/float64(cols)+eps)
		for c, v := range row {
			w := 1.0
			if weight != nil {
				w = weight[c]
			}
			out[r*cols+c] = v * scale * w
		}
	}
	return out
}

// RMSNormGEMVFloat64 computes fused RMSNorm followed by matrix-vector
// projection in float64: out[row] = sum_i (x[i] / rms(x) * weight[i] * wProj[row,i]).
func RMSNormGEMVFloat64(x, weight, wProj []float32, inDim, outDim int, eps float64) []float32 {
	var sq float64
	for _, v := range x {
		sq += float64(v) * float64(v)
	}
	scale := 1.0 / math.Sqrt(sq/float64(inDim)+eps)
	out := make([]float32, outDim)
	for row := range outDim {
		var acc float64
		for i := range inDim {
			acc += float64(x[i]) * scale * float64(weight[i]) * float64(wProj[row*inDim+i])
		}
		out[row] = float32(acc)
	}
	return out
}

// SwiGLUFloat64 computes elementwise silu(gate) * up in float64.
func SwiGLUFloat64(gate, up []float64) []float64 {
	out := make([]float64, len(gate))
	for i := range gate {
		g := gate[i]
		out[i] = (g / (1.0 + math.Exp(-g))) * up[i]
	}
	return out
}

// SwiGLUGEMVFloat64 computes fused SwiGLU MLP projection in float64:
// wDown * (silu(wGate * x) * (wUp * x)).
func SwiGLUGEMVFloat64(x, wGate, wUp, wDown []float32, hidden, inter int) []float32 {
	act := make([]float64, inter)
	for j := range inter {
		var gate, up float64
		for k := range hidden {
			gate += float64(x[k]) * float64(wGate[j*hidden+k])
			up += float64(x[k]) * float64(wUp[j*hidden+k])
		}
		act[j] = (gate / (1.0 + math.Exp(-gate))) * up
	}
	out := make([]float32, hidden)
	for i := range hidden {
		var acc float64
		for j := range inter {
			acc += act[j] * float64(wDown[i*inter+j])
		}
		out[i] = float32(acc)
	}
	return out
}

// RoPEFloat64 applies rotate-half rotary position embeddings in float64 across
// len(pos) tokens of heads heads of dim elements (dim even).
func RoPEFloat64(x []float64, pos []int, heads, dim int, base float64) []float64 {
	y := make([]float64, len(x))
	half := dim / 2
	for t, p := range pos {
		for i := range half {
			theta := float64(p) * math.Pow(base, -2.0*float64(i)/float64(dim))
			c, s := math.Cos(theta), math.Sin(theta)
			for h := range heads {
				off := (t*heads + h) * dim
				x0, x1 := x[off+i], x[off+half+i]
				y[off+i] = x0*c - x1*s
				y[off+half+i] = x1*c + x0*s
			}
		}
	}
	return y
}

// RMSNormQ8_1ScaledSum computes the multi-row Q8_1 normalization contract where
// cols%32 == 0 and S stores float16(float32(sum(round(y_i/d))) * d) (matching
// quant.RMSNormQ8_1 / census unit "cudaquant/rmsnorm-q8-1").
func RMSNormQ8_1ScaledSum(input, weight []float32, rows, cols int, epsilon float32, weighted bool) ([]Q8_1Block, error) {
	if rows <= 0 || cols <= 0 || rows > math.MaxInt/cols || cols%32 != 0 || epsilon < 0 || math.IsNaN(float64(epsilon)) || math.IsInf(float64(epsilon), 0) {
		return nil, fmt.Errorf("ref: invalid RMSNorm dimensions or epsilon")
	}
	if len(input) != rows*cols {
		return nil, fmt.Errorf("ref: input length mismatch")
	}
	if weighted && len(weight) != cols {
		return nil, fmt.Errorf("ref: weight length mismatch")
	}
	for _, v := range input {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("ref: nonfinite input")
		}
	}
	if weighted {
		for _, v := range weight {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, fmt.Errorf("ref: nonfinite weight")
			}
		}
	}
	out := make([]Q8_1Block, rows*cols/32)
	for r := range rows {
		var ss float64
		for c := range cols {
			v := input[r*cols+c]
			ss += float64(v) * float64(v)
		}
		denom := ss/float64(cols) + float64(epsilon)
		if denom == 0 {
			return nil, fmt.Errorf("ref: zero normalization denominator")
		}
		inv := float32(1.0 / math.Sqrt(denom))
		for b := range cols / 32 {
			var maxVal float32
			vals := [32]float32{}
			for i := range 32 {
				v := input[r*cols+b*32+i] * inv
				if weighted {
					v *= weight[b*32+i]
				}
				if math.IsInf(float64(v), 0) || math.IsNaN(float64(v)) {
					return nil, fmt.Errorf("ref: normalized value is nonfinite")
				}
				vals[i] = v
				if math.Abs(float64(v)) > float64(maxVal) {
					maxVal = float32(math.Abs(float64(v)))
				}
			}
			qscale := maxVal / 127
			q := &out[r*cols/32+b]
			q.D = Float32ToFloat16Bits(qscale)
			if qscale == 0 {
				continue
			}
			sum := 0
			for i, v := range vals {
				qv := int(math.Round(float64(v / qscale)))
				if qv > 127 {
					qv = 127
				} else if qv < -127 {
					qv = -127
				}
				q.Quants[i] = int8(qv)
				sum += qv
			}
			q.S = Float32ToFloat16Bits(float32(sum) * qscale)
		}
	}
	return out, nil
}

// DS4RMSQuantQ8_1Unfused computes the single-row ds4 rms_quant_q8_1 contract in
// float64: arbitrary cols (zero-padded partial tail block) and pre-quantization
// block sum S = float16(float32(sum_i y_i)).
func DS4RMSQuantQ8_1Unfused(x, weight []float32, eps float32) ([]Q8_1Block, error) {
	cols := len(x)
	if len(weight) != cols {
		return nil, fmt.Errorf("ref: x length %d != weight length %d", cols, len(weight))
	}
	if cols == 0 {
		return nil, nil
	}
	var sq float64
	for i := range cols {
		xv := float64(x[i])
		sq += xv * xv
	}
	norm := 1.0 / math.Sqrt(sq/float64(cols)+float64(eps))
	y := make([]float64, cols)
	for i := range cols {
		y[i] = float64(x[i]) * float64(weight[i]) * norm
	}

	nBlocks := (cols + 31) / 32
	out := make([]Q8_1Block, nBlocks)
	for b := range nBlocks {
		begin := b * 32
		end := min(begin+32, cols)
		var maxv, sumv float64
		for i := begin; i < end; i++ {
			v := y[i]
			if abs := math.Abs(v); abs > maxv {
				maxv = abs
			}
			sumv += v
		}
		d := maxv / 127.0
		out[b].D = Float32ToFloat16Bits(float32(d))
		out[b].S = Float32ToFloat16Bits(float32(sumv))
		if d != 0 {
			for i := begin; i < end; i++ {
				q := math.Round(y[i] / d)
				if q > 127 {
					q = 127
				} else if q < -127 {
					q = -127
				}
				out[b].Quants[i-begin] = int8(q)
			}
		}
	}
	return out, nil
}

// Q8_0MatvecFloat64 dequantizes Q8_0 weight blocks and computes W * x in float64.
func Q8_0MatvecFloat64(blocks []Q8_0Block, x []float32, rows, cols int) []float32 {
	blocksPerRow := cols / 32
	out := make([]float32, rows)
	for r := range rows {
		var acc float64
		for b := range blocksPerRow {
			blk := blocks[r*blocksPerRow+b]
			d := float64(Float16BitsToFloat32(blk.Scale))
			for i := range 32 {
				acc += d * float64(blk.Quants[i]) * float64(x[b*32+i])
			}
		}
		out[r] = float32(acc)
	}
	return out
}

// DecodeFP8E4M3FN decodes an OCP FP8 E4M3FN byte (0x7f and 0xff are NaN;
// maximum finite magnitude is 448.0).
func DecodeFP8E4M3FN(code uint8) float64 {
	sign := 1.0
	if code&0x80 != 0 {
		sign = -1.0
	}
	exp := int((code >> 3) & 0x0f)
	mant := int(code & 0x07)
	if exp == 0x0f && mant == 0x07 {
		return math.NaN()
	}
	if exp == 0 {
		if mant == 0 {
			if sign < 0 {
				return math.Copysign(0, -1)
			}
			return 0
		}
		return sign * (float64(mant) / 8.0) * math.Exp2(-6)
	}
	return sign * (1.0 + float64(mant)/8.0) * math.Exp2(float64(exp-7))
}

// EncodeFP8E4M3FN encodes x into OCP FP8 E4M3FN using round-to-nearest-even and
// saturating finite values beyond +-448.0 to the maximum finite code (0x7e/0xfe).
func EncodeFP8E4M3FN(x float64) uint8 {
	if math.IsNaN(x) {
		return 0x7f
	}
	var sign uint8
	if math.Signbit(x) {
		sign = 0x80
		x = -x
	}
	if x == 0 {
		return sign
	}
	if x >= 448.0 {
		return sign | 0x7e
	}
	bestCode := uint8(0)
	bestDiff := math.Inf(1)
	for code := uint8(0); code <= 0x7e; code++ {
		val := DecodeFP8E4M3FN(code)
		diff := math.Abs(x - val)
		if diff < bestDiff || (diff == bestDiff && (code&1) == 0) {
			bestDiff = diff
			bestCode = code
		}
	}
	return sign | bestCode
}

// DecodeFP8E4M3IEEE decodes a no-NaN E4M3 byte where exp=15, mant=7 represents
// finite +-480.0 (used by the ScaledFP8GEMV template).
func DecodeFP8E4M3IEEE(code uint8) float64 {
	if code == 0 {
		return 0
	}
	sign := 1.0
	if (code>>7)&1 == 1 {
		sign = -1.0
	}
	exp := int(code>>3) & 0x0f
	mant := float64(code & 0x07)
	if exp == 0 {
		return sign * (mant / 8.0) * math.Exp2(-6)
	}
	return sign * (1.0 + mant/8.0) * math.Exp2(float64(exp-7))
}

// ScaledFP8GEMVFloat64 evaluates the ScaledFP8GEMV kernel contract in float64.
func ScaledFP8GEMVFloat64(x []float32, w []byte, scale []float32, inDim, outDim int) []float32 {
	out := make([]float32, outDim)
	for row := range outDim {
		var acc float64
		for i := range inDim {
			acc += float64(x[i]) * DecodeFP8E4M3IEEE(w[row*inDim+i]) * float64(scale[row])
		}
		out[row] = float32(acc)
	}
	return out
}

var nvfp4E2M1Magnitudes = [8]float64{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}

// DecodeNVFP4E2M1 decodes a 4-bit NVFP4 E2M1 nibble (low 4 bits of code).
func DecodeNVFP4E2M1(code uint8) float64 {
	mag := nvfp4E2M1Magnitudes[code&0x07]
	if code&0x08 != 0 {
		return -mag
	}
	return mag
}

// RowTopKSoftmaxFloat64 selects the top-k columns per row (breaking ties toward
// lower column indices) and optionally normalizes selected scores by
// scale / (sum + eps).
func RowTopKSoftmaxFloat64(scores, keys []float64, rows, cols, k int, normalize bool, eps, scale float64) (ids []int32, weights []float64) {
	if keys == nil {
		keys = scores
	}
	ids = make([]int32, rows*k)
	weights = make([]float64, rows*k)
	used := make([]bool, cols)
	for r := range rows {
		clear(used)
		var normSum float64
		for pick := range k {
			bestCol := -1
			bestKey := math.Inf(-1)
			for c := range cols {
				if used[c] {
					continue
				}
				kv := keys[r*cols+c]
				if bestCol < 0 || kv > bestKey {
					bestKey = kv
					bestCol = c
				}
			}
			used[bestCol] = true
			ids[r*k+pick] = int32(bestCol)
			w := scores[r*cols+bestCol]
			weights[r*k+pick] = w
			normSum += w
		}
		if normalize {
			denom := normSum + eps
			for pick := range k {
				weights[r*k+pick] = weights[r*k+pick] / denom * scale
			}
		} else if scale != 1 && scale != 0 {
			for pick := range k {
				weights[r*k+pick] *= scale
			}
		}
	}
	return ids, weights
}

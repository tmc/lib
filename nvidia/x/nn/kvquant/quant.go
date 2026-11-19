// SPDX-License-Identifier: Apache-2.0

package kvquant

import (
	"fmt"
	"math"
)

// QuantizeNVFP4 quantizes src into 16-element NVFP4 blocks using the standard
// scale rule s = amax / 6 encoded in FP8 E4M3.
//
// len(src) must be a positive multiple of 16 and all elements must be finite.
// An all-zero block receives scale 0x00 and all-zero nibbles.
func QuantizeNVFP4(src []float32) (Block, error) {
	return quantizeNVFP4(src, []float32{6.0})
}

// QuantizeNVFP4Search quantizes src into 16-element NVFP4 blocks using
// Four-Over-Six block-scale search: for each block, it evaluates the E4M3
// scales for divisors 6 and 4 and selects the one with lower squared
// reconstruction error (ties keep 6).
func QuantizeNVFP4Search(src []float32) (Block, error) {
	return quantizeNVFP4(src, []float32{6.0, 4.0})
}

func quantizeNVFP4(src []float32, divisors []float32) (Block, error) {
	const blockSize = 16
	if len(src) == 0 || len(src)%blockSize != 0 {
		return Block{}, fmt.Errorf("kvquant: nvfp4 input length %d must be a positive multiple of %d", len(src), blockSize)
	}
	numBlocks := len(src) / blockSize
	packed := make([]byte, len(src)/2)
	scales := make([]uint8, numBlocks)

	for b := 0; b < numBlocks; b++ {
		off := b * blockSize
		grp := src[off : off+blockSize]
		amax, err := blockMaxAbs(grp, off)
		if err != nil {
			return Block{}, err
		}
		if amax == 0 {
			scales[b] = 0x00
			continue
		}

		bestCode := uint8(0)
		var bestPacked [blockSize / 2]byte
		bestErr := math.Inf(1)

		for idx, div := range divisors {
			sCode := EncodeE4M3Scale(amax / div)
			sVal := float32(e4m3PosTable[sCode])
			var cand [blockSize / 2]byte
			sse := quantizeBlockWithScale(grp, sVal, cand[:])
			if idx == 0 || sse < bestErr {
				bestErr = sse
				bestCode = sCode
				bestPacked = cand
			}
		}

		scales[b] = bestCode
		copy(packed[b*(blockSize/2):], bestPacked[:])
	}

	return Block{
		Format: NVFP4,
		Len:    len(src),
		Packed: packed,
		Scales: scales,
	}, nil
}

// QuantizeMXFP4 quantizes src into 32-element MXFP4 blocks using the OCP E8M0
// scale rule e = floor(log2(amax)) - 2.
//
// len(src) must be a positive multiple of 32 and all elements must be finite.
// An all-zero block receives scale code 0x00 (2^-127) and all-zero nibbles.
func QuantizeMXFP4(src []float32) (Block, error) {
	return quantizeMXFP4(src, false)
}

// QuantizeMXFP4Search quantizes src into 32-element MXFP4 blocks using
// adjacent-exponent block-scale search: for each block, it evaluates 2^e_ocp
// and 2^(e_ocp+1) and selects the one with lower squared reconstruction error
// (ties keep e_ocp).
func QuantizeMXFP4Search(src []float32) (Block, error) {
	return quantizeMXFP4(src, true)
}

func quantizeMXFP4(src []float32, search bool) (Block, error) {
	const blockSize = 32
	if len(src) == 0 || len(src)%blockSize != 0 {
		return Block{}, fmt.Errorf("kvquant: mxfp4 input length %d must be a positive multiple of %d", len(src), blockSize)
	}
	numBlocks := len(src) / blockSize
	packed := make([]byte, len(src)/2)
	scales := make([]uint8, numBlocks)

	for b := 0; b < numBlocks; b++ {
		off := b * blockSize
		grp := src[off : off+blockSize]
		amax, err := blockMaxAbs(grp, off)
		if err != nil {
			return Block{}, err
		}
		if amax == 0 {
			// E8M0 has no zero; OCP assigns the minimum exponent 0x00 (2^-127).
			scales[b] = EncodeE8M0Scale(e8m0MinExp)
			continue
		}

		// frexp returns frac in [0.5, 1) and k with amax = frac * 2^k,
		// so floor(log2(amax)) = k - 1, and e_ocp = k - 3.
		_, k := math.Frexp(float64(amax))
		eOCP := k - 3

		s0Code := EncodeE8M0Scale(eOCP)
		s0Val := float32(math.Ldexp(1.0, int(s0Code)-e8m0Bias))
		var p0 [blockSize / 2]byte
		sse0 := quantizeBlockWithScale(grp, s0Val, p0[:])

		bestCode := s0Code
		bestPacked := p0

		if search {
			s1Code := EncodeE8M0Scale(eOCP + 1)
			if s1Code != s0Code {
				s1Val := float32(math.Ldexp(1.0, int(s1Code)-e8m0Bias))
				var p1 [blockSize / 2]byte
				sse1 := quantizeBlockWithScale(grp, s1Val, p1[:])
				if sse1 < sse0 {
					bestCode = s1Code
					bestPacked = p1
				}
			}
		}

		scales[b] = bestCode
		copy(packed[b*(blockSize/2):], bestPacked[:])
	}

	return Block{
		Format: MXFP4,
		Len:    len(src),
		Packed: packed,
		Scales: scales,
	}, nil
}

func blockMaxAbs(grp []float32, baseOffset int) (float32, error) {
	var amax float32
	for i, v := range grp {
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return 0, fmt.Errorf("kvquant: input[%d] is %v: non-finite values are not representable", baseOffset+i, v)
		}
		a := float32(math.Abs(f))
		if a > amax {
			amax = a
		}
	}
	return amax, nil
}

// quantizeBlockWithScale quantizes grp using scale sVal, writing packed nibbles
// into dst and returning the float64 sum of squared reconstruction errors.
// When sVal == 0 (E4M3 scale underflow or zero block), all nibbles are 0 and
// the reconstructed values are 0.
func quantizeBlockWithScale(grp []float32, sVal float32, dst []byte) float64 {
	var sse float64
	if sVal == 0 {
		for i := range dst {
			dst[i] = 0
		}
		for _, v := range grp {
			d := float64(v)
			sse += d * d
		}
		return sse
	}
	invScale := float32(1.0 / float64(sVal))
	for i := 0; i < len(grp); i += 2 {
		n0 := EncodeE2M1(grp[i] * invScale)
		n1 := EncodeE2M1(grp[i+1] * invScale)
		dst[i/2] = n0 | (n1 << 4)

		d0 := float64(DecodeE2M1(n0)*sVal) - float64(grp[i])
		d1 := float64(DecodeE2M1(n1)*sVal) - float64(grp[i+1])
		sse += d0*d0 + d1*d1
	}
	return sse
}

// Dequantize unpacks b into a new float32 slice of length b.Len.
func (b Block) Dequantize() ([]float32, error) {
	bs := b.Format.BlockSize()
	if bs == 0 {
		return nil, fmt.Errorf("kvquant: unknown format %v", b.Format)
	}
	if b.Len <= 0 || b.Len%bs != 0 {
		return nil, fmt.Errorf("kvquant: block length %d must be a positive multiple of %d", b.Len, bs)
	}
	numBlocks := b.Len / bs
	if len(b.Packed) != b.Len/2 {
		return nil, fmt.Errorf("kvquant: packed length %d, want %d", len(b.Packed), b.Len/2)
	}
	if len(b.Scales) != numBlocks {
		return nil, fmt.Errorf("kvquant: scales length %d, want %d", len(b.Scales), numBlocks)
	}

	out := make([]float32, b.Len)
	for blk := 0; blk < numBlocks; blk++ {
		scale, err := decodeScale(b.Format, b.Scales[blk])
		if err != nil {
			return nil, fmt.Errorf("kvquant: block %d: %w", blk, err)
		}
		pOff := blk * (bs / 2)
		dOff := blk * bs
		for i := 0; i < bs/2; i++ {
			pb := b.Packed[pOff+i]
			out[dOff+2*i] = DecodeE2M1(pb&0x0F) * scale
			out[dOff+2*i+1] = DecodeE2M1(pb>>4) * scale
		}
	}
	return out, nil
}

func decodeScale(format Format, code uint8) (float32, error) {
	switch format {
	case NVFP4:
		return DecodeE4M3Scale(code)
	case MXFP4:
		return DecodeE8M0Scale(code)
	default:
		return 0, fmt.Errorf("kvquant: unknown format %v", format)
	}
}

// DualQuery holds a dual-residual FP4 query representation:
// First approximates q, and Second approximates the residual q - Dequantize(First).
type DualQuery struct {
	First  Block
	Second Block
}

// QuantizeDualQuery quantizes q into two FP4 blocks whose sum approximates q.
func QuantizeDualQuery(q []float32, format Format) (DualQuery, error) {
	first, err := quantizeDefault(q, format)
	if err != nil {
		return DualQuery{}, err
	}
	q1, err := first.Dequantize()
	if err != nil {
		return DualQuery{}, err
	}
	residual := make([]float32, len(q))
	for i := range q {
		residual[i] = q[i] - q1[i]
	}
	second, err := quantizeDefault(residual, format)
	if err != nil {
		return DualQuery{}, err
	}
	return DualQuery{First: first, Second: second}, nil
}

func quantizeDefault(src []float32, format Format) (Block, error) {
	switch format {
	case NVFP4:
		return QuantizeNVFP4(src)
	case MXFP4:
		return QuantizeMXFP4(src)
	default:
		return Block{}, fmt.Errorf("kvquant: unknown format %v", format)
	}
}

// Hadamard returns the normalized Sylvester Walsh-Hadamard transform of src.
//
// len(src) must be a positive power of two. The transform is orthogonal
// (H^T H = I), so Hadamard(q) . Hadamard(k) == q . k up to floating-point
// rounding, while dispersing single-channel outliers across all coordinates.
func Hadamard(src []float32) ([]float32, error) {
	n := len(src)
	if n <= 0 || n&(n-1) != 0 {
		return nil, fmt.Errorf("kvquant: Hadamard length %d must be a positive power of two", n)
	}
	out := make([]float32, n)
	copy(out, src)
	for stride := 1; stride < n; stride <<= 1 {
		for base := 0; base < n; base += 2 * stride {
			for i := 0; i < stride; i++ {
				a := out[base+i]
				b := out[base+stride+i]
				out[base+i] = a + b
				out[base+stride+i] = a - b
			}
		}
	}
	invSqrtN := float32(1.0 / math.Sqrt(float64(n)))
	for i := range out {
		out[i] *= invSqrtN
	}
	return out, nil
}

// MeanKeys computes the per-channel mean of n key vectors of dimension d
// stored row-major in k (length n*d), for static key smoothing.
func MeanKeys(k []float32, n, d int) ([]float32, error) {
	if n <= 0 || d <= 0 {
		return nil, fmt.Errorf("kvquant: invalid key shape [%d, %d]", n, d)
	}
	if len(k) != n*d {
		return nil, fmt.Errorf("kvquant: key slice length %d, want %d", len(k), n*d)
	}
	acc := make([]float64, d)
	for i := 0; i < n; i++ {
		row := k[i*d : (i+1)*d]
		for j, v := range row {
			f := float64(v)
			if math.IsNaN(f) || math.IsInf(f, 0) {
				return nil, fmt.Errorf("kvquant: key[%d,%d] is %v: non-finite", i, j, v)
			}
			acc[j] += f
		}
	}
	mean := make([]float32, d)
	invN := 1.0 / float64(n)
	for j := range mean {
		mean[j] = float32(acc[j] * invN)
	}
	return mean, nil
}

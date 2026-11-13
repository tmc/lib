// SPDX-License-Identifier: Apache-2.0

package cudaquant

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cudadtype"
)

// RecipeMXFP8 names the arithmetic of [QuantizeMXFP8]: OCP MX FP8 with
// float8_e4m3fn elements and one E8M0 scale per 32 elements, the scale
// rounded up from the float32 quotient amax/448 (see [QuantizeScaleUE8M0]),
// from inputs first rounded to bfloat16, nearest even. A change to the
// bytes the recipe produces must change the name.
//
// The scale rule matches the ROUND_UP mode of downcast_to_mxfp in the
// Triton project's triton_kernels package (MIT license) except for
// quotients below 2^-126, where that code takes 2^-126 and this recipe
// takes the smallest power of two not below the quotient, as
// cvt.rp.satfinite.ue8m0x2.f32 does. The code here is written from the
// OCP Microscaling Formats (MX) v1.0 specification, not from that
// implementation.
const RecipeMXFP8 = "mxfp8-e4m3fn-e8m0-k32-rceil-from-bf16-rne"

// MXFP8BlockSize is the number of elements that share one MXFP8 scale.
const MXFP8BlockSize = 32

// QuantizeMXFP8 quantizes src, little-endian elements of type dt, which
// must be [cudadtype.F32] or [cudadtype.BF16], by [RecipeMXFP8]. It writes
// one float8_e4m3fn byte per element to q and one E8M0 byte per 32
// elements to scales; for a row-major matrix whose row length is a
// multiple of 32, that is one scale per 32 columns, in row order.
//
// F32 elements are rounded to BF16, nearest even, before anything else.
// An all-zero block gets scale 0 (2^-127), and its zeros keep their
// signs. A block holding a NaN or infinity, after that rounding, gets
// scale 0xff, the E8M0 NaN, and code 0x7f with each element's sign;
// QuantizeMXFP8 counts those elements in nonfinite rather than failing.
//
// The element count must be a multiple of 32: QuantizeMXFP8 pads no
// block and returns an error wrapping [ErrPartialBlock] otherwise.
func QuantizeMXFP8(q, scales, src []byte, dt cudadtype.DType) (nonfinite int64, err error) {
	var size int
	switch dt {
	case cudadtype.F32:
		size = 4
	case cudadtype.BF16:
		size = 2
	default:
		return 0, fmt.Errorf("cudaquant: quantize mxfp8: unsupported source type %v", dt)
	}
	if len(src)%size != 0 {
		return 0, fmt.Errorf("cudaquant: quantize mxfp8: %d bytes is not a whole number of %v elements", len(src), dt)
	}
	n := len(src) / size
	if n%MXFP8BlockSize != 0 {
		return 0, fmt.Errorf("cudaquant: quantize mxfp8: %d elements: %w", n, ErrPartialBlock)
	}
	if len(q) != n || len(scales) != n/MXFP8BlockSize {
		return 0, fmt.Errorf("cudaquant: quantize mxfp8: %d elements need %d codes and %d scales, have %d and %d",
			n, n, n/MXFP8BlockSize, len(q), len(scales))
	}
	var block [MXFP8BlockSize]float32
	for b := range scales {
		amax := float32(0)
		bad := 0
		for i := range block {
			j := b*MXFP8BlockSize + i
			var h uint16
			if size == 2 {
				h = binary.LittleEndian.Uint16(src[2*j:])
			} else {
				h = cudadtype.BF16bits(math.Float32frombits(binary.LittleEndian.Uint32(src[4*j:])))
			}
			v := cudadtype.BF16frombits(h)
			block[i] = v
			if h&0x7f80 == 0x7f80 {
				bad++
				continue
			}
			amax = max(amax, math.Float32frombits(uint32(h&0x7fff)<<16))
		}
		codes := q[b*MXFP8BlockSize:][:MXFP8BlockSize]
		if bad > 0 {
			nonfinite += int64(bad)
			scales[b] = 0xff
			for i, v := range block {
				codes[i] = 0x7f | uint8(math.Float32bits(v)>>24)&0x80
			}
			continue
		}
		e := QuantizeScaleUE8M0(amax, fp8E4M3Max)
		scales[b] = e
		// inv is the exact power of two 2^(127-e), so v*inv is exact
		// unless it falls below 2^-126, far under E4M3's smallest step.
		inv := 1 / DequantizeScaleUE8M0(e)
		for i, v := range block {
			codes[i] = cudadtype.E4M3bits(v * inv)
		}
	}
	return nonfinite, nil
}

// DequantizeMXFP8 decodes MXFP8 codes q and their E8M0 scales, one per 32
// codes, into dst. Each value is the code's float8_e4m3fn value times
// 2^(scale-127), rounded once to float32; a product beyond float32's range
// becomes an infinity. A NaN scale or code is an error wrapping
// [ErrNonFinite].
func DequantizeMXFP8(dst []float32, q, scales []byte) error {
	if len(q)%MXFP8BlockSize != 0 {
		return fmt.Errorf("cudaquant: dequantize mxfp8: %d codes: %w", len(q), ErrPartialBlock)
	}
	if len(dst) != len(q) || len(scales) != len(q)/MXFP8BlockSize {
		return fmt.Errorf("cudaquant: dequantize mxfp8: %d codes need %d values and %d scales, have %d and %d",
			len(q), len(q), len(q)/MXFP8BlockSize, len(dst), len(scales))
	}
	for b, s := range scales {
		if s == 0xff {
			return fmt.Errorf("cudaquant: dequantize mxfp8: block %d scale 0xff: %w", b, ErrNonFinite)
		}
		scale := math.Ldexp(1, int(s)-127)
		for i, c := range q[b*MXFP8BlockSize:][:MXFP8BlockSize] {
			if c&0x7f == 0x7f {
				return fmt.Errorf("cudaquant: dequantize mxfp8: code %d is NaN %#02x: %w", b*MXFP8BlockSize+i, c, ErrNonFinite)
			}
			dst[b*MXFP8BlockSize+i] = float32(float64(cudadtype.E4M3frombits(c)) * scale)
		}
	}
	return nil
}

package qwen35

import (
	"encoding/binary"
	"fmt"
	"math"
)

// QuantFormat identifies the native on-disk and on-GPU storage format of a
// linear projection weight matrix.
type QuantFormat uint8

const (
	QuantBF16      QuantFormat = iota // BF16 [rows, cols]
	QuantFP8Block                     // F8_E4M3 [rows, cols] + F32/BF16 weight_scale_inv [ceil(rows/br), ceil(cols/bc)]
	QuantFP8Tensor                    // F8_E4M3 [rows, cols] + scalar F32 weight_scale
	QuantNVFP4                        // U8 [rows, cols/2] (2x E2M1) + F8_E4M3 weight_scale [rows, cols/16] + scalar F32 weight_scale_2
)

func (f QuantFormat) String() string {
	switch f {
	case QuantBF16:
		return "bf16"
	case QuantFP8Block:
		return "fp8_block"
	case QuantFP8Tensor:
		return "fp8_tensor"
	case QuantNVFP4:
		return "nvfp4"
	default:
		return fmt.Sprintf("unknown(%d)", f)
	}
}

// FP4LUT maps 4-bit E2M1 nibbles (0..15) to float32 values.
var FP4LUT = [16]float32{
	0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
	-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
}

var fp8E4M3LUT [256]float32

func init() {
	for i := 0; i < 256; i++ {
		fp8E4M3LUT[i] = decodeFP8E4M3Slow(byte(i))
	}
}

func decodeFP8E4M3Slow(b byte) float32 {
	sign := uint32(b>>7) & 1
	exp := int((b >> 3) & 0x0F)
	mant := int(b & 0x07)
	if exp == 0x0F && mant == 0x07 {
		return float32(math.NaN())
	}
	var val float64
	if exp == 0 {
		val = math.Ldexp(float64(mant)/8.0, -6)
	} else {
		val = math.Ldexp(1.0+float64(mant)/8.0, exp-7)
	}
	if sign != 0 {
		val = -val
	}
	return float32(val)
}

// DecodeFP8E4M3 converts an IEEE/OCP float8_e4m3fn byte to float32.
func DecodeFP8E4M3(b byte) float32 { return fp8E4M3LUT[b] }

// EncodeFP8E4M3 rounds a float32 to float8_e4m3fn (nearest even, saturating
// finite overflow to +/-448).
func EncodeFP8E4M3(v float32) byte {
	if math.IsNaN(float64(v)) {
		return 0x7F
	}
	sign := byte(0)
	if math.Signbit(float64(v)) {
		sign = 0x80
		v = -v
	}
	if v > 448.0 {
		v = 448.0
	}
	bestCode := byte(0)
	bestErr := float32(math.Inf(1))
	for code := 0; code < 127; code++ {
		d := fp8E4M3LUT[code]
		diff := v - d
		if diff < 0 {
			diff = -diff
		}
		if diff < bestErr || (diff == bestErr && (code&1) == 0) {
			bestErr = diff
			bestCode = byte(code)
		}
	}
	return sign | bestCode
}

// EncodeFP4E2M1 rounds a float32 to a 4-bit E2M1 nibble (0..15).
func EncodeFP4E2M1(v float32) byte {
	sign := byte(0)
	if math.Signbit(float64(v)) {
		sign = 8
		v = -v
	}
	if v > 6.0 {
		v = 6.0
	}
	best := byte(0)
	bestErr := float32(math.Inf(1))
	for i := 0; i < 8; i++ {
		diff := v - FP4LUT[i]
		if diff < 0 {
			diff = -diff
		}
		if diff < bestErr || (diff == bestErr && (i&1) == 0) {
			bestErr = diff
			best = byte(i)
		}
	}
	return sign | best
}

// BF16ToF32 converts a bfloat16 bit pattern to float32.
func BF16ToF32(h uint16) float32 { return math.Float32frombits(uint32(h) << 16) }

// F32ToBF16 rounds a float32 to bfloat16 (round-to-nearest-even).
func F32ToBF16(v float32) uint16 {
	bits := math.Float32bits(v)
	if (bits & 0x7FFFFFFF) > 0x7F800000 {
		return uint16((bits >> 16) | 0x0040)
	}
	roundBit := uint32(0x7FFF) + ((bits >> 16) & 1)
	return uint16((bits + roundBit) >> 16)
}

// F16ToF32 converts an IEEE float16 bit pattern to float32.
func F16ToF32(h uint16) float32 {
	sign := uint32(h>>15) & 1
	exp := int((h >> 10) & 0x1F)
	mant := int(h & 0x03FF)
	var val float64
	switch exp {
	case 0:
		val = math.Ldexp(float64(mant)/1024.0, -14)
	case 31:
		if mant == 0 {
			if sign != 0 {
				return float32(math.Inf(-1))
			}
			return float32(math.Inf(1))
		}
		return float32(math.NaN())
	default:
		val = math.Ldexp(1.0+float64(mant)/1024.0, exp-15)
	}
	if sign != 0 {
		val = -val
	}
	return float32(val)
}

// DecodeFloatSlice decodes raw little-endian F32, BF16, or F16 bytes into float32.
func DecodeFloatSlice(dtype string, raw []byte) ([]float32, error) {
	switch dtype {
	case "F32":
		if len(raw)%4 != 0 {
			return nil, fmt.Errorf("qwen35: F32 byte length %d not multiple of 4", len(raw))
		}
		out := make([]float32, len(raw)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
		return out, nil
	case "BF16":
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("qwen35: BF16 byte length %d not multiple of 2", len(raw))
		}
		out := make([]float32, len(raw)/2)
		for i := range out {
			out[i] = BF16ToF32(binary.LittleEndian.Uint16(raw[2*i:]))
		}
		return out, nil
	case "F16":
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("qwen35: F16 byte length %d not multiple of 2", len(raw))
		}
		out := make([]float32, len(raw)/2)
		for i := range out {
			out[i] = F16ToF32(binary.LittleEndian.Uint16(raw[2*i:]))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("qwen35: unsupported float dtype %q", dtype)
	}
}

func ceilDiv(a, b int) int { return (a + b - 1) / b }

// CPUWeight represents a linear projection matrix [Rows, Cols] in its native
// quantized format for CPU reference evaluation and unit tests.
type CPUWeight struct {
	Format      QuantFormat
	Rows, Cols  int
	Data        []byte    // raw BF16 (2B), F8_E4M3 (1B), or packed U8 NVFP4 (1B per 2 vals)
	BlockScales []float32 // QuantFP8Block: [ceil(Rows/BlockR), ceil(Cols/BlockC)]
	BlockR      int       // QuantFP8Block: 128
	BlockC      int       // QuantFP8Block: 128
	FP4Scales   []byte    // QuantNVFP4: F8_E4M3 [Rows, Cols/GroupSize]
	GroupSize   int       // QuantNVFP4: 16
	ScaleScalar float32   // QuantFP8Tensor: weight_scale; QuantNVFP4: weight_scale_2
}

// MatVec computes y = W @ x (y length Rows, x length Cols) directly from
// native quantized weights.
func (w *CPUWeight) MatVec(dst, x []float32) {
	switch w.Format {
	case QuantBF16:
		for r := 0; r < w.Rows; r++ {
			rowOff := r * w.Cols * 2
			var sum float32
			for c := 0; c < w.Cols; c++ {
				h := binary.LittleEndian.Uint16(w.Data[rowOff+2*c:])
				sum += BF16ToF32(h) * x[c]
			}
			dst[r] = sum
		}
	case QuantFP8Block:
		br := w.BlockR
		bc := w.BlockC
		if br <= 0 {
			br = 128
		}
		if bc <= 0 {
			bc = 128
		}
		scaleCols := ceilDiv(w.Cols, bc)
		for r := 0; r < w.Rows; r++ {
			sr := r / br
			rowOff := r * w.Cols
			var sum float32
			for cb := 0; cb < scaleCols; cb++ {
				sc := w.BlockScales[sr*scaleCols+cb]
				cStart := cb * bc
				cEnd := cStart + bc
				if cEnd > w.Cols {
					cEnd = w.Cols
				}
				var blkSum float32
				for c := cStart; c < cEnd; c++ {
					blkSum += DecodeFP8E4M3(w.Data[rowOff+c]) * x[c]
				}
				sum += blkSum * sc
			}
			dst[r] = sum
		}
	case QuantFP8Tensor:
		sc := w.ScaleScalar
		for r := 0; r < w.Rows; r++ {
			rowOff := r * w.Cols
			var sum float32
			for c := 0; c < w.Cols; c++ {
				sum += DecodeFP8E4M3(w.Data[rowOff+c]) * x[c]
			}
			dst[r] = sum * sc
		}
	case QuantNVFP4:
		gs := w.GroupSize
		if gs <= 0 {
			gs = 16
		}
		packedCols := w.Cols / 2
		scaleCols := ceilDiv(w.Cols, gs)
		s2 := w.ScaleScalar
		for r := 0; r < w.Rows; r++ {
			rowOff := r * packedCols
			sRowOff := r * scaleCols
			var sum float32
			for g := 0; g < scaleCols; g++ {
				sc := DecodeFP8E4M3(w.FP4Scales[sRowOff+g])
				cStart := g * gs
				cEnd := cStart + gs
				if cEnd > w.Cols {
					cEnd = w.Cols
				}
				var grpSum float32
				for c := cStart; c < cEnd; c += 2 {
					b := w.Data[rowOff+c/2]
					grpSum += FP4LUT[b&0x0F] * x[c]
					if c+1 < cEnd {
						grpSum += FP4LUT[(b>>4)&0x0F] * x[c+1]
					}
				}
				sum += grpSum * sc
			}
			dst[r] = sum * s2
		}
	default:
		panic(fmt.Sprintf("qwen35: unsupported QuantFormat %v", w.Format))
	}
}

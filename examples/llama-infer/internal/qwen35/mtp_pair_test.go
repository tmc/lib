package qwen35

import (
	"encoding/binary"
	"math"
	"testing"
)

// mtpB1Row models the lane-local operations and the B1 shuffle tree. Its
// fixture values have modest binary exponents, so the float64 fma is exact
// before conversion to the float32 register.
func mtpB1Row(w CPUWeight, row int, x []float32) float32 {
	fma := func(a, b, c float32) float32 {
		return float32(math.FMA(float64(a), float64(b), float64(c)))
	}
	var lanes [32]float32
	group := 8
	if w.Format == QuantFP8Block {
		group = 16
	}
	chunked := w.Cols - w.Cols%group
	decode := func(col int) float32 {
		i := row*w.Cols + col
		if w.Format == QuantFP8Block {
			return DecodeFP8E4M3(w.Data[i])
		}
		return BF16ToF32(binary.LittleEndian.Uint16(w.Data[2*i:]))
	}
	scale := func(col int) float32 {
		return w.BlockScales[(row/128)*ceilDiv(w.Cols, 128)+col/128]
	}
	for lane := range lanes {
		a := float32(0)
		for base := lane * group; base < chunked; base += 32 * group {
			if w.Format == QuantFP8Block {
				p := float32(0)
				for col := base; col < base+group; col++ {
					p = fma(decode(col), x[col], p)
				}
				a = fma(p, scale(base), a)
			} else {
				for col := base; col < base+group; col++ {
					a = fma(decode(col), x[col], a)
				}
			}
		}
		for col := chunked + lane; col < w.Cols; col += 32 {
			v := decode(col)
			if w.Format == QuantFP8Block {
				v *= scale(col)
			}
			a = fma(v, x[col], a)
		}
		lanes[lane] = a
	}
	for offset := len(lanes) / 2; offset > 0; offset /= 2 {
		for lane := range offset {
			lanes[lane] += lanes[lane+offset]
		}
	}
	return lanes[0]
}

func TestMTPB1Reference(t *testing.T) {
	const rows, cols = 129, 144
	x0, x1 := make([]float32, cols), make([]float32, cols)
	for col := range x0 {
		x0[col], x1[col] = 1, 2
		if col >= 128 {
			x1[col] = -1
		}
	}
	fp8 := CPUWeight{
		Format: QuantFP8Block, Rows: rows, Cols: cols,
		Data: make([]byte, rows*cols), BlockScales: []float32{1, 2, 3, 4},
	}
	for i := range fp8.Data {
		fp8.Data[i] = 0x38 // 1
	}
	bf16 := CPUWeight{Format: QuantBF16, Rows: rows, Cols: cols, Data: make([]byte, rows*cols*2)}
	for i := 0; i < len(bf16.Data); i += 2 {
		binary.LittleEndian.PutUint16(bf16.Data[i:], F32ToBF16(1))
	}
	for _, tc := range []struct {
		w    CPUWeight
		row  int
		want [2]float32
	}{
		{fp8, 0, [2]float32{128 + 2*16, 2*128 - 2*16}},
		{fp8, 128, [2]float32{3*128 + 4*16, 2*3*128 - 4*16}},
		{bf16, 128, [2]float32{144, 2*128 - 16}},
	} {
		got := [2]float32{mtpB1Row(tc.w, tc.row, x0), mtpB1Row(tc.w, tc.row, x1)}
		if got != tc.want {
			t.Errorf("%s row %d = %v, want %v", tc.w.Format, tc.row, got, tc.want)
		}
	}
}

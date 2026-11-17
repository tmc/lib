// SPDX-License-Identifier: Apache-2.0

package quant

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestPackNVFP4WeightErrors(t *testing.T) {
	tests := []struct {
		name       string
		w          []float32
		rows, cols int
	}{
		{"zero_rows", nil, 0, 64},
		{"cols_not_64", make([]float32, 32), 1, 32},
		{"length_mismatch", make([]float32, 63), 1, 64},
		{"nan", append(make([]float32, 63), float32(math.NaN())), 1, 64},
		{"inf", append(make([]float32, 63), float32(math.Inf(-1))), 1, 64},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := PackNVFP4Weight(tt.w, tt.rows, tt.cols); err == nil {
				t.Fatal("PackNVFP4Weight succeeded, want error")
			}
		})
	}
}

// TestPackNVFP4WeightExactGrid packs a weight whose every element is an E2M1
// value times an exact E4M3 block scale times a power-of-two tensor scale,
// with one block at the top of the E4M3 range so amax pins TensorScale.
// Every element must survive the round trip bit for bit.
func TestPackNVFP4WeightExactGrid(t *testing.T) {
	const rows, cols = 4, 128
	const tensorScale = 1.0 / 1024
	blockScales := []float32{448, 1, 0.5, 3, 0.25, 6, 0.125, 1.5, 0, 12, 0.375, 2, 5, 40, 0.0625, 96,
		7, 9, 10, 11, 13, 14, 15, 16, 18, 20, 22, 24, 26, 28, 30, 32}
	w := make([]float32, rows*cols)
	for i := range w {
		w[i] = E2M1Table[(i*7+3)%16] * blockScales[i/16] * tensorScale
	}
	w[0] = 6 * 448 * tensorScale // amax

	q, err := PackNVFP4Weight(w, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	if q.TensorScale != tensorScale {
		t.Fatalf("TensorScale = %v, want %v", q.TensorScale, float32(tensorScale))
	}
	if len(q.Packed) != rows*cols/2 || len(q.Scales) != rows*cols/16 {
		t.Fatalf("len(Packed), len(Scales) = %d, %d, want %d, %d", len(q.Packed), len(q.Scales), rows*cols/2, rows*cols/16)
	}
	got, err := q.Dequantize()
	if err != nil {
		t.Fatal(err)
	}
	for i := range w {
		if got[i] != w[i] {
			t.Fatalf("element %d (block %d) = %v, want %v", i, i/16, got[i], w[i])
		}
	}
}

func TestPackNVFP4WeightAllZero(t *testing.T) {
	q, err := PackNVFP4Weight(make([]float32, 64), 1, 64)
	if err != nil {
		t.Fatal(err)
	}
	if q.TensorScale != 0 {
		t.Errorf("TensorScale = %v, want 0", q.TensorScale)
	}
	y, err := q.GEMV(make([]float32, 64))
	if err != nil {
		t.Fatal(err)
	}
	if y[0] != 0 {
		t.Errorf("y[0] = %v, want 0", y[0])
	}
}

// llamaProjection is one of the seven linear projections of a Llama decoder
// layer, with Llama-3.2-1B's [out, in] shape.
type llamaProjection struct {
	name       string
	rows, cols int
}

var llama32_1BProjections = []llamaProjection{
	{"q_proj", 2048, 2048},
	{"k_proj", 512, 2048},
	{"v_proj", 512, 2048},
	{"o_proj", 2048, 2048},
	{"gate_proj", 8192, 2048},
	{"up_proj", 8192, 2048},
	{"down_proj", 2048, 8192},
}

// TestPackNVFP4WeightLlamaProjections packs the seven Llama-3.2-1B projection
// shapes from Gaussian weights and checks the storage cost, the GEMV oracle
// against an unquantized float64 GEMV, and that the oracle matches a
// block-by-block evaluation straight from the packed bytes.
func TestPackNVFP4WeightLlamaProjections(t *testing.T) {
	if testing.Short() {
		t.Skip("packs 50M weights")
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for _, p := range llama32_1BProjections {
		t.Run(p.name, func(t *testing.T) {
			w := make([]float32, p.rows*p.cols)
			for i := range w {
				w[i] = float32(rng.NormFloat64() * 0.02)
			}
			x := make([]float32, p.cols)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			q, err := PackNVFP4Weight(w, p.rows, p.cols)
			if err != nil {
				t.Fatal(err)
			}
			if got, want := float64(len(q.Packed)+len(q.Scales))/float64(len(w)), 0.5625; got != want {
				t.Errorf("bytes per weight = %v, want %v", got, want)
			}
			y, err := q.GEMV(x)
			if err != nil {
				t.Fatal(err)
			}
			ref := make([]float64, p.rows)
			for r := range ref {
				for c, v := range w[r*p.cols : (r+1)*p.cols] {
					ref[r] += float64(v) * float64(x[c])
				}
			}
			var dot, ny, nr float64
			for r := range ref {
				dot += float64(y[r]) * ref[r]
				ny += float64(y[r]) * float64(y[r])
				nr += ref[r] * ref[r]
			}
			cos := dot / math.Sqrt(ny*nr)
			t.Logf("cosine(NVFP4 GEMV, float GEMV) = %.5f", cos)
			if cos < 0.99 {
				t.Errorf("cosine(NVFP4 GEMV, float GEMV) = %.5f, want >= 0.99", cos)
			}
			for _, r := range []int{0, p.rows / 2, p.rows - 1} {
				if got, want := y[r], gemvRowFromPacked(q, r, x); !closeRel(got, want, 1e-5) {
					t.Errorf("row %d: GEMV = %v, packed-byte evaluation = %v", r, got, want)
				}
			}
		})
	}
}

// gemvRowFromPacked evaluates output row r of q·x directly from the packed
// nibbles and scale bytes, without Dequantize or UnpackE2M1WithE4M3Scale.
func gemvRowFromPacked(q *NVFP4Weight, r int, x []float32) float32 {
	var acc float64
	for kb := 0; kb < q.Cols/16; kb++ {
		s := decodeE4M3Spec(q.Scales[r*q.Cols/16+kb])
		var blk float64
		for i := 0; i < 16; i++ {
			c := kb*16 + i
			nib := q.Packed[(r*q.Cols+c)/2] >> (4 * (c % 2)) & 0xf
			blk += float64(E2M1Table[nib]) * float64(x[c])
		}
		acc += blk * s
	}
	return float32(acc * float64(q.TensorScale))
}

func closeRel(got, want float32, tol float64) bool {
	d := math.Abs(float64(got) - float64(want))
	return d <= tol*math.Max(math.Abs(float64(want)), 1e-6)
}

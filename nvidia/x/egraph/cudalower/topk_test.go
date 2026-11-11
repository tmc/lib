package cudalower

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// moe8Router is Moe8's biased sigmoid top-8 over 256 experts
// (moe8_decode_layer/reference.py:51-53, 418-424, 462-463).
func moe8Router() RowTopK {
	return RowTopK{
		Name: "moe8_route", D: 256, K: 8, X: F32, Bias: F32,
		Score:     MustLambda("(sigmoid (mul $0 0.1767766952966369))"),
		Key:       MustLambda("(add $0 $1)"),
		Normalize: true, Eps: 1e-15, Scale: 1,
	}
}

func TestRowTopKEmulated(t *testing.T) {
	tests := []struct {
		name string
		k    RowTopK
		rows int
	}{
		{"moe8_route", moe8Router(), 11},
		{"plain_bf16", RowTopK{Name: "top4", D: 64, K: 4, X: BF16}, 9},
		{"odd_per", RowTopK{Name: "top3", D: 96, K: 3, X: F32, Bias: BF16, Key: MustLambda("(sub $0 $1)")}, 3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := rand.New(rand.NewPCG(21, 22))
			x := make([]float32, tt.rows*tt.k.D)
			for i := range x {
				x[i] = tt.k.X.Round(float32(r.NormFloat64() * 4))
			}
			// A repeated value in row 0 exercises ties (lower column first).
			x[5], x[40] = 30, 30
			var bias []float32
			bufs := []emuBuf{{"x", tt.k.X.cType(), typed{tt.k.X, f64s(x)}.bytes()}}
			if tt.k.Bias != 0 {
				bias = make([]float32, tt.k.D)
				for i := range bias {
					bias[i] = tt.k.Bias.Round(float32(r.NormFloat64() * 0.05))
				}
				bias[5], bias[40] = 0, 0
				bufs = append(bufs, emuBuf{"bias", tt.k.Bias.cType(), typed{tt.k.Bias, f64s(bias)}.bytes()})
			}
			bufs = append(bufs,
				emuBuf{"ids", "int32_t", poison(4 * tt.rows * tt.k.K)},
				emuBuf{"weights", "float", poison(4 * tt.rows * tt.k.K)})
			src, err := tt.k.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			grid, block := tt.k.Grid(tt.rows)
			args := "x, ids, weights"
			if tt.k.Bias != 0 {
				args = "x, bias, ids, weights"
			}
			out := runEmu(t, src, fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, %s, %d, %s)",
				grid[0], block[0], tt.k.Name, tt.rows, args), bufs...)
			wantIDs, wantW, err := tt.k.Reference(tt.rows, x, bias)
			if err != nil {
				t.Fatal(err)
			}
			gotIDs := bytesI32(out["ids"])
			gotW := bytesF32(out["weights"])
			for i := range wantIDs {
				if gotIDs[i] != wantIDs[i] {
					t.Fatalf("ids[%d] = %d, want %d", i, gotIDs[i], wantIDs[i])
				}
				if d := math.Abs(float64(gotW[i] - wantW[i])); d > 1e-6*math.Abs(float64(wantW[i]))+1e-7 {
					t.Fatalf("weights[%d] = %g, want %g", i, gotW[i], wantW[i])
				}
			}
		})
	}
}

// TestMoe8RouterFormula checks Reference against reference.py's formula for
// one row: the biased scores pick, the unbiased scores weigh.
func TestMoe8RouterFormula(t *testing.T) {
	k := moe8Router()
	r := rand.New(rand.NewPCG(23, 24))
	x := make([]float32, 256)
	bias := make([]float32, 256)
	scores := make([]float64, 256)
	for i := range x {
		x[i] = float32(r.NormFloat64() * 4)
		bias[i] = float32(r.NormFloat64() * 0.1)
		scores[i] = float64(float32(1 / (1 + math.Exp(-float64(x[i])*0.1767766952966369))))
	}
	ids, w, err := k.Reference(1, x, bias)
	if err != nil {
		t.Fatal(err)
	}
	var sum float64
	for _, id := range ids {
		sum += scores[id]
	}
	for s, id := range ids {
		key := float32(scores[id]) + bias[id]
		for c := range 256 {
			if !contains(ids, int32(c)) && float32(scores[c])+bias[c] > key {
				t.Fatalf("slot %d picked %d but %d has a larger biased score", s, id, c)
			}
		}
		if want := scores[id] / (sum + 1e-15); math.Abs(float64(w[s])-want) > 1e-6 {
			t.Errorf("weight %d = %g, want %g", s, w[s], want)
		}
	}
}

func contains(s []int32, v int32) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}

func f64s(v []float32) []float64 {
	out := make([]float64, len(v))
	for i, f := range v {
		out[i] = float64(f)
	}
	return out
}

func bytesI32(b []byte) []int32 {
	out := make([]int32, len(b)/4)
	for i := range out {
		out[i] = int32(uint32(b[4*i]) | uint32(b[4*i+1])<<8 | uint32(b[4*i+2])<<16 | uint32(b[4*i+3])<<24)
	}
	return out
}

func TestRowTopKGolden(t *testing.T) {
	src, err := moe8Router().Source()
	if err != nil {
		t.Fatal(err)
	}
	checkGolden(t, "moe8_route.cu", src)
}

func ExampleRowTopK() {
	k := RowTopK{
		Name: "route", D: 256, K: 8, X: F32, Bias: F32,
		Score:     MustLambda("(sigmoid (mul $0 0.1767766952966369))"),
		Key:       MustLambda("(add $0 $1)"),
		Normalize: true, Eps: 1e-15,
	}
	x := make([]float32, 256)
	x[7], x[200] = 9, 8
	ids, w, _ := k.Reference(1, x, make([]float32, 256))
	fmt.Println(ids[:3])
	fmt.Printf("%.4f\n", w[0])
	// Output:
	// [7 200 0]
	// 0.1792
}

// TestRowTopKMasked runs rows with fewer than K selectable keys: keys of
// -inf (a mask) and NaN are never picked, and the slots past the last
// selectable key get id -1 and weight 0, which ExpertAlign skips. Before
// this, such a slot got id 0x7fffffff, which align reduces mod E into a
// real expert.
func TestRowTopKMasked(t *testing.T) {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	const d, k = 64, 4
	fill := func(n int, v float32) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = v
		}
		return s
	}

	// Identity keys, five rows.
	px := fill(5*d, -inf)
	px[0*d+3], px[0*d+10] = 2, 1 // two finite keys
	for c := range 6 {
		px[1*d+c] = nan // NaN keys and one finite
	}
	px[1*d+7] = -3
	// row 2 is all masked
	for c := range d {
		px[3*d+c] = nan // all NaN
	}
	px[4*d+1], px[4*d+2], px[4*d+4], px[4*d+63], px[4*d+0] = inf, 5, 4, -100, nan // exactly K, +inf first

	// The mask is a -inf bias on the key; the weights come from finite
	// sigmoid scores and normalize over the picked slots only.
	bias := fill(d, -inf)
	bias[2], bias[9] = 0, 0.1
	bx := make([]float32, 3*d)
	for i := range bx {
		bx[i] = float32(i%7) - 3
	}
	for r := range 3 {
		bx[r*d+2], bx[r*d+9] = 4, 1 // sigmoid(4) > sigmoid(1) + 0.1
	}

	sigmoidKey := func(name string, eps float32) RowTopK {
		return RowTopK{Name: name, D: d, K: k, X: F32, Bias: F32,
			Score: MustLambda("(sigmoid $0)"), Key: MustLambda("(add $0 $1)"), Normalize: true, Eps: eps, Scale: 2.5}
	}
	tests := []struct {
		name    string
		k       RowTopK
		x, bias []float32
		wantIDs []int32
	}{
		{"plain", RowTopK{Name: "top4_masked", D: d, K: k, X: F32}, px, nil, []int32{
			3, 10, -1, -1,
			7, -1, -1, -1,
			-1, -1, -1, -1,
			-1, -1, -1, -1,
			1, 2, 4, 63,
		}},
		{"biased", sigmoidKey("top4_bias_masked", 1e-6), bx, bias, []int32{2, 9, -1, -1, 2, 9, -1, -1, 2, 9, -1, -1}},
		// Eps 0: an all-masked row divides 0 by 0 unless empty slots are skipped.
		{"all_masked_normalized", sigmoidKey("top4_all_masked", 0), fill(d, 1), fill(d, -inf), []int32{-1, -1, -1, -1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			nrows := len(tt.x) / d
			wantIDs, wantW, err := tt.k.Reference(nrows, tt.x, tt.bias)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(wantIDs, tt.wantIDs) {
				t.Fatalf("Reference ids = %v, want %v", wantIDs, tt.wantIDs)
			}
			for i, id := range wantIDs {
				if id < 0 && wantW[i] != 0 {
					t.Fatalf("Reference weights[%d] = %g for an empty slot, want 0", i, wantW[i])
				}
			}
			src, err := tt.k.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			bufs := []emuBuf{{"x", "float", typed{F32, f64s(tt.x)}.bytes()}}
			args := "x, ids, weights"
			if tt.k.Bias != 0 {
				bufs = append(bufs, emuBuf{"bias", "float", typed{F32, f64s(tt.bias)}.bytes()})
				args = "x, bias, ids, weights"
			}
			bufs = append(bufs,
				emuBuf{"ids", "int32_t", poison(4 * nrows * k)},
				emuBuf{"weights", "float", poison(4 * nrows * k)})
			grid, block := tt.k.Grid(nrows)
			out := runEmu(t, src, fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, %s, %d, %s)",
				grid[0], block[0], tt.k.Name, nrows, args), bufs...)
			gotIDs, gotW := bytesI32(out["ids"]), bytesF32(out["weights"])
			if !slices.Equal(gotIDs, tt.wantIDs) {
				t.Fatalf("kernel ids = %v, want %v", gotIDs, tt.wantIDs)
			}
			for i := range wantW {
				if math.IsNaN(float64(gotW[i])) || math.Abs(float64(gotW[i]-wantW[i])) > 1e-6*math.Abs(float64(wantW[i]))+1e-7 {
					t.Fatalf("kernel weights[%d] = %g, want %g", i, gotW[i], wantW[i])
				}
			}
		})
	}
}

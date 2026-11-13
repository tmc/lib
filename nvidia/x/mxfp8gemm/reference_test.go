package mxfp8gemm

import (
	"math"
	"math/big"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadtype"
)

// TestE4M3Parts checks every byte against cudadtype's decoder.
func TestE4M3Parts(t *testing.T) {
	for b := range 256 {
		m, e, nan := e4m3Parts(byte(b))
		want := cudadtype.E4M3frombits(byte(b))
		if nan != math.IsNaN(float64(want)) {
			t.Fatalf("byte %#02x: nan = %v, want %v", b, nan, want)
		}
		if !nan && math.Ldexp(float64(m), e) != float64(want) {
			t.Fatalf("byte %#02x: %d×2^%d, want %v", b, m, e, want)
		}
	}
}

// ratDot is Dot computed independently: each element as a big.Rat, each
// product and the sum exact, rounded by big.Rat.
func ratDot(x, w Matrix, r, n int) float32 {
	k := x.Cols
	sum := new(big.Rat)
	for j := range k {
		a := cudadtype.E4M3frombits(x.Data[r*k+j])
		b := cudadtype.E4M3frombits(w.Data[n*k+j])
		sa, sb := x.Scales[(r*k+j)/Block], w.Scales[(n*k+j)/Block]
		if a != a || b != b || sa == 0xff || sb == 0xff {
			return float32(math.NaN())
		}
		p := new(big.Rat).SetFloat64(float64(a))
		p.Mul(p, new(big.Rat).SetFloat64(float64(b)))
		p.Mul(p, pow2(int(sa)+int(sb)-254))
		sum.Add(sum, p)
	}
	f, _ := sum.Float32()
	return f
}

func pow2(e int) *big.Rat {
	if e >= 0 {
		return new(big.Rat).SetInt(new(big.Int).Lsh(big.NewInt(1), uint(e)))
	}
	return new(big.Rat).SetFrac(big.NewInt(1), new(big.Int).Lsh(big.NewInt(1), uint(-e)))
}

// randMatrix returns rows×cols random finite E4M3 bytes with scales drawn
// from [lo, hi].
func randMatrix(r *rand.Rand, rows, cols int, lo, hi byte) Matrix {
	m := Matrix{Rows: rows, Cols: cols, Data: make([]byte, rows*cols), Scales: make([]byte, rows*cols/Block)}
	for i := range m.Data {
		for {
			if b := byte(r.IntN(256)); b&0x7f != 0x7f {
				m.Data[i] = b
				break
			}
		}
	}
	for i := range m.Scales {
		m.Scales[i] = lo + byte(r.IntN(int(hi-lo)+1))
	}
	return m
}

func TestDotExact(t *testing.T) {
	tests := []struct {
		name   string
		k      int
		lo, hi byte
		rows   int
	}{
		{"k32 narrow scales", 32, 120, 130, 400},
		{"k256 narrow scales", 256, 112, 123, 200},
		{"k1920 model scales", 1920, 100, 127, 40},
		{"k128 wide scales", 128, 0, 254, 400},
		{"k512 tiny scales", 512, 0, 20, 100},
		{"k64 huge scales", 64, 230, 254, 200},
	}
	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := rand.New(rand.NewPCG(uint64(i), 1))
			x := randMatrix(r, tt.rows, tt.k, tt.lo, tt.hi)
			w := randMatrix(r, tt.rows, tt.k, tt.lo, tt.hi)
			for j := range tt.rows {
				got, mag := Dot(x, w, j, (j*7)%tt.rows)
				want := ratDot(x, w, j, (j*7)%tt.rows)
				if math.Float32bits(got) != math.Float32bits(want) && !(got == 0 && want == 0) {
					t.Fatalf("row %d: Dot = %v (%#08x), want %v (%#08x)", j, got, math.Float32bits(got), want, math.Float32bits(want))
				}
				var m float64
				for c := range tt.k {
					m += math.Abs(float64(cudadtype.E4M3frombits(x.Data[j*tt.k+c])) * float64(cudadtype.E4M3frombits(w.Data[(j*7)%tt.rows*tt.k+c])) *
						math.Ldexp(1, int(x.Scales[(j*tt.k+c)/Block])+int(w.Scales[((j*7)%tt.rows*tt.k+c)/Block])-254))
				}
				if math.Abs(mag-m) > 1e-12*m {
					t.Fatalf("row %d: mag = %v, want %v", j, mag, m)
				}
			}
		})
	}
}

// row builds a one-row matrix from (element, scale) pairs, one per block,
// the other elements of each block zero.
func row(blocks ...[3]byte) Matrix {
	m := Matrix{Rows: 1, Cols: Block * len(blocks), Data: make([]byte, Block*len(blocks)), Scales: make([]byte, len(blocks))}
	for i, b := range blocks {
		m.Data[i*Block], m.Data[i*Block+1], m.Scales[i] = b[0], b[1], b[2]
	}
	return m
}

func TestDotSpecial(t *testing.T) {
	const (
		one     = 0x38 // 1.0
		sixteen = 0x58 // 16.0
		max     = 0x7e // 448
		tiny    = 0x02 // 2^-8, subnormal
		least   = 0x01 // 2^-9
		neg     = 0x80
	)
	tests := []struct {
		name string
		x, w Matrix
		want float32
	}{
		// 16·16 + 2^-8·2^-8 = 2^8·(1 + 2^-24): a tie, to even.
		{"tie in a block", row([3]byte{sixteen, tiny, 127}), row([3]byte{sixteen, tiny, 127}), 256},
		// 1 + 1.5·2·2^-24 across blocks 24 binades apart: tie, up to even.
		{"tie across blocks", row([3]byte{one, 0, 127}, [3]byte{0x3c, 0, 115}), row([3]byte{one, 0, 127}, [3]byte{0x40, 0, 115}),
			1 + 2*0x1p-23},
		{"cancellation", row([3]byte{max, max | neg, 127}), row([3]byte{max, max, 127}), 0},
		{"overflow", row([3]byte{max, max, 254}), row([3]byte{max, max, 254}), float32(math.Inf(1))},
		{"negative overflow", row([3]byte{max | neg, max | neg, 254}), row([3]byte{max, max, 254}), float32(math.Inf(-1))},
		// 2^-9·2^-9·2^-127·2^-127 = 2^-272, far below float32.
		{"underflow", row([3]byte{least, 0, 0}), row([3]byte{least, 0, 0}), 0},
		// 2^-18·2^(2·(4−127)) = 2^-264: zero; 2^-18·2^(2·64−254) = 2^-144: subnormal.
		{"subnormal", row([3]byte{least, 0, 64}), row([3]byte{least, 0, 64}), 0x1p-144},
		{"half the least subnormal rounds to zero", row([3]byte{least, 0, 61}), row([3]byte{least, 0, 61}), 0},
		// 2^-150 + 2^-192 is just over half the least subnormal.
		{"just over half rounds up", row([3]byte{least, 0, 61}, [3]byte{least, 0, 40}), row([3]byte{least, 0, 61}, [3]byte{least, 0, 40}), 0x1p-149},
		{"nan element", row([3]byte{0x7f, 0, 127}), row([3]byte{one, 0, 127}), float32(math.NaN())},
		{"nan element times zero", row([3]byte{0xff, 0, 127}), row([3]byte{0, 0, 127}), float32(math.NaN())},
		{"nan scale", row([3]byte{one, 0, 0xff}), row([3]byte{one, 0, 127}), float32(math.NaN())},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, _ := Dot(tt.x, tt.w, 0, 0)
			if want := ratDot(tt.x, tt.w, 0, 0); math.Float32bits(want) != math.Float32bits(tt.want) && !(want != want && tt.want != tt.want) {
				t.Fatalf("test case: big.Rat gives %v, case says %v", want, tt.want)
			}
			if math.Float32bits(got) != math.Float32bits(tt.want) && !(got != got && tt.want != tt.want) {
				t.Errorf("Dot = %v (%#08x), want %v (%#08x)", got, math.Float32bits(got), tt.want, math.Float32bits(tt.want))
			}
		})
	}
}

func TestReference(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 5))
	const k, n = 96, 3
	x := randMatrix(r, 11, k, 110, 140)
	w := randMatrix(r, 4*n, k, 110, 140)
	offsets := []int32{0, 3, 3, 9, 10} // group 1 is empty; row 10 is outside
	res, err := Reference(x, w, offsets)
	if err != nil {
		t.Fatal(err)
	}
	if res.Rows != 10 || res.N != n || res.K != k || len(res.Value) != 10*n {
		t.Fatalf("Reference = %d×%d (K %d, %d values), want 10×%d (K %d)", res.Rows, res.N, res.K, len(res.Value), n, k)
	}
	for g := range 4 {
		for i := offsets[g]; i < offsets[g+1]; i++ {
			for j := range n {
				v, mag := Dot(x, w, int(i), g*n+j)
				if res.Value[int(i)*n+j] != v || res.Mag[int(i)*n+j] != mag {
					t.Fatalf("out[%d, %d] = %v, %v; want Dot with weight row %d: %v, %v", i, j, res.Value[int(i)*n+j], res.Mag[int(i)*n+j], g*n+j, v, mag)
				}
			}
		}
	}

	bad := []struct {
		name    string
		x, w    Matrix
		offsets []int32
		want    string
	}{
		{"no groups", x, w, []int32{0}, "at least one group"},
		{"offset not zero", x, w, []int32{1, 2}, "start at 0"},
		{"decreasing", x, w, []int32{0, 5, 4, 6, 7}, "less than"},
		{"past x", x, w, []int32{0, 12}, "cover 12 rows"},
		{"w not divisible", x, w, []int32{0, 1, 2, 3, 4, 5}, "not a positive multiple"},
		{"columns differ", x, randMatrix(r, 4*n, 64, 127, 127), offsets, "columns"},
		{"short data", Matrix{Rows: 2, Cols: 32, Data: make([]byte, 63), Scales: make([]byte, 2)}, w, []int32{0, 1}, "have 63 elements"},
		{"cols not a block", Matrix{Rows: 1, Cols: 48, Data: make([]byte, 48), Scales: make([]byte, 1)}, w, []int32{0, 1}, "multiple of 32"},
	}
	for _, tt := range bad {
		if _, err := Reference(tt.x, tt.w, tt.offsets); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: Reference error %v, want one containing %q", tt.name, err, tt.want)
		}
	}
}

// TestToleranceCoversFloat32Orders checks the claim Tolerance documents:
// float32 sums of the exact products, in index order and reversed, sit
// within it, and with room to spare.
func TestToleranceCoversFloat32Orders(t *testing.T) {
	r := rand.New(rand.NewPCG(8, 8))
	const k = 1920
	x := randMatrix(r, 64, k, 100, 127)
	w := randMatrix(r, 64, k, 100, 127)
	res, err := Reference(x, w, []int32{0, 64})
	if err != nil {
		t.Fatal(err)
	}
	fwd, rev := make([]float32, 64*64), make([]float32, 64*64)
	for i := range 64 {
		for j := range 64 {
			p := make([]float32, k)
			for c := range k {
				p[c] = cudadtype.E4M3frombits(x.Data[i*k+c]) * cudadtype.E4M3frombits(w.Data[j*k+c]) *
					float32(math.Ldexp(1, int(x.Scales[(i*k+c)/Block])+int(w.Scales[(j*k+c)/Block])-254))
			}
			for c := range k {
				fwd[i*64+j] += p[c]
				rev[i*64+j] += p[k-1-c]
			}
		}
	}
	for name, got := range map[string][]float32{"index order": fwd, "reversed": rev} {
		worst, at := res.Compare(got, false)
		if worst > 0.5 {
			t.Errorf("%s: worst %.3g of the bound at %d (got %v, want %v)", name, worst, at, got[at], res.Value[at])
		}
		t.Logf("%s: worst %.3g of the bound", name, worst)
	}
}

func TestCompare(t *testing.T) {
	res := &Result{Rows: 1, N: 5, K: 32, Value: []float32{1, 0, float32(math.NaN()), 3, 1001}, Mag: []float64{2, 0, math.NaN(), 3, 1001}}
	tol := Tolerance(32, 2) // 2^-17
	nan := float32(math.NaN())
	bf := cudadtype.BF16frombits(cudadtype.BF16bits(1001)) // 1000
	tests := []struct {
		name  string
		got   []float32
		bf16  bool
		worst float64
		at    int
	}{
		{"exact", []float32{1, 0, nan, 3, 1001}, false, 0, 0},
		{"half the bound", []float32{1 + float32(tol/2), 0, nan, 3, 1001}, false, 0.5, 0},
		{"over the bound", []float32{1 + float32(2*tol), 0, nan, 3, 1001}, false, 2, 0},
		{"nonzero for exact zero", []float32{1, 0x1p-149, nan, 3, 1001}, false, math.Inf(1), 1},
		{"number for nan", []float32{1, 0, 0, 3, 1001}, false, math.Inf(1), 2},
		{"nan for number", []float32{1, 0, nan, nan, 1001}, false, math.Inf(1), 3},
		{"bf16 rounding allowed", []float32{1, 0, nan, 3, bf}, true, 1 / (Tolerance(32, 1001) + 0x1p-8*(1001+Tolerance(32, 1001)) + 0x1p-134), 4},
		{"bf16 rounding refused for f32", []float32{1, 0, nan, 3, bf}, false, 1 / Tolerance(32, 1001), 4},
		{"wrong length", []float32{1}, false, math.Inf(1), -1},
	}
	for _, tt := range tests {
		worst, at := res.Compare(tt.got, tt.bf16)
		if worst != tt.worst && !(math.Abs(worst-tt.worst) < 1e-9*tt.worst) || at != tt.at {
			t.Errorf("%s: Compare = %v, %d; want %v, %d", tt.name, worst, at, tt.worst, tt.at)
		}
	}
}

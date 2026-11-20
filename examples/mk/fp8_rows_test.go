package main

import (
	"math"
	"math/rand/v2"
	"testing"
)

// e4m3Nearest returns the e4m3 byte nearest to v by search over the 127
// non-negative finite values, ties to the even byte, magnitudes above 448
// saturated to 448, and NaN as 0x7F, with v's sign.
func e4m3Nearest(v float32) uint8 {
	var sign uint8
	if math.Signbit(float64(v)) {
		sign = 0x80
	}
	a := math.Abs(float64(v))
	if math.IsNaN(a) {
		return sign | 0x7f
	}
	if a >= e4m3Max {
		return sign | 0x7e
	}
	best, bestD := uint8(0), math.Inf(1)
	for b := range uint8(0x7f) {
		d := math.Abs(a - float64(DecodeFP8E4M3(b)))
		if d < bestD || d == bestD && b&1 == 0 {
			best, bestD = b, d
		}
	}
	return sign | best
}

// TestEncodeFP8E4M3Exhaustive checks EncodeFP8E4M3 against a search over
// the e4m3 values: on every bfloat16 value, on the midpoint of every pair
// of adjacent e4m3 values and on its float32 neighbours, and on random
// float32 values across the e4m3 range and past it.
func TestEncodeFP8E4M3Exhaustive(t *testing.T) {
	check := func(v float32) {
		t.Helper()
		if got, want := EncodeFP8E4M3(v), e4m3Nearest(v); got != want {
			t.Fatalf("EncodeFP8E4M3(%g = %#08x) = %#02x, want %#02x", v, math.Float32bits(v), got, want)
		}
	}
	for b := range 1 << 16 {
		check(math.Float32frombits(uint32(b) << 16))
	}
	for b := range uint8(0x7e) {
		lo, hi := float64(DecodeFP8E4M3(b)), float64(DecodeFP8E4M3(b+1))
		mid := float32((lo + hi) / 2) // exact: e4m3 values have 4 significant bits
		for _, v := range []float32{mid, math.Nextafter32(mid, 0), math.Nextafter32(mid, 1000)} {
			check(v)
			check(-v)
		}
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for range 1 << 20 {
		check(float32(math.Ldexp(2*rng.Float64()-1, rng.IntN(24)-14)))
	}
	for b := range 256 {
		if v := DecodeFP8E4M3(uint8(b)); !math.IsNaN(float64(v)) && EncodeFP8E4M3(v) != uint8(b) {
			t.Errorf("byte %#02x decodes to %g, which encodes to %#02x", b, v, EncodeFP8E4M3(v))
		}
	}
}

// TestQuantizeActivationRowsE4M3 checks the per-token scale, amax/448,
// and the codes of rows of each kind, an all-zero row's scale of 0
// included.
func TestQuantizeActivationRowsE4M3(t *testing.T) {
	sub := math.Float32frombits(1 << 16) // the least bfloat16 subnormal
	tests := []struct {
		name  string
		row   []float32
		scale float32
		codes map[int]uint8 // index: expected code
	}{
		{"mixed", []float32{1, -3.5, 0.25, 7}, 7.0 / 448, map[int]uint8{3: 0x7e, 1: 0xf6, 0: 0x68}},
		{"negative max", []float32{-448, 1, 0}, 1, map[int]uint8{0: 0xfe, 1: 0x38, 2: 0}},
		{"zero row", []float32{0, 0, 0}, 0, map[int]uint8{0: 0, 1: 0, 2: 0}},
		// 1/scale is infinite here: sub and -sub saturate, and 0 stays 0.
		{"subnormal amax", []float32{sub, -sub, 0}, sub / 448, map[int]uint8{0: 0x7e, 1: 0xfe, 2: 0}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			q, s, err := QuantizeActivationRowsE4M3(tt.row, 1, len(tt.row))
			if err != nil {
				t.Fatal(err)
			}
			if s[0] != tt.scale {
				t.Errorf("scale %g, want %g", s[0], tt.scale)
			}
			for i, want := range tt.codes {
				if q[i] != want {
					t.Errorf("value %d (%g): code %#02x, want %#02x", i, tt.row[i], q[i], want)
				}
			}
		})
	}
}

// TestQuantizeWeightRowsE4M3 checks the per-channel scale, amax*(1/448)
// with amax floored at 1e-10, and its multiplier, 448/amax, computed
// apart from it.
func TestQuantizeWeightRowsE4M3(t *testing.T) {
	inv := float32(1.0 / 448)
	tests := []struct {
		name  string
		row   []float32
		scale float32
		codes map[int]uint8
	}{
		{"mixed", []float32{1, -3.5, 0.25, 7}, 7 * inv, map[int]uint8{3: 0x7e, 1: 0xf6, 0: 0x68}},
		{"zero row", []float32{0, 0}, 1e-10 * inv, map[int]uint8{0: 0, 1: 0}},
		// Below the floor the multiplier is 448/1e-10, so 1e-11 maps
		// to 44.8, code 0x5e (44), rather than to 448.
		{"below the floor", []float32{1e-11, -1e-11}, 1e-10 * inv, map[int]uint8{0: EncodeFP8E4M3(1e-11 * (448 / float32(1e-10))), 1: 0x80 | EncodeFP8E4M3(1e-11*(448/float32(1e-10)))}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			q, s, err := QuantizeWeightRowsE4M3(tt.row, 1, len(tt.row))
			if err != nil {
				t.Fatal(err)
			}
			if s[0] != tt.scale {
				t.Errorf("scale %g, want %g", s[0], tt.scale)
			}
			for i, want := range tt.codes {
				if q[i] != want {
					t.Errorf("value %d (%g): code %#02x, want %#02x", i, tt.row[i], q[i], want)
				}
			}
		})
	}
	// The scale and the multiplier are not reciprocals bit for bit, which
	// is why both are computed as SGLang computes them.
	differ := 0
	for a := float32(1); a < 2; a = math.Nextafter32(a, 2) {
		if (a*inv)*(448/a) != 1 {
			differ++
		}
		if differ > 0 {
			break
		}
	}
	if differ == 0 {
		t.Error("amax*(1/448) and 448/amax are reciprocals for every amax in [1, 2)")
	}
}

// TestQuantizeRowsE4M3HalfStep checks, for both quantizers, that every
// value dequantizes to within half an e4m3 step of its scaled value.
func TestQuantizeRowsE4M3HalfStep(t *testing.T) {
	const rows, k = 16, 300
	rng := rand.New(rand.NewPCG(3, 4))
	x := make([]float32, rows*k)
	for i := range x {
		x[i] = float32(rng.NormFloat64() * math.Ldexp(1, rng.IntN(8)-4))
	}
	for _, quant := range []struct {
		name string
		f    func([]float32, int, int) ([]uint8, []float32, error)
	}{
		{"activation", QuantizeActivationRowsE4M3},
		{"weight", QuantizeWeightRowsE4M3},
	} {
		q, s, err := quant.f(x, rows, k)
		if err != nil {
			t.Fatal(err)
		}
		for i := range x {
			u := float64(x[i]) / float64(s[i/k])
			// Half a step: 2^(e-4) for |u| in [2^e, 2^(e+1)), e >= -6;
			// 2^-10 below 2^-6, where the step is the subnormal 2^-9.
			// The scale is within an ulp of amax/448, which a 2^-20
			// relative allowance covers.
			half := math.Ldexp(1, -10)
			if _, e := math.Frexp(math.Abs(u)); e-1 >= -6 {
				half = math.Ldexp(1, e-1-4)
			}
			if d := math.Abs(float64(DecodeFP8E4M3(q[i])) - u); d > half*(1+0x1p-20) {
				t.Fatalf("%s value %d: %g scales to %g, dequantizes to %g, off by %g > %g", quant.name, i, x[i], u, DecodeFP8E4M3(q[i]), d, half)
			}
		}
	}
}

func TestQuantizeRowsE4M3Errors(t *testing.T) {
	inf := float32(math.Inf(1))
	nan := float32(math.NaN())
	for _, tt := range []struct {
		name    string
		x       []float32
		rows, k int
	}{
		{"short", make([]float32, 5), 2, 3},
		{"infinity", []float32{1, inf}, 1, 2},
		{"NaN", []float32{nan, 1}, 2, 1},
	} {
		if _, _, err := QuantizeActivationRowsE4M3(tt.x, tt.rows, tt.k); err == nil {
			t.Errorf("activation %s: no error", tt.name)
		}
		if _, _, err := QuantizeWeightRowsE4M3(tt.x, tt.rows, tt.k); err == nil {
			t.Errorf("weight %s: no error", tt.name)
		}
	}
}

func TestQuantizeWeightRowsBF16E4M3(t *testing.T) {
	w := []uint16{bf16Bits(1), bf16Bits(-2), bf16Bits(0.5), bf16Bits(4)}
	q, s, err := QuantizeWeightRowsBF16E4M3(w, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	inv := float32(1.0 / 448)
	if s[0] != 2*inv || s[1] != 4*inv {
		t.Errorf("scales %v, want [%g %g]", s, 2*inv, 4*inv)
	}
	if q[1] != 0xfe || q[3] != 0x7e || q[0] != 0x76 || q[2] != 0x66 {
		t.Errorf("codes % x, want 76 fe 66 7e", q)
	}
}

// fp8RowsReference returns y[r][j] = sx[r]·sw[j]·Σ_i e4m3(qx[r][i])·e4m3(qw[j][i]),
// plus y0[r][j] when accumulating, in float64. The sum is exact: each
// product of two e4m3 values is a multiple of 2⁻¹⁸ below 2¹⁸, so a sum of
// fewer than 2¹⁷ of them needs at most 53 significant bits.
func fp8RowsReference(qx []uint8, sx []float32, qw []uint8, sw []float32, y0 []float32, rows, n, k int, accumulate bool) []float64 {
	y := make([]float64, rows*n)
	for r := range rows {
		for j := range n {
			var sum float64
			for i := range k {
				sum += float64(DecodeFP8E4M3(qx[r*k+i])) * float64(DecodeFP8E4M3(qw[j*k+i]))
			}
			v := float64(sx[r]) * float64(sw[j]) * sum
			if accumulate {
				v += float64(y0[r*n+j])
			}
			y[r*n+j] = v
		}
	}
	return y
}

// TestFP8RowsReferenceExact checks that fp8RowsReference's sum is exact
// at the largest k the device step uses, with every product at the
// extremes of the e4m3 range.
func TestFP8RowsReferenceExact(t *testing.T) {
	const k = 14336
	qx := make([]uint8, k)
	qw := make([]uint8, k)
	for i := range k {
		qx[i], qw[i] = 0x7e, 0x7e // 448·448
		if i%2 == 1 {
			qx[i], qw[i] = 0x01, 0x01 // 2⁻⁹·2⁻⁹
		}
	}
	got := fp8RowsReference(qx, []float32{1}, qw, []float32{1}, nil, 1, 1, k, false)[0]
	want := float64(k/2)*448*448 + float64(k/2)*math.Ldexp(1, -18)
	if got != want {
		t.Errorf("sum %v, want %v", got, want)
	}
}

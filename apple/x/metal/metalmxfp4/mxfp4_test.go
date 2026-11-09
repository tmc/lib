package metalmxfp4

import (
	"math"
	"testing"
)

func TestMetalMXFP4Roundtrip(t *testing.T) {
	groupSize := 32
	numElements := 128
	src := make([]float32, numElements)
	for i := range src {
		src[i] = float32(math.Cos(float64(i+1)*0.2)) * 4.0
	}

	packed, scales, err := Quantize(src, groupSize)
	if err != nil {
		t.Fatalf("Quantize: %v", err)
	}

	dst := make([]float32, numElements)
	if err := Dequantize(packed, scales, groupSize, dst); err != nil {
		t.Fatalf("Dequantize: %v", err)
	}

	for i := 0; i < numElements; i++ {
		diff := float32(math.Abs(float64(src[i] - dst[i])))
		if diff > 1.5 {
			t.Errorf("element %d diff %f too large", i, diff)
		}
	}
}

// TestE2M1bits checks e2m1bits against the rounding rule of
// cvt.rn.satfinite.e2m1x2.f32, the rule NVIDIA GPUs apply to FP4 weights:
// to nearest, ties to even, saturating finite overflow and ±Inf to ±6, NaN
// of either sign to +6, and a value rounding to zero keeping its sign. Rows
// with a finite magnitude of at most 6 also go through Quantize with a group
// scale of exactly 1.
func TestE2M1bits(t *testing.T) {
	tests := []struct {
		name string
		in   float32
		want uint8
	}{
		{"+0", 0, 0x0},
		{"-0", float32(math.Copysign(0, -1)), 0x8},
		{"0.1 to 0", 0.1, 0x0},
		{"-0.1 to -0", -0.1, 0x8},
		{"tie 0.25 to 0", 0.25, 0x0},
		{"tie 0.75 to 1", 0.75, 0x2},
		{"tie 1.25 to 1", 1.25, 0x2},
		{"tie 1.75 to 2", 1.75, 0x4},
		{"tie 2.5 to 2", 2.5, 0x4},
		{"tie 3.5 to 4", 3.5, 0x6},
		{"tie 5 to 4", 5, 0x6},
		{"tie -0.25 to -0", -0.25, 0x8},
		{"tie -0.75 to -1", -0.75, 0xa},
		{"tie -1.25 to -1", -1.25, 0xa},
		{"tie -1.75 to -2", -1.75, 0xc},
		{"tie -2.5 to -2", -2.5, 0xc},
		{"tie -3.5 to -4", -3.5, 0xe},
		{"tie -5 to -4", -5, 0xe},
		{"above tie", 0.7500001, 0x2},
		{"below tie", 1.7499999, 0x3},
		{"above 5", 5.0000005, 0x7},
		{"6", 6, 0x7},
		{"-6", -6, 0xf},
		{"overflow", 7, 0x7},
		{"negative overflow", -1e30, 0xf},
		{"max float", math.MaxFloat32, 0x7},
		{"+Inf", float32(math.Inf(1)), 0x7},
		{"-Inf", float32(math.Inf(-1)), 0xf},
		{"NaN", float32(math.NaN()), 0x7},
		{"-NaN", math.Float32frombits(0xffc00000), 0x7},
	}
	for _, tt := range tests {
		if got := e2m1bits(tt.in); got != tt.want {
			t.Errorf("%s: e2m1bits(%v) = %#x (%v), want %#x (%v)", tt.name, tt.in, got, E2M1Table[got], tt.want, E2M1Table[tt.want])
		}
		if !(math.Abs(float64(tt.in)) <= 6) {
			continue
		}
		packed, _, err := Quantize([]float32{6, tt.in}, 2)
		if err != nil {
			t.Fatalf("Quantize(%v): %v", tt.in, err)
		}
		if got := packed[0] >> 4; got != tt.want {
			t.Errorf("%s: Quantize code(%v) = %#x, want %#x", tt.name, tt.in, got, tt.want)
		}
	}
}

// TestE2M1bitsNearest checks e2m1bits against a brute-force search of the
// grid, breaking ties toward the even code, on a sweep of [-7, 7] and on the
// float32 neighbours of every midpoint.
func TestE2M1bitsNearest(t *testing.T) {
	nearest := func(f float32) uint8 {
		a := math.Abs(float64(f))
		best := uint8(0)
		for c := uint8(1); c < 8; c++ {
			d, bd := math.Abs(a-float64(E2M1Table[c])), math.Abs(a-float64(E2M1Table[best]))
			if d < bd || d == bd && c%2 == 0 {
				best = c
			}
		}
		if math.Signbit(float64(f)) {
			best |= 0x8
		}
		return best
	}
	var in []float32
	for i := -7 * 1024; i <= 7*1024; i++ {
		in = append(in, float32(i)/1024)
	}
	for _, m := range []float32{0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5} {
		for _, f := range []float32{m, -m} {
			in = append(in, math.Nextafter32(f, 0), math.Nextafter32(f, 8*f))
		}
	}
	for _, f := range in {
		if got, want := e2m1bits(f), nearest(f); got != want {
			t.Fatalf("e2m1bits(%v) = %#x, nearest = %#x", f, got, want)
		}
	}
}

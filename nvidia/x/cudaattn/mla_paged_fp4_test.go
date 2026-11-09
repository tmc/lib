package cudaattn

import (
	"math"
	"testing"
)

// TestQuantizeFP4BlocksRounding checks that quantizeFP4Blocks rounds elements
// as cvt.rn.satfinite.e2m1x2.f32 does: to nearest, ties to even, a value
// rounding to zero keeping its sign, and NaN of either sign encoding as +6.
// The block holds 6 so that its scale is exactly 1 and element 1 reaches the
// rounding unscaled. A finite overflow or an infinity sets the block scale
// instead, so neither reaches the rounding unscaled and neither has a row.
func TestQuantizeFP4BlocksRounding(t *testing.T) {
	tests := []struct {
		name string
		in   float32
		want uint8
	}{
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
		{"+0", 0, 0x0},
		{"-0", float32(math.Copysign(0, -1)), 0x8},
		{"-0.1 to -0", -0.1, 0x8},
		{"6", 6, 0x7},
		{"-6", -6, 0xf},
		{"NaN", float32(math.NaN()), 0x7},
		{"-NaN", math.Float32frombits(0xffc00000), 0x7},
	}
	for _, tt := range tests {
		out, scales := quantizeFP4Blocks([]float32{6, tt.in}, 2)
		if scales[0] != 1 {
			t.Fatalf("%s: block scale = %v, want 1", tt.name, scales[0])
		}
		if got := out[0] >> 4; got != tt.want {
			t.Errorf("%s: code(%v) = %#x, want %#x", tt.name, tt.in, got, tt.want)
		}
	}
}

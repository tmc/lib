package cudalower

import (
	"fmt"
	"math"
	"testing"
)

// e2m1EncodeTests are the cases of cvt.rn.satfinite.e2m1x2.f32 rounding:
// nearest, ties to even, ±6 on overflow, +6 for NaN, signed zero.
var e2m1EncodeTests = []struct {
	name string
	in   float32
	want uint8
}{
	{"+0", 0, 0x0},
	{"-0", float32(math.Copysign(0, -1)), 0x8},
	{"0.5", 0.5, 0x1},
	{"1", 1, 0x2},
	{"1.5", 1.5, 0x3},
	{"2", 2, 0x4},
	{"3", 3, 0x5},
	{"4", 4, 0x6},
	{"6", 6, 0x7},
	{"-0.5", -0.5, 0x9},
	{"-1", -1, 0xa},
	{"-1.5", -1.5, 0xb},
	{"-2", -2, 0xc},
	{"-3", -3, 0xd},
	{"-4", -4, 0xe},
	{"-6", -6, 0xf},
	{"tie 0.25", 0.25, 0x0},
	{"tie 0.75", 0.75, 0x2},
	{"tie 1.25", 1.25, 0x2},
	{"tie 1.75", 1.75, 0x4},
	{"tie 2.5", 2.5, 0x4},
	{"tie 3.5", 3.5, 0x6},
	{"tie 5", 5, 0x6},
	{"tie -0.25", -0.25, 0x8},
	{"tie -0.75", -0.75, 0xa},
	{"tie -1.25", -1.25, 0xa},
	{"tie -1.75", -1.75, 0xc},
	{"tie -2.5", -2.5, 0xc},
	{"tie -3.5", -3.5, 0xe},
	{"tie -5", -5, 0xe},
	{"above tie 0.75", 0.7500001, 0x2},
	{"below tie 0.75", 0.7499999, 0x1},
	{"below tie 1.75", 1.7499999, 0x3},
	{"below tie 3.5", 3.4999998, 0x5},
	{"above tie 5", 5.0000005, 0x7},
	{"subnormal 0.1", 0.1, 0x0},
	{"subnormal 0.3", 0.3, 0x1},
	{"subnormal -0.1", -0.1, 0x8},
	{"subnormal -0.3", -0.3, 0x9},
	{"float32 subnormal", math.Float32frombits(1), 0x0},
	{"overflow 7", 7, 0x7},
	{"overflow -100", -100, 0xf},
	{"overflow max float32", math.MaxFloat32, 0x7},
	{"+Inf", float32(math.Inf(1)), 0x7},
	{"-Inf", float32(math.Inf(-1)), 0xf},
	{"NaN", float32(math.NaN()), 0x7},
	{"-NaN", float32(-math.NaN()), 0x7},
}

func TestEncodeE2M1(t *testing.T) {
	for _, tt := range e2m1EncodeTests {
		if got := EncodeE2M1(tt.in); got != tt.want {
			t.Errorf("EncodeE2M1(%v) [%s] = %#x, want %#x", tt.in, tt.name, got, tt.want)
		}
	}
}

// TestEncodeE2M1Emulated runs eg_f32_to_e2m1_code, the device helper the
// dynamic NVFP4 quantizers pack activations with, on the same cases.
func TestEncodeE2M1Emulated(t *testing.T) {
	in := make([]float32, len(e2m1EncodeTests))
	for i, tt := range e2m1EncodeTests {
		in[i] = tt.in
	}
	launch := fmt.Sprintf("for (int i = 0; i < %d; ++i) out[i] = eg_f32_to_e2m1_code(in[i]);", len(in))
	res := runEmu(t, dynQuantDeviceHelpers, launch,
		emuBuf{"out", "uint8_t", poison(len(in))},
		emuBuf{"in", "float", f32Bytes(in)},
	)
	for i, tt := range e2m1EncodeTests {
		if got := res["out"][i]; got != tt.want {
			t.Errorf("eg_f32_to_e2m1_code(%v) [%s] = %#x, want %#x", tt.in, tt.name, got, tt.want)
		}
	}
}

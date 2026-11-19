package tcgen05

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/eval"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func TestUE8M0AndFP6Packing(t *testing.T) {
	// 1. Verify EncodeUE8M0 and DecodeUE8M0 match cuda across all 256 codes and boundaries.
	for c := range 256 {
		b := uint8(c)
		if got, want := math.Float32bits(DecodeUE8M0(b)), math.Float32bits(cuda.E8M0frombits(b)); got != want {
			t.Fatalf("DecodeUE8M0(%#02x) bits=%#08x, want %#08x", b, got, want)
		}
	}
	if got := EncodeUE8M0(1.0); got != 127 {
		t.Fatalf("EncodeUE8M0(1.0) = %d, want 127", got)
	}
	if got := DecodeUE8M0(127); got != 1.0 {
		t.Fatalf("DecodeUE8M0(127) = %v, want 1.0", got)
	}
	if got := EncodeUE8M0(float32(math.NaN())); got != 0xFF {
		t.Fatalf("EncodeUE8M0(NaN) = 0x%x, want 0xFF", got)
	}
	if got := EncodeUE8M0(math.Float32frombits(0xffc00001)); got != 0xFF {
		t.Fatalf("EncodeUE8M0(-NaN) = 0x%x, want 0xFF", got)
	}
	for _, neg := range []float32{0, float32(math.Copysign(0, -1)), -1.0, float32(math.Inf(-1))} {
		if got := EncodeUE8M0(neg); got != 0 {
			t.Fatalf("EncodeUE8M0(%v) = %d, want 0", neg, got)
		}
	}
	if !math.IsNaN(float64(DecodeUE8M0(0xFF))) {
		t.Fatalf("DecodeUE8M0(0xFF) = %v, want NaN", DecodeUE8M0(0xFF))
	}
	for e := -20; e <= 20; e++ {
		wantScale := float32(math.Ldexp(1.0, e))
		code := EncodeUE8M0(wantScale)
		if int(code) != e+127 {
			t.Fatalf("EncodeUE8M0(2^%d) = %d, want %d", e, code, e+127)
		}
		if got := DecodeUE8M0(code); got != wantScale {
			t.Fatalf("DecodeUE8M0(%d) = %v, want %v", code, got, wantScale)
		}
		// Verify smallest power-of-two >= scale for intermediate value 1.5 * 2^(e-1).
		mid := float32(math.Ldexp(1.5, e-1))
		if gotCode := EncodeUE8M0(mid); int(gotCode) != e+127 {
			t.Fatalf("EncodeUE8M0(%v) = %d, want %d", mid, gotCode, e+127)
		}
	}

	// 2. Verify QuantizeMXFP8E4M3 and DequantizeMXFP8E4M3 on 32-element blocks.
	src := make([]float32, 64)
	for i := range 32 {
		src[i] = float32((i%8)-4) * 2.0 // exact E4M3 values at scale = 1.0
	}
	for i := 32; i < 64; i++ {
		src[i] = float32((i%8)-4) * 16.0 // scaled block
	}
	codes, scales := QuantizeMXFP8E4M3(src)
	if len(codes) != 64 || len(scales) != 2 {
		t.Fatalf("QuantizeMXFP8E4M3 lengths = (%d, %d), want (64, 2)", len(codes), len(scales))
	}
	deq := DequantizeMXFP8E4M3(codes, scales)
	for i, want := range src {
		if deq[i] != want {
			t.Fatalf("DequantizeMXFP8E4M3[%d] = %v, want %v", i, deq[i], want)
		}
	}

	// 3. Verify EncodeFP6E3M2 / DecodeFP6E3M2 and EncodeFP6E2M3 / DecodeFP6E2M3 across all 64 codes.
	if got := DecodeFP6E3M2(31); got != 28.0 {
		t.Fatalf("DecodeFP6E3M2(31) = %v, want 28.0", got)
	}
	if got := DecodeFP6E3M2(63); got != -28.0 {
		t.Fatalf("DecodeFP6E3M2(63) = %v, want -28.0", got)
	}
	if got := DecodeFP6E2M3(31); got != 7.5 {
		t.Fatalf("DecodeFP6E2M3(31) = %v, want 7.5", got)
	}
	for code := uint8(0); code < 64; code++ {
		v32 := DecodeFP6E3M2(code)
		if got := EncodeFP6E3M2(v32); got != code {
			t.Fatalf("EncodeFP6E3M2(DecodeFP6E3M2(%d=%v)) = %d, want %d", code, v32, got, code)
		}
		v23 := DecodeFP6E2M3(code)
		if got := EncodeFP6E2M3(v23); got != code {
			t.Fatalf("EncodeFP6E2M3(DecodeFP6E2M3(%d=%v)) = %d, want %d", code, v23, got, code)
		}
	}

	// 4. Verify PackFP6x4 and UnpackFP6x4 round-trip across all 6-bit combinations.
	rng := rand.New(rand.NewPCG(11, 22))
	for trial := range 512 {
		c0 := uint8((trial + rng.IntN(64)) & 0x3f)
		c1 := uint8((trial*3 + rng.IntN(64)) & 0x3f)
		c2 := uint8((trial*7 + rng.IntN(64)) & 0x3f)
		c3 := uint8((trial*13 + rng.IntN(64)) & 0x3f)
		packed := PackFP6x4(c0, c1, c2, c3)
		wantB0 := c0 | (c1 << 6)
		wantB1 := (c1 >> 2) | (c2 << 4)
		wantB2 := (c2 >> 4) | (c3 << 2)
		if packed != [3]uint8{wantB0, wantB1, wantB2} {
			t.Fatalf("PackFP6x4(%d,%d,%d,%d) = %v, want [%d %d %d]",
				c0, c1, c2, c3, packed, wantB0, wantB1, wantB2)
		}
		unpacked := UnpackFP6x4(packed)
		if unpacked != [4]uint8{c0, c1, c2, c3} {
			t.Fatalf("UnpackFP6x4(%v) = %v, want [%d %d %d %d]",
				packed, unpacked, c0, c1, c2, c3)
		}
	}
}

func TestTCGen05MXFP8AndW4A8GEMM(t *testing.T) {
	cases := []struct {
		name         string
		mixedW4A8    bool
		useShiftDown bool
	}{
		{name: "pure_mxfp8", mixedW4A8: false, useShiftDown: false},
		{name: "mixed_w4a8", mixedW4A8: true, useShiftDown: false},
		{name: "mxfp8_shift_down", mixedW4A8: false, useShiftDown: true},
		{name: "w4a8_shift_down", mixedW4A8: true, useShiftDown: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			k := TCGen05MXFP8GEMM{
				Name:         "test_" + tc.name,
				M:            128,
				N:            128,
				K:            64,
				MixedW4A8:    tc.mixedW4A8,
				UseShiftDown: tc.useShiftDown,
			}

			for _, target := range []layout.Target{layout.SM100A, layout.SM103A} {
				sum, err := layout.VerifyTrace(target, k.TraceEvents())
				if err != nil {
					t.Fatalf("VerifyTrace(%s) failed: %v", target, err)
				}
				wantShifts := 0
				if tc.useShiftDown {
					wantShifts = 1
				}
				if sum.CTAs != 1 || sum.CTAGroup != 1 || sum.MaxAllocatedColumns != 160 || sum.Copies != 1 || sum.MMAs != 1 || sum.Shifts != wantShifts || sum.Loads != 4 {
					t.Fatalf("VerifyTrace(%s) unexpected summary: %+v", target, sum)
				}
			}

			src, err := k.CUDA()
			if err != nil {
				t.Fatalf("CUDA() failed: %v", err)
			}
			for _, want := range []string{
				"tcgen05.cp.cta_group::1.32x128b.warpx4",
				"tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X",
				"tcgen05.ld.sync.aligned.32x32b.x1.b32",
				"elect.sync",
			} {
				if !strings.Contains(src, want) {
					t.Fatalf("CUDA() missing %q", want)
				}
			}
			if tc.useShiftDown && !strings.Contains(src, "tcgen05.shift.cta_group::1.down") {
				t.Fatalf("CUDA() with UseShiftDown=true missing tcgen05.shift.cta_group::1.down")
			}

			rng := rand.New(rand.NewPCG(101, 202))
			aF32 := make([]float32, k.M*k.K)
			bF32 := make([]float32, k.N*k.K)
			for i := range aF32 {
				aF32[i] = float32(rng.IntN(7)-3) * 0.5
			}
			for i := range bF32 {
				bF32[i] = float32(rng.IntN(7)-3) * 0.5
			}

			aData, aScales := QuantizeMXFP8E4M3(aF32)
			var bData, bScales []uint8
			if tc.mixedW4A8 {
				bData, bScales = QuantizeMXFP4E2M1(bF32)
			} else {
				bData, bScales = QuantizeMXFP8E4M3(bF32)
			}

			want, err := k.Reference(aData, aScales, bData, bScales)
			if err != nil {
				t.Fatalf("Reference() failed: %v", err)
			}

			grid, block := k.Grid()
			launch := fmt.Sprintf("eg_emu_launch(dim3(%d, %d, %d), dim3(%d, %d, %d), 0, %s, a_data, a_scales, b_data, b_scales, out)",
				grid[0], grid[1], grid[2], block[0], block[1], block[2], k.Name)
			res := runEmu(t, src, launch,
				emuBuf{"a_data", "uint8_t", aData},
				emuBuf{"a_scales", "uint8_t", aScales},
				emuBuf{"b_data", "uint8_t", bData},
				emuBuf{"b_scales", "uint8_t", bScales},
				emuBuf{"out", "float", poison(4 * k.M * k.N)},
			)
			got := bytesF32(res["out"])

			var maxDiff float64
			for i := range want {
				diff := math.Abs(float64(got[i] - want[i]))
				if diff > maxDiff {
					maxDiff = diff
				}
				if math.IsNaN(float64(got[i])) || diff != 0 {
					t.Fatalf("out[%d] = %g, want %g (diff %g)", i, got[i], want[i], diff)
				}
			}
			if maxDiff != 0 {
				t.Fatalf("maxDiff = %g, want 0", maxDiff)
			}
		})
	}
}

func ExampleTCGen05MXFP8GEMM() {
	k := TCGen05MXFP8GEMM{
		Name:         "blackwell_w4a8_shift_gemm",
		M:            128,
		N:            128,
		K:            64,
		MixedW4A8:    true,
		UseShiftDown: true,
	}
	idesc, _ := k.InstDescriptor()
	dec, _ := DecodeInstDesc(KindMXF8F6F4, idesc)
	sum, err := layout.VerifyTrace(layout.SM100A, k.TraceEvents())
	src, _ := k.CUDA()
	fmt.Printf("0x%08x\n", idesc)
	fmt.Println(
		err == nil,
		dec.AType,
		dec.BType,
		dec.ScaleType,
		sum.MMAs,
		sum.Shifts,
		strings.Contains(src, "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X"),
		strings.Contains(src, "tcgen05.shift.cta_group::1.down"),
	)
	// Output:
	// 0x08a01400
	// true e4m3 e2m1 ue8m0 1 1 true true
}

func TestEncodeE2M1(t *testing.T) {
	inf := float32(math.Inf(1))
	tests := []struct {
		v    float32
		want uint8
	}{
		{0, 0x0},
		{float32(math.Copysign(0, -1)), 0x8},
		{0.25, 0x0}, // ties go to the even code
		{0.75, 0x2},
		{1.25, 0x2},
		{1.75, 0x4},
		{2.5, 0x4},
		{3.5, 0x6},
		{5, 0x6},
		{-0.25, 0x8},
		{-0.75, 0xa},
		{-1.25, 0xa},
		{-1.75, 0xc},
		{-2.5, 0xc},
		{-3.5, 0xe},
		{-5, 0xe},
		{0.1, 0x0}, // below the subnormal 0.5's half-step
		{0.3, 0x1},
		{-0.1, 0x8},
		{-3, 0xd},
		{6, 0x7},
		{7, 0x7}, // magnitudes above 6 saturate
		{1e8, 0x7},
		{math.MaxFloat32, 0x7},
		{inf, 0x7},
		{-inf, 0xf},
		{-1e30, 0xf},
		{float32(math.NaN()), 0x7}, // NaN becomes +6
		{float32(-math.NaN()), 0x7},
	}
	for _, tt := range tests {
		if got := EncodeE2M1(tt.v); got != tt.want {
			t.Errorf("EncodeE2M1(%v) = %#x, want %#x", tt.v, got, tt.want)
		}
	}
	for c := range uint8(16) {
		if got := EncodeE2M1(FromE2M1(c)); got != c && !(c == 0x8 && got == 0x8) {
			t.Errorf("EncodeE2M1(FromE2M1(%#x)) = %#x", c, got)
		}
	}
}

// TestEncodeUE8M0MatchesCudaSweep sweeps EncodeUE8M0 and FromUE8M0Bits against
// x/cuda across Stride: 257 (16,711,936 float32 patterns across all 10 IEEE
// classes) plus all 524,288 upper-16-bit binade/subnormal/tie/non-finite
// boundary patterns, with eval.Control and a perturbed-reference Sweep check.
func TestEncodeUE8M0MatchesCudaSweep(t *testing.T) {
	for c := range 256 {
		b := uint8(c)
		if got, want := math.Float32bits(FromUE8M0Bits(b)), math.Float32bits(cuda.E8M0frombits(b)); got != want {
			t.Fatalf("FromUE8M0Bits(%#02x) bits=%#08x, want %#08x", b, got, want)
		}
	}
	wantUE8M0 := func(x uint32) uint32 {
		f := math.Float32frombits(x)
		if f <= 0 {
			return 0
		}
		return uint32(cuda.E8M0bits(f))
	}
	spec := eval.Spec{
		In:     eval.Float32,
		Stride: 257,
		Eval: func(in, out []uint32) error {
			for i, x := range in {
				out[i] = uint32(EncodeUE8M0(math.Float32frombits(x)))
			}
			return nil
		},
		Want: wantUE8M0,
	}
	controls := []uint32{
		0x00000000, 0x80000000, 0x00400001, 0x80400001,
		0x3f800000, 0xbf800000, 0x7f800000, 0xff800000,
		0x7fc00000, 0xffc00001,
	}
	if err := eval.Control(spec, controls); err != nil {
		t.Fatalf("Control: %v", err)
	}
	badSpec := spec
	badSpec.Stride = 65537
	badSpec.Want = func(x uint32) uint32 {
		if x == 0x3f800000 || x == 0x00000000 {
			return wantUE8M0(x) ^ 1
		}
		return wantUE8M0(x)
	}
	badTally, err := eval.Sweep(badSpec)
	if err != nil {
		t.Fatalf("perturbed Sweep: %v", err)
	}
	if badTally.Mismatches() == 0 {
		t.Fatal("perturbed Sweep mismatches = 0, want > 0")
	}

	tally, err := eval.Sweep(spec)
	if err != nil {
		t.Fatalf("Sweep: %v", err)
	}
	if err := tally.Err(); err != nil {
		t.Fatalf("%v", err)
	}

	lows := []uint32{0x0000, 0x0001, 0x3fff, 0x4000, 0x7fff, 0x8000, 0x8001, 0xffff}
	for hi := range uint32(1 << 16) {
		for _, lo := range lows {
			x := hi<<16 | lo
			if g, w := uint32(EncodeUE8M0(math.Float32frombits(x))), wantUE8M0(x); g != w {
				t.Fatalf("boundary %#08x: got %#02x, want %#02x", x, g, w)
			}
		}
	}
}

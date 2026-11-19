package cuda_test

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestE5M2HandTable(t *testing.T) {
	// Derived from format parameters S=1, E=5, M=2, bias=15 (IEEE binary8).
	decodeTests := []struct {
		name string
		code uint8
		want uint32 // float32 bit pattern
	}{
		{"+0", 0x00, 0x00000000},
		{"-0", 0x80, 0x80000000},
		{"smallest subnormal 2^-16", 0x01, math.Float32bits(float32(math.Ldexp(1, -16)))},
		{"largest subnormal 3*2^-16", 0x03, math.Float32bits(float32(math.Ldexp(3, -16)))},
		{"-smallest subnormal", 0x81, math.Float32bits(-float32(math.Ldexp(1, -16)))},
		{"smallest normal 2^-14", 0x04, math.Float32bits(float32(math.Ldexp(1, -14)))},
		{"1.0", 0x3c, math.Float32bits(1.0)},
		{"1.25", 0x3d, math.Float32bits(1.25)},
		{"1.5", 0x3e, math.Float32bits(1.5)},
		{"1.75", 0x3f, math.Float32bits(1.75)},
		{"2.0", 0x40, math.Float32bits(2.0)},
		{"largest finite 57344", 0x7b, math.Float32bits(57344)},
		{"-largest finite -57344", 0xfb, math.Float32bits(-57344)},
		{"+inf", 0x7c, 0x7f800000},
		{"-inf", 0xfc, 0xff800000},
	}
	for _, tt := range decodeTests {
		got := math.Float32bits(cuda.E5M2frombits(tt.code))
		if got != tt.want {
			t.Errorf("%s: E5M2frombits(%#02x) = %#08x, want %#08x", tt.name, tt.code, got, tt.want)
		}
		wantBack := tt.code
		if tt.code&0x7f == 0x7c {
			wantBack = (tt.code & 0x80) | 0x7b
		}
		if back := cuda.E5M2bits(math.Float32frombits(got)); back != wantBack {
			t.Errorf("%s: E5M2bits(E5M2frombits(%#02x)) = %#02x, want %#02x", tt.name, tt.code, back, wantBack)
		}
	}
	for _, code := range []uint8{0x7d, 0x7e, 0x7f, 0xfd, 0xfe, 0xff} {
		f := cuda.E5M2frombits(code)
		if !math.IsNaN(float64(f)) {
			t.Errorf("E5M2frombits(%#02x) = %v, want NaN", code, f)
		}
		if math.Signbit(float64(f)) != (code&0x80 != 0) {
			t.Errorf("E5M2frombits(%#02x) wrong NaN sign bit", code)
		}
	}

	// Measured on NVIDIA GB10 (sm_121a, driver 580.173.02 / 13050, CUDA 13.5
	// V13.5.37; x/nn/quant TestNativeCvtSweep, x/isa/tileir
	// TestFP8CrossPairsAndE5M2Device and TestFP8ItofDevice): E5M2 encode
	// saturates |f| >= 61440 and ±Inf to ±57344 (0x7b/0xfb) and canonicalizes
	// all NaNs to 0x7f.
	encodeTests := []struct {
		name string
		in   uint32 // float32 bits
		want uint8
	}{
		{"+0", 0x00000000, 0x00},
		{"-0", 0x80000000, 0x80},
		{"2^-17 tie to 0", math.Float32bits(float32(math.Ldexp(1, -17))), 0x00},
		{"next after 2^-17 rounds to 0x01", math.Float32bits(math.Nextafter32(float32(math.Ldexp(1, -17)), 1)), 0x01},
		{"3*2^-17 tie to 2*2^-16", math.Float32bits(float32(math.Ldexp(3, -17))), 0x02},
		{"5*2^-17 tie to 2*2^-16", math.Float32bits(float32(math.Ldexp(5, -17))), 0x02},
		{"7*2^-17 tie to normal 2^-14", math.Float32bits(float32(math.Ldexp(7, -17))), 0x04},
		{"1.125 tie down", math.Float32bits(1.125), 0x3c},
		{"1.375 tie up", math.Float32bits(1.375), 0x3e},
		{"1.875 tie to 2.0", math.Float32bits(1.875), 0x40},
		{"57344 max finite", math.Float32bits(57344), 0x7b},
		{"below 61440 stays finite", math.Float32bits(math.Nextafter32(61440, 0)), 0x7b},
		{"61440 tie saturates to +57344", math.Float32bits(61440), 0x7b},
		{"-61440 tie saturates to -57344", math.Float32bits(-61440), 0xfb},
		{"max float32 saturates to +57344", 0x7f7fffff, 0x7b},
		{"-max float32 saturates to -57344", 0xff7fffff, 0xfb},
		{"+inf saturates to +57344", 0x7f800000, 0x7b},
		{"-inf saturates to -57344", 0xff800000, 0xfb},
		{"+snan", 0x7f800001, 0x7f},
		{"-snan", 0xff800001, 0x7f},
		{"+qnan", 0x7fc00000, 0x7f},
		{"-nan", 0xffc12345, 0x7f},
	}
	for _, tt := range encodeTests {
		if got := cuda.E5M2bits(math.Float32frombits(tt.in)); got != tt.want {
			t.Errorf("%s: E5M2bits(%#08x) = %#02x, want %#02x", tt.name, tt.in, got, tt.want)
		}
	}
}

func TestE5M2MidpointsAndOracle(t *testing.T) {
	// Exhaustive midpoints across all finite non-negative codes 0x00..0x7b.
	for b := 0; b < 0x7b; b++ {
		lo, hi := cuda.E5M2frombits(uint8(b)), cuda.E5M2frombits(uint8(b+1))
		mid := float32((float64(lo) + float64(hi)) / 2)
		want := uint8(b)
		if b&1 == 1 {
			want = uint8(b + 1)
		}
		for _, sign := range []uint8{0, 0x80} {
			vMid, vLo, vHi := mid, math.Nextafter32(mid, 0), math.Nextafter32(mid, 1e6)
			if sign != 0 {
				vMid, vLo, vHi = -vMid, -vLo, -vHi
			}
			if got := cuda.E5M2bits(vMid); got != want|sign {
				t.Fatalf("midpoint %#x sign %#x (%g): got %#x want %#x", b, sign, vMid, got, want|sign)
			}
			if got := cuda.E5M2bits(vLo); got != uint8(b)|sign {
				t.Fatalf("below midpoint %#x sign %#x: got %#x", b, sign, got)
			}
			if got := cuda.E5M2bits(vHi); got != uint8(b+1)|sign {
				t.Fatalf("above midpoint %#x sign %#x: got %#x", b, sign, got)
			}
		}
	}

	// Independent brute-force nearest-even oracle across codecInputs.
	table := make([]float64, 0x7c)
	for b := range table {
		table[b] = float64(cuda.E5M2frombits(uint8(b)))
	}
	oracle := func(f float32) uint8 {
		u := math.Float32bits(f)
		sign := uint8(u>>24) & 0x80
		if math.IsNaN(float64(f)) {
			return 0x7f
		}
		a := math.Abs(float64(f))
		if a >= 61440 || math.IsInf(a, 1) {
			return sign | 0x7b
		}
		best := 0
		bestD := a
		for i := 1; i < len(table); i++ {
			d := math.Abs(a - table[i])
			if d < bestD || d == bestD && i&1 == 0 {
				best = i
				bestD = d
			}
		}
		return sign | uint8(best)
	}
	for _, u := range codecInputs() {
		f := math.Float32frombits(u)
		if got, want := cuda.E5M2bits(f), oracle(f); got != want {
			t.Fatalf("E5M2bits(%#08x) = %#02x, oracle = %#02x", u, got, want)
		}
	}
}

func TestE8M0HandTableAndBoundaries(t *testing.T) {
	// Derived from format parameters S=0, E=8, M=0, bias=127 (exponent-only unsigned).
	decodeTests := []struct {
		code uint8
		want float32
	}{
		{0x00, float32(math.Ldexp(1, -127))},
		{0x01, float32(math.Ldexp(1, -126))},
		{0x7e, 0.5},
		{0x7f, 1.0},
		{0x80, 2.0},
		{0xfe, float32(math.Ldexp(1, 127))},
	}
	for _, tt := range decodeTests {
		if got := math.Float32bits(cuda.E8M0frombits(tt.code)); got != math.Float32bits(tt.want) {
			t.Errorf("E8M0frombits(%#02x) = %#08x, want %#08x", tt.code, got, math.Float32bits(tt.want))
		}
	}
	if !math.IsNaN(float64(cuda.E8M0frombits(0xff))) {
		t.Fatalf("E8M0frombits(0xff) = %v, want NaN", cuda.E8M0frombits(0xff))
	}

	// Special values for both positive_inf (E8M0bits) and zero (E8M0bitsZero).
	// Measured over all 2^32 float32 inputs without fabsf on NVIDIA GB10
	// (sm_121a, driver 580.173.02 / 13050, CUDA 13.5 V13.5.37; x/nn/quant
	// TestNativeCvtSweep, x/isa/tileir TestFP8CrossPairsAndE5M2Device): both modes
	// operate on |x|.
	minVal := float32(math.Ldexp(1, -127))
	maxVal := float32(math.Ldexp(1, 127))
	edgeTests := []struct {
		name       string
		in         float32
		wantPosInf uint8
		wantZero   uint8
	}{
		{"+0", 0, 0x00, 0x00},
		{"-0", float32(math.Copysign(0, -1)), 0x00, 0x00},
		{"-1", -1, 0x7f, 0x7f},
		{"-1.5", -1.5, 0x80, 0x7f},
		{"-max float32", -math.MaxFloat32, 0xfe, 0xfe},
		{"-inf", float32(math.Inf(-1)), 0xfe, 0xfe},
		{"below 2^-127", float32(math.Ldexp(1, -128)), 0x00, 0x00},
		{"-below 2^-127", -float32(math.Ldexp(1, -128)), 0x00, 0x00},
		{"2^-127 exact", minVal, 0x00, 0x00},
		{"-2^-127 exact", -minVal, 0x00, 0x00},
		{"between 2^-127 and 2^-126", float32(math.Ldexp(1.5, -127)), 0x01, 0x00},
		{"-between 2^-127 and 2^-126", -float32(math.Ldexp(1.5, -127)), 0x01, 0x00},
		{"2^-126 exact", float32(math.Ldexp(1, -126)), 0x01, 0x01},
		{"1.0 exact", 1.0, 0x7f, 0x7f},
		{"1.5", 1.5, 0x80, 0x7f},
		{"2.0 exact", 2.0, 0x80, 0x80},
		{"2^127 exact", maxVal, 0xfe, 0xfe},
		{"max float32", math.MaxFloat32, 0xfe, 0xfe},
		{"+inf", float32(math.Inf(1)), 0xfe, 0xfe},
		{"+qnan", float32(math.NaN()), 0xff, 0xff},
		{"-nan", -float32(math.NaN()), 0xff, 0xff},
	}
	for _, tt := range edgeTests {
		if got := cuda.E8M0bits(tt.in); got != tt.wantPosInf {
			t.Errorf("%s: E8M0bits(%v) = %#02x, want %#02x", tt.name, tt.in, got, tt.wantPosInf)
		}
		if got := cuda.E8M0bitsZero(tt.in); got != tt.wantZero {
			t.Errorf("%s: E8M0bitsZero(%v) = %#02x, want %#02x", tt.name, tt.in, got, tt.wantZero)
		}
	}

	// Exhaustive boundary check across all 255 finite powers of two (both signs).
	for b := 0; b < 0xfe; b++ {
		lo, hi := cuda.E8M0frombits(uint8(b)), cuda.E8M0frombits(uint8(b+1))
		mid := float32(float64(lo) * 1.5)
		aboveLo := math.Nextafter32(lo, hi)
		belowHi := math.Nextafter32(hi, lo)

		for _, s := range []float32{1, -1} {
			if got := cuda.E8M0bits(s * lo); got != uint8(b) {
				t.Fatalf("pos_inf exact %#02x (sign %g): got %#02x", b, s, got)
			}
			if got := cuda.E8M0bits(s * aboveLo); got != uint8(b+1) {
				t.Fatalf("pos_inf above %#02x (sign %g): got %#02x", b, s, got)
			}
			if got := cuda.E8M0bits(s * mid); got != uint8(b+1) {
				t.Fatalf("pos_inf mid %#02x (sign %g): got %#02x", b, s, got)
			}
			if got := cuda.E8M0bits(s * belowHi); got != uint8(b+1) {
				t.Fatalf("pos_inf below %#02x (sign %g): got %#02x", b+1, s, got)
			}

			if got := cuda.E8M0bitsZero(s * lo); got != uint8(b) {
				t.Fatalf("zero exact %#02x (sign %g): got %#02x", b, s, got)
			}
			if got := cuda.E8M0bitsZero(s * aboveLo); got != uint8(b) {
				t.Fatalf("zero above %#02x (sign %g): got %#02x", b, s, got)
			}
			if got := cuda.E8M0bitsZero(s * mid); got != uint8(b) {
				t.Fatalf("zero mid %#02x (sign %g): got %#02x", b, s, got)
			}
			if got := cuda.E8M0bitsZero(s * belowHi); got != uint8(b) {
				t.Fatalf("zero below %#02x (sign %g): got %#02x", b+1, s, got)
			}
		}
	}
}

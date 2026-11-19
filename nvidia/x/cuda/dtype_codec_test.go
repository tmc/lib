package cuda_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/eval"
)

// codecInputs returns float32 inputs for the encoders: every top half-word
// with low half-words on and around each rounding boundary and tie at bits
// 12 through 15 (the F16 cut and the subnormal F16 cuts), plus random bits.
// The bfloat16 and e4m3 cuts lie in the top half-word, which is exhaustive.
func codecInputs() []uint32 {
	var low []uint32
	for k := uint32(0); k < 16; k++ {
		low = append(low, k<<12, k<<12|1, k<<12|0xfff)
	}
	in := make([]uint32, 0, len(low)<<16+1<<20)
	for hi := range uint32(1 << 16) {
		for _, lo := range low {
			in = append(in, hi<<16|lo)
		}
	}
	r := rand.New(rand.NewPCG(1, 2))
	for range 1 << 20 {
		in = append(in, r.Uint32())
	}
	return in
}

// sweep requires got to agree with want, under equal, at every bit pattern
// of the format in.
func sweep(t *testing.T, name string, in eval.Format, equal func(got, want uint32) bool, got, want func(uint32) uint32) {
	t.Helper()
	tally, err := eval.Sweep(eval.Spec{
		In: in,
		Eval: func(in, out []uint32) error {
			for i, x := range in {
				out[i] = got(x)
			}
			return nil
		},
		Want:  want,
		Equal: equal,
	})
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	if err := tally.Err(); err != nil {
		t.Errorf("%s: %v", name, err)
	}
}

// TestCodecsMatchOld compares the codecs bit for bit with the
// implementation each package carried before they moved here.
func TestCodecsMatchOld(t *testing.T) {
	sweep(t, "cuda.BF16frombits", eval.BFloat16, eval.Bitwise,
		func(b uint32) uint32 { return math.Float32bits(cuda.BF16frombits(uint16(b))) },
		func(b uint32) uint32 { return math.Float32bits(oldBF16frombits(uint16(b))) })
	sweep(t, "cuda.F16frombits", eval.Float16, eval.Bitwise,
		func(b uint32) uint32 { return math.Float32bits(cuda.F16frombits(uint16(b))) },
		func(b uint32) uint32 { return math.Float32bits(oldF16frombits(uint16(b))) })
	for b := range uint32(1 << 8) {
		if got, want := math.Float32bits(cuda.E4M3frombits(uint8(b))), math.Float32bits(oldE4M3frombits(uint8(b))); got != want {
			t.Fatalf("cuda.E4M3frombits(%#02x) = %#08x, want %#08x", b, got, want)
		}
	}
	for _, u := range codecInputs() {
		f := math.Float32frombits(u)
		if got, want := cuda.BF16bits(f), oldBF16bits(f); got != want {
			t.Fatalf("cuda.BF16bits(%#08x) = %#04x, want %#04x", u, got, want)
		}
		if got, want := cuda.F16bits(f), oldF16bits(f); got != want {
			t.Fatalf("cuda.F16bits(%#08x) = %#04x, want %#04x", u, got, want)
		}
		// Measured on NVIDIA GB10 (sm_121a, driver 580.173.02 / 13050, CUDA
		// 13.5 V13.5.37; x/nn/quant TestNativeCvtSweep, x/isa/tileir
		// TestFP8DeviceAndAssembler): hardware cvt.rn.satfinite.e4m3x2.f32 and
		// cuda_tile.ftof map all negative NaNs to canonical 0x7f rather than
		// oldE4M3bits's 0xff.
		wantE4 := oldE4M3bits(f)
		if u > 0xff800000 {
			wantE4 = 0x7f
		}
		if got := cuda.E4M3bits(f); got != wantE4 {
			t.Fatalf("cuda.E4M3bits(%#08x) = %#02x, want %#02x", u, got, wantE4)
		}
	}
}

func TestCodecEdges(t *testing.T) {
	tests := []struct {
		name string
		in   uint32 // float32 bits
		bf16 uint16
		f16  uint16
		e4m3 uint8
	}{
		{"+0", 0x00000000, 0x0000, 0x0000, 0x00},
		{"-0", 0x80000000, 0x8000, 0x8000, 0x80},
		{"+inf", 0x7f800000, 0x7f80, 0x7c00, 0x7e},
		{"-inf", 0xff800000, 0xff80, 0xfc00, 0xfe},
		{"nan signaling", 0x7f800001, 0x7fc0, 0x7e00, 0x7f},
		{"-nan signaling", 0xff800001, 0xffc0, 0xfe00, 0x7f},
		{"nan quiet", 0x7fc00000, 0x7fc0, 0x7e00, 0x7f},
		{"nan payload", 0x7fbfffff, 0x7fc0, 0x7e00, 0x7f},
		{"-nan payload", 0xffc12345, 0xffc0, 0xfe00, 0x7f},
		{"max float32", 0x7f7fffff, 0x7f80, 0x7c00, 0x7e},
		{"smallest float32 subnormal", 0x00000001, 0x0000, 0x0000, 0x00},
		{"largest float32 subnormal", 0x807fffff, 0x8080, 0x8000, 0x80},
		{"1", 0x3f800000, 0x3f80, 0x3c00, 0x38},
		{"bf16 tie to even down", 0x3f808000, 0x3f80, 0x3c04, 0x38},
		{"bf16 tie to even up", 0x3f818000, 0x3f82, 0x3c0c, 0x38},
		{"bf16 above tie", 0x3f808001, 0x3f81, 0x3c04, 0x38},
		{"f16 1+2^-11 tie down", 0x3f801000, 0x3f80, 0x3c00, 0x38},
		{"f16 1+3*2^-11 tie up", 0x3f803000, 0x3f80, 0x3c02, 0x38},
		{"f16 65504", 0x477fe000, 0x4780, 0x7bff, 0x7e},
		{"f16 65519", 0x477fefff, 0x4780, 0x7bff, 0x7e},
		{"f16 65520 overflows", 0x477ff000, 0x4780, 0x7c00, 0x7e},
		{"f16 2^-24 smallest subnormal", 0x33800000, 0x3380, 0x0001, 0x00},
		{"f16 2^-25 tie to 0", 0x33000000, 0x3300, 0x0000, 0x00},
		{"f16 3*2^-25 tie to 2", 0x33c00000, 0x33c0, 0x0002, 0x00},
		{"f16 above 2^-25", 0x33000001, 0x3300, 0x0001, 0x00},
		{"f16 1023.5*2^-24 tie to normal", 0x387fe000, 0x3880, 0x0400, 0x00},
		{"e4m3 2^-9 smallest subnormal", 0x3b000000, 0x3b00, 0x1800, 0x01},
		{"e4m3 2^-10 tie to 0", 0x3a800000, 0x3a80, 0x1400, 0x00},
		{"e4m3 3*2^-10 tie to 2", 0x3b400000, 0x3b40, 0x1a00, 0x02},
		{"e4m3 7.5*2^-9 tie to normal", 0x3c700000, 0x3c70, 0x2380, 0x08},
		{"e4m3 1.0625 tie down", 0x3f880000, 0x3f88, 0x3c40, 0x38},
		{"e4m3 1.1875 tie up", 0x3f980000, 0x3f98, 0x3cc0, 0x3a},
		{"e4m3 448", 0x43e00000, 0x43e0, 0x5f00, 0x7e},
		{"e4m3 464 saturates", 0x43e80000, 0x43e8, 0x5f40, 0x7e},
		{"e4m3 -1e9 saturates", 0xce6e6b28, 0xce6e, 0xfc00, 0xfe},
	}
	for _, tt := range tests {
		f := math.Float32frombits(tt.in)
		if got := cuda.BF16bits(f); got != tt.bf16 {
			t.Errorf("%s: cuda.BF16bits(%#08x) = %#04x, want %#04x", tt.name, tt.in, got, tt.bf16)
		}
		if got := cuda.F16bits(f); got != tt.f16 {
			t.Errorf("%s: cuda.F16bits(%#08x) = %#04x, want %#04x", tt.name, tt.in, got, tt.f16)
		}
		if got := cuda.E4M3bits(f); got != tt.e4m3 {
			t.Errorf("%s: cuda.E4M3bits(%#08x) = %#02x, want %#02x", tt.name, tt.in, got, tt.e4m3)
		}
		// Every encoding round-trips: NaN to the canonical NaN of its sign.
		if got := cuda.BF16bits(cuda.BF16frombits(tt.bf16)); got != tt.bf16 {
			t.Errorf("%s: cuda.BF16bits(cuda.BF16frombits(%#04x)) = %#04x", tt.name, tt.bf16, got)
		}
		if got := cuda.F16bits(cuda.F16frombits(tt.f16)); got != tt.f16 {
			t.Errorf("%s: cuda.F16bits(cuda.F16frombits(%#04x)) = %#04x", tt.name, tt.f16, got)
		}
		if got := cuda.E4M3bits(cuda.E4M3frombits(tt.e4m3)); got != tt.e4m3 {
			t.Errorf("%s: cuda.E4M3bits(cuda.E4M3frombits(%#02x)) = %#02x", tt.name, tt.e4m3, got)
		}
	}
}

// TestDecodeNaNPayload checks that the 16-bit decoders keep NaN payloads
// and signs, as the device conversions do.
func TestDecodeNaNPayload(t *testing.T) {
	for _, tt := range []struct {
		name string
		got  float32
		want uint32
	}{
		{"cuda.BF16frombits(0x7f81)", cuda.BF16frombits(0x7f81), 0x7f810000},
		{"cuda.BF16frombits(0xffff)", cuda.BF16frombits(0xffff), 0xffff0000},
		{"cuda.F16frombits(0x7c01)", cuda.F16frombits(0x7c01), 0x7f802000},
		{"cuda.F16frombits(0xfe00)", cuda.F16frombits(0xfe00), 0xffc00000},
		{"cuda.E4M3frombits(0xff)", cuda.E4M3frombits(0xff), 0xffc00000},
	} {
		if got := math.Float32bits(tt.got); got != tt.want {
			t.Errorf("%s = %#08x, want %#08x", tt.name, got, tt.want)
		}
	}
}

// TestE4M3Midpoints checks every encoding round-trips and every midpoint
// between neighbours rounds to the one with an even mantissa.
func TestE4M3Midpoints(t *testing.T) {
	for b := 0; b < 0x7e; b++ {
		lo, hi := cuda.E4M3frombits(uint8(b)), cuda.E4M3frombits(uint8(b+1))
		if got := cuda.E4M3bits(lo); got != uint8(b) {
			t.Fatalf("round trip %#x: got %#x", b, got)
		}
		if got := cuda.E4M3bits(-lo); lo != 0 && got != uint8(b)|0x80 {
			t.Fatalf("negative round trip %#x: got %#x", b, got)
		}
		mid := float32((float64(lo) + float64(hi)) / 2)
		want := uint8(b)
		if b&1 == 1 {
			want = uint8(b + 1)
		}
		if got := cuda.E4M3bits(mid); got != want {
			t.Fatalf("midpoint %g of %#x,%#x: got %#x want %#x", mid, b, b+1, got, want)
		}
		if got := cuda.E4M3bits(math.Nextafter32(mid, 0)); got != uint8(b) {
			t.Fatalf("below midpoint of %#x: got %#x", b, got)
		}
		if got := cuda.E4M3bits(math.Nextafter32(mid, 1000)); got != uint8(b+1) {
			t.Fatalf("above midpoint of %#x: got %#x", b, got)
		}
	}
	if !math.IsNaN(float64(cuda.E4M3frombits(0x7f))) || !math.IsNaN(float64(cuda.E4M3frombits(0xff))) {
		t.Fatal("0x7f and 0xff must decode to NaN")
	}
}

// e2m1Nearest is a brute-force oracle for E2M1 rounding: the grid value
// nearest |f|, ties to the even code, saturating at 6.
func e2m1Nearest(f float32) float32 {
	grid := [8]float64{0, 0.5, 1, 1.5, 2, 3, 4, 6}
	a := math.Abs(float64(f))
	best := 0
	for i := 1; i < len(grid); i++ {
		d, bd := math.Abs(a-grid[i]), math.Abs(a-grid[best])
		if d < bd || d == bd && i%2 == 0 {
			best = i
		}
	}
	if a > 6 {
		best = 7
	}
	return float32(math.Copysign(grid[best], float64(f)))
}

func TestRoundE2M1(t *testing.T) {
	tests := []struct {
		in, want float32
	}{
		{0.25, 0}, {0.26, 0.5}, {0.75, 1}, {1.25, 1}, {1.75, 2}, {2.5, 2},
		{3.5, 4}, {5, 4}, {5.0001, 6}, {6, 6}, {7, 6}, {100, 6},
		{float32(math.Inf(1)), 6}, {float32(math.Inf(-1)), -6},
		{-0.3, -0.5}, {-2.9, -3},
	}
	for _, tt := range tests {
		if got := cuda.E2M1.Round(tt.in); got != tt.want {
			t.Errorf("cuda.E2M1.Round(%v) = %v, want %v", tt.in, got, tt.want)
		}
	}
	if got := cuda.E2M1.Round(-0.1); got != 0 || !math.Signbit(float64(got)) {
		t.Errorf("cuda.E2M1.Round(-0.1) = %v, want -0", got)
	}
	for _, nan := range []float32{float32(math.NaN()), float32(-math.NaN())} {
		if got := cuda.E2M1.Round(nan); got != 6 {
			t.Errorf("cuda.E2M1.Round(%v) = %v, want 6", nan, got)
		}
	}
	for _, u := range codecInputs() {
		f := math.Float32frombits(u)
		if f != f {
			continue
		}
		if got, want := cuda.E2M1.Round(f), e2m1Nearest(f); math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("cuda.E2M1.Round(%v) = %v, want %v", f, got, want)
		}
	}
}

// The old* functions are the codecs as tcgen05, nvl72, egraph/train and
// egraph/cudalower each carried them, kept to pin the exported ones bit for bit.

// oldBF16bits returns the bfloat16 encoding of f, rounded to nearest even.
// NaN becomes 0x7fc0 with f's sign.
func oldBF16bits(f float32) uint16 {
	u := math.Float32bits(f)
	if u&0x7fffffff > 0x7f800000 {
		return 0x7fc0 | uint16(u>>16)&0x8000
	}
	u += 0x7fff + (u>>16)&1
	return uint16(u >> 16)
}

func oldBF16frombits(b uint16) float32 { return math.Float32frombits(uint32(b) << 16) }

// oldF16bits returns the IEEE binary16 encoding of f, rounded to nearest even.
func oldF16bits(f float32) uint16 {
	u := math.Float32bits(f)
	s, a := uint16(u>>16)&0x8000, u&0x7fffffff
	switch {
	case a > 0x7f800000:
		return s | 0x7e00
	case a >= 0x477ff000:
		return s | 0x7c00
	case a < 0x38800000:
		return s | uint16(math.RoundToEven(float64(math.Float32frombits(a))*(1<<24)))
	}
	r := ((a>>23)-112)<<10 | (a>>13)&0x3ff
	if rem := a & 0x1fff; rem > 0x1000 || rem == 0x1000 && r&1 == 1 {
		r++
	}
	return s | uint16(r)
}

func oldF16frombits(h uint16) float32 {
	s := uint32(h&0x8000) << 16
	e := uint32(h>>10) & 31
	m := uint32(h & 0x3ff)
	switch {
	case e == 0:
		v := float32(m) / (1 << 24)
		if s != 0 {
			return -v
		}
		return v
	case e == 31:
		return math.Float32frombits(s | 0x7f800000 | m<<13)
	}
	return math.Float32frombits(s | (e+112)<<23 | m<<13)
}

// oldE4M3bits encodes f as float8_e4m3fn, rounding to nearest even and
// saturating finite overflow to ±448. NaN encodes as 0x7f with f's sign.
func oldE4M3bits(f float32) uint8 {
	bits := math.Float32bits(f)
	sign := uint8(bits>>24) & 0x80
	a := bits & 0x7fffffff
	if a > 0x7f800000 {
		return sign | 0x7f
	}
	if a >= 0x43e00000 { // 448
		return sign | 0x7e
	}
	if a < 0x3c800000 { // below 2^-6: subnormal, step 2^-9
		m := uint8(math.RoundToEven(float64(math.Float32frombits(a)) * 512))
		return sign | m // m == 8 is 2^-6, the smallest normal
	}
	e := int(a>>23) - 127 + 7
	m := (a >> 20) & 7
	rem := a & 0xfffff
	if rem > 0x80000 || rem == 0x80000 && m&1 == 1 {
		m++
		if m == 8 {
			m = 0
			e++
		}
	}
	if e > 15 || e == 15 && m == 7 {
		return sign | 0x7e
	}
	return sign | uint8(e<<3) | uint8(m)
}

// oldE4M3frombits decodes a float8_e4m3fn encoding. 0x7f and 0xff are NaN.
func oldE4M3frombits(b uint8) float32 {
	e, m := int(b>>3)&15, int(b&7)
	var v float32
	switch {
	case e == 15 && m == 7:
		v = float32(math.NaN())
	case e == 0:
		v = float32(m) / 512
	default:
		v = float32(math.Ldexp(1+float64(m)/8, e-7))
	}
	if b&0x80 != 0 {
		return -v
	}
	return v
}

func TestE2M1bits(t *testing.T) {
	nan := float32(math.NaN())
	tests := []struct {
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

		// Ties between adjacent values go to the even code.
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

		// Just off each tie.
		{"above 0.25", 0.2500001, 0x1},
		{"below 0.75", 0.7499999, 0x1},
		{"above 1.25", 1.2500001, 0x3},
		{"below 1.75", 1.7499999, 0x3},
		{"above 2.5", 2.5000002, 0x5},
		{"below 3.5", 3.4999998, 0x5},
		{"above 5", 5.0000005, 0x7},

		// The subnormal step: 0.5 is the only subnormal, and anything
		// below 0.25 in magnitude, float32 subnormals included, is ±0.
		{"0.1", 0.1, 0x0},
		{"0.3", 0.3, 0x1},
		{"-0.1", -0.1, 0x8},
		{"-0.3", -0.3, 0x9},
		{"min subnormal", math.Float32frombits(1), 0x0},
		{"-min subnormal", -math.Float32frombits(1), 0x8},

		// Finite overflow and infinities saturate to ±6.
		{"6.5", 6.5, 0x7},
		{"7", 7, 0x7},
		{"-100", -100, 0xf},
		{"max float32", math.MaxFloat32, 0x7},
		{"-max float32", -math.MaxFloat32, 0xf},
		{"+Inf", float32(math.Inf(1)), 0x7},
		{"-Inf", float32(math.Inf(-1)), 0xf},

		// NaN of either sign is +6.
		{"NaN", nan, 0x7},
		{"-NaN", -nan, 0x7},
		{"NaN payload", math.Float32frombits(0xffc00001), 0x7},
	}
	for _, tt := range tests {
		if got := cuda.E2M1bits(tt.in); got != tt.want {
			t.Errorf("cuda.E2M1bits(%v) [%s] = %#x, want %#x", tt.in, tt.name, got, tt.want)
		}
	}
}

// TestE2M1bitsNearest checks cuda.E2M1bits against a nearest-grid search on the
// codec inputs, and that it agrees with cuda.E2M1.Round and cuda.E2M1frombits.
func TestE2M1bitsNearest(t *testing.T) {
	for _, u := range codecInputs() {
		f := math.Float32frombits(u)
		if f != f {
			continue
		}
		got := cuda.E2M1bits(f)
		if v, want := cuda.E2M1frombits(got), e2m1Nearest(f); math.Float32bits(v) != math.Float32bits(want) {
			t.Fatalf("cuda.E2M1frombits(cuda.E2M1bits(%v)) = %v, want %v", f, v, want)
		}
		if v, want := cuda.E2M1frombits(got), cuda.E2M1.Round(f); math.Float32bits(v) != math.Float32bits(want) {
			t.Fatalf("cuda.E2M1frombits(cuda.E2M1bits(%v)) = %v, cuda.E2M1.Round = %v", f, v, want)
		}
	}
}

func TestE2M1frombits(t *testing.T) {
	want := [16]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6}
	for b := range uint8(16) {
		got := cuda.E2M1frombits(b)
		if got != want[b] || math.Signbit(float64(got)) != (b&8 != 0) {
			t.Errorf("cuda.E2M1frombits(%#x) = %v, want %v", b, got, want[b])
		}
		if back := cuda.E2M1bits(got); back != b {
			t.Errorf("cuda.E2M1bits(cuda.E2M1frombits(%#x)) = %#x", b, back)
		}
		if cuda.E2M1frombits(b|0xf0) != got {
			t.Errorf("cuda.E2M1frombits(%#x) reads the high nibble", b|0xf0)
		}
	}
}

// TestRoundIdempotent checks that every finite encoding decodes to a value
// that rounds back to itself, E5M2 ±Inf saturates to ±57344, and every NaN
// rounds to a NaN.
func TestRoundIdempotent(t *testing.T) {
	self := func(b uint32) uint32 { return b }
	sweep(t, "bf16 round trip", eval.BFloat16, eval.ULP(eval.BFloat16, 0),
		func(b uint32) uint32 { return uint32(cuda.BF16bits(cuda.BF16frombits(uint16(b)))) }, self)
	sweep(t, "f16 round trip", eval.Float16, eval.ULP(eval.Float16, 0),
		func(b uint32) uint32 { return uint32(cuda.F16bits(cuda.F16frombits(uint16(b)))) }, self)
	for b := range 1 << 8 {
		if f := cuda.E4M3frombits(uint8(b)); f == f && cuda.E4M3bits(f) != uint8(b) {
			t.Fatalf("e4m3 %#02x -> %v -> %#02x", b, f, cuda.E4M3bits(f))
		}
		if f := cuda.E5M2frombits(uint8(b)); f == f {
			want := uint8(b)
			if uint8(b)&0x7f == 0x7c {
				want = (uint8(b) & 0x80) | 0x7b
			}
			if cuda.E5M2bits(f) != want {
				t.Fatalf("e5m2 %#02x -> %v -> %#02x, want %#02x", b, f, cuda.E5M2bits(f), want)
			}
		}
		if f := cuda.E8M0frombits(uint8(b)); f == f {
			if got := cuda.E8M0bits(f); got != uint8(b) {
				t.Fatalf("e8m0 pos_inf %#02x -> %v -> %#02x", b, f, got)
			}
			if got := cuda.E8M0bitsZero(f); got != uint8(b) {
				t.Fatalf("e8m0 zero %#02x -> %v -> %#02x", b, f, got)
			}
		}
	}
}

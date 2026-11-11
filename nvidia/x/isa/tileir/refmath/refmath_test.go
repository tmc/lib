package refmath

import (
	"math"
	"math/big"
	"math/rand/v2"
	"testing"
)

// ulps returns the distance between got and want in units in the last
// place of want.
func ulps(got, want float64) float64 {
	if got == want {
		return 0
	}
	return math.Abs(got-want) / (math.Nextafter(math.Abs(want), math.Inf(1)) - math.Abs(want))
}

// TestKnown checks values that package math gets wrong, against values
// computed to 3000 bits with mpmath 1.3.0.
func TestKnown(t *testing.T) {
	tests := []struct {
		name      string
		got, want float64
		math      float64 // what package math returns
	}{
		{"Sin(-6.805903595773202e+291)", Sin(-6.805903595773202e+291), -9.6559813338575361e-05, math.Sin(-6.805903595773202e+291)},
		{"Sin(MaxFloat64)", Sin(math.MaxFloat64), 0.0049619547891840618, math.Sin(math.MaxFloat64)},
		{"Cos(-8.913408686075077e+220)", Cos(-8.913408686075077e+220), 7.008310923805458e-06, math.Cos(-8.913408686075077e+220)},
		{"Tan(-8.913408686075077e+220)", Tan(-8.913408686075077e+220), -142687.73329943095, math.Tan(-8.913408686075077e+220)},
		{"Tan(1.5201527167714224e+37)", Tan(1.5201527167714224e+37), 30365.980173543085, math.Tan(1.5201527167714224e+37)},
		{"Log2(1.0000140920966696)", Log2(1.0000140920966696), 2.0330454731904044e-05, math.Log2(1.0000140920966696)},
		{"Cosh(-709.7905940328884)", Cosh(-709.7905940328884), 9.05958490840921e+307, math.Cosh(-709.7905940328884)},
		{"Sinh(-710.1448444490759)", Sinh(-710.1448444490759), -1.2910923285019844e+308, math.Sinh(-710.1448444490759)},
		{"Tan(9.88304082287838e-08)", Tan(9.88304082287838e-08), 9.883040822878412e-08, math.Tan(9.88304082287838e-08)},
		{"Pow(3.1729116442106378, 589.25)", Pow(3.1729116442106378, 589.25), 3.048694002038994e+295, math.Pow(3.1729116442106378, 589.25)},
		{"Atan2(-5e-324, -2.75)", Atan2(-5e-324, -2.75), -math.Pi, math.Atan2(-5e-324, -2.75)},
	}
	for _, tt := range tests {
		if d := ulps(tt.got, tt.want); d > 2 {
			t.Errorf("%s = %v, want %v: %v ulp", tt.name, tt.got, tt.want, d)
		}
		if d := ulps(tt.math, tt.want); d <= 2 {
			t.Errorf("package math's %s = %v is within %v ulp: no replacement is needed", tt.name, tt.math, d)
		}
	}
}

// TestValues checks Sinh and Pow against values computed to 500 bits
// with mpmath 1.3.0, and Pow against math.Pow where that one is good.
func TestValues(t *testing.T) {
	for _, tt := range []struct{ x, want float64 }{
		{0.2129, 0.214511981047034}, {0.3, 0.3045202934471426}, {1e-05, 1.0000000000166668e-05},
		{0.9999, 1.1750468914560688}, {5.5, 122.34392274639096}, {21.9, 1621881641.7888238}, {300, 9.712131976206279e+129},
	} {
		if d := ulps(Sinh(tt.x), tt.want); d > 1 {
			t.Errorf("Sinh(%v) = %v, want %v: %v ulp", tt.x, Sinh(tt.x), tt.want, d)
		}
		if got := Sinh(-tt.x); got != -Sinh(tt.x) {
			t.Errorf("Sinh(%v) = %v, not symmetric", -tt.x, got)
		}
	}
	for _, tt := range []struct{ x, y, want float64 }{
		{1.5, 700.3, 2.0735223300058032e+123}, {0.7, -1500.75, 2.9452112357287914e+232}, {1.0000001, 1e9, 2.6881038582144647e+43},
		{9.5, -9.99, 1.708209698045471e-10}, {2, -1074, 5e-324}, {1.1, 7000.5, 5.881558894572704e+289},
		{3.56062212395084e-301, 0.4592, 1.0815850778077207e-138}, {1e300, -0.99, 1.0000000000000062e-297}, {-2, 3, -8}, {-2, -1074, 5e-324}, {-2, -1073, -1e-323}, {10, 2, 100}, {-0.5, 1075, math.Copysign(0, -1)}, {2, 1024, math.Inf(1)},
	} {
		if d := ulps(Pow(tt.x, tt.y), tt.want); d > 2 || math.Signbit(Pow(tt.x, tt.y)) != math.Signbit(tt.want) {
			t.Errorf("Pow(%v, %v) = %v, want %v: %v ulp", tt.x, tt.y, Pow(tt.x, tt.y), tt.want, d)
		}
	}
	rng := rand.New(rand.NewPCG(5, 6))
	same := func(a, b float64) bool { return math.Float64bits(a) == math.Float64bits(b) || a != a && b != b }
	special := []float64{0, math.Copysign(0, -1), 1, -1, 0.5, 2, -3, 1.5, math.Inf(1), math.Inf(-1), math.NaN(), 5e-324, math.MaxFloat64, 1 << 62, 1 << 53}
	for _, x := range special {
		for _, y := range special {
			if got, want := Pow(x, y), math.Pow(x, y); !same(got, want) && !(ulps(got, want) <= 8) {
				t.Errorf("Pow(%v, %v) = %v, math.Pow %v", x, y, got, want)
			}
		}
	}
	for range 20000 {
		x, y := rng.Float64()*10, rng.Float64()*20-10
		if got, want := Pow(x, y), math.Pow(x, y); ulps(got, want) > 8 {
			t.Fatalf("Pow(%v, %v) = %v, math.Pow %v", x, y, got, want)
		}
	}
}

// TestSpecial checks the special cases and that the functions are those
// of package math where package math is good.
func TestSpecial(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	same := func(a, b float64) bool { return math.Float64bits(a) == math.Float64bits(b) || a != a && b != b }
	for _, x := range []float64{0, math.Copysign(0, -1), 1, -2.5, 1000, -1e5, inf, -inf, nan, 5e-324} {
		for _, f := range []struct {
			name      string
			got, want float64
		}{
			{"Sin", Sin(x), math.Sin(x)},
			{"Cos", Cos(x), math.Cos(x)},
			{"Tan", Tan(x), math.Tan(x)},
			{"Sinh", Sinh(x), math.Sinh(x)},
			{"Cosh", Cosh(x), math.Cosh(x)},
		} {
			if !same(f.got, f.want) {
				t.Errorf("%s(%v) = %v, want %v", f.name, x, f.got, f.want)
			}
		}
	}
	for _, tt := range []struct{ x, want float64 }{
		{8, 3}, {0.25, -2}, {1, 0}, {0, -inf}, {-1, nan}, {inf, inf}, {nan, nan}, {5e-324, -1074},
	} {
		if got := Log2(tt.x); !same(got, tt.want) {
			t.Errorf("Log2(%v) = %v, want %v", tt.x, got, tt.want)
		}
	}
	if got := Log2(math.MaxFloat64); ulps(got, 1024) > 1 {
		t.Errorf("Log2(MaxFloat64) = %v, want 1024 within 1 ulp", got)
	}
	for _, tt := range []struct{ y, x, want float64 }{
		{0, -1, math.Pi}, {math.Copysign(0, -1), -1, -math.Pi}, {0, 1, 0}, {math.Copysign(0, -1), 1, math.Copysign(0, -1)},
		{1, 0, math.Pi / 2}, {-1, 0, -math.Pi / 2}, {nan, 1, nan}, {1, nan, nan}, {inf, -inf, 3 * math.Pi / 4}, {-1e-300, -1e300, -math.Pi},
	} {
		if got := Atan2(tt.y, tt.x); !same(got, tt.want) {
			t.Errorf("Atan2(%v, %v) = %v, want %v", tt.y, tt.x, got, tt.want)
		}
	}
	if got := Sinh(-math.MaxFloat64); got != -inf {
		t.Errorf("Sinh(-MaxFloat64) = %v", got)
	}
	if got := Cosh(711); got != inf {
		t.Errorf("Cosh(711) = %v", got)
	}
}

// TestIdentities checks the trigonometric functions of large arguments
// against each other and against package math across the threshold,
// where both reductions are good.
func TestIdentities(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for range 20000 {
		x := math.Float64frombits(rng.Uint64())
		if !large(x) {
			continue
		}
		s, c := Sin(x), Cos(x)
		if d := math.Abs(s*s + c*c - 1); d > 4e-16 {
			t.Fatalf("Sin(%v)^2 + Cos^2 = 1 + %v", x, d)
		}
		if d := ulps(Tan(x), s/c); d > 4 {
			t.Fatalf("Tan(%v) = %v, Sin/Cos = %v: %v ulp", x, Tan(x), s/c, d)
		}
		if Sin(-x) != -s || Cos(-x) != c {
			t.Fatalf("Sin or Cos of %v is not symmetric", x)
		}
	}
	for range 20000 {
		x := (rng.Float64()*2 - 1) * (1 << 28)
		r, lo, _ := reduce(x)
		if math.Abs(r) > math.Pi/4*(1+1e-15) || math.Abs(lo) > math.Abs(r)*0x1p-52 {
			t.Fatalf("reduce(%v) = %v + %v", x, r, lo)
		}
		s, c := sincos(x)
		if d := ulps(s, math.Sin(x)); d > 2 && math.Abs(s) > 1e-6 {
			t.Fatalf("sine of %v: %v, math.Sin %v: %v ulp", x, s, math.Sin(x), d)
		}
		if d := ulps(c, math.Cos(x)); d > 2 && math.Abs(c) > 1e-6 {
			t.Fatalf("cosine of %v: %v, math.Cos %v: %v ulp", x, c, math.Cos(x), d)
		}
	}
}

// TestLog2 checks Log2 against the logarithm computed from the exact
// identity log2(x) = (ln x)/ln 2 with a correction term in big.Float.
func TestLog2(t *testing.T) {
	// log2(1+e) for tiny e is e/ln2 * (1 - e/2 + e^2/3 - ...).
	ln2 := new(big.Float).SetPrec(200)
	ln2.SetString("0.693147180559945309417232121458176568075500134360255254120680009493393621969694715605863326996418687")
	for _, e := range []float64{0x1p-30, 3 * 0x1p-33, -0x1p-31, 0x1p-40, 5 * 0x1p-45, -7 * 0x1p-50} {
		b := new(big.Float).SetPrec(200).SetFloat64(e)
		sum, term := new(big.Float).SetPrec(200), new(big.Float).SetPrec(200).Set(b)
		for k := 1; k < 12; k++ {
			d := new(big.Float).SetPrec(200).Quo(term, big.NewFloat(float64(k)))
			if k%2 == 0 {
				sum.Sub(sum, d)
			} else {
				sum.Add(sum, d)
			}
			term.Mul(term, b)
		}
		want, _ := sum.Quo(sum, ln2).Float64()
		if d := ulps(Log2(1+e), want); d > 1 {
			t.Errorf("Log2(1+%v) = %v, want %v: %v ulp", e, Log2(1+e), want, d)
		}
	}
}

// TestPowI checks integer powers in float32 and float64.
func TestPowI(t *testing.T) {
	f64 := func(f float64) float64 { return f }
	f32 := func(f float64) float64 { return float64(float32(f)) }
	tests := []struct {
		x     float64
		n     int64
		round func(float64) float64
		want  float64
	}{
		{2, 10, f64, 1024}, {2, -2, f64, 0.25}, {-3, 3, f32, -27}, {0, -1, f32, math.Inf(1)}, {7, 0, f32, 1},
		// 256^128 overflows, so its reciprocal is zero, not 2^-1024.
		{256, -128, f64, 0}, {256, -127, f64, 0x1p-1016},
		// 2^-140 is a float32, but 2^140 is not.
		{2, -140, f32, 0}, {2, -120, f32, 0x1p-120}, {2, -140, f64, 0x1p-140},
		{-2, -1025, f64, math.Copysign(0, -1)}, {2, math.MinInt32, f64, 0},
		{math.NaN(), 0, f32, 1},
		// 1.1f^5 with every product rounded is 2 float32 values below
		// 1.1f^5 rounded once.
		{float64(float32(1.1)), 5, f32, float64(float32(1.1) * float32(1.1) * float32(1.1) * float32(1.1) * float32(1.1))},
	}
	for _, tt := range tests {
		if got := PowI(tt.x, tt.n, tt.round); math.Float64bits(got) != math.Float64bits(tt.want) {
			t.Errorf("PowI(%v, %d) = %v, want %v", tt.x, tt.n, got, tt.want)
		}
	}
}

// TestFMA checks that FMA rounded to float32 is the exact sum rounded
// once: on values of nearly one exponent, and on products that are ties
// between two float32 values, which a small addend decides and a sum
// rounded to float64 first gets wrong.
func TestFMA(t *testing.T) {
	exact := func(x, y, z float32) float32 {
		p := new(big.Float).SetPrec(400).SetFloat64(float64(x))
		p.Mul(p, new(big.Float).SetFloat64(float64(y)))
		p.Add(p, new(big.Float).SetFloat64(float64(z)))
		f, _ := p.Float32()
		return f
	}
	rng := rand.New(rand.NewPCG(1, 2))
	near := func() float32 {
		r := rng.Uint32()
		return math.Float32frombits(r&0x80000000 | (124+r>>8%7)<<23 | r>>9&0x7fffff)
	}
	twice := 0
	check := func(x, y, z float32) {
		t.Helper()
		got, want := float32(FMA(float64(x), float64(y), float64(z))), exact(x, y, z)
		if got != want {
			t.Fatalf("FMA(%v, %v, %v) = %v, want %v", x, y, z, got, want)
		}
		// The conversion keeps the compiler from fusing the two.
		if float32(float64(float64(x)*float64(y))+float64(z)) != want {
			twice++
		}
	}
	for range 50000 {
		x, y := near(), near()
		check(x, y, near())
		// A sum that cancels to the last places of the product, and one
		// far below it.
		check(x, y, -float32(float64(x)*float64(y)))
		check(x, y, near()*0x1p-30)
		check(x*0x1p-80, y*0x1p-60, near()*0x1p-140) // subnormal results
	}
	// (1+a/4096)(1+b/4096) with a and b odd ends in 2^-24, half of the
	// last place of a float32 near 1.
	for a := float32(1); a < 64; a += 2 {
		for b := float32(1); b < 64; b += 2 {
			for _, z := range []float32{0x1p-60, -0x1p-60, 0x1p-100, -0x1p-140} {
				check(1+a/4096, 1+b/4096, z)
				check(-(1 + a/4096), 1+b/4096, z)
			}
		}
	}
	check(math.MaxFloat32, 2, -math.MaxFloat32)
	check(math.MaxFloat32, 1, math.MaxFloat32)
	check(math.SmallestNonzeroFloat32, 0.5, math.SmallestNonzeroFloat32)
	if twice < 1000 {
		t.Errorf("rounding the float64 sum gave the exact result on all but %d inputs: the inputs do not show a second rounding", twice)
	}
}

func BenchmarkPow(b *testing.B) {
	for b.Loop() {
		Pow(3.25, 17.5)
	}
}

func BenchmarkSinLarge(b *testing.B) {
	for b.Loop() {
		Sin(1e300)
	}
}

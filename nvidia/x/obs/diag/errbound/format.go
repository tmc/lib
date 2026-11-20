package errbound

import "math"

// A Format is a binary floating-point format with round-to-nearest-even
// rounding.
type Format struct {
	Name string

	// Bits is the significand precision, including the implicit leading
	// bit: 24 for IEEE binary32.
	Bits int

	// MinExp is the exponent of the smallest positive normal value:
	// -126 for binary32.
	MinExp int

	// MaxFinite is the largest finite magnitude.
	MaxFinite float64

	// NoInf reports that the format has no infinities, so a value that
	// overflows becomes NaN (E4M3).
	NoInf bool
}

// Formats a precision declaration can name.
var (
	Binary64      = Format{Name: "fp64", Bits: 53, MinExp: -1022, MaxFinite: math.MaxFloat64}
	Binary32      = Format{Name: "fp32", Bits: 24, MinExp: -126, MaxFinite: math.MaxFloat32}
	TensorFloat32 = Format{Name: "tf32", Bits: 11, MinExp: -126, MaxFinite: 0x1.ffcp127}
	BFloat16      = Format{Name: "bf16", Bits: 8, MinExp: -126, MaxFinite: 0x1.fep127}
	Binary16      = Format{Name: "fp16", Bits: 11, MinExp: -14, MaxFinite: 65504}
	E4M3          = Format{Name: "e4m3", Bits: 4, MinExp: -6, MaxFinite: 448, NoInf: true}
	E5M2          = Format{Name: "e5m2", Bits: 3, MinExp: -14, MaxFinite: 57344}
)

// Unit returns the unit roundoff 2^-Bits, the largest relative error of
// rounding a normal value to nearest.
func (f Format) Unit() float64 { return math.Ldexp(1, -f.Bits) }

// Eta returns the largest absolute error of rounding a value in the
// subnormal range to nearest, half the subnormal spacing. With flush to zero
// the error is up to the smallest normal value instead.
func (f Format) Eta(ftz bool) float64 {
	if ftz {
		return math.Ldexp(1, f.MinExp)
	}
	return math.Ldexp(1, f.MinExp-f.Bits)
}

// Round rounds x to the nearest value of f, ties to even. A finite result
// beyond MaxFinite becomes an infinity, or NaN when the format has none.
// Round requires f.Bits <= 53.
func (f Format) Round(x float64) float64 {
	if x == 0 || math.IsNaN(x) || math.IsInf(x, 0) {
		return x
	}
	_, e := math.Frexp(x) // x = m * 2^e, 0.5 <= |m| < 1
	msb := e - 1
	if msb < f.MinExp {
		msb = f.MinExp
	}
	q := msb - f.Bits + 1 // exponent of the last significand bit
	r := math.Ldexp(math.RoundToEven(math.Ldexp(x, -q)), q)
	if math.Abs(r) > f.MaxFinite {
		if f.NoInf {
			return math.NaN()
		}
		return math.Copysign(math.Inf(1), x)
	}
	return r
}

// Representable reports whether x is a finite value of f.
func (f Format) Representable(x float64) bool {
	return !math.IsInf(x, 0) && !math.IsNaN(x) && f.Round(x) == x
}

// lsb returns the exponent of the lowest set bit of x's significand. It
// returns a large value for zero, so zero never limits a lattice.
func lsb(x float64) int {
	if x == 0 {
		return math.MaxInt32
	}
	m, e := math.Frexp(math.Abs(x))
	bits := math.Float64bits(m)
	// m has 53 significant bits; strip trailing zeros of the 52-bit fraction.
	frac := bits & (1<<52 - 1)
	tz := 52
	if frac != 0 {
		tz = 0
		for frac&1 == 0 {
			frac >>= 1
			tz++
		}
	}
	// m = 1.f * 2^-1, so the bit at fraction position 52-tz has exponent
	// e-1-(52-tz).
	return e - 1 - (52 - tz)
}

// gamma returns γ_n = n·u/(1-n·u), the constant of the classical
// worst-case bound for n roundings, or +Inf when n·u >= 1.
func gamma(n int, u float64) float64 {
	if n <= 0 {
		return 0
	}
	nu := float64(n) * u
	if nu >= 1 {
		return math.Inf(1)
	}
	return nu / (1 - nu)
}

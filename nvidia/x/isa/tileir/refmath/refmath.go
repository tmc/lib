// Package refmath has the float64 mathematical functions that the Tile IR
// interpreter and CPU implementations of Tile IR operations compute with
// as the reference for what a device computes.
//
// Each is the function of package math, replaced where that one is far
// from the true value: the trigonometric functions of large arguments,
// Tan of small ones, Log2 near 1, Sinh, Cosh just below overflow, Pow
// of a large exponent, and Atan2 where the quotient underflows. Compared
// with a device, package math was the one in error in those places. The
// results are within a few units in the last place of the true value,
// not correctly rounded.
//
// PowI and FMA are not functions of package math: they compute what the
// Tile IR operations fpowi and fma compute.
//
// The import path of this package is provisional: the package may move.
package refmath

import (
	"math"
	"math/big"
	"sync"
)

// reduceMin is the least magnitude that the trigonometric functions
// reduce themselves. Below it package math subtracts a multiple of a
// 100-bit pi/4; above it its reduction is good to 2^-61 of a quadrant,
// which near a zero of the function is thousands of units in the last
// place.
const reduceMin = 1 << 20

// twoOverPi returns 2/pi to at least prec bits.
var twoOverPi = sync.OnceValue(func() *big.Float {
	// Machin: pi/4 = 4 atan(1/5) - atan(1/239), in fixed point.
	const bits = 1400
	atanInv := func(n int64) *big.Int {
		sum := new(big.Int)
		term := new(big.Int).Lsh(big.NewInt(1), bits)
		term.Quo(term, big.NewInt(n))
		n2 := big.NewInt(n * n)
		for k := int64(0); term.Sign() != 0; k++ {
			t := new(big.Int).Quo(term, big.NewInt(2*k+1))
			if k%2 == 0 {
				sum.Add(sum, t)
			} else {
				sum.Sub(sum, t)
			}
			term.Quo(term, n2)
		}
		return sum
	}
	pi := atanInv(5)
	pi.Lsh(pi, 2).Sub(pi, atanInv(239)).Lsh(pi, 2) // pi * 2^bits
	f := new(big.Float).SetPrec(bits).SetInt(pi)
	f.SetMantExp(f, -bits)
	return f.Quo(big.NewFloat(2).SetPrec(bits), f)
})

// reduce returns r+lo, the remainder of x divided by pi/2 to the nearest
// quotient, and that quotient modulo 4. x is finite and not zero.
func reduce(x float64) (r, lo float64, quadrant int) {
	// The quotient has exp bits before the point; keep 160 after it.
	_, exp := math.Frexp(x)
	prec := uint(max(exp, 0) + 53 + 160)
	q := new(big.Float).SetPrec(prec).SetFloat64(x)
	q.Mul(q, twoOverPi())
	// k is the quotient rounded to nearest.
	half := big.NewFloat(0.5)
	if q.Sign() < 0 {
		half.Neg(half)
	}
	k, _ := new(big.Float).SetPrec(prec).Add(q, half).Int(nil)
	q.Sub(q, new(big.Float).SetPrec(prec).SetInt(k)) // in [-1/2, 1/2]
	q.Quo(q, twoOverPi())
	r, _ = q.Float64()
	lo, _ = q.Sub(q, big.NewFloat(r)).Float64()
	return r, lo, int(new(big.Int).And(k, big.NewInt(3)).Int64())
}

// sincos returns the sine and cosine of x, which is finite and at least
// reduceMin in magnitude.
func sincos(x float64) (sin, cos float64) {
	r, lo, quadrant := reduce(x)
	s, c := math.Sincos(r)
	s, c = s+lo*c, c-lo*s
	switch quadrant {
	case 1:
		return c, -s
	case 2:
		return -s, -c
	case 3:
		return -c, s
	}
	return s, c
}

func large(x float64) bool { return math.Abs(x) >= reduceMin && !math.IsInf(x, 0) }

// Sin returns the sine of x, in radians.
func Sin(x float64) float64 {
	if !large(x) {
		return math.Sin(x)
	}
	s, _ := sincos(x)
	return s
}

// Cos returns the cosine of x, in radians.
func Cos(x float64) float64 {
	if !large(x) {
		return math.Cos(x)
	}
	_, c := sincos(x)
	return c
}

// Tan returns the tangent of x, in radians.
func Tan(x float64) float64 {
	if math.Abs(x) < 0x1p-13 {
		// math.Tan returns x below 1e-7, dropping a cube that is
		// tens of units in the last place there.
		x2 := x * x
		return x + x*x2*(1.0/3+x2*(2.0/15))
	}
	if !large(x) {
		return math.Tan(x)
	}
	r, lo, quadrant := reduce(x)
	t := math.Tan(r)
	t += lo * (1 + t*t)
	if quadrant%2 == 1 {
		return -1 / t
	}
	return t
}

// expOverflow is above the greatest x for which math.Sinh and math.Cosh
// do not overflow in computing Exp(x)/2, and below where the functions
// themselves do.
const expOverflow = 709

// Sinh returns the hyperbolic sine of x, from Expm1 as FreeBSD's
// e_sinh.c computes it. The series of math.Sinh for small x is a few
// units in the last place off.
func Sinh(x float64) float64 {
	a := math.Abs(x)
	switch {
	case a < 0x1p-28, math.IsNaN(x):
		return x
	case a < 1:
		t := math.Expm1(a)
		return math.Copysign((2*t-t*t/(t+1))/2, x)
	case a < 22:
		t := math.Expm1(a)
		return math.Copysign((t+t/(t+1))/2, x)
	case a < expOverflow:
		return math.Copysign(math.Exp(a)/2, x)
	}
	w := math.Exp(a / 2)
	return math.Copysign(w/2*w, x)
}

// Cosh returns the hyperbolic cosine of x.
func Cosh(x float64) float64 {
	if a := math.Abs(x); a >= expOverflow {
		w := math.Exp(a / 2)
		return w / 2 * w
	}
	return math.Cosh(x)
}

// Log2 returns the base-2 logarithm of x. It is exact for a power of
// two. math.Log2 adds the exponent of x to the logarithm of its
// fraction, which near 1 cancels.
func Log2(x float64) float64 {
	if frac, exp := math.Frexp(x); frac == 0.5 {
		return float64(exp - 1)
	}
	const (
		hi = 0x1.71547652b82fep+0 // 1/ln 2
		lo = 0x1.777d0ffda0d24p-56
	)
	l := math.Log(x)
	if math.IsInf(l, 0) || math.IsNaN(l) {
		return l
	}
	p := l * hi
	return p + (math.FMA(l, hi, -p) + l*lo)
}

// Atan2 returns the arc tangent of y/x in the quadrant of the point
// (x, y). Its sign is that of y, which math.Atan2 loses where y/x
// underflows to zero and x is negative.
func Atan2(y, x float64) float64 {
	return math.Copysign(math.Atan2(y, x), y)
}

// ln2 is the natural logarithm of 2.
var ln2 = sync.OnceValue(func() *big.Float {
	f, _, err := big.ParseFloat("0.693147180559945309417232121458176568075500134360255254120680009493393621969694715605863326996418687", 10, powPrec, big.ToNearestEven)
	if err != nil {
		panic(err)
	}
	return f
})

const powPrec = 192

// Pow returns x raised to the power y, with the special cases of
// math.Pow, which is hundreds of units in the last place off in two
// places. It squares x once for every bit of the integer part of y,
// doubling the error each time; and it rounds the logarithm of x before
// multiplying it by the fraction of y, an error the exponential then
// magnifies by that product. Pow computes the integer power exactly and
// takes the logarithm of the fraction of x alone.
func Pow(x, y float64) float64 {
	p := math.Pow(x, y)
	if p == 0 || math.IsInf(p, 0) || math.IsNaN(p) || x == 0 || math.IsInf(x, 0) || math.IsNaN(x) || !(math.Abs(y) < 1<<62) {
		// A finite nonzero power of an exponent that large is of an x
		// so near 1 that it has no fraction bits: it is 1.
		return p
	}
	yi, yf := math.Modf(math.Abs(y))
	if yf > 0.5 {
		yi, yf = yi+1, yf-1
	}
	pow := new(big.Float).SetPrec(powPrec).SetInt64(1)
	sq := new(big.Float).SetPrec(powPrec).SetFloat64(math.Abs(x))
	for n := int64(yi); n != 0; {
		if n&1 != 0 {
			pow.Mul(pow, sq)
		}
		if n >>= 1; n != 0 {
			sq.Mul(sq, sq)
		}
	}
	if yf != 0 {
		// p is not a NaN, so x is positive. The exponent of the result
		// is yf*(e ln 2 + ln m): only ln m is rounded, and it is small.
		m, e := math.Frexp(x)
		if m < math.Sqrt2/2 {
			m, e = m*2, e-1
		}
		z := new(big.Float).SetPrec(powPrec).SetInt64(int64(e))
		z.Mul(z, ln2()).Add(z, big.NewFloat(math.Log(m))).Mul(z, big.NewFloat(yf))
		hi, _ := z.Float64()
		lo, _ := z.Sub(z, big.NewFloat(hi)).Float64()
		pow.Mul(pow, big.NewFloat(math.Exp(hi))).Mul(pow, big.NewFloat(1+lo))
	}
	if y < 0 {
		pow.Quo(big.NewFloat(1), pow)
	}
	f, _ := pow.Float64()
	return math.Copysign(f, p)
}

// PowI returns x raised to the integer power n as the Tile IR operation
// fpowi computes it in a format that round rounds to: by squaring and
// multiplying, each product rounded, as compiler-rt's __powidf2 does. A
// negative power is the reciprocal of the positive one: where that one
// overflows the result is zero, not the subnormal number that x to the
// n may be.
func PowI(x float64, n int64, round func(float64) float64) float64 {
	r := 1.0
	for m := n; ; {
		if m&1 != 0 {
			r = round(r * x)
		}
		if m /= 2; m == 0 {
			break
		}
		x = round(x * x)
	}
	if n < 0 {
		return round(1 / r)
	}
	return r
}

// FMA returns x*y+z rounded to odd: the exact sum if it is a float64,
// and otherwise its neighbor whose last bit is set. Rounding that to a
// narrower format gives what rounding the exact sum would. The product
// x*y must be exact in float64, as it is for float32 operands.
func FMA(x, y, z float64) float64 {
	a := float64(x * y)
	s := a + z
	if math.IsInf(s, 0) || math.IsNaN(s) {
		return s
	}
	// TwoSum: s + e is the exact sum.
	bb := s - a
	e := (a - (s - bb)) + (z - bb)
	if e != 0 && math.Float64bits(s)&1 == 0 {
		// s is not zero: a nonzero error means a rounded, nonzero sum.
		if (e > 0) == (s > 0) {
			return math.Float64frombits(math.Float64bits(s) + 1)
		}
		return math.Float64frombits(math.Float64bits(s) - 1)
	}
	return s
}

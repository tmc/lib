package errbound

import (
	"math"
	"math/rand/v2"
)

// A Fill generates n input values representable in f.
type Fill func(r *rand.Rand, f Format, n int) []float64

// Normal fills with normal values of standard deviation scale.
func Normal(scale float64) Fill {
	return func(r *rand.Rand, f Format, n int) []float64 {
		xs := make([]float64, n)
		for i := range xs {
			xs[i] = clamp(f, r.NormFloat64()*scale)
		}
		return xs
	}
}

// Uniform fills with values uniform in [lo, hi).
func Uniform(lo, hi float64) Fill {
	return func(r *rand.Rand, f Format, n int) []float64 {
		xs := make([]float64, n)
		for i := range xs {
			xs[i] = clamp(f, lo+(hi-lo)*r.Float64())
		}
		return xs
	}
}

// Coherent fills with values in [scale, 2·scale), for scale a power of
// two, whose low significand bits make rounding to any narrower format
// (TF32, FP16, BF16, E4M3) round down. A kernel that sheds precision on
// these inputs makes errors of one sign that add up coherently in sums,
// while an honest kernel's bound does not grow with them, so shedding that
// random inputs hide shows up.
func Coherent(scale float64) Fill {
	return func(r *rand.Rand, f Format, n int) []float64 {
		frac := f.Bits - 1
		xs := make([]float64, n)
		for i := range xs {
			x := 1.0
			for b := 1; b <= frac; b++ {
				switch b {
				case 4, 8, 11: // the rounding bit of E4M3, BF16 and FP16/TF32
					continue
				case 5, 9, 12: // keep a tail below each rounding bit
					x += math.Ldexp(1, -b)
				default:
					if r.IntN(2) == 1 {
						x += math.Ldexp(1, -b)
					}
				}
			}
			xs[i] = f.Round(x * scale)
		}
		return xs
	}
}

// clamp rounds x to f, saturating at the largest finite value.
func clamp(f Format, x float64) float64 {
	x = math.Max(-f.MaxFinite, math.Min(f.MaxFinite, x))
	return f.Round(x)
}

// Pow2 fills with powers of two 2^k, k uniform in [lo, hi]. Products with
// powers of two are exact, so Pow2 beside a [Coherent] input keeps the
// coherent rounding direction through multiplications.
func Pow2(lo, hi int) Fill {
	return func(r *rand.Rand, f Format, n int) []float64 {
		xs := make([]float64, n)
		for i := range xs {
			xs[i] = clamp(f, math.Ldexp(1, lo+r.IntN(hi-lo+1)))
		}
		return xs
	}
}

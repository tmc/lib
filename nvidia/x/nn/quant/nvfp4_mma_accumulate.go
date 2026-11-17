// SPDX-License-Identifier: Apache-2.0

package quant

import "math"

// NVFP4MMAAccumulate returns one output element of one [NVFP4MMAInstr]
// step as sm_121a computes it: c plus the 64 products
// a[k]·b[k]·sfa[k/16]·sfb[k/16]. a and b hold E2M1 values and sfa and sfb
// UE4M3 values.
//
// The device aligns each product by its unnormalised exponent
// ilogb(a)+ilogb(b)+ilogb(sfa)+ilogb(sfb), and c by ilogb(c)+4. It drops
// the bits of each term more than 39 places below the largest of these,
// toward zero, and sums the rest exactly. Then it truncates the sum to
// float32 (round toward zero). Three rounds of probes on a GB10 established
// this model; they are in this package's accumulate_*_test.go files. NaN
// inputs are not modeled.
func NVFP4MMAAccumulate(c float32, a, b *[64]float32, sfa, sfb *[4]float32) float32 {
	return nvfp4Accumulate(c, a, b, sfa, sfb, nvfp4MMAModel)
}

// accModelParams parameterises nvfp4Accumulate for the hypotheses the
// probes test. nvfp4MMAModel is the measured one.
type accModelParams struct {
	window     int  // bits kept below the anchor
	cOffset    int  // c's anchor is ilogb(c)+cOffset
	scaleNorm  bool // anchor a product's scales by ilogb(sfa·sfb), not ilogb(sfa)+ilogb(sfb)
	floor      bool // drop bits toward -inf, not toward zero
	roundEven  bool // final rounding to nearest even, not toward zero
	f32Partial bool // round each partial sum to float32 (a mutant, not a hypothesis)
}

// nvfp4MMAAccumulation names the model NVFP4MMAAccumulate implements, as
// the probe tests name their hypotheses: products anchored by their
// unnormalised exponents and c by its exponent plus 4, a 39-bit window,
// and truncation toward zero.
const nvfp4MMAAccumulation = "raw39-rz-c+4"

var nvfp4MMAModel = accModelParams{window: 39, cOffset: 4}

func nvfp4Accumulate(c float32, a, b *[64]float32, sfa, sfb *[4]float32, m accModelParams) float32 {
	anchor := math.MinInt
	if c != 0 {
		anchor = math.Ilogb(float64(c)) + m.cOffset
	}
	var prods [64]float64
	for k := range 64 {
		sa, sb := float64(sfa[k/16]), float64(sfb[k/16])
		prods[k] = float64(a[k]) * float64(b[k]) * sa * sb // exact: at most 12 significant bits
		if prods[k] == 0 {
			continue
		}
		e := math.Ilogb(float64(a[k])) + math.Ilogb(float64(b[k]))
		if m.scaleNorm {
			e += math.Ilogb(sa * sb)
		} else {
			e += math.Ilogb(sa) + math.Ilogb(sb)
		}
		anchor = max(anchor, e)
	}
	if anchor == math.MinInt {
		return c // every term is zero
	}
	unit := math.Ldexp(1, anchor-m.window)
	drop := math.Trunc
	if m.floor {
		drop = math.Floor
	}
	// The kept terms lie on a grid of unit and below 2^(anchor+4), so
	// their sum, under 2^(anchor+11), is exact in float64's 53 bits.
	s := drop(float64(c)/unit) * unit
	for _, p := range prods {
		s += drop(p/unit) * unit
		if m.f32Partial {
			s = float64(float32(s))
		}
	}
	if m.roundEven {
		return float32(s)
	}
	return float32TowardZero(s)
}

// float32TowardZero rounds x to float32 toward zero.
func float32TowardZero(x float64) float32 {
	f := float32(x)
	if math.Abs(float64(f)) > math.Abs(x) {
		f = math.Nextafter32(f, 0)
	}
	return f
}

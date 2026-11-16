package lower

import (
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// convertSteps returns the operations that change the element type of a
// tile and keep its shape. Where Tile IR leaves a result undefined they
// return an error.
func convertSteps() []stepOp {
	return []stepOp{
		{name: "ftof", step: ftof},
		{name: "ftoi", step: ftoi},
		{name: "itof", step: itof},
		{name: "exti", step: exti},
		{name: "trunci", step: trunci},
		{name: "bitcast", step: bitcast},
		{name: "pack", step: pack},
		{name: "unpack", step: unpack},
	}
}

// e5m2SatFiniteBits rounds f to FP8 E5M2 with GB10 cuda_tile.ftof saturation:
// |f| >= 61440 and ±Inf clamp to ±57344 (sign|0x7b), and all NaNs map to 0x7f.
func e5m2SatFiniteBits(f float32) uint8 {
	b := cuda.E5M2bits(f)
	if b&0x7f > 0x7c {
		return 0x7f
	}
	if b&0x7f == 0x7c {
		return (b & 0x80) | 0x7b
	}
	return b
}

// ftof interprets cuda_tile.ftof.
//
// NaN contract for E4M3 and E5M2 conversions (k/sk == KindFloat8E4M3 or
// KindFloat8E5M2): any NaN result is guaranteed only to be a positive quiet NaN
// (math.IsNaN(x) && !math.Signbit(x)). The interpreter represents float NaN
// results with Go math.NaN() (float32 0x7fc00000); on NVIDIA GB10 (sm_121,
// driver 580.173.02, CUDA 13.5 V13.5.37):
//   - -> f8E4M3FN saturates finite >448 and ±Inf to ±448 (0x7e/0xfe, matching
//     cudadtype.E4M3bits) and canonicalizes every NaN to 0x7f; f8E4M3FN -> float
//     decodes both 0x7f and 0xff to positive quiet NaN 0x7fffffff.
//   - -> f8E5M2 saturates finite |x|>=61440 and ±Inf to ±57344 (0x7b/0xfb) and
//     canonicalizes every NaN to 0x7f; f8E5M2 -> float preserves 0x7c/0xfc as
//     ±Inf and decodes all 6 NaN codes (0x7d..0x7f, 0xfd..0xff) to positive quiet
//     NaN 0x7fffffff.
//   - -> f8E8M0FNU uses |x| on negative finite inputs and -Inf for both zero and
//     positive_inf rounding modes, mapping NaN to 0xff.
//
// Data-movement ops and floatBits/floatOf keep IEEE/byte representations unchanged.
func ftof(c *call) ([]*tileValue, error) {
	v := newValue(c.rt)
	sk := c.args[0].kind()
	k := c.rt.ElementType.Kind()
	if k == tileir.KindFloat8E8M0 {
		bitsFn := cuda.E8M0bits
		if tileAttr(c.op, "rounding_mode") == "zero" {
			bitsFn = cuda.E8M0bitsZero
		}
		for i, a := range c.args[0].f {
			if a != a {
				v.f[i] = math.NaN()
			} else {
				v.f[i] = float64(cuda.E8M0frombits(bitsFn(oddFloat32(math.Abs(a)))))
			}
		}
		return []*tileValue{v}, nil
	}
	if k == tileir.KindFloat8E5M2 {
		for i, a := range c.args[0].f {
			if a != a {
				v.f[i] = floatOf(k, 0x7f)
				continue
			}
			v.f[i] = floatOf(k, uint64(e5m2SatFiniteBits(oddFloat32(a))))
		}
		return []*tileValue{v}, nil
	}
	for i, a := range c.args[0].f {
		// Positive quiet NaN contract for E4M3 and E5M2 conversions (device emits 0x7f / 0x7fffffff).
		if a != a && (k == tileir.KindFloat8E4M3 || sk == tileir.KindFloat8E4M3 || sk == tileir.KindFloat8E5M2) {
			v.f[i] = math.NaN()
			continue
		}
		v.f[i] = round(k, a)
	}
	return []*tileValue{v}, nil
}

func exti(c *call) ([]*tileValue, error) {
	v := newValue(c.rt)
	bits := intBits(c.args[0].kind())
	signed := tileAttr(c.op, "signedness") == "signed"
	for i, x := range c.args[0].i {
		switch {
		case !signed:
			v.i[i] = int64(unsigned(x, bits))
		case bits == 1:
			v.i[i] = -x // an i1 is held as 0 or 1
		default:
			v.i[i] = x
		}
	}
	return []*tileValue{v}, nil
}

func trunci(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	width := intBits(c.rt.ElementType.Kind())
	noSigned := strings.Contains(tileAttr(c.op, "overflow"), "no_signed_wrap") || tileAttr(c.op, "overflow") == "no_wrap"
	noUnsigned := strings.Contains(tileAttr(c.op, "overflow"), "no_unsigned_wrap") || tileAttr(c.op, "overflow") == "no_wrap"
	from := intBits(c.args[0].kind())
	for i, x := range c.args[0].i {
		w := wrap(x, width)
		if noSigned && w != x || noUnsigned && unsigned(w, width) != unsigned(x, from) {
			return nil, fmt.Errorf("trunci of %d overflows i%d", x, width)
		}
		v.i[i] = w
	}
	return []*tileValue{v}, nil
}

func itof(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	rk := c.rt.ElementType.Kind()
	signed := isSigned(c)
	from := intBits(c.args[0].kind())
	for i, x := range c.args[0].i {
		var f float64
		switch {
		case !signed:
			f = oddFloat64(unsigned(x, from))
		case x < 0:
			f = -oddFloat64(-uint64(x))
		default:
			f = oddFloat64(uint64(x))
		}
		if rk == tileir.KindFloat64 {
			// Round to nearest even, not to odd.
			f = float64(x)
			if !signed {
				f = float64(unsigned(x, from))
			}
		}
		v.f[i] = round(rk, f)
	}
	return []*tileValue{v}, nil
}

func ftoi(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	width := intBits(c.rt.ElementType.Kind())
	// The integers of the result type are those in [lo, lim).
	lo, lim := 0.0, math.Ldexp(1, int(width))
	greatest := int64(-1)
	if isSigned(c) {
		lo, lim = -math.Ldexp(1, int(width)-1), math.Ldexp(1, int(width)-1)
		greatest = int64(uint64(1)<<(width-1) - 1)
	}
	saturating := tileAttr(c.op, "saturating") != ""
	for i, f := range c.args[0].f {
		t := math.Trunc(f)
		if !saturating && (f != f || t < lo || t >= lim) {
			return nil, fmt.Errorf("ftoi of %v is undefined", f)
		}
		switch {
		case f != f:
			v.i[i] = 0
		case t >= lim:
			v.i[i] = wrap(greatest, width)
		case t < lo:
			v.i[i] = wrap(int64(lo), width)
		case t >= math.Ldexp(1, 63):
			v.i[i] = int64(uint64(t))
		default:
			v.i[i] = wrap(int64(t), width)
		}
	}
	return []*tileValue{v}, nil
}

func bitcast(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	rk := c.rt.ElementType.Kind()
	if elemBits(c.args[0].kind()) != elemBits(rk) {
		return nil, fmt.Errorf("bitcast from %v to %v changes width", c.args[0].kind(), rk)
	}
	for i := range elements(c.rt) {
		v.setBits(i, c.args[0].bits(i))
	}
	return []*tileValue{v}, nil
}

// byteWidth returns the width in bytes of an element of kind k that pack
// and unpack reinterpret: 2, 4 or 8. An 8-bit element has no use for
// them, and an i1 element has no byte order.
func byteWidth(op string, k tileir.TypeKind) (int, error) {
	switch w := elemBits(k); w {
	case 16, 32, 64:
		return int(w / 8), nil
	}
	return 0, fmt.Errorf("%s of %v elements", op, k)
}

// pack is cuda_tile.pack: the bytes of the elements of a rank-one tile,
// each element least significant byte first.
func pack(c *call) ([]*tileValue, error) {
	from := c.args[0]
	n, err := byteWidth("pack", from.kind())
	if err != nil {
		return nil, err
	}
	if rk := c.rt.ElementType.Kind(); rk != tileir.KindInt8 || elements(c.rt) != elements(from.typ)*n {
		return nil, fmt.Errorf("pack of %d elements of %v to %d elements of %v", elements(from.typ), from.kind(), elements(c.rt), rk)
	}
	v := newValue(c.rt)
	for i := range elements(from.typ) {
		b := from.bits(i)
		for j := range n {
			v.setBits(i*n+j, b>>(8*j)&0xff)
		}
	}
	return []*tileValue{v}, nil
}

// unpack is cuda_tile.unpack, the inverse of pack: elements made of the
// bytes of a rank-one tile of i8, least significant byte first.
func unpack(c *call) ([]*tileValue, error) {
	from := c.args[0]
	rk := c.rt.ElementType.Kind()
	n, err := byteWidth("unpack", rk)
	if err != nil {
		return nil, err
	}
	if from.kind() != tileir.KindInt8 || elements(from.typ) != elements(c.rt)*n {
		return nil, fmt.Errorf("unpack of %d elements of %v to %d elements of %v", elements(from.typ), from.kind(), elements(c.rt), rk)
	}
	v := newValue(c.rt)
	for i := range elements(c.rt) {
		var b uint64
		for j := range n {
			b |= from.bits(i*n+j) << (8 * j)
		}
		v.setBits(i, b)
	}
	return []*tileValue{v}, nil
}

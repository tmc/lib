package lower

import (
	"fmt"
	"math"
	"math/bits"
	"reflect"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// This file holds the interpreter's support for element types other than
// f32: typed buffers, integer arithmetic and the conversions.

// elemBits returns the width in bits of the element type k, or 0 if the
// interpreter does not hold elements of that type.
func elemBits(k tileir.TypeKind) uint {
	switch k {
	case tileir.KindFloat16, tileir.KindBFloat16:
		return 16
	case tileir.KindFloat32:
		return 32
	case tileir.KindFloat64:
		return 64
	}
	return intBits(k)
}

// oddFloat32 returns f rounded to float32 by rounding to odd: an inexact
// result is the neighbor of f whose last significand bit is set. Rounding
// that to nearest even in a narrower format gives the same result as
// rounding f itself, which rounding f to the nearest float32 first does
// not.
func oddFloat32(f float64) float32 {
	t := float32(f)
	if float64(t) == f || f != f {
		return t
	}
	if math.Float32bits(t)&1 == 1 {
		return t
	}
	// t is even and inexact: the other neighbor of f is odd.
	if float64(t) < f {
		return math.Nextafter32(t, float32(math.Inf(1)))
	}
	return math.Nextafter32(t, float32(math.Inf(-1)))
}

// oddFloat64 returns the unsigned integer u as a float64, rounded to odd
// if it does not fit; see oddFloat32.
func oddFloat64(u uint64) float64 {
	n := bits.Len64(u)
	if n <= 53 {
		return float64(u)
	}
	s := uint(n - 53)
	m := u >> s
	if u&(1<<s-1) != 0 {
		m |= 1
	}
	return math.Ldexp(float64(m), int(s))
}

// bits returns the encoding of element i of v.
func (v *tileValue) bits(i int) uint64 {
	switch k := v.kind(); k {
	case tileir.KindFloat16:
		return uint64(cuda.F16bits(oddFloat32(v.f[i])))
	case tileir.KindBFloat16:
		return uint64(cuda.BF16bits(oddFloat32(v.f[i])))
	case tileir.KindFloat32:
		return uint64(math.Float32bits(float32(v.f[i])))
	case tileir.KindFloat64:
		return math.Float64bits(v.f[i])
	default:
		return unsigned(v.i[i], intBits(k))
	}
}

// setBits sets element i of v to the value with encoding b.
func (v *tileValue) setBits(i int, b uint64) {
	switch k := v.kind(); k {
	case tileir.KindFloat16:
		v.f[i] = float64(cuda.F16frombits(uint16(b)))
	case tileir.KindBFloat16:
		v.f[i] = float64(cuda.BF16frombits(uint16(b)))
	case tileir.KindFloat32:
		v.f[i] = float64(math.Float32frombits(uint32(b)))
	case tileir.KindFloat64:
		v.f[i] = math.Float64frombits(b)
	default:
		v.i[i] = wrap(int64(b), intBits(k))
	}
}

// A buffer is the memory behind one parameter: a slice.
type buffer struct {
	f32 []float32     // the slice, if it is a []float32
	v   reflect.Value // the slice, otherwise
}

// newBuffer returns data, which must be a slice, as the memory of
// elements of type k. The element type of the slice must be float32 for
// f32, float64 for f64, of kind uint16 for f16 and bf16, bool for i1, and
// a signed or unsigned integer of k's width for the other integers.
func newBuffer(data any, k tileir.TypeKind) (*buffer, error) {
	if f32, ok := data.([]float32); ok && k == tileir.KindFloat32 {
		return &buffer{f32: f32}, nil
	}
	v := reflect.ValueOf(data)
	if v.Kind() != reflect.Slice {
		return nil, fmt.Errorf("buffer is a %T, not a slice", data)
	}
	var ok bool
	switch e := v.Type().Elem().Kind(); k {
	case tileir.KindFloat32:
		ok = e == reflect.Float32
	case tileir.KindFloat64:
		ok = e == reflect.Float64
	case tileir.KindFloat16, tileir.KindBFloat16:
		ok = e == reflect.Uint16
	case tileir.KindInt1:
		ok = e == reflect.Bool
	case tileir.KindInt8:
		ok = e == reflect.Int8 || e == reflect.Uint8
	case tileir.KindInt16:
		ok = e == reflect.Int16 || e == reflect.Uint16
	case tileir.KindInt32:
		ok = e == reflect.Int32 || e == reflect.Uint32
	case tileir.KindInt64:
		ok = e == reflect.Int64 || e == reflect.Uint64
	default:
		return nil, fmt.Errorf("no buffers of element type %v", k)
	}
	if !ok {
		return nil, fmt.Errorf("buffer is a %T, which cannot hold %v elements", data, k)
	}
	return &buffer{v: v}, nil
}

func (b *buffer) len() int {
	if b.f32 != nil {
		return len(b.f32)
	}
	return b.v.Len()
}

// load sets element i of v to element off of the buffer.
func (b *buffer) load(v *tileValue, i, off int) {
	if b.f32 != nil {
		v.f[i] = float64(b.f32[off])
		return
	}
	switch e := b.v.Index(off); e.Kind() {
	case reflect.Bool:
		v.i[i] = b2i(e.Bool())
	case reflect.Float32, reflect.Float64:
		v.f[i] = e.Float()
	case reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		v.i[i] = e.Int()
	default:
		v.setBits(i, e.Uint())
	}
}

// store sets element off of the buffer to element i of v.
func (b *buffer) store(v *tileValue, i, off int) {
	if b.f32 != nil {
		b.f32[off] = float32(v.f[i])
		return
	}
	switch e := b.v.Index(off); e.Kind() {
	case reflect.Bool:
		e.SetBool(v.i[i]&1 != 0)
	case reflect.Float32, reflect.Float64:
		e.SetFloat(v.f[i])
	case reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		e.SetInt(v.i[i])
	default:
		e.SetUint(v.bits(i))
	}
}

// typedStep interprets the integer operations that read their operands
// as signed or unsigned, and the conversions between integer and
// floating-point tiles. Where Tile IR leaves a result undefined it
// returns an error.
func typedStep(name string, op *tileir.Operation, args []*tileValue, rt *tileir.TileType) (*tileValue, error) {
	v := newValue(rt)
	rk := rt.ElementType.Kind()
	width := intBits(rk)
	signed := tileAttr(op, "signedness") != "unsigned"
	if n := elements(args[0].typ); n != elements(rt) {
		return nil, fmt.Errorf("%s of %d elements to %d", name, n, elements(rt))
	}
	switch name {
	case "trunci":
		noSigned := strings.Contains(tileAttr(op, "overflow"), "no_signed_wrap") || tileAttr(op, "overflow") == "no_wrap"
		noUnsigned := strings.Contains(tileAttr(op, "overflow"), "no_unsigned_wrap") || tileAttr(op, "overflow") == "no_wrap"
		from := intBits(args[0].kind())
		for i, x := range args[0].i {
			w := wrap(x, width)
			if noSigned && w != x || noUnsigned && unsigned(w, width) != unsigned(x, from) {
				return nil, fmt.Errorf("trunci of %d overflows i%d", x, width)
			}
			v.i[i] = w
		}
	case "divi":
		rounding := tileAttr(op, "rounding")
		for i := range v.i {
			a, b := args[0].i[i], args[1].i[i]
			if b == 0 {
				return nil, fmt.Errorf("divi of %d by zero is undefined", a)
			}
			if !signed {
				ua, ub := unsigned(a, width), unsigned(b, width)
				q := ua / ub
				if rounding == "positive_inf" && ua%ub != 0 {
					q++
				}
				v.i[i] = wrap(int64(q), width)
				continue
			}
			if b == -1 && a == wrap(1<<(width-1), width) {
				return nil, fmt.Errorf("divi of %d by -1 overflows and is undefined", a)
			}
			q := a / b
			if r := a % b; r != 0 {
				switch pos := (r < 0) == (b < 0); {
				case rounding == "negative_inf" && !pos:
					q--
				case rounding == "positive_inf" && pos:
					q++
				}
			}
			v.i[i] = q
		}
	case "maxi", "mini":
		for i := range v.i {
			a, b := args[0].i[i], args[1].i[i]
			less := a < b
			if !signed {
				less = unsigned(a, width) < unsigned(b, width)
			}
			if less == (name == "maxi") {
				a = b
			}
			v.i[i] = a
		}
	case "negi":
		noWrap := strings.Contains(tileAttr(op, "overflow"), "no_signed_wrap") || tileAttr(op, "overflow") == "no_wrap"
		for i, x := range args[0].i {
			w := wrap(-x, width)
			if noWrap && x != 0 && w == x {
				return nil, fmt.Errorf("signed overflow in negi: %d", x)
			}
			v.i[i] = w
		}
	case "absi":
		// The operand is signed and the result unsigned (Ops.td:108-119):
		// the most negative value keeps its bits.
		for i, x := range args[0].i {
			if x < 0 {
				x = wrap(-x, width)
			}
			v.i[i] = x
		}
	case "itof":
		from := intBits(args[0].kind())
		for i, x := range args[0].i {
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
	case "ftoi":
		// The integers of the result type are those in [lo, lim).
		lo, lim := 0.0, math.Ldexp(1, int(width))
		greatest := int64(-1)
		if signed {
			lo, lim = -math.Ldexp(1, int(width)-1), math.Ldexp(1, int(width)-1)
			greatest = int64(uint64(1)<<(width-1) - 1)
		}
		saturating := tileAttr(op, "saturating") != ""
		for i, f := range args[0].f {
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
	case "bitcast":
		if elemBits(args[0].kind()) != elemBits(rk) {
			return nil, fmt.Errorf("bitcast from %v to %v changes width", args[0].kind(), rk)
		}
		for i := range elements(rt) {
			v.setBits(i, args[0].bits(i))
		}
	default:
		return nil, fmt.Errorf("no interpretation for %s", op.OpCode)
	}
	return v, nil
}

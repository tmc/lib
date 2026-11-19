package lower

import (
	"fmt"
	"math"
	"math/bits"
	"reflect"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// This file holds the interpreter's support for element types other than
// f32: typed buffers, integer arithmetic and the conversions.

// elemBits returns the width in bits of the element type k, or 0 if the
// interpreter does not hold elements of that type.
func elemBits(k tileir.TypeKind) uint {
	switch k {
	case tileir.KindFloat4E2M1:
		return 4
	case tileir.KindFloat8E4M3, tileir.KindFloat8E5M2, tileir.KindFloat8E8M0:
		return 8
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

// A floating-point element is held as a float64: every value of f16, bf16
// and f32 is one. A NaN of those types is held as the float64 NaN of the
// same sign whose leading fraction bits are the NaN's own, so that
// floatBits gives back the encoding floatOf was given, signaling bit and
// payload included. An operation that only moves elements, such as a
// load, a store, a select or a bitcast, therefore keeps the encoding of a
// NaN, as a device does. A Go conversion between float32 and float64
// does not: it quiets a signaling NaN.

// fracBits returns the number of fraction bits of the floating-point
// element type k.
func fracBits(k tileir.TypeKind) uint {
	switch k {
	case tileir.KindFloat8E8M0:
		return 0
	case tileir.KindFloat4E2M1:
		return 1
	case tileir.KindFloat8E5M2:
		return 2
	case tileir.KindFloat8E4M3:
		return 3
	case tileir.KindFloat16:
		return 10
	case tileir.KindBFloat16:
		return 7
	case tileir.KindFloat32:
		return 23
	}
	return 52
}

// floatOf returns the element of the floating-point type k with the
// encoding b.
func floatOf(k tileir.TypeKind, b uint64) float64 {
	switch k {
	case tileir.KindFloat64:
		return math.Float64frombits(b)
	case tileir.KindFloat8E4M3:
		return float64(cuda.E4M3frombits(uint8(b)))
	case tileir.KindFloat8E8M0:
		return float64(cuda.E8M0frombits(uint8(b)))
	case tileir.KindFloat4E2M1:
		return float64(cuda.E2M1frombits(uint8(b)))
	}
	width, frac := elemBits(k), fracBits(k)
	exp := uint64(1)<<(width-1-frac) - 1
	if m := b & (1<<frac - 1); b>>frac&exp == exp && m != 0 {
		return math.Float64frombits(b>>(width-1)<<63 | 0x7ff<<52 | m<<(52-frac))
	}
	switch k {
	case tileir.KindFloat8E5M2:
		return float64(cuda.E5M2frombits(uint8(b)))
	case tileir.KindFloat16:
		return float64(cuda.F16frombits(uint16(b)))
	case tileir.KindBFloat16:
		return float64(cuda.BF16frombits(uint16(b)))
	}
	return float64(math.Float32frombits(uint32(b)))
}

// floatBits returns the encoding of f as an element of the
// floating-point type k, rounding to nearest even. For 4- and 8-bit
// floating-point types it delegates directly to cuda; for 16- and 32-bit
// types the encoding of a NaN keeps the sign and leading fraction bits of f
// (or quiet NaN if those bits are zero).
func floatBits(k tileir.TypeKind, f float64) uint64 {
	switch k {
	case tileir.KindFloat64:
		return math.Float64bits(f)
	case tileir.KindFloat8E8M0:
		return uint64(cuda.E8M0bits(oddFloat32(f)))
	case tileir.KindFloat8E4M3:
		return uint64(cuda.E4M3bits(oddFloat32(f)))
	case tileir.KindFloat8E5M2:
		return uint64(cuda.E5M2bits(oddFloat32(f)))
	case tileir.KindFloat4E2M1:
		return uint64(cuda.E2M1bits(oddFloat32(f)))
	}
	if f != f {
		width, frac := elemBits(k), fracBits(k)
		u := math.Float64bits(f)
		m := u << 12 >> (64 - frac)
		if m == 0 {
			m = 1 << (frac - 1)
		}
		return u>>63<<(width-1) | (1<<(width-1-frac)-1)<<frac | m
	}
	switch k {
	case tileir.KindFloat16:
		return uint64(cuda.F16bits(oddFloat32(f)))
	case tileir.KindBFloat16:
		return uint64(cuda.BF16bits(oddFloat32(f)))
	}
	return uint64(math.Float32bits(float32(f)))
}

// bits returns the encoding of element i of v.
func (v *tileValue) bits(i int) uint64 {
	k := v.kind()
	if isFloat(k) {
		if v.rawSet != nil && v.rawSet[i] {
			return v.raw[i]
		}
		return floatBits(k, v.f[i])
	}
	return unsigned(v.i[i], intBits(k))
}

// setFloat sets element i of v to the computed floating-point value f and
// clears any preserved raw bit pattern at i.
func (v *tileValue) setFloat(i int, f float64) {
	v.f[i] = f
	if v.rawSet != nil {
		v.rawSet[i] = false
	}
}

// setBits sets element i of v to the value with encoding b.
func (v *tileValue) setBits(i int, b uint64) {
	k := v.kind()
	if isFloat(k) {
		if v.rawSet == nil {
			v.raw = make([]uint64, len(v.f))
			v.rawSet = make([]bool, len(v.f))
		}
		w := elemBits(k)
		if w < 64 {
			b &= 1<<w - 1
		}
		v.raw[i] = b
		v.rawSet[i] = true
		v.f[i] = floatOf(k, b)
		return
	}
	v.i[i] = wrap(int64(b), intBits(k))
}

// A buffer is the memory behind one parameter: a slice.
type buffer struct {
	f32      []float32     // the slice, if it is a []float32
	v        reflect.Value // the slice, otherwise
	constant bool          // the memory of a constant global, which no store reaches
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
	case tileir.KindFloat8E4M3, tileir.KindFloat8E5M2, tileir.KindFloat8E8M0, tileir.KindFloat4E2M1:
		ok = e == reflect.Uint8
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

var float32Type = reflect.TypeFor[float32]()

// load sets element i of v to element off of the buffer.
func (b *buffer) load(v *tileValue, i, off int) {
	if b.f32 != nil {
		v.setBits(i, uint64(math.Float32bits(b.f32[off])))
		return
	}
	switch e := b.v.Index(off); e.Kind() {
	case reflect.Bool:
		v.i[i] = b2i(e.Bool())
	case reflect.Float32:
		// Not e.Float, which converts to float64.
		v.setBits(i, uint64(math.Float32bits(e.Convert(float32Type).Interface().(float32))))
	case reflect.Float64:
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
		b.f32[off] = math.Float32frombits(uint32(v.bits(i)))
		return
	}
	switch e := b.v.Index(off); e.Kind() {
	case reflect.Bool:
		e.SetBool(v.i[i]&1 != 0)
	case reflect.Float32:
		// Not e.SetFloat, which converts from float64.
		e.Set(reflect.ValueOf(math.Float32frombits(uint32(v.bits(i)))).Convert(e.Type()))
	case reflect.Float64:
		e.SetFloat(v.f[i])
	case reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		e.SetInt(v.i[i])
	default:
		e.SetUint(v.bits(i))
	}
}

// typedResult returns a new value of the result type of c after checking
// that the first operand has as many elements.
func typedResult(c *call) (*tileValue, error) {
	if n := elements(c.args[0].typ); n != elements(c.rt) {
		return nil, fmt.Errorf("%s of %d elements to %d", c.name, n, elements(c.rt))
	}
	return newValue(c.rt), nil
}

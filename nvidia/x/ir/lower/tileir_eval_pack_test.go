package lower

import (
	"encoding/binary"
	"math"
	"reflect"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// resizeKernel returns a kernel that loads m elements of type in from %x,
// applies f, and stores the n elements of type out that f returns to %z.
func resizeKernel(m, n int64, in, out tileir.Type, f func(b *tilebuild.Builder, x string) string) *tileir.Module {
	var b tilebuild.Builder
	tok := b.MakeToken()
	x, tok := b.LoadOf(in, b.OffsetPtrOf(in, "%x", b.Iota(m), []int64{m}), tok, []int64{m})
	b.Store(b.OffsetPtrOf(out, "%z", b.Iota(n), []int64{n}), f(&b, x), tok)
	b.Return()
	pin, pout := tileir.NewTile(nil, tileir.NewPointer(in)), tileir.NewTile(nil, tileir.NewPointer(out))
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name:       "k",
		Entry:      true,
		Params:     []*tileir.Param{tilebuild.Param("%z", pout), tilebuild.Param("%x", pin)},
		Operations: b.Ops(),
	}}}
}

// packCase is a vector of elements and its bytes. The bytes are written
// here with encoding/binary, from the bit patterns, and not read back
// from the interpreter's own conversions.
type packCase struct {
	name string
	elem tileir.Type
	x    any // the elements, as a buffer of the interpreter takes them
	bits []uint64
	size int // bytes in an element
}

func packCases() []packCase {
	return []packCase{
		{"f32", tileir.Float32, float32s(0x7f93da00, 0x3f800000, 0xffc12345, 0x7f800001), []uint64{0x7f93da00, 0x3f800000, 0xffc12345, 0x7f800001}, 4},
		{"f16", tileir.Float16, []uint16{0x7c01, 0x3c00, 0xfe01, 0x7e00}, []uint64{0x7c01, 0x3c00, 0xfe01, 0x7e00}, 2},
		{"bf16", tileir.BFloat16, []uint16{0x7f81, 0x3f80, 0xffab, 0x7fff}, []uint64{0x7f81, 0x3f80, 0xffab, 0x7fff}, 2},
		{"f64", tileir.Float64, float64s(0x7ff0000000000001, 0x3ff0000000000000, 0xfff4000000000123, 0x8000000000000000),
			[]uint64{0x7ff0000000000001, 0x3ff0000000000000, 0xfff4000000000123, 0x8000000000000000}, 8},
		{"i16", tileir.Int16, []int16{0x0102, -2, math.MinInt16, math.MaxInt16}, []uint64{0x0102, 0xfffe, 0x8000, 0x7fff}, 2},
		{"u16", tileir.Int16, []uint16{0x0102, 0xfffe, 0x8000, 0x7fff}, []uint64{0x0102, 0xfffe, 0x8000, 0x7fff}, 2},
		{"i32", tileir.Int32, []int32{0x04030201, -2, math.MinInt32, math.MaxInt32}, []uint64{0x04030201, 0xfffffffe, 0x80000000, 0x7fffffff}, 4},
		{"u32", tileir.Int32, []uint32{0x04030201, 0xfffffffe, 0x80000000, 0x7fffffff}, []uint64{0x04030201, 0xfffffffe, 0x80000000, 0x7fffffff}, 4},
		{"i64", tileir.Int64, []int64{0x0807060504030201, -2, math.MinInt64, math.MaxInt64}, []uint64{0x0807060504030201, 0xfffffffffffffffe, 1 << 63, 1<<63 - 1}, 8},
		{"u64", tileir.Int64, []uint64{0x0807060504030201, 0xfffffffffffffffe, 1 << 63, 1<<63 - 1}, []uint64{0x0807060504030201, 0xfffffffffffffffe, 1 << 63, 1<<63 - 1}, 8},
	}
}

// bytesOf returns the bytes of the elements with the given bit patterns,
// each least significant byte first.
func (c packCase) bytesOf() []uint8 {
	var out []byte
	for _, b := range c.bits {
		switch c.size {
		case 2:
			out = binary.LittleEndian.AppendUint16(out, uint16(b))
		case 4:
			out = binary.LittleEndian.AppendUint32(out, uint32(b))
		case 8:
			out = binary.LittleEndian.AppendUint64(out, b)
		}
	}
	return out
}

// TestEvalPack checks pack and unpack against the byte order of
// encoding/binary and that unpack of pack returns every element with its
// encoding, the payloads of NaNs included.
func TestEvalPack(t *testing.T) {
	for _, c := range packCases() {
		n := int64(len(c.bits))
		m := n * int64(c.size)
		bytes := tileir.NewTile([]int64{m}, tileir.Int8)
		vec := tileir.NewTile([]int64{n}, c.elem)
		t.Run(c.name+"/pack", func(t *testing.T) {
			mod := resizeKernel(n, m, c.elem, tileir.Int8, func(b *tilebuild.Builder, x string) string { return b.Pack(x, bytes) })
			z := make([]uint8, m)
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": c.x, "z": z}); err != nil {
				t.Fatal(err)
			}
			if want := c.bytesOf(); !slices.Equal(z, want) {
				t.Errorf("pack = % x, want % x", z, want)
			}
		})
		t.Run(c.name+"/unpack", func(t *testing.T) {
			mod := resizeKernel(m, n, tileir.Int8, c.elem, func(b *tilebuild.Builder, x string) string { return b.Unpack(x, vec) })
			z := reflect.MakeSlice(reflect.TypeOf(c.x), int(n), int(n))
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": c.bytesOf(), "z": z.Interface()}); err != nil {
				t.Fatal(err)
			}
			if got, want := encodingsOf(z.Interface()), c.bits; !slices.Equal(got, want) {
				t.Errorf("unpack = %#x, want %#x", got, want)
			}
		})
		t.Run(c.name+"/round trip", func(t *testing.T) {
			mod := resizeKernel(n, n, c.elem, c.elem, func(b *tilebuild.Builder, x string) string {
				return b.Unpack(b.Pack(x, bytes), vec)
			})
			z := reflect.MakeSlice(reflect.TypeOf(c.x), int(n), int(n))
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": c.x, "z": z.Interface()}); err != nil {
				t.Fatal(err)
			}
			if got, want := encodingsOf(z.Interface()), c.bits; !slices.Equal(got, want) {
				t.Errorf("unpack(pack(x)) = %#x, want %#x", got, want)
			}
		})
	}
}

// encodingsOf returns the bit patterns of the elements of s, a slice of
// any element type of a buffer.
func encodingsOf(s any) []uint64 {
	switch s := s.(type) {
	case []float32, []float64, []uint16:
		return encodings(s)
	}
	v := reflect.ValueOf(s)
	out := make([]uint64, v.Len())
	for i := range out {
		e := v.Index(i)
		switch e.Kind() {
		case reflect.Int16:
			out[i] = uint64(uint16(e.Int()))
		case reflect.Int32:
			out[i] = uint64(uint32(e.Int()))
		case reflect.Int64:
			out[i] = uint64(e.Int())
		default:
			out[i] = e.Uint()
		}
	}
	return out
}

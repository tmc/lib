package lower

import (
	"math"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

type kelvin float32 // a named float32, which reflection reads as a float64 unless told not to

// encodings returns the encodings of the elements of s, a slice of
// floating-point elements or of their 16-bit encodings.
func encodings(s any) []uint64 {
	switch s := s.(type) {
	case []float32:
		out := make([]uint64, len(s))
		for i, f := range s {
			out[i] = uint64(math.Float32bits(f))
		}
		return out
	case []kelvin:
		out := make([]uint64, len(s))
		for i, f := range s {
			out[i] = uint64(math.Float32bits(float32(f)))
		}
		return out
	case []float64:
		out := make([]uint64, len(s))
		for i, f := range s {
			out[i] = math.Float64bits(f)
		}
		return out
	case []uint16:
		out := make([]uint64, len(s))
		for i, h := range s {
			out[i] = uint64(h)
		}
		return out
	}
	panic("encodings of an unknown slice")
}

func float32s(bits ...uint32) []float32 {
	out := make([]float32, len(bits))
	for i, b := range bits {
		out[i] = math.Float32frombits(b)
	}
	return out
}

func kelvins(bits ...uint32) []kelvin {
	out := make([]kelvin, len(bits))
	for i, b := range bits {
		out[i] = kelvin(math.Float32frombits(b))
	}
	return out
}

func float64s(bits ...uint64) []float64 {
	out := make([]float64, len(bits))
	for i, b := range bits {
		out[i] = math.Float64frombits(b)
	}
	return out
}

// TestEvalKeepsNaN checks that the operations that move elements and
// compute nothing store the encodings they were given: a signaling NaN
// stays signaling and every NaN keeps its sign and payload, for each
// floating-point element type. A device does the same.
func TestEvalKeepsNaN(t *testing.T) {
	// Each input is eight elements: signaling and quiet NaNs with
	// payloads in the high and the low fraction bits, of both signs,
	// and an infinity and a negative zero, which no NaN may turn into.
	inputs := []struct {
		name string
		elem tileir.Type
		same tileir.Type // an integer type of the same width
		x    any
		twin tileir.Type // another floating-point type of the same width, or nil
	}{
		{"f32", tileir.Float32, tileir.Int32,
			float32s(0x7f93da00, 0x7fc00000, 0xffc12345, 0x7f800001, 0xff800001, 0x7fffffff, 0x7f800000, 0x80000000), nil},
		{"f32 named", tileir.Float32, tileir.Int32,
			kelvins(0x7f93da00, 0x7fc00000, 0xffc12345, 0x7f800001, 0xff800001, 0x7fffffff, 0x7f800000, 0x80000000), nil},
		{"f16", tileir.Float16, tileir.Int16,
			[]uint16{0x7c01, 0x7d55, 0x7e00, 0xfe01, 0xfc01, 0x7fff, 0x7c00, 0x8000}, tileir.BFloat16},
		{"bf16", tileir.BFloat16, tileir.Int16,
			[]uint16{0x7f81, 0x7fc0, 0xffab, 0x7fff, 0xff81, 0x7fa5, 0x7f80, 0x8000}, tileir.Float16},
		{"f64", tileir.Float64, tileir.Int64,
			float64s(0x7ff0000000000001, 0x7ff8000000000000, 0xfff4000000000123, 0x7fffffffffffffff,
				0xfff0000000000001, 0x7ff0000020000000, 0x7ff0000000000000, 0x8000000000000000), nil},
	}
	const n = 8
	lanes := []int64{n}
	ops := []struct {
		name string
		mod  func(elem, same, twin tileir.Type) *tileir.Module
	}{
		{"load and store", func(elem, same, twin tileir.Type) *tileir.Module {
			return typedKernel(n, elem, elem, func(b *tilebuild.Builder, x, y string) string { return x })
		}},
		{"view load and store", func(elem, same, twin tileir.Type) *tileir.Module {
			tn := tensor{shape: []int64{n}, strides: []int64{1}, tile: []int64{n}, static: true}
			var b tilebuild.Builder
			ptr := tileir.NewTile(nil, tileir.NewPointer(elem))
			params := []*tileir.Param{tilebuild.Param("%z", ptr), tilebuild.Param("%x", ptr), tilebuild.Param("%y", ptr)}
			tok := b.MakeToken()
			zero := b.ConstI64("i", 0, nil)
			from, fromType := tn.emit(&b, elem, "%x", &params, nil)
			to, _ := tn.emit(&b, elem, "%z", &params, nil)
			val, tok := b.LoadView(from, fromType, []string{zero}, tok)
			b.StoreView(to, val, []string{zero}, tok)
			return viewModule(params, &b)
		}},
		{"select", func(elem, same, twin tileir.Type) *tileir.Module {
			return typedKernel(n, elem, elem, func(b *tilebuild.Builder, x, y string) string {
				// True in the even elements: x there, y in the others.
				cond := b.Const("c", tileir.Int1, 1, lanes)
				b.Ops()[b.Len()-1].Attributes = `{value = dense<"0x55">}`
				return b.Select(cond, x, y, tileir.NewTile(lanes, elem))
			})
		}},
		{"bitcast to an integer and back", func(elem, same, twin tileir.Type) *tileir.Module {
			return typedKernel(n, elem, elem, func(b *tilebuild.Builder, x, y string) string {
				return b.Bitcast(b.Bitcast(x, tileir.NewTile(lanes, same)), tileir.NewTile(lanes, elem))
			})
		}},
		{"bitcast to a float and back", func(elem, same, twin tileir.Type) *tileir.Module {
			if twin == nil {
				return nil
			}
			return typedKernel(n, elem, elem, func(b *tilebuild.Builder, x, y string) string {
				return b.Bitcast(b.Bitcast(x, tileir.NewTile(lanes, twin)), tileir.NewTile(lanes, elem))
			})
		}},
		{"reshape and broadcast", func(elem, same, twin tileir.Type) *tileir.Module {
			return typedKernel(n, elem, elem, func(b *tilebuild.Builder, x, y string) string {
				row := tileir.NewTile([]int64{1, n}, elem)
				return b.Reshape(b.Broadcast(b.Reshape(x, row), row), tileir.NewTile(lanes, elem))
			})
		}},
	}
	for _, in := range inputs {
		for _, op := range ops {
			mod := op.mod(in.elem, in.same, in.twin)
			if mod == nil {
				continue
			}
			t.Run(in.name+"/"+op.name, func(t *testing.T) {
				if err := mod.CheckOpTable(); err != nil {
					t.Fatal(err)
				}
				z := reflect.MakeSlice(reflect.TypeOf(in.x), n, n).Interface()
				if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": in.x, "y": in.x, "z": z}); err != nil {
					t.Fatal(err)
				}
				got, want := encodings(z), encodings(in.x)
				for i := range want {
					if got[i] != want[i] {
						t.Errorf("element %d: stored %#x, want the %#x that was loaded", i, got[i], want[i])
					}
				}
			})
		}
	}
}

// TestEvalKeepsNaNScalar is TestEvalKeepsNaN for a scalar parameter and
// for a constant, broadcast to a tile and stored.
func TestEvalKeepsNaNScalar(t *testing.T) {
	for _, tt := range []struct {
		elem tileir.Type
		bits uint64
		a    any // the scalar, in a one-element buffer
		out  any
	}{
		{tileir.Float32, 0x7f93da00, float32s(0x7f93da00), make([]float32, 2)},
		{tileir.Float32, 0xff800001, kelvins(0xff800001), make([]kelvin, 2)},
		{tileir.Float16, 0x7c01, []uint16{0x7c01}, make([]uint16, 2)},
		{tileir.BFloat16, 0xff81, []uint16{0xff81}, make([]uint16, 2)},
		{tileir.Float64, 0x7ff0000000000001, float64s(0x7ff0000000000001), make([]float64, 2)},
	} {
		for _, constant := range []bool{false, true} {
			lanes := []int64{2}
			var b tilebuild.Builder
			tok := b.MakeToken()
			src := "%a"
			if constant {
				src = b.Const("c", tt.elem, tt.bits, nil)
			}
			a := b.Broadcast(b.Reshape(src, tileir.NewTile([]int64{1}, tt.elem)), tileir.NewTile(lanes, tt.elem))
			b.Store(b.OffsetPtrOf(tt.elem, "%z", b.Iota(2), lanes), a, tok)
			b.Return()
			mod := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
				Name:  "k",
				Entry: true,
				Params: []*tileir.Param{
					tilebuild.Param("%z", tileir.NewTile(nil, tileir.NewPointer(tt.elem))),
					tilebuild.Param("%a", tileir.NewTile(nil, tt.elem)),
				},
				Operations: b.Ops(),
			}}}
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"z": tt.out, "a": tt.a}); err != nil {
				t.Errorf("%s: %v", tt.elem, err)
				continue
			}
			for i, got := range encodings(tt.out) {
				if got != tt.bits {
					t.Errorf("%s, constant %v: element %d: stored %#x, want %#x", tt.elem, constant, i, got, tt.bits)
				}
			}
		}
	}
}

// TestFloatEncoding checks floatOf and floatBits against each other on
// every encoding of the 16-bit types and on the edges of f32, and that
// an operation that computes still gives a quiet NaN its usual encoding.
func TestFloatEncoding(t *testing.T) {
	for _, k := range []tileir.TypeKind{tileir.KindFloat16, tileir.KindBFloat16} {
		for b := range uint64(1 << 16) {
			if got := floatBits(k, floatOf(k, b)); got != b {
				t.Fatalf("%v: encoding %#x comes back %#x", k, b, got)
			}
		}
	}
	for _, b := range []uint64{0, 0x80000000, 1, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7f800001, 0x7fbfffff, 0x7fc00000, 0xffffffff, 0x7f93da00} {
		if got := floatBits(tileir.KindFloat32, floatOf(tileir.KindFloat32, b)); got != b {
			t.Errorf("f32: encoding %#x comes back %#x", b, got)
		}
	}
	for _, tt := range []struct {
		k    tileir.TypeKind
		f    float64
		want uint64
	}{
		{tileir.KindFloat32, math.NaN(), 0x7fc00000},
		{tileir.KindFloat16, math.NaN(), 0x7e00},
		{tileir.KindBFloat16, math.NaN(), 0x7fc0},
		{tileir.KindFloat32, math.Copysign(math.NaN(), -1), 0xffc00000},
		// A float64 NaN with a payload below the bits a narrow type keeps
		// is still a NaN, not an infinity.
		{tileir.KindFloat32, math.Float64frombits(0x7ff0000000000001), 0x7fc00000},
		{tileir.KindFloat16, math.Float64frombits(0xfff0000000000001), 0xfe00},
		{tileir.KindFloat32, math.Inf(1), 0x7f800000},
		{tileir.KindFloat16, 65520, 0x7c00},
	} {
		if got := floatBits(tt.k, tt.f); got != tt.want {
			t.Errorf("floatBits(%v, %v) = %#x, want %#x", tt.k, tt.f, got, tt.want)
		}
	}
}

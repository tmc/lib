package lower

import (
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

var negZero = math.Copysign(0, -1)

// typedKernel returns a one-block kernel that loads n elements of type
// in from x and y, applies f and stores the result, of element type out,
// into z.
func typedKernel(n int64, in, out tileir.Type, f func(b *tilebuild.Builder, x, y string) string) *tileir.Module {
	lanes := []int64{n}
	var b tilebuild.Builder
	tok := b.MakeToken()
	elems := b.Iota(n)
	x, tok := b.LoadOf(in, b.OffsetPtrOf(in, "%x", elems, lanes), tok, lanes)
	y, tok := b.LoadOf(in, b.OffsetPtrOf(in, "%y", elems, lanes), tok, lanes)
	b.Store(b.OffsetPtrOf(out, "%z", elems, lanes), f(&b, x, y), tok)
	b.Return()
	pin, pout := tileir.NewTile(nil, tileir.NewPointer(in)), tileir.NewTile(nil, tileir.NewPointer(out))
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name:       "k",
		Entry:      true,
		Params:     []*tileir.Param{tilebuild.Param("%z", pout), tilebuild.Param("%x", pin), tilebuild.Param("%y", pin)},
		Operations: b.Ops(),
	}}}
}

// pad returns s, a slice, lengthened to n elements with copies of its
// first one: a tile has a power-of-two length.
func pad(s any, n int) any {
	v := reflect.ValueOf(s)
	out := reflect.MakeSlice(v.Type(), n, n)
	for i := range n {
		j := 0
		if i < v.Len() {
			j = i
		}
		out.Index(i).Set(v.Index(j))
	}
	return out.Interface()
}

// width returns the length of the tile that holds the slice s.
func width(s any) int {
	n := 1
	for n < reflect.ValueOf(s).Len() {
		n *= 2
	}
	return n
}

// evalTyped runs f over x and y, slices of one type and length, and
// returns the stored result, a slice like want.
func evalTyped(t *testing.T, in, out tileir.Type, x, y, want any, f func(b *tilebuild.Builder, x, y string) string) (any, error) {
	t.Helper()
	n := width(x)
	z := reflect.MakeSlice(reflect.TypeOf(want), n, n)
	mod := typedKernel(int64(n), in, out, f)
	if err := mod.CheckOpTable(); err != nil {
		t.Fatal(err)
	}
	err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": pad(x, n), "y": pad(y, n), "z": z.Interface()})
	return z.Slice(0, reflect.ValueOf(x).Len()).Interface(), err
}

func tileOfLen(v any, elem tileir.Type) *tileir.TileType {
	return tileir.NewTile([]int64{int64(width(v))}, elem)
}

func TestEvalIntegerOps(t *testing.T) {
	type B = tilebuild.Builder
	i8, i64 := tileir.Int8, tileir.Int64
	tests := []struct {
		name string
		elem tileir.Type
		x, y any
		f    func(b *B, x, y string, ty tileir.Type) string
		want any
	}{
		{"addi wraps", i8, []int8{127, -128, 1}, []int8{1, -1, 2},
			func(b *B, x, y string, ty tileir.Type) string { return b.WrapI("addi", x, y, ty) }, []int8{-128, 127, 3}},
		{"mulhii u8", i8, []uint8{255, 128, 16, 3}, []uint8{255, 2, 16, 5},
			func(b *B, x, y string, ty tileir.Type) string { return b.MulHiI(x, y, ty) }, []uint8{254, 1, 1, 0}},
		{"mulhii u32", tileir.Int32, []uint32{math.MaxUint32, 1 << 31, 7}, []uint32{math.MaxUint32, 2, 9},
			func(b *B, x, y string, ty tileir.Type) string { return b.MulHiI(x, y, ty) }, []uint32{math.MaxUint32 - 1, 1, 0}},
		{"mulhii u64", i64, []uint64{math.MaxUint64, 1 << 63, 3}, []uint64{math.MaxUint64, 4, 5},
			func(b *B, x, y string, ty tileir.Type) string { return b.MulHiI(x, y, ty) }, []uint64{math.MaxUint64 - 1, 2, 0}},
		{"subi wraps unsigned", i8, []uint8{0, 5}, []uint8{1, 3},
			func(b *B, x, y string, ty tileir.Type) string { return b.WrapI("subi", x, y, ty) }, []uint8{255, 2}},
		{"muli wraps", i64, []int64{math.MaxInt64, -3}, []int64{2, 5},
			func(b *B, x, y string, ty tileir.Type) string { return b.WrapI("muli", x, y, ty) }, []int64{-2, -15}},
		{"maxi signed", i8, []int8{-1, 5, -128}, []int8{1, -5, 127},
			func(b *B, x, y string, ty tileir.Type) string { return b.MaxI(x, y, true, ty) }, []int8{1, 5, 127}},
		{"maxi unsigned", i8, []uint8{255, 5, 128}, []uint8{1, 251, 127},
			func(b *B, x, y string, ty tileir.Type) string { return b.MaxI(x, y, false, ty) }, []uint8{255, 251, 128}},
		{"mini signed", i8, []int8{-1, 5, -128}, []int8{1, -5, 127},
			func(b *B, x, y string, ty tileir.Type) string { return b.MinI(x, y, true, ty) }, []int8{-1, -5, -128}},
		{"mini unsigned", i64, []uint64{math.MaxUint64, 5}, []uint64{1, 1 << 63},
			func(b *B, x, y string, ty tileir.Type) string { return b.MinI(x, y, false, ty) }, []uint64{1, 5}},
		{"divi signed", i8, []int8{-7, 7, -7, 7, 127, -128}, []int8{2, -2, -2, 2, 1, 1},
			func(b *B, x, y string, ty tileir.Type) string { return b.DivI(x, y, true, ty) }, []int8{-3, -3, 3, 3, 127, -128}},
		{"divi unsigned", i8, []uint8{250, 255, 128}, []uint8{7, 255, 2},
			func(b *B, x, y string, ty tileir.Type) string { return b.DivI(x, y, false, ty) }, []uint8{35, 1, 64}},
		{"divi unsigned wide", i64, []uint64{math.MaxUint64}, []uint64{2},
			func(b *B, x, y string, ty tileir.Type) string { return b.DivI(x, y, false, ty) }, []uint64{math.MaxInt64}},
		{"negi", i8, []int8{1, -1, 0, -128, 127}, []int8{0, 0, 0, 0, 0},
			func(b *B, x, y string, ty tileir.Type) string { return b.NegI(x, ty) }, []int8{-1, 1, 0, -128, -127}},
		{"absi", i8, []int8{1, -1, 0, -128, -127}, []int8{0, 0, 0, 0, 0},
			func(b *B, x, y string, ty tileir.Type) string { return b.AbsI(x, ty) }, []int8{1, 1, 0, -128, 127}},
		{"absi wide", i64, []int64{math.MinInt64, -5}, []int64{0, 0},
			func(b *B, x, y string, ty tileir.Type) string { return b.AbsI(x, ty) }, []int64{math.MinInt64, 5}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ty := tileOfLen(tt.x, tt.elem)
			got, err := evalTyped(t, tt.elem, tt.elem, tt.x, tt.y, tt.want, func(b *B, x, y string) string { return tt.f(b, x, y, ty) })
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("got %v, want %v", got, tt.want)
			}
		})
	}
}

// TestEvalDivisionRounding checks the divi rounding modes that tilebuild
// does not emit.
func TestEvalDivisionRounding(t *testing.T) {
	x, y := []int8{-7, 7, -7, 7, 6}, []int8{2, -2, -2, 2, 2}
	for rounding, want := range map[string][]int8{
		"zero":         {-3, -3, 3, 3, 3},
		"negative_inf": {-4, -4, 3, 3, 3},
		"positive_inf": {-3, -3, 4, 4, 3},
	} {
		ty := tileOfLen(x, tileir.Int8)
		got, err := evalTyped(t, tileir.Int8, tileir.Int8, x, y, want, func(b *tilebuild.Builder, x, y string) string {
			res := b.Name("divi")
			b.Emit([]string{res}, "divi", []string{x, y}, "{signedness = signed, rounding = "+rounding+"}", ty)
			return res
		})
		if err != nil || !reflect.DeepEqual(got, want) {
			t.Errorf("rounding %s: got %v, %v; want %v", rounding, got, err, want)
		}
	}
}

// TestEvalUndefined checks that the interpreter refuses what Tile IR
// leaves undefined.
func TestEvalUndefined(t *testing.T) {
	type B = tilebuild.Builder
	i8x1 := tileir.NewTile([]int64{1}, tileir.Int8)
	tests := []struct {
		name string
		in   tileir.Type
		x, y any
		f    func(b *B, x, y string) string
		want string
	}{
		{"divide by zero", tileir.Int8, []int8{1}, []int8{0},
			func(b *B, x, y string) string { return b.DivI(x, y, true, i8x1) }, "by zero"},
		{"unsigned divide by zero", tileir.Int8, []uint8{1}, []uint8{0},
			func(b *B, x, y string) string { return b.DivI(x, y, false, i8x1) }, "by zero"},
		{"divide overflow", tileir.Int8, []int8{-128}, []int8{-1},
			func(b *B, x, y string) string { return b.DivI(x, y, true, i8x1) }, "overflows"},
		{"ftoi of NaN", tileir.Float32, []float32{float32(math.NaN())}, []float32{0},
			func(b *B, x, y string) string {
				res := b.Name("ftoi")
				b.Emit([]string{res}, "ftoi", []string{x}, "{signedness = signed, rounding_mode = nearest_int_to_zero}", i8x1)
				return res
			}, "undefined"},
		{"ftoi out of range", tileir.Float32, []float32{128}, []float32{0},
			func(b *B, x, y string) string {
				res := b.Name("ftoi")
				b.Emit([]string{res}, "ftoi", []string{x}, "{signedness = signed, rounding_mode = nearest_int_to_zero}", i8x1)
				return res
			}, "undefined"},
		{"negi no wrap", tileir.Int8, []int8{-128}, []int8{0},
			func(b *B, x, y string) string {
				res := b.Name("negi")
				b.Emit([]string{res}, "negi", []string{x}, "{overflow = no_signed_wrap}", i8x1)
				return res
			}, "overflow"},
	}
	for _, tt := range tests {
		_, err := evalTyped(t, tt.in, tileir.Int8, tt.x, tt.y, []int8{}, tt.f)
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: error %v, want one containing %q", tt.name, err, tt.want)
		}
	}
}

func TestEvalConversions(t *testing.T) {
	type B = tilebuild.Builder
	nan, inf := math.NaN(), math.Inf(1)
	// above is just above the tie between the float16s 1 and 1+2^-10.
	// Rounded to float32 first it becomes the tie, and then 1.
	above := 1 + 0x1p-11 + 0x1p-40
	tests := []struct {
		name    string
		in, out tileir.Type
		x       any
		f       func(b *B, x string, ty tileir.Type) string
		want    any
	}{
		{"ftof f64 to f16", tileir.Float64, tileir.Float16,
			[]float64{1, 1 + 0x1p-11, 1 + 3*0x1p-11, above, 65519.99, 65520, 0x1p-25, 0x1p-25 * (1 + 0x1p-30), negZero, inf, 1e-300},
			func(b *B, x string, ty tileir.Type) string { return b.FToF(x, ty) },
			[]uint16{0x3c00, 0x3c00, 0x3c02, 0x3c01, 0x7bff, 0x7c00, 0, 1, 0x8000, 0x7c00, 0}},
		{"ftof f64 to bf16", tileir.Float64, tileir.BFloat16,
			[]float64{1, 1 + 0x1p-8, 1 + 0x1p-8 + 0x1p-40, -2, inf, 1e39},
			func(b *B, x string, ty tileir.Type) string { return b.FToF(x, ty) },
			[]uint16{0x3f80, 0x3f80, 0x3f81, 0xc000, 0x7f80, 0x7f80}},
		{"ftof f16 to f32", tileir.Float16, tileir.Float32,
			[]uint16{0x3c00, 0x0001, 0x7bff, 0xfc00, 0x8000},
			func(b *B, x string, ty tileir.Type) string { return b.FToF(x, ty) },
			[]float32{1, 0x1p-24, 65504, float32(-inf), float32(negZero)}},
		{"ftof bf16 to f16", tileir.BFloat16, tileir.Float16,
			[]uint16{0x3f80, 0x4780, 0x0080},
			func(b *B, x string, ty tileir.Type) string { return b.FToF(x, ty) },
			[]uint16{0x3c00, 0x7c00, 0}},
		{"itof i64 to f32", tileir.Int64, tileir.Float32,
			// The last is just above a float32 tie; float64 cannot hold it.
			[]int64{1<<24 + 1, 1<<24 + 3, -(1<<24 + 1), math.MaxInt64, math.MinInt64, 1<<60 + 1<<36 + 1},
			func(b *B, x string, ty tileir.Type) string { return b.IToF(x, true, ty) },
			[]float32{1 << 24, 1<<24 + 4, -(1 << 24), 0x1p63, -0x1p63, 0x1p60 + 0x1p37}},
		{"itof u64 to f64", tileir.Int64, tileir.Float64,
			[]uint64{math.MaxUint64, 1 << 63, 1<<53 + 1},
			func(b *B, x string, ty tileir.Type) string { return b.IToF(x, false, ty) },
			[]float64{0x1p64, 0x1p63, 0x1p53}},
		{"itof i8 to f16", tileir.Int8, tileir.Float16,
			[]int8{-128, 127, 0},
			func(b *B, x string, ty tileir.Type) string { return b.IToF(x, true, ty) },
			[]uint16{0xd800, 0x57f0, 0}},
		{"itof u8 to f16", tileir.Int8, tileir.Float16,
			[]uint8{128, 255},
			func(b *B, x string, ty tileir.Type) string { return b.IToF(x, false, ty) },
			[]uint16{0x5800, 0x5bf8}},
		{"itof i64 to f16", tileir.Int64, tileir.Float16,
			[]int64{65519, 65520, 2049, 2051},
			func(b *B, x string, ty tileir.Type) string { return b.IToF(x, true, ty) },
			[]uint16{0x7bff, 0x7c00, 0x6800, 0x6802}},
		{"itof bool to f32", tileir.Int1, tileir.Float32,
			[]bool{true, false},
			func(b *B, x string, ty tileir.Type) string { return b.IToF(x, false, ty) },
			[]float32{1, 0}},
		{"ftoi f64 to i8", tileir.Float64, tileir.Int8,
			[]float64{nan, inf, -inf, 300.7, -300.7, -3.9, 3.9, 127.9, -128.9, negZero},
			func(b *B, x string, ty tileir.Type) string { return b.FToI(x, true, ty) },
			[]int8{0, 127, -128, 127, -128, -3, 3, 127, -128, 0}},
		{"ftoi f64 to u8", tileir.Float64, tileir.Int8,
			[]float64{nan, inf, -inf, -1.5, -0.5, 255.9, 256, 3.9},
			func(b *B, x string, ty tileir.Type) string { return b.FToI(x, false, ty) },
			[]uint8{0, 255, 0, 0, 0, 255, 255, 3}},
		{"ftoi f64 to i64", tileir.Float64, tileir.Int64,
			[]float64{0x1p63, -0x1p63, -0x1p64, 0x1p62, inf},
			func(b *B, x string, ty tileir.Type) string { return b.FToI(x, true, ty) },
			[]int64{math.MaxInt64, math.MinInt64, math.MinInt64, 1 << 62, math.MaxInt64}},
		{"ftoi f64 to u64", tileir.Float64, tileir.Int64,
			[]float64{0x1p63, 0x1p64, 0x1p63 + 0x1p11, -1, inf},
			func(b *B, x string, ty tileir.Type) string { return b.FToI(x, false, ty) },
			[]uint64{1 << 63, math.MaxUint64, 1<<63 + 1<<11, 0, math.MaxUint64}},
		{"exti signed", tileir.Int8, tileir.Int32,
			[]int8{-1, 127, -128},
			func(b *B, x string, ty tileir.Type) string { return b.ExtI(x, true, ty) },
			[]int32{-1, 127, -128}},
		{"exti unsigned", tileir.Int8, tileir.Int32,
			[]uint8{255, 127, 128},
			func(b *B, x string, ty tileir.Type) string { return b.ExtI(x, false, ty) },
			[]uint32{255, 127, 128}},
		{"exti unsigned of signed bits", tileir.Int8, tileir.Int64,
			[]int8{-1},
			func(b *B, x string, ty tileir.Type) string { return b.ExtI(x, false, ty) },
			[]int64{255}},
		{"exti bool", tileir.Int1, tileir.Int8,
			[]bool{true, false},
			func(b *B, x string, ty tileir.Type) string { return b.ExtI(x, false, ty) },
			[]int8{1, 0}},
		{"exti bool signed", tileir.Int1, tileir.Int8,
			[]bool{true, false},
			func(b *B, x string, ty tileir.Type) string { return b.ExtI(x, true, ty) },
			[]int8{-1, 0}},
		{"trunci", tileir.Int32, tileir.Int8,
			[]int32{0x12345, 0x80, -1, 0x1ff},
			func(b *B, x string, ty tileir.Type) string { return b.TruncI(x, ty) },
			[]int8{0x45, -128, -1, -1}},
		{"trunci unsigned", tileir.Int64, tileir.Int16,
			[]uint64{math.MaxUint64, 0x18000},
			func(b *B, x string, ty tileir.Type) string { return b.TruncI(x, ty) },
			[]uint16{0xffff, 0x8000}},
		{"bitcast f32 to i32", tileir.Float32, tileir.Int32,
			[]float32{1, -2, 0, float32(negZero), float32(inf)},
			func(b *B, x string, ty tileir.Type) string { return b.Bitcast(x, ty) },
			[]uint32{0x3f800000, 0xc0000000, 0, 0x80000000, 0x7f800000}},
		{"bitcast i64 to f64", tileir.Int64, tileir.Float64,
			[]uint64{0x3ff0000000000000, 0x8000000000000000},
			func(b *B, x string, ty tileir.Type) string { return b.Bitcast(x, ty) },
			[]float64{1, negZero}},
		{"bitcast i16 to f16", tileir.Int16, tileir.Float16,
			[]int16{0x3c00, -0x8000, 0x7e00, 1},
			func(b *B, x string, ty tileir.Type) string { return b.Bitcast(x, ty) },
			[]uint16{0x3c00, 0x8000, 0x7e00, 1}},
		{"bitcast f16 to bf16", tileir.Float16, tileir.BFloat16,
			[]uint16{0x3c00, 0x7c00, 0x8001},
			func(b *B, x string, ty tileir.Type) string { return b.Bitcast(x, ty) },
			[]uint16{0x3c00, 0x7c00, 0x8001}},
		{"bitcast bf16 to i16", tileir.BFloat16, tileir.Int16,
			[]uint16{0x3f80, 0xffc0},
			func(b *B, x string, ty tileir.Type) string { return b.Bitcast(x, ty) },
			[]int16{0x3f80, -0x40}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ty := tileOfLen(tt.x, tt.out)
			got, err := evalTyped(t, tt.in, tt.out, tt.x, tt.x, tt.want, func(b *B, x, y string) string { return tt.f(b, x, ty) })
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("got %#v, want %#v", got, tt.want)
			}
		})
	}
}

// TestEvalHalfArithmetic checks that arithmetic on f16 and bf16 tiles
// rounds each result to the tile's type.
func TestEvalHalfArithmetic(t *testing.T) {
	type B = tilebuild.Builder
	tests := []struct {
		name string
		elem tileir.Type
		op   string
		x, y []uint16
		want []uint16
	}{
		// 1 + 2^-11 is a tie and rounds to even; 2048 + 1 is too.
		{"f16 add", tileir.Float16, "addf", []uint16{0x3c00, 0x6800, 0x7bff, 0x3c00}, []uint16{0x1000, 0x3c00, 0x7bff, 0x3c00}, []uint16{0x3c00, 0x6800, 0x7c00, 0x4000}},
		{"f16 mul", tileir.Float16, "mulf", []uint16{0x3c01, 0x0001, 0x7bff}, []uint16{0x3c01, 0x3800, 0x4000}, []uint16{0x3c02, 0x0000, 0x7c00}},
		{"f16 div", tileir.Float16, "divf", []uint16{0x3c00, 0x3c00}, []uint16{0x4200, 0x0000}, []uint16{0x3555, 0x7c00}},
		{"bf16 add", tileir.BFloat16, "addf", []uint16{0x3f80, 0x3f80}, []uint16{0x3b80, 0x3f80}, []uint16{0x3f80, 0x4000}},
		{"bf16 mul", tileir.BFloat16, "mulf", []uint16{0x3f81, 0x4040}, []uint16{0x3f81, 0x4040}, []uint16{0x3f82, 0x4110}},
	}
	for _, tt := range tests {
		ty := tileOfLen(tt.x, tt.elem)
		got, err := evalTyped(t, tt.elem, tt.elem, tt.x, tt.y, tt.want, func(b *B, x, y string) string { return b.BinaryF(tt.op, x, y, ty) })
		if err != nil || !reflect.DeepEqual(got, tt.want) {
			t.Errorf("%s: got %#v, %v; want %#v", tt.name, got, err, tt.want)
		}
	}
}

type celsius uint16 // a named element type, as a float16 type would be

// TestEvalBuffers copies a buffer of every element type through a load
// and a store.
func TestEvalBuffers(t *testing.T) {
	tests := []struct {
		elem tileir.Type
		x    any
	}{
		{tileir.Int1, []bool{true, false, true, true}},
		{tileir.Int8, []int8{-128, -1, 0, 127}},
		{tileir.Int8, []uint8{0, 1, 128, 255}},
		{tileir.Int16, []int16{-32768, -1, 0, 32767}},
		{tileir.Int16, []uint16{0, 1, 32768, 65535}},
		{tileir.Int32, []int32{math.MinInt32, -1, 0, math.MaxInt32}},
		{tileir.Int32, []uint32{0, 1, 1 << 31, math.MaxUint32}},
		{tileir.Int64, []int64{math.MinInt64, -1, 0, math.MaxInt64}},
		{tileir.Int64, []uint64{0, 1, 1 << 63, math.MaxUint64}},
		{tileir.Float16, []celsius{0x3c00, 0x8000, 0x7c00, 0x0001}},
		{tileir.BFloat16, []uint16{0x3f80, 0x8000, 0xff80, 0x0001}},
		{tileir.Float32, []float32{1.5, float32(negZero), float32(math.Inf(-1)), math.SmallestNonzeroFloat32}},
		{tileir.Float64, []float64{1.5, negZero, math.Inf(-1), math.SmallestNonzeroFloat64}},
	}
	for _, tt := range tests {
		got, err := evalTyped(t, tt.elem, tt.elem, tt.x, tt.x, tt.x, func(b *tilebuild.Builder, x, y string) string { return x })
		if err != nil {
			t.Errorf("%T: %v", tt.x, err)
			continue
		}
		if !reflect.DeepEqual(got, tt.x) {
			t.Errorf("%T as %s: copied %v, want %v", tt.x, tt.elem, got, tt.x)
		}
	}
	// Buffers that do not fit the parameter.
	for _, tt := range tests[:3] {
		for _, bad := range []any{[]float64{1, 2, 3, 4}, []int32{1, 2, 3, 4}, "text", [4]int8{}} {
			mod := typedKernel(4, tt.elem, tt.elem, func(b *tilebuild.Builder, x, y string) string { return x })
			err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": bad, "y": bad, "z": bad})
			if err == nil || !strings.Contains(err.Error(), "parameter %z") {
				t.Errorf("%s with %T: error %v", tt.elem, bad, err)
			}
		}
	}
}

// TestEvalScalarParameters checks scalar parameters of every class.
func TestEvalScalarParameters(t *testing.T) {
	for _, tt := range []struct {
		elem tileir.Type
		a    any
		out  any
		want any
	}{
		{tileir.Int8, []int8{-5}, []int8{0, 0}, []int8{-5, -5}},
		{tileir.Int64, []uint64{math.MaxUint64}, []uint64{0, 0}, []uint64{math.MaxUint64, math.MaxUint64}},
		{tileir.Float16, []uint16{0x3c00}, []uint16{0, 0}, []uint16{0x3c00, 0x3c00}},
		{tileir.Float64, []float64{2.5}, []float64{0, 0}, []float64{2.5, 2.5}},
		{tileir.Int1, []bool{true}, []bool{false, false}, []bool{true, true}},
	} {
		lanes := []int64{2}
		var b tilebuild.Builder
		tok := b.MakeToken()
		ty := tileir.NewTile(lanes, tt.elem)
		a := b.Broadcast(b.Reshape("%a", tileir.NewTile([]int64{1}, tt.elem)), ty)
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
		if !reflect.DeepEqual(tt.out, tt.want) {
			t.Errorf("%s: got %v, want %v", tt.elem, tt.out, tt.want)
		}
	}
}

func TestOddFloat(t *testing.T) {
	for _, tt := range []struct {
		f    float64
		want float32
	}{
		{1, 1},
		{1 + 0x1p-40, 1 + 0x1p-23},           // inexact: the odd neighbor, above
		{1 + 0x1p-23 + 0x1p-40, 1 + 0x1p-23}, // the odd neighbor, below
		{1 + 0x1p-24, 1 + 0x1p-23},           // a tie goes to odd too
		{-(1 + 0x1p-40), -(1 + 0x1p-23)},
		{1e300, math.MaxFloat32},
		{math.Inf(1), float32(math.Inf(1))},
		{0x1p-200, math.SmallestNonzeroFloat32},
	} {
		if got := oddFloat32(tt.f); got != tt.want {
			t.Errorf("oddFloat32(%v) = %v, want %v", tt.f, got, tt.want)
		}
	}
	for _, tt := range []struct {
		u    uint64
		want float64
	}{
		{1 << 53, 0x1p53},
		{1<<53 + 1, 0x1p53 + 2},
		{1<<54 + 1, 0x1p54 + 4},
		{1<<54 + 4, 0x1p54 + 4},
		{math.MaxUint64, 0x1p64 - 0x1p11},
	} {
		if got := oddFloat64(tt.u); got != tt.want {
			t.Errorf("oddFloat64(%d) = %v, want %v", tt.u, got, tt.want)
		}
	}
}

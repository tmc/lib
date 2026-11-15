package lower

import (
	"bytes"
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tileprintf"
)

// utilityKernel returns a kernel of one block that loads the n elements
// of type elem from %x, passes them and the token to emit, which returns
// the token it ends on, and stores them to %z.
func utilityKernel(n int64, elem tileir.Type, emit func(b *tilebuild.Builder, x, tok string) string) *tileir.Module {
	var b tilebuild.Builder
	shape := []int64{n}
	tok := b.MakeToken()
	x, tok := b.LoadOf(elem, b.OffsetPtrOf(elem, "%x", b.Iota(n), shape), tok, shape)
	tok = emit(&b, x, tok)
	b.Store(b.OffsetPtrOf(elem, "%z", b.Iota(n), shape), x, tok)
	b.Return()
	ptr := tileir.NewTile(nil, tileir.NewPointer(elem))
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name:       "k",
		Entry:      true,
		Params:     []*tileir.Param{tilebuild.Param("%z", ptr), tilebuild.Param("%x", ptr)},
		Operations: b.Ops(),
	}}}
}

func runUtility(t *testing.T, m *tileir.Module, grid [3]int, x any) (string, error) {
	t.Helper()
	var out bytes.Buffer
	z := cloneZero(x)
	err := EvalBuffersTo(&out, m, grid, map[string]any{"z": z, "x": x})
	return out.String(), err
}

func cloneZero(x any) any {
	switch x := x.(type) {
	case []int32:
		return make([]int32, len(x))
	case []int8:
		return make([]int8, len(x))
	case []uint8:
		return make([]uint8, len(x))
	case []int64:
		return make([]int64, len(x))
	case []float32:
		return make([]float32, len(x))
	case []float64:
		return make([]float64, len(x))
	}
	panic("cloneZero")
}

func TestAssertInterpreted(t *testing.T) {
	i32 := tileir.Int32
	kernel := func(pred string) *tileir.Module {
		return utilityKernel(4, i32, func(b *tilebuild.Builder, x, tok string) string {
			zero := b.Const("zero", i32, 0, []int64{4})
			b.Assert(b.CmpI(pred, x, zero, true, []int64{4}), "x must be positive")
			return tok
		})
	}
	tests := []struct {
		name string
		pred string
		x    []int32
		want string // in the error, or "" for none
	}{
		{"holds", "greater_than", []int32{1, 2, 3, 4}, ""},
		{"fails", "greater_than", []int32{1, 0, 3, -4}, "assertion failed: x must be positive (element [1] of 2 false)"},
		{"fails first", "greater_than", []int32{0, 1, 1, 1}, "(element [0] of 1 false)"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := runUtility(t, kernel(tt.pred), [3]int{1, 1, 1}, tt.x)
			switch {
			case tt.want == "" && err != nil:
				t.Errorf("error: %v", err)
			case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
				t.Errorf("error %v, want %q", err, tt.want)
			}
		})
	}
}

// TestAssertScalar checks the message of an assert of a scalar, which has
// no element to name.
func TestAssertScalar(t *testing.T) {
	var b tilebuild.Builder
	zero := b.Const("zero", tileir.Int32, 0, nil)
	b.Assert(b.CmpI("equal", zero, zero, true, nil), "holds")
	one := b.Const("one", tileir.Int32, 1, nil)
	b.Assert(b.CmpI("equal", zero, one, true, nil), "scalar fails")
	b.Return()
	m := &tileir.Module{Name: "m", Functions: []*tileir.Function{{Name: "k", Entry: true, Operations: b.Ops()}}}
	err := EvalBuffers(m, [3]int{1, 1, 1}, map[string]any{})
	if err == nil || !strings.HasSuffix(err.Error(), "assertion failed: scalar fails") {
		t.Errorf("error %v, want the message with no element", err)
	}
}

func TestAssumeInterpreted(t *testing.T) {
	tests := []struct {
		name    string
		elem    tileir.Type
		divisor uint64
		x       any
		want    string
	}{
		{"i32 holds", tileir.Int32, 4, []int32{0, 4, -8, 1 << 30}, ""},
		{"i32 fails", tileir.Int32, 4, []int32{0, 4, 6, 8}, "div_by<4> is false: element [2] is 6"},
		{"negative fails", tileir.Int32, 4, []int32{0, 4, -3, 8}, "element [2] is -3"},
		{"div_by 1", tileir.Int32, 1, []int32{1, 2, 3, 5}, ""},
		{"i8 holds", tileir.Int8, 8, []int8{-128, 0, 8, 120}, ""},
		{"i8 by 256 holds only for 0", tileir.Int8, 256, []int8{0, 0, 0, 0}, ""},
		{"i8 by 256 fails", tileir.Int8, 256, []int8{0, -128, 0, 0}, "div_by<256> is false"},
		{"i64 holds", tileir.Int64, 1 << 62, []int64{0, 1 << 62, -1 << 62, 0}, ""},
		{"i64 fails", tileir.Int64, 1 << 62, []int64{0, 1 << 61, 0, 0}, "is false"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := utilityKernel(4, tt.elem, func(b *tilebuild.Builder, x, tok string) string {
				b.AssumeDivBy(x, tt.divisor, tileir.NewTile([]int64{4}, tt.elem))
				return tok
			})
			_, err := runUtility(t, m, [3]int{1, 1, 1}, tt.x)
			switch {
			case tt.want == "" && err != nil:
				t.Errorf("error: %v", err)
			case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
				t.Errorf("error %v, want %q", err, tt.want)
			}
		})
	}
}

// TestAssumeGroupsInterpreted checks the predicates with groups and
// bounds: each holds on a tile that satisfies it, and fails, naming the
// element, on one element changed.
func TestAssumeEveryDoesNotWrap(t *testing.T) {
	m := utilityKernel(4, tileir.Int64, func(b *tilebuild.Builder, x, tok string) string {
		b.AssumeDivByEvery(x, 2, 4, 0, tileir.NewTile([]int64{4}, tileir.Int64))
		return tok
	})
	_, err := runUtility(t, m, [3]int{1, 1, 1}, []int64{math.MaxInt64 - 1, math.MaxInt64, math.MinInt64, math.MinInt64 + 1})
	if err == nil || !strings.Contains(err.Error(), "element [2] is -9223372036854775808") {
		t.Errorf("error %v, want the wrap at element 2", err)
	}
}

func TestAssumeGroupsInterpreted(t *testing.T) {
	i64 := func(v int64) *int64 { return &v }
	tests := []struct {
		name  string
		elem  tileir.Type
		x     any
		build func(b *tilebuild.Builder, x string, ty tileir.Type) string
		want  string
	}{
		{"every holds", tileir.Int32, []int32{8, 9, 10, 11, 4, 5, 6, 7}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeDivByEvery(x, 4, 4, 0, ty)
		}, ""},
		{"every partial last group", tileir.Int32, []int32{8, 9, 10, 11, 4, 5, 6, 7}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeDivByEvery(x, 4, 3, 0, ty)
		}, "element [3] is 11"},
		{"every first not divisible", tileir.Int32, []int32{8, 9, 10, 11, 5, 6, 7, 8}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeDivByEvery(x, 4, 4, 0, ty)
		}, "element [4] is 5"},
		{"every breaks a group", tileir.Int32, []int32{8, 9, 11, 12, 4, 5, 6, 7}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeDivByEvery(x, 4, 4, 0, ty)
		}, "element [2] is 11, not one more than the 9"},
		{"every does not wrap", tileir.Int8, []int8{126, 127, -128, -127}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeDivByEvery(x, 1, 4, 0, ty)
		}, "element [2] is -128"},
		{"every of 2 wraps in no group", tileir.Int8, []int8{126, 127, -128, -127}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeDivByEvery(x, 2, 2, 0, ty)
		}, ""},
		{"same holds", tileir.Int32, []int32{3, 3, 7, 7}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeSameElements(x, []int64{2}, ty)
		}, ""},
		{"same fails", tileir.Int32, []int32{3, 3, 7, 8}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeSameElements(x, []int64{2}, ty)
		}, "element [3] is 8, and the first of its group, [2], is 7"},
		{"same of 1 holds for anything", tileir.Int32, []int32{1, 2, 3, 4}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeSameElements(x, []int64{1}, ty)
		}, ""},
		{"same of the whole tile", tileir.Int32, []int32{5, 5, 5, 5}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeSameElements(x, []int64{4}, ty)
		}, ""},
		{"same of 3 leaves a short last group", tileir.Int32, []int32{5, 5, 5, 6}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeSameElements(x, []int64{3}, ty)
		}, ""},
		{"bounded holds", tileir.Int32, []int32{-2, 0, 5, 9}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeBounded(x, i64(-2), i64(9), ty)
		}, ""},
		{"bounded fails below", tileir.Int32, []int32{-3, 0, 5, 9}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeBounded(x, i64(-2), i64(9), ty)
		}, "element [0] is -3"},
		{"bounded fails above", tileir.Int32, []int32{-2, 0, 5, 10}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeBounded(x, i64(-2), i64(9), ty)
		}, "element [3] is 10"},
		{"bounded with no upper bound", tileir.Int32, []int32{0, 1 << 30, 5, 9}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeBounded(x, i64(0), nil, ty)
		}, ""},
		{"bounded with no lower bound", tileir.Int8, []int8{-128, 0, 5, 9}, func(b *tilebuild.Builder, x string, ty tileir.Type) string {
			return b.AssumeBounded(x, nil, i64(9), ty)
		}, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			n := int64(reflect.ValueOf(tt.x).Len())
			ty := tileir.NewTile([]int64{n}, tt.elem)
			m := utilityKernel(n, tt.elem, func(b *tilebuild.Builder, x, tok string) string {
				tt.build(b, x, ty)
				return tok
			})
			_, err := runUtility(t, m, [3]int{1, 1, 1}, tt.x)
			switch {
			case tt.want == "" && err != nil:
				t.Errorf("error: %v", err)
			case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
				t.Errorf("error %v, want %q", err, tt.want)
			}
		})
	}
}

// TestAssumeResult checks that assume passes its operand through, so that
// a use of its result sees the values.
func TestAssumeResult(t *testing.T) {
	m := utilityKernel(4, tileir.Int32, func(b *tilebuild.Builder, x, tok string) string {
		a := b.AssumeDivBy(x, 2, tileir.NewTile([]int64{4}, tileir.Int32))
		return b.Print("%d ", []string{a}, tok)
	})
	out, err := runUtility(t, m, [3]int{1, 1, 1}, []int32{2, 4, -6, 8})
	if err != nil || out != "[2, 4, -6, 8] " {
		t.Errorf("printed %q, error %v; want the assumed tile", out, err)
	}
}

func TestPrintInterpreted(t *testing.T) {
	f32 := []float32{1.5, -2.25, 100000, 0.000125}
	tests := []struct {
		name   string
		elem   tileir.Type
		format string
		x      any
		want   string
	}{
		{"d", tileir.Int32, "%d,", []int32{1, -2, 3, 1 << 30}, "[1, -2, 3, 1073741824],"},
		{"width and flags", tileir.Int32, "[%5d|%-5d|%05d|%+d]", []int32{7, 7, 7, 7}, "[[    7,     7,     7,     7]|[7    , 7    , 7    , 7    ]|[00007, 00007, 00007, 00007]|[+7, +7, +7, +7]]"},
		{"u of i32", tileir.Int32, "%u ", []int32{-1, 0, 5, 1}, "[4294967295, 0, 5, 1] "},
		{"x of i8", tileir.Int8, "%x ", []int8{-1, 16, 127, -128}, "[ff, 10, 7f, 80] "},
		{"X with hash", tileir.Int8, "%#X ", []int8{-1, 16, 1, 2}, "[0XFF, 0X10, 0X1, 0X2] "},
		{"o", tileir.Int32, "%o ", []int32{8, 64, 1, 7}, "[10, 100, 1, 7] "},
		{"lld", tileir.Int64, "%lld ", []int64{-1 << 62, 1, 2, 3}, "[-4611686018427387904, 1, 2, 3] "},
		{"hhu of u8", tileir.Int8, "%hhu ", []uint8{200, 1, 2, 3}, "[200, 1, 2, 3] "},
		{"c", tileir.Int8, "%c", []int8{'a', 'b', 'c', 'd'}, "[a, b, c, d]"},
		{"percent", tileir.Int32, "%d%% ", []int32{1, 2, 3, 4}, "[1, 2, 3, 4]% "},
		{"literal only", tileir.Int32, "hi\n", []int32{1, 2, 3, 4}, "hi\n"}, // with no expression, once
		{"f", tileir.Float32, "%f ", f32, "[1.500000, -2.250000, 100000.000000, 0.000125] "},
		{"precision", tileir.Float32, "%.2f ", f32, "[1.50, -2.25, 100000.00, 0.00] "},
		{"width", tileir.Float32, "%+08.3f ", f32, "[+001.500, -002.250, +100000.000, +000.000] "},
		{"e", tileir.Float32, "%e ", f32, "[1.500000e+00, -2.250000e+00, 1.000000e+05, 1.250000e-04] "},
		{"g", tileir.Float32, "%g ", f32, "[1.5, -2.25, 100000, 0.000125] "},
		{"G", tileir.Float32, "%G ", []float32{1e10, 1, 1, 1}, "[1E+10, 1, 1, 1] "},
		{"f64", tileir.Float64, "%lf ", []float64{1.0 / 3, 2, 3, 4}, "[0.333333, 2.000000, 3.000000, 4.000000] "},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := utilityKernel(4, tt.elem, func(b *tilebuild.Builder, x, tok string) string {
				return b.Print(tt.format, printArgs(tt.format, x), tok)
			})
			out, err := runUtility(t, m, [3]int{1, 1, 1}, tt.x)
			if err != nil {
				t.Fatal(err)
			}
			if out != tt.want {
				t.Errorf("printed %q, want %q", out, tt.want)
			}
		})
	}
}

// printArgs returns x once for each expression of format.
func printArgs(format string, x string) []string {
	n, _ := tileprintf.Expressions(format)
	args := make([]string, n)
	for i := range args {
		args[i] = x
	}
	return args
}

func TestPrintNonFinite(t *testing.T) {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	tests := []struct {
		format, want string
	}{
		{"%f ", "[inf, -inf, nan, inf] "},
		{"%F ", "[INF, -INF, NAN, INF] "},
		{"%6f|", "[   inf,   -inf,    nan,    inf]|"},
		{"%-6f|", "[inf   , -inf  , nan   , inf   ]|"},
		{"%+f ", "[+inf, -inf, nan, +inf] "},
		{"%g ", "[inf, -inf, nan, inf] "},
	}
	for _, tt := range tests {
		t.Run(tt.format, func(t *testing.T) {
			m := utilityKernel(4, tileir.Float32, func(b *tilebuild.Builder, x, tok string) string {
				return b.Print(tt.format, []string{x}, tok)
			})
			out, err := runUtility(t, m, [3]int{1, 1, 1}, []float32{inf, -inf, nan, inf})
			if err != nil || out != tt.want {
				t.Errorf("printed %q, error %v; want %q", out, err, tt.want)
			}
		})
	}
}

func TestPrintTwoArguments(t *testing.T) {
	m := utilityKernel(4, tileir.Int32, func(b *tilebuild.Builder, x, tok string) string {
		return b.Print("(%d, %x) ", []string{x, x}, tok)
	})
	out, err := runUtility(t, m, [3]int{1, 1, 1}, []int32{1, 2, 255, -1})
	if err != nil || out != "([1, 2, 255, -1], [1, 2, ff, ffffffff]) " {
		t.Errorf("printed %q, error %v", out, err)
	}
}

// TestPrintOrder checks that a print is ordered by its token: the
// prints of one block are in the order of the chain.
func TestPrintOrder(t *testing.T) {
	m := utilityKernel(2, tileir.Int32, func(b *tilebuild.Builder, x, tok string) string {
		tok = b.Print("a%d ", []string{x}, tok)
		tok = b.Print("b%d ", []string{x}, tok)
		return tok
	})
	out, err := runUtility(t, m, [3]int{1, 1, 1}, []int32{1, 2})
	if err != nil || out != "a[1, 2] b[1, 2] " {
		t.Errorf("printed %q, error %v", out, err)
	}
}

func TestPrintErrors(t *testing.T) {
	tests := []struct {
		name   string
		elem   tileir.Type
		format string
		x      any
		want   string
	}{
		{"float for d", tileir.Float32, "%d", []float32{1, 2}, "%d is given a float"},
		{"integer for f", tileir.Int32, "%f", []int32{1, 2}, "%f is given an integer"},
		{"s", tileir.Int32, "%s", []int32{1, 2}, "%s is not interpreted"},
		{"a", tileir.Float32, "%a", []float32{1, 2}, "%a is not interpreted"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := utilityKernel(2, tt.elem, func(b *tilebuild.Builder, x, tok string) string {
				return b.Print(tt.format, []string{x}, tok)
			})
			out, err := runUtility(t, m, [3]int{1, 1, 1}, tt.x)
			if err == nil || !strings.Contains(err.Error(), tt.want) || out != "" {
				t.Errorf("printed %q, error %v; want error %q", out, err, tt.want)
			}
		})
	}
}

// TestPrintBlocks checks that the blocks print in order, to the writer
// given, and to nowhere by default.
func TestPrintBlocks(t *testing.T) {
	var b tilebuild.Builder
	tok := b.MakeToken()
	id, _, _ := b.BlockID()
	id64 := b.ExtI(id, false, tileir.NewTile(nil, tileir.Int64))
	one := b.Reshape(id64, tileir.NewTile([]int64{1}, tileir.Int64))
	tok = b.Print("block %lld\n", []string{one}, tok)
	b.Store(b.OffsetPtrOf(tileir.Int64, "%z", b.Iota(1), []int64{1}), one, tok)
	b.Return()
	ptr := tileir.NewTile(nil, tileir.NewPointer(tileir.Int64))
	m := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name: "k", Entry: true, Params: []*tileir.Param{tilebuild.Param("%z", ptr)}, Operations: b.Ops(),
	}}}
	var out bytes.Buffer
	if err := EvalBuffersTo(&out, m, [3]int{3, 1, 1}, map[string]any{"z": make([]int64, 1)}); err != nil {
		t.Fatal(err)
	}
	if want := "block [0]\nblock [1]\nblock [2]\n"; out.String() != want {
		t.Errorf("printed %q, want %q", out.String(), want)
	}
	if err := EvalBuffers(m, [3]int{3, 1, 1}, map[string]any{"z": make([]int64, 1)}); err != nil {
		t.Errorf("EvalBuffers: %v", err)
	}
}

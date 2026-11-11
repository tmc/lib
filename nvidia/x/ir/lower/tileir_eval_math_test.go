package lower

import (
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// TestEvalMath checks the exact mathematical operations and the special
// values of the others on f32.
func TestEvalMath(t *testing.T) {
	type B = tilebuild.Builder
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	nz := float32(negZero)
	unary := func(op string) func(b *B, x, y string, ty *tileir.TileType) string {
		return func(b *B, x, y string, ty *tileir.TileType) string { return b.MathF(op, x, ty) }
	}
	tests := []struct {
		name string
		x, y []float32
		want []float32
		f    func(b *B, x, y string, ty *tileir.TileType) string
	}{
		{"sqrt", []float32{4, 2, 0, nz, -1, inf}, []float32{0}, []float32{2, 1.4142135, 0, nz, nan, inf}, unary("sqrt")},
		{"floor", []float32{2.5, -2.5, nz, 3, -0.5, inf}, []float32{0}, []float32{2, -3, nz, 3, -1, inf}, unary("floor")},
		{"ceil", []float32{2.5, -2.5, nz, 3, -0.5, 0.5}, []float32{0}, []float32{3, -2, nz, 3, nz, 1}, unary("ceil")},
		{"log", []float32{1, 0, -1, inf}, []float32{0}, []float32{0, -inf, nan, inf}, unary("log")},
		{"log2", []float32{8, 0.25, 0}, []float32{0}, []float32{3, -2, -inf}, unary("log2")},
		{"exp2", []float32{3, -2, 0, -inf}, []float32{0}, []float32{8, 0.25, 1, 0}, unary("exp2")},
		{"sin", []float32{0, nz, inf}, []float32{0}, []float32{0, nz, nan}, unary("sin")},
		{"cos", []float32{0, inf}, []float32{0}, []float32{1, nan}, unary("cos")},
		{"tan", []float32{0, nz}, []float32{0}, []float32{0, nz}, unary("tan")},
		{"sinh", []float32{0, inf, -inf}, []float32{0}, []float32{0, inf, -inf}, unary("sinh")},
		{"cosh", []float32{0, -inf}, []float32{0}, []float32{1, inf}, unary("cosh")},
		{"tanh", []float32{0, inf, -inf, 100}, []float32{0}, []float32{0, 1, -1, 1}, unary("tanh")},
		{"fpowf", []float32{2, 4, -8, 0, nan, 1}, []float32{10, 0.5, 1.0 / 3, -1, 0, nan}, []float32{1024, 2, nan, inf, 1, 1},
			func(b *B, x, y string, ty *tileir.TileType) string { return b.PowF(x, y, ty) }},
		{"atan2", []float32{0, nz, 1, -1, 1}, []float32{-1, -1, 0, 0, 1}, []float32{math.Pi, -math.Pi, math.Pi / 2, -math.Pi / 2, math.Pi / 4},
			func(b *B, x, y string, ty *tileir.TileType) string { return b.Atan2(x, y, ty) }},
		{"remf", []float32{7, -7, 7, -7, nz, 1, inf, 5, -6}, []float32{3, 3, -3, -3, 2, 0, 2, inf, 3}, []float32{1, -1, 1, -1, nz, nan, nan, 5, nz},
			func(b *B, x, y string, ty *tileir.TileType) string { return b.RemF(x, y, ty) }},
		{"ModF", []float32{7, -7, 7, -7, nz, 1, inf, 5, -6, 6, 5, -5}, []float32{3, 3, -3, -3, 2, 0, 2, inf, 3, -3, -inf, inf},
			[]float32{1, 2, -2, -1, 0, nan, nan, 5, 0, nz, -inf, inf},
			func(b *B, x, y string, ty *tileir.TileType) string { return b.ModF(x, y, ty) }},
		// 1+2^-12 squared is 1+2^-11+2^-24: the product rounds to
		// 1+2^-11, and the fused sum with -(1+2^-11) keeps the 2^-24.
		{"fma", []float32{1 + 1.0/4096, 3, inf}, []float32{1 + 1.0/4096, 4, 0}, []float32{1.0 / (1 << 24), 3*4 + 3, nan},
			func(b *B, x, y string, ty *tileir.TileType) string {
				neg := b.Const("c", tileir.Float32, uint64(math.Float32bits(-(1 + 1.0/2048))), ty.Shape)
				first := b.FMA(x, y, neg, ty)
				// The other elements add x: 3*4+3, and inf*0+inf is a NaN.
				rest := b.FMA(x, y, x, ty)
				pick := b.CmpF("less_than", x, b.ConstF32("two", 2, ty.Shape), ty.Shape)
				return b.Select(pick, first, rest, ty)
			}},
	}
	for _, tt := range tests {
		y := tt.y
		for len(y) < len(tt.x) {
			y = append(y, y[0])
		}
		ty := tileOfLen(tt.x, tileir.Float32)
		got, err := evalTyped(t, tileir.Float32, tileir.Float32, tt.x, y, tt.want, func(b *B, x, y string) string { return tt.f(b, x, y, ty) })
		if err != nil {
			t.Errorf("%s: %v", tt.name, err)
			continue
		}
		for i, g := range got.([]float32) {
			if w := tt.want[i]; math.Float32bits(g) != math.Float32bits(w) && !(g != g && w != w) {
				t.Errorf("%s(%v, %v) = %v, want %v", tt.name, tt.x[i], y[i], g, w)
			}
		}
	}
}

// TestEvalHalfFMA checks that fma on f16 rounds the exact sum once. In
// the first lane x*y is just under half a unit in the last place of c:
// rounded to f32 first the sum is a tie, which then rounds up to 0x3c02.
func TestEvalHalfFMA(t *testing.T) {
	x := []uint16{0x3c01, 0x3c00}
	y := []uint16{0x0ffe, 0x3c00}
	want := []uint16{0x3c01, 0x4000} // and 1*1 + (1+2^-10), a tie
	ty := tileOfLen(x, tileir.Float16)
	got, err := evalTyped(t, tileir.Float16, tileir.Float16, x, y, want, func(b *tilebuild.Builder, x, y string) string {
		return b.FMA(x, y, b.Const("c", tileir.Float16, 0x3c01, ty.Shape), ty)
	})
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("got %#v, %v; want %#v", got, err, want)
	}
}

// TestEvalIntegerDivision checks remi, the divisions that round toward
// an infinity and the floored remainder against Go's own operators.
func TestEvalIntegerDivision(t *testing.T) {
	type B = tilebuild.Builder
	var x, y []int8
	for a := -128; a < 128; a += 5 {
		for _, b := range []int8{1, 2, 3, 7, 100, 127, -1, -2, -3, -7, -128} {
			if a == -128 && b == -1 {
				continue
			}
			x, y = append(x, int8(a)), append(y, b)
		}
	}
	floor := func(a, b int) int { return int(math.Floor(float64(a) / float64(b))) }
	ceil := func(a, b int) int { return int(math.Ceil(float64(a) / float64(b))) }
	i8 := tileOfLen(x, tileir.Int8)
	tests := []struct {
		name   string
		signed bool
		want   func(a, b int) int
		f      func(b *B, x, y string) string
	}{
		{"remi signed", true, func(a, b int) int { return a % b }, func(b *B, x, y string) string { return b.RemI(x, y, true, i8) }},
		{"remi unsigned", false, func(a, b int) int { return a % b }, func(b *B, x, y string) string { return b.RemI(x, y, false, i8) }},
		{"ModI signed", true, func(a, b int) int { return a - b*floor(a, b) }, func(b *B, x, y string) string { return b.ModI(x, y, true, i8) }},
		{"ModI unsigned", false, func(a, b int) int { return a % b }, func(b *B, x, y string) string { return b.ModI(x, y, false, i8) }},
		{"FloorDivI signed", true, floor, func(b *B, x, y string) string { return b.FloorDivI(x, y, true, i8) }},
		{"FloorDivI unsigned", false, floor, func(b *B, x, y string) string { return b.FloorDivI(x, y, false, i8) }},
		{"CeilDivI signed", true, ceil, func(b *B, x, y string) string { return b.CeilDivI(x, y, true, i8) }},
		{"CeilDivI unsigned", false, ceil, func(b *B, x, y string) string { return b.CeilDivI(x, y, false, i8) }},
	}
	for _, tt := range tests {
		want := make([]int8, len(x))
		for i := range x {
			a, b := int(x[i]), int(y[i])
			if !tt.signed {
				a, b = int(uint8(x[i])), int(uint8(y[i]))
			}
			want[i] = int8(tt.want(a, b))
		}
		got, err := evalTyped(t, tileir.Int8, tileir.Int8, x, y, want, tt.f)
		if err != nil {
			t.Errorf("%s: %v", tt.name, err)
			continue
		}
		for i, g := range got.([]int8) {
			if g != want[i] {
				t.Errorf("%s(%d, %d) = %d, want %d", tt.name, x[i], y[i], g, want[i])
				break
			}
		}
	}
	i8x1 := tileir.NewTile([]int64{1}, tileir.Int8)
	for _, tt := range []struct {
		name   string
		x, y   int8
		signed bool
		want   string
	}{
		{"remainder by zero", 1, 0, true, "by zero"},
		{"unsigned remainder by zero", 1, 0, false, "by zero"},
		{"remainder overflow", -128, -1, true, "overflows"},
	} {
		_, err := evalTyped(t, tileir.Int8, tileir.Int8, []int8{tt.x}, []int8{tt.y}, []int8{}, func(b *B, x, y string) string { return b.RemI(x, y, tt.signed, i8x1) })
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: error %v, want one containing %q", tt.name, err, tt.want)
		}
	}
	// An unsigned 128 over 255 is defined: only the signed reading overflows.
	if got, err := evalTyped(t, tileir.Int8, tileir.Int8, []int8{-128}, []int8{-1}, []int8{}, func(b *B, x, y string) string { return b.RemI(x, y, false, i8x1) }); err != nil || got.([]int8)[0] != -128 {
		t.Errorf("unsigned remi(128, 255) = %v, %v, want 128", got, err)
	}
}

// TestEvalPowI checks fpowi with exponents of each integer type it takes.
func TestEvalPowI(t *testing.T) {
	// 2^128 overflows f32, so 2^-128 is zero, not the subnormal number.
	x := []float32{2, 2, -3, 0.5, 0, 7, 2, 2}
	want := []float32{8, 0.25, -27, 4, float32(math.Inf(1)), 1, 0x1p-120, 0}
	n := []int64{3, -2, 3, -2, -1, 0, -120, -128}
	for _, elem := range []tileir.Type{tileir.Int8, tileir.Int16, tileir.Int32} {
		ty := tileOfLen(x, tileir.Float32)
		got, err := evalTyped(t, tileir.Float32, tileir.Float32, x, x, want, func(b *tilebuild.Builder, x, y string) string {
			// The exponents, as a tile: n[i] where the lane is i.
			lane := b.Iota(int64(ty.Shape[0]))
			exp := b.Const("n", elem, 0, ty.Shape)
			for i, v := range n {
				at := b.CmpI("equal", lane, b.ConstI64("i", int64(i), ty.Shape), true, ty.Shape)
				exp = b.Select(at, b.Const("n", elem, uint64(v), ty.Shape), exp, tileir.NewTile(ty.Shape, elem))
			}
			return b.PowI(x, exp, ty)
		})
		if err != nil || !reflect.DeepEqual(got, want) {
			t.Errorf("%s exponent: got %v, %v; want %v", elem, got, err, want)
		}
	}
}

package lower

import (
	"math"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

func TestEvalBitwise(t *testing.T) {
	type B = tilebuild.Builder
	i1, i8, i64 := tileir.Int1, tileir.Int8, tileir.Int64
	bit := func(op string) func(b *B, x, y string, ty tileir.Type) string {
		return func(b *B, x, y string, ty tileir.Type) string { return b.BitI(op, x, y, ty) }
	}
	// less compares what f gives with zero as signed: a result that is
	// not sign-extended reads as positive.
	less := func(f func(b *B, x, y string, ty tileir.Type) string) func(b *B, x, y string, ty tileir.Type) string {
		return func(b *B, x, y string, ty tileir.Type) string {
			zero := b.Const("zero", i8, 0, ty.(*tileir.TileType).Shape)
			return b.ExtI(b.CmpI("less_than", f(b, x, y, ty), zero, true, ty.(*tileir.TileType).Shape), false, ty)
		}
	}
	tests := []struct {
		name string
		elem tileir.Type
		x, y any
		f    func(b *B, x, y string, ty tileir.Type) string
		want any
	}{
		{"andi", i8, []int8{-1, 0x55, -128}, []int8{0x0f, 0x33, -1}, bit("andi"), []int8{0x0f, 0x11, -128}},
		{"ori", i8, []int8{-128, 0x55, 0}, []int8{0x0f, 0x33, 0}, bit("ori"), []int8{-113, 0x77, 0}},
		{"xori", i8, []uint8{0xff, 0x55}, []uint8{0x0f, 0xff}, bit("xori"), []uint8{0xf0, 0xaa}},
		{"xori wide", i64, []int64{math.MinInt64, 5}, []int64{-1, -1}, bit("xori"), []int64{math.MaxInt64, -6}},
		{"andi bool", i1, []bool{true, true, false, false}, []bool{true, false, true, false}, bit("andi"), []bool{true, false, false, false}},
		{"ori bool", i1, []bool{true, true, false, false}, []bool{true, false, true, false}, bit("ori"), []bool{true, true, true, false}},
		{"xori bool", i1, []bool{true, true, false, false}, []bool{true, false, true, false}, bit("xori"), []bool{false, true, true, false}},
		{"xori is signed", i8, []int8{0x7f, 1}, []int8{-1, 1}, less(bit("xori")), []int8{1, 0}},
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

// TestEvalCompare checks cmpf with each ordering on NaNs, cmpi with
// each signedness, and select on i1 values.
func TestEvalCompare(t *testing.T) {
	type B = tilebuild.Builder
	nan := math.NaN()
	x := []float64{1, 2, 2, nan, 1, nan, negZero}
	y := []float64{2, 1, 2, 1, nan, nan, 0}
	n := []int64{int64(width(x))}
	for _, tt := range []struct {
		pred    string
		ordered bool
		want    []bool
	}{
		{"equal", true, []bool{false, false, true, false, false, false, true}},
		{"not_equal", false, []bool{true, true, false, true, true, true, false}},
		{"not_equal", true, []bool{true, true, false, false, false, false, false}},
		{"less_than", true, []bool{true, false, false, false, false, false, false}},
		{"less_than", false, []bool{true, false, false, true, true, true, false}},
		{"less_than_or_equal", true, []bool{true, false, true, false, false, false, true}},
		{"greater_than", true, []bool{false, true, false, false, false, false, false}},
		{"greater_than_or_equal", true, []bool{false, true, true, false, false, false, true}},
	} {
		got, err := evalTyped(t, tileir.Float64, tileir.Int1, x, y, tt.want, func(b *B, x, y string) string {
			if tt.ordered {
				return b.CmpF(tt.pred, x, y, n)
			}
			return b.CmpFUnordered(tt.pred, x, y, n)
		})
		if err != nil || !reflect.DeepEqual(got, tt.want) {
			t.Errorf("cmpf %s ordered=%v: got %v, %v; want %v", tt.pred, tt.ordered, got, err, tt.want)
		}
	}

	ix, iy := []int8{-1, 1, -128, 5}, []int8{1, -1, 127, 5}
	in := []int64{int64(width(ix))}
	for _, tt := range []struct {
		pred   string
		signed bool
		want   []bool
	}{
		{"less_than", true, []bool{true, false, true, false}},
		{"less_than", false, []bool{false, true, false, false}},
		{"greater_than_or_equal", true, []bool{false, true, false, true}},
		{"greater_than_or_equal", false, []bool{true, false, true, true}},
		{"equal", true, []bool{false, false, false, true}},
		{"not_equal", false, []bool{true, true, true, false}},
		{"less_than_or_equal", true, []bool{true, false, true, true}},
		{"greater_than", false, []bool{true, false, true, false}},
	} {
		got, err := evalTyped(t, tileir.Int8, tileir.Int1, ix, iy, tt.want, func(b *B, x, y string) string {
			return b.CmpI(tt.pred, x, y, tt.signed, in)
		})
		if err != nil || !reflect.DeepEqual(got, tt.want) {
			t.Errorf("cmpi %s signed=%v: got %v, %v; want %v", tt.pred, tt.signed, got, err, tt.want)
		}
	}

	bx, by := []bool{true, true, false, false}, []bool{true, false, true, false}
	want := []bool{true, false, false, false} // x ? y : x
	got, err := evalTyped(t, tileir.Int1, tileir.Int1, bx, by, want, func(b *B, x, y string) string {
		return b.Select(x, y, x, tileOfLen(bx, tileir.Int1))
	})
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("select on i1: got %v, %v; want %v", got, err, want)
	}
}

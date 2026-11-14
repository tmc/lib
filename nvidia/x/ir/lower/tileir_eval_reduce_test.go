package lower

import (
	"fmt"
	"math"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

type half uint16 // an f16 or bf16 buffer element: its encoding

// spread returns the rank-0 tile s as a tile of n elements.
func spread(b *tilebuild.Builder, s string, n int64, elem tileir.Type) string {
	return b.Broadcast(b.Reshape(s, tileir.NewTile([]int64{1}, elem)), tileir.NewTile([]int64{n}, elem))
}

// TestEvalReduceTypes interprets reductions over each kind of element
// the encoder writes an identity for, in the order of the elements from
// the identity.
func TestEvalReduceTypes(t *testing.T) {
	type B = tilebuild.Builder
	f16 := func(f float32) half { return half(cuda.F16bits(f)) }
	bf16 := func(f float32) half { return half(cuda.BF16bits(f)) }
	reduce := func(elem tileir.Type, id uint64, body func(b *B, l, r string, s tileir.Type) string) func(b *B, x, y string) string {
		return func(b *B, x, y string) string {
			ty := tileir.NewTile([]int64{4}, elem)
			scalar := tileir.NewTile(nil, elem)
			r := b.Reduce([]string{x}, []*tileir.TileType{ty}, 0, []uint64{id}, func(lhs, rhs []string) []string {
				return []string{body(b, lhs[0], rhs[0], scalar)}
			})
			return spread(b, r[0], 4, elem)
		}
	}
	addf := func(b *B, l, r string, s tileir.Type) string { return b.BinaryF("addf", l, r, s) }
	tests := []struct {
		name string
		elem tileir.Type
		x    any
		want any
		f    func(b *B, x, y string) string
	}{
		{"i8 sum wraps", tileir.Int8, []int8{100, 100, 100, -1}, []int8{43, 43, 43, 43},
			reduce(tileir.Int8, 0, func(b *B, l, r string, s tileir.Type) string { return b.WrapI("addi", l, r, s) })},
		{"i8 max from the least", tileir.Int8, []int8{-128, -100, -128, -127}, []int8{-100, -100, -100, -100},
			reduce(tileir.Int8, 0x80, func(b *B, l, r string, s tileir.Type) string { return b.MaxI(l, r, true, s) })},
		{"i16 min from the greatest", tileir.Int16, []int16{32767, 32766, 32767, 32767}, []int16{32766, 32766, 32766, 32766},
			reduce(tileir.Int16, 0x7fff, func(b *B, l, r string, s tileir.Type) string { return b.MinI(l, r, true, s) })},
		{"i64 product", tileir.Int64, []int64{3, -5, 7, 1 << 40}, []int64{-105 << 40, -105 << 40, -105 << 40, -105 << 40},
			reduce(tileir.Int64, 1, func(b *B, l, r string, s tileir.Type) string { return b.WrapI("muli", l, r, s) })},
		// 2048 + 1 is a tie that rounds to even, 2048, at every step in
		// order; 1+1+1 first would give 2052.
		{"f16 sum rounds each step", tileir.Float16, []half{f16(2048), f16(1), f16(1), f16(1)}, []half{f16(2048), f16(2048), f16(2048), f16(2048)},
			reduce(tileir.Float16, 0, addf)},
		{"bf16 sum rounds each step", tileir.BFloat16, []half{bf16(256), bf16(1), bf16(1), bf16(1)}, []half{bf16(256), bf16(256), bf16(256), bf16(256)},
			reduce(tileir.BFloat16, 0, addf)},
		{"f64 max from -Inf", tileir.Float64, []float64{-1e300, -math.MaxFloat64, -2e300, -1e301}, []float64{-1e300, -1e300, -1e300, -1e300},
			reduce(tileir.Float64, math.Float64bits(math.Inf(-1)), func(b *B, l, r string, s tileir.Type) string { return b.MaxF(l, r, s) })},
		{"f16 min from +Inf", tileir.Float16, []half{f16(3), f16(-2), f16(5), f16(7)}, []half{f16(-2), f16(-2), f16(-2), f16(-2)},
			reduce(tileir.Float16, 0x7c00, func(b *B, l, r string, s tileir.Type) string { return b.MinF(l, r, s) })},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := evalTyped(t, tt.elem, tt.elem, tt.x, tt.x, tt.want, tt.f)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("got %v, want %v", got, tt.want)
			}
		})
	}
}

// TestEvalScan interprets cuda_tile.scan forward and in reverse, along
// each dimension of a 2x4 tile.
func TestEvalScan(t *testing.T) {
	type B = tilebuild.Builder
	x := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	scan := func(dim int, reverse bool, id float32, op string) func(b *B, x, y string) string {
		return func(b *B, x, y string) string {
			flat := tileir.NewTile([]int64{8}, tileir.Float32)
			ty := tileir.NewTile([]int64{2, 4}, tileir.Float32)
			scalar := tileir.NewTile(nil, tileir.Float32)
			r := b.Scan(b.Reshape(x, ty), ty, dim, reverse, uint64(math.Float32bits(id)), func(l, r string) string {
				return b.BinaryF(op, l, r, scalar)
			})
			return b.Reshape(r, flat)
		}
	}
	tests := []struct {
		name string
		want []float32
		f    func(b *B, x, y string) string
	}{
		{"sum dim 1", []float32{1, 3, 6, 10, 5, 11, 18, 26}, scan(1, false, 0, "addf")},
		{"sum dim 0", []float32{1, 2, 3, 4, 6, 8, 10, 12}, scan(0, false, 0, "addf")},
		{"sum dim 1 reverse", []float32{10, 9, 7, 4, 26, 21, 15, 8}, scan(1, true, 0, "addf")},
		{"product dim 1", []float32{1, 2, 6, 24, 5, 30, 210, 1680}, scan(1, false, 1, "mulf")},
	}
	seen := make(map[string]bool)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := evalTyped(t, tileir.Float32, tileir.Float32, x, x, tt.want, tt.f)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("got %v, want %v", got, tt.want)
			}
			s := fmt.Sprint(got)
			if seen[s] {
				t.Errorf("two scans give %v: the cases do not tell them apart", got)
			}
			seen[s] = true
		})
	}
}

// TestEvalScanInt interprets a scan of integers, which wraps around.
func TestEvalScanInt(t *testing.T) {
	x := []int8{100, 27, 1, -1}
	want := []int8{100, 127, -128, 127}
	got, err := evalTyped(t, tileir.Int8, tileir.Int8, x, x, want, func(b *tilebuild.Builder, x, y string) string {
		ty := tileir.NewTile([]int64{4}, tileir.Int8)
		return b.Scan(x, ty, 0, false, 0, func(l, r string) string { return b.WrapI("addi", l, r, tileir.NewTile(nil, tileir.Int8)) })
	})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}

// TestEvalMmaf interprets mmaf on rank-two and on batched rank-three
// tiles, and from f16 operands into an f32 accumulator.
func TestEvalMmaf(t *testing.T) {
	type B = tilebuild.Builder
	mma := func(in, out tileir.Type, shape []int64) func(b *B, x, y string) string {
		return func(b *B, x, y string) string {
			n := int64(1)
			for _, d := range shape {
				n *= d
			}
			a := b.Reshape(x, tileir.NewTile(shape, in))
			c := b.Reshape(y, tileir.NewTile(shape, in))
			acc := b.Const("one", out, map[tileir.TypeKind]uint64{tileir.KindFloat32: 0x3f800000, tileir.KindFloat64: 0x3ff0000000000000}[out.Kind()], nil)
			ones := make([]int64, len(shape))
			for i := range ones {
				ones[i] = 1
			}
			accT := b.Broadcast(b.Reshape(acc, tileir.NewTile(ones, out)), tileir.NewTile(shape, out))
			return b.Reshape(b.MmaF(a, c, accT, tileir.NewTile(shape, out)), tileir.NewTile([]int64{n}, out))
		}
	}
	// x = [[1 2] [3 4]], y = [[5 6] [7 8]]: x*y + 1 = [[20 23] [44 51]].
	x4, y4 := []float32{1, 2, 3, 4}, []float32{5, 6, 7, 8}
	want4 := []float32{20, 23, 44, 51}
	got, err := evalTyped(t, tileir.Float32, tileir.Float32, x4, y4, want4, mma(tileir.Float32, tileir.Float32, []int64{2, 2}))
	if err != nil || !reflect.DeepEqual(got, want4) {
		t.Errorf("rank 2: got %v, %v, want %v", got, err, want4)
	}
	// Two matrices: the second batch is y*x.
	x8 := append(append([]float64{}, 1, 2, 3, 4), 5, 6, 7, 8)
	y8 := append(append([]float64{}, 5, 6, 7, 8), 1, 2, 3, 4)
	want8 := []float64{20, 23, 44, 51, 24, 35, 32, 47}
	got, err = evalTyped(t, tileir.Float64, tileir.Float64, x8, y8, want8, mma(tileir.Float64, tileir.Float64, []int64{2, 2, 2}))
	if err != nil || !reflect.DeepEqual(got, want8) {
		t.Errorf("rank 3: got %v, %v, want %v", got, err, want8)
	}
	// 2049 * 2049 = 4198401 is not an f16 but is an f32.
	h := func(f float32) half { return half(cuda.F16bits(f)) }
	xh, yh := []half{h(2049 - 1), h(0), h(0), h(2048)}, []half{h(2048), h(0), h(0), h(2050)}
	wantH := []float32{2048*2048 + 1, 1, 1, 2048*2050 + 1}
	got, err = evalTyped(t, tileir.Float16, tileir.Float32, xh, yh, wantH, mma(tileir.Float16, tileir.Float32, []int64{2, 2}))
	if err != nil || !reflect.DeepEqual(got, wantH) {
		t.Errorf("f16 into f32: got %v, %v, want %v", got, err, wantH)
	}
}

// TestEvalMmai interprets mmai on int8 operands read as signed or
// unsigned, into an int32 accumulator that wraps around.
func TestEvalMmai(t *testing.T) {
	type B = tilebuild.Builder
	mma := func(lhs, rhs bool, acc int32, shape []int64) func(b *B, x, y string) string {
		return func(b *B, x, y string) string {
			n := int64(1)
			ones := make([]int64, len(shape))
			for i, d := range shape {
				n *= d
				ones[i] = 1
			}
			a := b.Reshape(x, tileir.NewTile(shape, tileir.Int8))
			c := b.Reshape(y, tileir.NewTile(shape, tileir.Int8))
			k := b.Const("acc", tileir.Int32, uint64(uint32(acc)), nil)
			accT := b.Broadcast(b.Reshape(k, tileir.NewTile(ones, tileir.Int32)), tileir.NewTile(shape, tileir.Int32))
			return b.Reshape(b.MmaI(a, c, accT, lhs, rhs, tileir.NewTile(shape, tileir.Int32)), tileir.NewTile([]int64{n}, tileir.Int32))
		}
	}
	// x = [[1 -2] [3 -4]] and y = [[5 6] [-7 -128]]. Read as unsigned, -2
	// is 254, -4 is 252 and -7 is 249 and -128 is 128.
	x, y := []int8{1, -2, 3, -4}, []int8{5, 6, -7, -128}
	tests := []struct {
		name     string
		lhs, rhs bool
		acc      int32
		want     []int32
	}{
		{"signed", true, true, 10, []int32{1*5 + -2*-7 + 10, 1*6 + -2*-128 + 10, 3*5 + -4*-7 + 10, 3*6 + -4*-128 + 10}},
		{"unsigned", false, false, 10, []int32{1*5 + 254*249 + 10, 1*6 + 254*128 + 10, 3*5 + 252*249 + 10, 3*6 + 252*128 + 10}},
		{"unsigned lhs", false, true, 0, []int32{1*5 + 254*-7, 1*6 + 254*-128, 3*5 + 252*-7, 3*6 + 252*-128}},
		{"signed lhs", true, false, 0, []int32{1*5 + -2*249, 1*6 + -2*128, 3*5 + -4*249, 3*6 + -4*128}},
		{"wrap", true, true, math.MaxInt32, []int32{math.MinInt32 + 1*5 + -2*-7 - 1, math.MinInt32 + 1*6 + -2*-128 - 1, math.MinInt32 + 3*5 + -4*-7 - 1, math.MinInt32 + 3*6 + -4*-128 - 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := evalTyped(t, tileir.Int8, tileir.Int32, x, y, tt.want, mma(tt.lhs, tt.rhs, tt.acc, []int64{2, 2}))
			if err != nil || !reflect.DeepEqual(got, tt.want) {
				t.Errorf("got %v, %v, want %v", got, err, tt.want)
			}
		})
	}
	// Two matrices: the second batch is y*x, signed.
	x8 := []int8{1, 2, 3, 4, 5, 6, 7, 8}
	y8 := []int8{5, 6, 7, 8, 1, 2, 3, 4}
	want8 := []int32{19, 22, 43, 50, 23, 34, 31, 46}
	got, err := evalTyped(t, tileir.Int8, tileir.Int32, x8, y8, want8, mma(true, true, 0, []int64{2, 2, 2}))
	if err != nil || !reflect.DeepEqual(got, want8) {
		t.Errorf("rank 3: got %v, %v, want %v", got, err, want8)
	}
}

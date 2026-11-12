package lower

import (
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// shapeRun runs a kernel that loads the n elements of %x as a tile of
// the shape in, applies emit, and stores the result, whose shape is out,
// into %z. It returns %z. A tile is in row-major order, so element e of
// %x is the element of the tile at the coordinates e spells in the mixed
// radix of in, the last dimension being the lowest digit.
func shapeRun(t *testing.T, in, out []int64, x []float32, emit func(b *tilebuild.Builder, x string) string) ([]float32, error) {
	t.Helper()
	count := func(shape []int64) int64 {
		n := int64(1)
		for _, d := range shape {
			n *= d
		}
		return n
	}
	n, m := count(in), count(out)
	var b tilebuild.Builder
	tok := b.MakeToken()
	v, tok := b.Load(b.OffsetPtr("%x", b.Iota(n), []int64{n}), tok, []int64{n})
	v = emit(&b, b.Reshape(v, tileir.NewTile(in, tileir.Float32)))
	v = b.Reshape(v, tileir.NewTile([]int64{m}, tileir.Float32))
	b.Store(b.OffsetPtr("%z", b.Iota(m), []int64{m}), v, tok)
	b.Return()
	ptr := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	mod := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name:       "k",
		Entry:      true,
		Params:     []*tileir.Param{tilebuild.Param("%x", ptr), tilebuild.Param("%z", ptr)},
		Operations: b.Ops(),
	}}}
	z := make([]float32, m)
	for i := range z {
		z[i] = -1
	}
	err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": x, "z": z})
	return z, err
}

// counting returns 0, 1, ..., n-1: every element differs, and the
// sequence is not its own reverse, so a tile laid out in another order
// or read backward shows.
func counting(n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(i)
	}
	return x
}

func f32Tile(shape ...int64) *tileir.TileType { return tileir.NewTile(shape, tileir.Float32) }

func index(b *tilebuild.Builder, idx ...int) []string {
	var out []string
	for _, i := range idx {
		out = append(out, b.ConstI32("i", i, nil))
	}
	return out
}

// TestShapeOps checks permute, cat, extract and insert on tiles whose
// extents all differ, against results written out by hand from the
// definitions in cuda-tile's Ops.td. Element (i, j, k) of the 2x4x8
// tile of the counting numbers is 32i+8j+k.
func TestShapeOps(t *testing.T) {
	tests := []struct {
		name    string
		in, out []int64
		emit    func(b *tilebuild.Builder, x string) string
		// want gives element e of the result, if not nil, and spot holds
		// some elements written out, or all of them.
		want func(e int) float32
		spot map[int]float32
	}{
		{
			// result[k][i][j] = x[i][j][k]; the result is 8x2x4.
			name: "permute 2 0 1", in: []int64{2, 4, 8}, out: []int64{8, 2, 4},
			emit: func(b *tilebuild.Builder, x string) string { return b.Permute(x, []int{2, 0, 1}, f32Tile(8, 2, 4)) },
			want: func(e int) float32 { k, i, j := e/8, e/4%2, e%4; return float32(32*i + 8*j + k) },
			spot: map[int]float32{0: 0, 1: 8, 3: 24, 4: 32, 8: 1, 13: 41, 63: 63},
		},
		{
			// The inverse permutation: result[j][k][i] = x[i][j][k], 4x8x2.
			name: "permute 1 2 0", in: []int64{2, 4, 8}, out: []int64{4, 8, 2},
			emit: func(b *tilebuild.Builder, x string) string { return b.Permute(x, []int{1, 2, 0}, f32Tile(4, 8, 2)) },
			want: func(e int) float32 { j, k, i := e/16, e/2%8, e%2; return float32(32*i + 8*j + k) },
			spot: map[int]float32{1: 32, 2: 1, 16: 8, 19: 41},
		},
		{
			name: "transpose a matrix", in: []int64{2, 4}, out: []int64{4, 2},
			emit: func(b *tilebuild.Builder, x string) string { return b.Permute(x, []int{1, 0}, f32Tile(4, 2)) },
			spot: map[int]float32{0: 0, 1: 4, 2: 1, 3: 5, 4: 2, 5: 6, 6: 3, 7: 7},
		},
		{
			name: "permute rank four", in: []int64{2, 4, 8, 16}, out: []int64{16, 4, 2, 8},
			emit: func(b *tilebuild.Builder, x string) string {
				return b.Permute(x, []int{3, 1, 0, 2}, f32Tile(16, 4, 2, 8))
			},
			// result[l][j][i][k] = x[i][j][k][l] = 512i+128j+16k+l.
			want: func(e int) float32 { l, j, i, k := e/64, e/16%4, e/8%2, e%8; return float32(512*i + 128*j + 16*k + l) },
		},
		{
			// Rows 0 and 1 of the 2x4, then the same again.
			name: "cat along 0", in: []int64{2, 4}, out: []int64{4, 4},
			emit: func(b *tilebuild.Builder, x string) string { return b.Cat(x, x, 0, f32Tile(4, 4)) },
			want: func(e int) float32 { return float32(e % 8) },
			spot: map[int]float32{0: 0, 3: 3, 4: 4, 7: 7, 8: 0, 11: 3, 12: 4, 15: 7},
		},
		{
			// Each row twice over: 0 1 2 3 0 1 2 3, 4 5 6 7 4 5 6 7.
			name: "cat along 1", in: []int64{2, 4}, out: []int64{2, 8},
			emit: func(b *tilebuild.Builder, x string) string { return b.Cat(x, x, 1, f32Tile(2, 8)) },
			want: func(e int) float32 { return float32(4*(e/8) + e%4) },
			spot: map[int]float32{0: 0, 3: 3, 4: 0, 7: 3, 8: 4, 11: 7, 12: 4, 15: 7},
		},
		{
			// The operands in order: the transpose's first rows come second.
			name: "cat of two tiles", in: []int64{2, 2}, out: []int64{2, 4},
			emit: func(b *tilebuild.Builder, x string) string {
				return b.Cat(x, b.Permute(x, []int{1, 0}, f32Tile(2, 2)), 1, f32Tile(2, 4))
			},
			spot: map[int]float32{0: 0, 1: 1, 2: 0, 3: 2, 4: 2, 5: 3, 6: 1, 7: 3},
		},
		{
			// Subtile (1, 0, 3) of shape 1x2x2: i = 1, j in 0..1, k in 6..7.
			name: "extract", in: []int64{2, 4, 8}, out: []int64{1, 2, 2},
			emit: func(b *tilebuild.Builder, x string) string {
				return b.Extract(x, index(b, 1, 0, 3), f32Tile(1, 2, 2))
			},
			spot: map[int]float32{0: 38, 1: 39, 2: 46, 3: 47},
		},
		{
			// Subtile (0, 1, 1) of shape 2x2x4: j in 2..3, k in 4..7.
			name: "extract across the first dimension", in: []int64{2, 4, 8}, out: []int64{2, 2, 4},
			emit: func(b *tilebuild.Builder, x string) string {
				return b.Extract(x, index(b, 0, 1, 1), f32Tile(2, 2, 4))
			},
			want: func(e int) float32 { i, j, k := e/8, e/4%2, e%4; return float32(32*i + 8*(j+2) + k + 4) },
			spot: map[int]float32{0: 20, 4: 28, 8: 52, 15: 63},
		},
		{
			// Subtile (1, 0) of the 4x4, rows 2..3 and columns 0..1, becomes
			// the transpose of subtile (0, 1), which is 2 3 / 6 7.
			name: "insert", in: []int64{4, 4}, out: []int64{4, 4},
			emit: func(b *tilebuild.Builder, x string) string {
				corner := b.Extract(x, index(b, 0, 1), f32Tile(2, 2))
				return b.Insert(b.Permute(corner, []int{1, 0}, f32Tile(2, 2)), x, index(b, 1, 0), f32Tile(4, 4))
			},
			want: func(e int) float32 {
				switch e {
				case 8:
					return 2
				case 9:
					return 6
				case 12:
					return 3
				case 13:
					return 7
				}
				return float32(e)
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			n := 1
			for _, d := range tt.in {
				n *= int(d)
			}
			z, err := shapeRun(t, tt.in, tt.out, counting(n), tt.emit)
			if err != nil {
				t.Fatal(err)
			}
			for e, want := range tt.spot {
				if z[e] != want {
					t.Errorf("element %d = %v, want %v", e, z[e], want)
				}
			}
			if tt.want == nil {
				if len(tt.spot) != len(z) {
					t.Fatalf("%d of %d elements checked", len(tt.spot), len(z))
				}
				return
			}
			bad := 0
			for e := range z {
				if z[e] != tt.want(e) {
					if bad++; bad <= 4 {
						t.Errorf("element %d = %v, want %v", e, z[e], tt.want(e))
					}
				}
			}
			// Every element wrong is a fault of the layout, not of a value:
			// say so, and show the tile.
			if bad == len(z) {
				t.Errorf("every element differs: the tile is laid out in another order\n got %v", z)
			} else if bad > 0 {
				t.Errorf("%d of %d elements differ", bad, len(z))
			}
			if strings.HasPrefix(tt.name, "permute") || strings.HasPrefix(tt.name, "transpose") {
				// A permutation moves every element and loses none.
				for e, v := range slices.Sorted(slices.Values(z)) {
					if v != float32(e) {
						t.Fatalf("the result is not a rearrangement of its input: sorted element %d is %v", e, v)
					}
				}
			}
		})
	}
}

// TestShapeUndefined checks that the interpreter refuses a subtile index
// outside the tile, which Tile IR leaves undefined, read as unsigned.
func TestShapeUndefined(t *testing.T) {
	for _, tt := range []struct {
		name  string
		index []int
	}{
		{"past the end", []int{0, 2}},
		{"negative", []int{-1, 0}},
	} {
		t.Run("extract "+tt.name, func(t *testing.T) {
			_, err := shapeRun(t, []int64{4, 4}, []int64{2, 2}, counting(16), func(b *tilebuild.Builder, x string) string {
				return b.Extract(x, index(b, tt.index...), f32Tile(2, 2))
			})
			if err == nil || !strings.Contains(err.Error(), "undefined") {
				t.Errorf("err = %v, want an undefined index", err)
			}
		})
		t.Run("insert "+tt.name, func(t *testing.T) {
			_, err := shapeRun(t, []int64{4, 4}, []int64{4, 4}, counting(16), func(b *tilebuild.Builder, x string) string {
				sub := b.Extract(x, index(b, 0, 0), f32Tile(2, 2))
				return b.Insert(sub, x, index(b, tt.index...), f32Tile(4, 4))
			})
			if err == nil || !strings.Contains(err.Error(), "undefined") {
				t.Errorf("err = %v, want an undefined index", err)
			}
		})
	}
}

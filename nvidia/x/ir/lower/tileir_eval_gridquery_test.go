package lower

import (
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// gridQueryModule returns a kernel over a rank-two f32 tensor view with
// dynamic extents, tiles of 4x8, whose blocks all store the grid, the
// extents of the view and the number of tiles along each dimension, in
// that order, to the i32 output.
func gridQueryModule(t *testing.T, elem tileir.Type) *tileir.Module {
	t.Helper()
	tv := &tileir.TensorViewType{
		Shape:       []int64{tileir.DynamicDim, tileir.DynamicDim},
		Strides:     []int64{tileir.DynamicDim, 1},
		ElementType: tileir.Float32,
	}
	pv := &tileir.PartitionViewType{TileShape: []int64{4, 8}, View: tv, Padding: tileir.PadZero}
	i32, i64 := tileir.NewTile(nil, tileir.Int32), tileir.NewTile(nil, tileir.Int64)
	one := tileir.NewTile([]int64{1}, tileir.Int32)

	var b tilebuild.Builder
	tok := b.MakeToken()
	nx, ny, nz := b.NumBlocks()
	tview := b.MakeTensorView("%x", tv, []string{"%h", "%w", "%s"})
	pview := b.MakePartitionView(tview, pv)
	vals := []string{nx, ny, nz}
	vals = append(vals, b.TensorShape(tview, tv, elem)...)
	vals = append(vals, b.IndexSpaceShape(pview, pv, elem)...)
	for k, v := range vals {
		if elem != tileir.Int32 && k >= 3 { // 64-bit results
			v = b.TruncI(v, i32)
		}
		at := b.Reshape(b.ConstI64("k", int64(k), nil), tileir.NewTile([]int64{1}, tileir.Int64))
		tok = b.Store(b.OffsetPtrOf(tileir.Int32, "%out", at, []int64{1}), b.Reshape(v, one), tok)
	}
	b.Return()
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name: "k", Entry: true,
		Params: []*tileir.Param{
			tilebuild.Param("%out", tileir.NewTile(nil, tileir.NewPointer(tileir.Int32))),
			tilebuild.Param("%x", tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))),
			tilebuild.Param("%h", i64), tilebuild.Param("%w", i64), tilebuild.Param("%s", i64),
		},
		Operations: b.Ops(),
	}}}
}

// TestGridQueries checks the grid and the shapes of views, for extents
// that are and are not a multiple of the tile.
func TestGridQueries(t *testing.T) {
	for _, tt := range []struct {
		name string
		elem tileir.Type
		h, w int64
		grid [3]int
	}{
		{"multiple", tileir.Int32, 8, 16, [3]int{4, 2, 1}},
		{"ragged", tileir.Int32, 10, 17, [3]int{3, 3, 2}},
		{"ragged64", tileir.Int64, 5, 9, [3]int{2, 2, 1}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			mod := gridQueryModule(t, tt.elem)
			out := make([]int32, 7)
			bufs := map[string]any{
				"out": out,
				"x":   make([]float32, tt.h*tt.w),
				"h":   []int64{tt.h}, "w": []int64{tt.w}, "s": []int64{tt.w},
			}
			if err := EvalBuffers(mod, tt.grid, bufs); err != nil {
				t.Fatal(err)
			}
			want := []int32{
				int32(tt.grid[0]), int32(tt.grid[1]), int32(tt.grid[2]),
				int32(tt.h), int32(tt.w),
				int32((tt.h + 3) / 4), int32((tt.w + 7) / 8),
			}
			if !slices.Equal(out, want) {
				t.Errorf("stored %v, want %v", out, want)
			}
		})
	}
}

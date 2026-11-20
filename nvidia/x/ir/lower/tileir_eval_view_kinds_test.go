package lower

import (
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// A grid is a rank-two f32 array in a buffer of rows by cols elements
// with a row stride of ld, which is at least cols, and a guard region of
// ld elements after it.
type grid struct {
	rows, cols, ld int64
}

func (g grid) tensor() *tileir.TensorViewType {
	return &tileir.TensorViewType{Shape: []int64{g.rows, g.cols}, Strides: []int64{g.ld, 1}, ElementType: tileir.Float32}
}

// buffer returns a buffer that holds its element number plus one
// everywhere, guard region included, so a read of the wrong element shows.
func (g grid) buffer() []float32 {
	buf := make([]float32, g.rows*g.ld+g.ld)
	for i := range buf {
		buf[i] = float32(i + 1)
	}
	return buf
}

// at returns the buffer element of coordinate (r, c), or -1 if it is
// outside the array.
func (g grid) at(r, c int64) int {
	if r < 0 || r >= g.rows || c < 0 || c >= g.cols {
		return -1
	}
	return int(r*g.ld + c)
}

// viewAccess builds a kernel that loads, or stores, one tile through the
// view that make makes of a tensor view of %mem. The load writes the
// tile's elements in order to %out through pointers; the store takes them
// from %out. The index operands are %i0 and %i1, scalar i32 tiles, except
// that of the sparse dimension, if sparse is not -1, which is a tile of
// the i64 element indices at %rows.
func viewAccess(store bool, g grid, sparse, rows int, make func(b *tilebuild.Builder, tview string) (string, tilebuild.TileView)) *tileir.Module {
	var b tilebuild.Builder
	ptr := func(e tileir.Type) *tileir.TileType { return tileir.NewTile(nil, tileir.NewPointer(e)) }
	params := []*tileir.Param{tilebuild.Param("%out", ptr(tileir.Float32)), tilebuild.Param("%mem", ptr(tileir.Float32))}
	if sparse >= 0 {
		params = append(params, tilebuild.Param("%rows", ptr(tileir.Int64)))
	}
	params = append(params,
		tilebuild.Param("%i0", tileir.NewTile(nil, tileir.Int32)),
		tilebuild.Param("%i1", tileir.NewTile(nil, tileir.Int32)))
	tok := b.MakeToken()
	view, ty := make(&b, b.MakeTensorView("%mem", g.tensor(), nil))
	index := []string{"%i0", "%i1"}
	if sparse >= 0 {
		var idx string
		idx, tok = b.LoadOf(tileir.Int64, b.OffsetPtrOf(tileir.Int64, "%rows", b.Iota(int64(rows)), []int64{int64(rows)}), tok, []int64{int64(rows)})
		index[sparse] = idx
	}
	tile := ty.TileType()
	n := int64(1)
	for _, d := range tile.Shape {
		n *= d
	}
	flatTile := tileir.NewTile([]int64{n}, tileir.Float32)
	outs := b.OffsetPtrOf(tileir.Float32, "%out", b.Iota(n), []int64{n})
	if store {
		var flat string
		flat, tok = b.LoadOf(tileir.Float32, outs, tok, []int64{n})
		b.StoreView(view, b.Reshape(flat, tile), index, tok)
	} else {
		var x string
		x, tok = b.LoadView(view, ty, index, tok)
		b.Store(outs, b.Reshape(x, flatTile), tok)
	}
	b.Return()
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{Name: "k", Entry: true, Params: params, Operations: b.Ops()}}}
}

func stridedAccess(store bool, g grid, tile, steps []int64, padding string) *tileir.Module {
	return viewAccess(store, g, -1, 0, func(b *tilebuild.Builder, tview string) (string, tilebuild.TileView) {
		ty := &tileir.StridedViewType{TileShape: tile, TraversalStrides: steps, View: g.tensor(), Padding: padding}
		return b.MakeStridedView(tview, ty), ty
	})
}

func gatherAccess(store bool, g grid, tile []int64, sparse int, padding string) *tileir.Module {
	return viewAccess(store, g, sparse, int(tile[sparse]), func(b *tilebuild.Builder, tview string) (string, tilebuild.TileView) {
		ty := &tileir.GatherScatterViewType{TileShape: tile, View: g.tensor(), SparseDim: sparse, Padding: padding}
		return b.MakeGatherScatterView(tview, ty), ty
	})
}

// padBits are the bits a load reads outside the tensor for each padding
// value.
var padBits = map[string]uint32{
	tileir.PadZero:    0,
	tileir.PadNegZero: 0x80000000,
	tileir.PadNaN:     0x7fc00000,
	tileir.PadPosInf:  0x7f800000,
	tileir.PadNegInf:  0xff800000,
}

// TestStridedViewLoad checks the elements a strided view load reads: the
// tile at index (i, j) starts at element (i*steps[0], j*steps[1]), for
// every tile of the index space, with overlapping tiles, gaps between
// them and tiles that reach past the array, which read the padding value.
func TestStridedViewLoad(t *testing.T) {
	g := grid{rows: 7, cols: 9, ld: 11}
	tests := []struct {
		tile, steps []int64
		padding     string
	}{
		{[]int64{4, 2}, []int64{4, 2}, tileir.PadZero}, // a partition view
		{[]int64{4, 2}, []int64{3, 5}, tileir.PadNaN},  // gaps in dimension 1, overlap in 0
		{[]int64{2, 4}, []int64{1, 1}, tileir.PadNegInf},
		{[]int64{4, 4}, []int64{6, 8}, tileir.PadPosInf}, // one-element tail tiles
		{[]int64{2, 2}, []int64{7, 9}, tileir.PadNegZero},
		{[]int64{8, 16}, []int64{3, 4}, tileir.PadZero}, // a tile larger than the array
	}
	for _, tt := range tests {
		name := fmt.Sprintf("tile%v/steps%v/%s", tt.tile, tt.steps, tt.padding)
		mod := stridedAccess(false, g, tt.tile, tt.steps, tt.padding)
		space := [2]int64{(g.rows + tt.steps[0] - 1) / tt.steps[0], (g.cols + tt.steps[1] - 1) / tt.steps[1]}
		for i := range space[0] {
			for j := range space[1] {
				out := make([]float32, tt.tile[0]*tt.tile[1])
				bufs := map[string]any{"out": out, "mem": g.buffer(), "i0": []int32{int32(i)}, "i1": []int32{int32(j)}}
				if err := EvalBuffers(mod, [3]int{1, 1, 1}, bufs); err != nil {
					t.Fatalf("%s: tile (%d,%d): %v", name, i, j, err)
				}
				for r := range tt.tile[0] {
					for c := range tt.tile[1] {
						want := padBits[tt.padding]
						if off := g.at(i*tt.steps[0]+r, j*tt.steps[1]+c); off >= 0 {
							want = math.Float32bits(float32(off + 1))
						}
						if got := math.Float32bits(out[r*tt.tile[1]+c]); got != want {
							t.Errorf("%s: tile (%d,%d) element (%d,%d) = %#08x, want %#08x", name, i, j, r, c, got, want)
						}
					}
				}
			}
		}
	}
}

// TestStridedViewStore checks that a strided view store writes the
// elements of the tile that are inside the array, where a gap between
// tiles is left as it was, and nothing else.
func TestStridedViewStore(t *testing.T) {
	g := grid{rows: 7, cols: 9, ld: 11}
	tile, steps := []int64{2, 4}, []int64{3, 5}
	mod := stridedAccess(true, g, tile, steps, "")
	for i := range int64(3) {
		for j := range int64(2) {
			in := make([]float32, tile[0]*tile[1])
			for k := range in {
				in[k] = -float32(k + 1)
			}
			mem := g.buffer()
			bufs := map[string]any{"out": in, "mem": mem, "i0": []int32{int32(i)}, "i1": []int32{int32(j)}}
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, bufs); err != nil {
				t.Fatalf("tile (%d,%d): %v", i, j, err)
			}
			want := g.buffer()
			for r := range tile[0] {
				for c := range tile[1] {
					if off := g.at(i*steps[0]+r, j*steps[1]+c); off >= 0 {
						want[off] = in[r*tile[1]+c]
					}
				}
			}
			if !reflect.DeepEqual(mem, want) {
				t.Errorf("tile (%d,%d): buffer =\n%v, want\n%v", i, j, mem, want)
			}
		}
	}
}

// TestGatherScatterViewLoad checks the elements a gather/scatter view
// load reads: row k of the tile is the row of the array that element k of
// the index tile names, from the start offset along the other dimension;
// a row outside the array, as a signed or unsigned index, and elements of
// a run past the end of a row read the padding value.
func TestGatherScatterViewLoad(t *testing.T) {
	g := grid{rows: 8, cols: 16, ld: 20}
	tests := []struct {
		sparse  int
		tile    []int64
		indices []int64
		start   int32
		padding string
	}{
		{0, []int64{4, 8}, []int64{6, 1, 4, 3}, 4, tileir.PadZero},
		{0, []int64{4, 8}, []int64{5, 5, 0, 7}, 0, tileir.PadNaN}, // a row twice
		{0, []int64{4, 8}, []int64{6, 8, 4, 100}, 12, tileir.PadNegInf},
		{0, []int64{4, 8}, []int64{-1, 2, math.MinInt64, math.MaxInt64}, 9, tileir.PadPosInf},
		{1, []int64{4, 8}, []int64{15, 0, 9, 3, 7, 7, 2, 11}, 4, tileir.PadZero},
		{1, []int64{2, 4}, []int64{15, 16, -3, 40}, 6, tileir.PadNegZero},
		{0, []int64{8, 2}, []int64{7, 6, 5, 4, 3, 2, 1, 0}, 15, tileir.PadNaN}, // a run of one element inside
	}
	for _, tt := range tests {
		name := fmt.Sprintf("sparse%d/tile%v/start%d/%s", tt.sparse, tt.tile, tt.start, tt.padding)
		mod := gatherAccess(false, g, tt.tile, tt.sparse, tt.padding)
		out := make([]float32, tt.tile[0]*tt.tile[1])
		bufs := map[string]any{"out": out, "mem": g.buffer(), "rows": tt.indices[:tt.tile[tt.sparse]]}
		bufs["i0"], bufs["i1"] = []int32{tt.start}, []int32{tt.start}
		if err := EvalBuffers(mod, [3]int{1, 1, 1}, bufs); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		for r := range tt.tile[0] {
			for c := range tt.tile[1] {
				coord := [2]int64{int64(tt.start) + r, int64(tt.start) + c}
				coord[tt.sparse] = tt.indices[[2]int64{r, c}[tt.sparse]]
				want := padBits[tt.padding]
				if off := g.at(coord[0], coord[1]); off >= 0 {
					want = math.Float32bits(float32(off + 1))
				}
				if got := math.Float32bits(out[r*tt.tile[1]+c]); got != want {
					t.Errorf("%s: element (%d,%d) = %#08x, want %#08x", name, r, c, got, want)
				}
			}
		}
	}
}

// TestGatherScatterViewStore checks that a scatter writes row k of the
// tile to the row that element k of the index tile names, skips a row
// outside the array and elements of a run past the end of a row, and
// writes nothing else.
func TestGatherScatterViewStore(t *testing.T) {
	g := grid{rows: 8, cols: 16, ld: 20}
	tests := []struct {
		sparse  int
		tile    []int64
		indices []int64
		start   int32
	}{
		{0, []int64{4, 8}, []int64{5, 1, 7, 3}, 4},
		{0, []int64{4, 8}, []int64{5, 9, -2, 3}, 12}, // rows outside; the run reaches past the row
		{1, []int64{4, 8}, []int64{15, 0, 9, 3, 7, 4, 2, 16}, 2},
	}
	for _, tt := range tests {
		name := fmt.Sprintf("sparse%d/start%d/%v", tt.sparse, tt.start, tt.indices)
		mod := gatherAccess(true, g, tt.tile, tt.sparse, "")
		in := make([]float32, tt.tile[0]*tt.tile[1])
		for k := range in {
			in[k] = -float32(k + 1)
		}
		mem := g.buffer()
		bufs := map[string]any{"out": in, "mem": mem, "rows": tt.indices[:tt.tile[tt.sparse]]}
		bufs["i0"], bufs["i1"] = []int32{tt.start}, []int32{tt.start}
		if err := EvalBuffers(mod, [3]int{1, 1, 1}, bufs); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		want := g.buffer()
		for r := range tt.tile[0] {
			for c := range tt.tile[1] {
				coord := [2]int64{int64(tt.start) + r, int64(tt.start) + c}
				coord[tt.sparse] = tt.indices[[2]int64{r, c}[tt.sparse]]
				if off := g.at(coord[0], coord[1]); off >= 0 {
					want[off] = in[r*tt.tile[1]+c]
				}
			}
		}
		if !reflect.DeepEqual(mem, want) {
			t.Errorf("%s: buffer =\n%v, want\n%v", name, mem, want)
		}
	}
}

// TestViewKindErrors names what the interpreter refuses of strided and
// gather/scatter views: an index outside the index space, a run that
// starts outside the array and a load of an element outside it through a
// view with no padding value.
func TestViewKindErrors(t *testing.T) {
	g := grid{rows: 7, cols: 9, ld: 11}
	tests := []struct {
		name string
		mod  *tileir.Module
		bufs map[string]any
		want string
	}{
		{"strided index past the space", stridedAccess(false, g, []int64{2, 2}, []int64{3, 5}, tileir.PadZero),
			map[string]any{"i0": []int32{3}, "i1": []int32{0}}, "index 3 of dimension 0 is outside the view's 3 tiles of 2 every 3 over 7 elements"},
		{"strided index past the space in dimension 1", stridedAccess(false, g, []int64{2, 2}, []int64{3, 5}, tileir.PadZero),
			map[string]any{"i0": []int32{0}, "i1": []int32{2}}, "index 2 of dimension 1 is outside the view's 2 tiles of 2 every 5 over 9 elements"},
		{"strided negative index", stridedAccess(false, g, []int64{2, 2}, []int64{3, 5}, tileir.PadZero),
			map[string]any{"i0": []int32{-1}, "i1": []int32{0}}, "is outside the view's"},
		{"strided load past the array without padding", stridedAccess(false, g, []int64{4, 2}, []int64{3, 5}, ""),
			map[string]any{"i0": []int32{2}, "i1": []int32{0}}, "outside the tensor view, through a view with no padding value"},
		{"gather start past the array", gatherAccess(false, g, []int64{4, 2}, 0, tileir.PadZero),
			map[string]any{"i0": []int32{0}, "i1": []int32{9}, "rows": []int64{0, 1, 2, 3}}, "start offset 9 of dimension 1 is outside the view's 9 elements"},
		{"gather negative start", gatherAccess(false, g, []int64{4, 2}, 0, tileir.PadZero),
			map[string]any{"i0": []int32{0}, "i1": []int32{-1}, "rows": []int64{0, 1, 2, 3}}, "start offset 4294967295 of dimension 1"},
		{"gather row outside without padding", gatherAccess(false, g, []int64{4, 2}, 0, ""),
			map[string]any{"i0": []int32{0}, "i1": []int32{0}, "rows": []int64{0, 1, 2, 70}}, "outside the tensor view, through a view with no padding value"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tt.bufs["out"], tt.bufs["mem"] = make([]float32, 64), g.buffer()
			if err := EvalBuffers(tt.mod, [3]int{1, 1, 1}, tt.bufs); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error %v, want one with %q", err, tt.want)
			}
		})
	}
}

// TestPartitionAndStridedViewPadZeroFloat8E8M0 checks that out-of-bounds
// lanes of f8E8M0FNU partition and strided views with padding_value = zero
// fill raw byte 0x00 and decode through ftof to 2^-127 (0x1p-127), matching
// NVIDIA GB10 hardware.
func TestPartitionAndStridedViewPadZeroFloat8E8M0(t *testing.T) {
	const partIR = `cuda_tile.module @m {
  cuda_tile.entry @k(%z: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z_dim0: !cuda_tile.tile<i64>, %z_dim1: !cuda_tile.tile<i64>, %s: !cuda_tile.tile<!cuda_tile.ptr<f8E8M0FNU>>, %s_dim0: !cuda_tile.tile<i64>, %s_dim1: !cuda_tile.tile<i64>) {
    %tok_0 = cuda_tile.make_token : !cuda_tile.token
    %bx_1, %by_2, %bz_3 = cuda_tile.get_tile_block_id : () -> (!cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>)
    %exti_4 = cuda_tile.exti %bx_1, {signedness = unsigned} : !cuda_tile.tile<i64>
    %exti_5 = cuda_tile.exti %by_2, {signedness = unsigned} : !cuda_tile.tile<i64>
    %tview_6 = cuda_tile.make_tensor_view %s, %s_dim0, %s_dim1, %s_dim1 : !cuda_tile.tensor_view<?x?xf8E8M0FNU, strides=[?,1]>
    %pview_7 = cuda_tile.make_partition_view %tview_6 : !cuda_tile.partition_view<tile=(4x4), padding_value = zero, tensor_view<?x?xf8E8M0FNU, strides=[?,1]>>
    %ld_8, %tok_9 = cuda_tile.load_view_tko %pview_7, %exti_4, %exti_5, %tok_0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4x4xf8E8M0FNU>, !cuda_tile.token)
    %perm_10 = cuda_tile.permute %ld_8, {permutation = [1, 0]} : !cuda_tile.tile<4x4xf8E8M0FNU>
    %ftof_11 = cuda_tile.ftof %perm_10, {rounding_mode = nearest_even} : !cuda_tile.tile<4x4xf32>
    %tview_12 = cuda_tile.make_tensor_view %z, %z_dim0, %z_dim1, %z_dim1 : !cuda_tile.tensor_view<?x?xf32, strides=[?,1]>
    %pview_13 = cuda_tile.make_partition_view %tview_12 : !cuda_tile.partition_view<tile=(4x4), tensor_view<?x?xf32, strides=[?,1]>>
    %tok_14 = cuda_tile.store_view_tko %ftof_11, %pview_13, %exti_4, %exti_5, %tok_9, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}
`
	const stridedIR = `cuda_tile.module @m {
  cuda_tile.entry @k(%z: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z_dim0: !cuda_tile.tile<i64>, %z_dim1: !cuda_tile.tile<i64>, %s: !cuda_tile.tile<!cuda_tile.ptr<f8E8M0FNU>>, %s_dim0: !cuda_tile.tile<i64>, %s_dim1: !cuda_tile.tile<i64>) {
    %tok_0 = cuda_tile.make_token : !cuda_tile.token
    %bx_1, %by_2, %bz_3 = cuda_tile.get_tile_block_id : () -> (!cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>)
    %exti_4 = cuda_tile.exti %bx_1, {signedness = unsigned} : !cuda_tile.tile<i64>
    %exti_5 = cuda_tile.exti %by_2, {signedness = unsigned} : !cuda_tile.tile<i64>
    %tview_6 = cuda_tile.make_tensor_view %s, %s_dim0, %s_dim1, %s_dim1 : !cuda_tile.tensor_view<?x?xf8E8M0FNU, strides=[?,1]>
    %sview_7 = cuda_tile.make_strided_view %tview_6 : !cuda_tile.strided_view<tile=(4x4), traversal_strides=[4,4], padding_value = zero, tensor_view<?x?xf8E8M0FNU, strides=[?,1]>>
    %ld_8, %tok_9 = cuda_tile.load_view_tko %sview_7, %exti_4, %exti_5, %tok_0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4x4xf8E8M0FNU>, !cuda_tile.token)
    %perm_10 = cuda_tile.permute %ld_8, {permutation = [1, 0]} : !cuda_tile.tile<4x4xf8E8M0FNU>
    %ftof_11 = cuda_tile.ftof %perm_10, {rounding_mode = nearest_even} : !cuda_tile.tile<4x4xf32>
    %tview_12 = cuda_tile.make_tensor_view %z, %z_dim0, %z_dim1, %z_dim1 : !cuda_tile.tensor_view<?x?xf32, strides=[?,1]>
    %pview_13 = cuda_tile.make_partition_view %tview_12 : !cuda_tile.partition_view<tile=(4x4), tensor_view<?x?xf32, strides=[?,1]>>
    %tok_14 = cuda_tile.store_view_tko %ftof_11, %pview_13, %exti_4, %exti_5, %tok_9, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}
`
	s := []uint8{127, 128, 129, 126, 130, 131} // 2x3: [1, 2, 4; 0.5, 8, 16]
	want := []float32{
		1, 0.5, 0x1p-127, 0x1p-127,
		2, 8, 0x1p-127, 0x1p-127,
		4, 16, 0x1p-127, 0x1p-127,
		0x1p-127, 0x1p-127, 0x1p-127, 0x1p-127,
	}
	for _, tc := range []struct {
		name string
		ir   string
	}{
		{"partition", partIR},
		{"strided", stridedIR},
	} {
		mod, err := tileir.ParseString(tc.ir)
		if err != nil {
			t.Fatalf("%s: ParseString: %v", tc.name, err)
		}
		got := make([]float32, 16)
		bufs := map[string]any{
			"z": got, "z_dim0": []int64{4}, "z_dim1": []int64{4},
			"s": s, "s_dim0": []int64{2}, "s_dim1": []int64{3},
		}
		if err := EvalBuffers(mod, [3]int{1, 1, 1}, bufs); err != nil {
			t.Fatalf("%s: EvalBuffers: %v", tc.name, err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s: got %v, want %v", tc.name, got, want)
		}
	}
}

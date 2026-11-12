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

// A tensor is an array laid out in a buffer from element 0, the element
// at coordinate c being buffer element Σ c[d]*strides[d], and its
// partition into tiles.
type tensor struct {
	shape, strides, tile []int64
	padding              string
	static               bool // the view type holds the shape and strides
	narrow               bool // the dynamic shape and strides are i8, not i64
}

func (tn tensor) rank() int { return len(tn.shape) }

// span returns the number of buffer elements from the first element of
// the tensor to its last.
func (tn tensor) span() int {
	n := int64(1)
	for d := range tn.shape {
		n += (tn.shape[d] - 1) * tn.strides[d]
	}
	return int(n)
}

// tiles returns the number of tiles along each dimension.
func (tn tensor) tiles() []int64 {
	out := make([]int64, tn.rank())
	for d := range out {
		out[d] = (tn.shape[d] + tn.tile[d] - 1) / tn.tile[d]
	}
	return out
}

func (tn tensor) tileElements() int64 {
	n := int64(1)
	for _, t := range tn.tile {
		n *= t
	}
	return n
}

// odometer calls f with each coordinate below limit in row-major order,
// the last dimension fastest. f must not keep the slice.
func odometer(limit []int64, f func(c []int64)) {
	for _, l := range limit {
		if l <= 0 {
			return
		}
	}
	c := make([]int64, len(limit))
	for {
		f(c)
		d := len(c) - 1
		for ; d >= 0; d-- {
			if c[d]++; c[d] < limit[d] {
				break
			}
			c[d] = 0
		}
		if d < 0 {
			return
		}
	}
}

// eachOf calls f for each element of the tile at index, in row-major
// order: with the element's number and its buffer element, or -1 if the
// element is outside the tensor.
func (tn tensor) eachOf(index []int64, f func(e, off int)) {
	e := 0
	odometer(tn.tile, func(k []int64) {
		off := 0
		for d := range k {
			c := index[d]*tn.tile[d] + k[d]
			if c >= tn.shape[d] {
				off = -1
				break
			}
			off += int(c * tn.strides[d])
		}
		f(e, off)
		e++
	})
}

// emit emits the tensor view and partition view of tn over the pointer
// parameter base and returns the partition view and its type. A tensor
// that is not static takes its shape and strides from i64 parameters,
// which emit adds to params with their one-element buffers in bufs.
func (tn tensor) emit(b *tilebuild.Builder, elem tileir.Type, base string, params *[]*tileir.Param, bufs map[string]any) (string, *tileir.PartitionViewType) {
	tv := &tileir.TensorViewType{ElementType: elem}
	var dynamic []string
	extent := tileir.NewTile(nil, tileir.Int64)
	if tn.narrow {
		extent = tileir.NewTile(nil, tileir.Int8)
	}
	for _, dims := range []struct {
		kind string
		vals []int64
		out  *[]int64
	}{{"n", tn.shape, &tv.Shape}, {"s", tn.strides, &tv.Strides}} {
		for d, v := range dims.vals {
			if tn.static {
				*dims.out = append(*dims.out, v)
				continue
			}
			*dims.out = append(*dims.out, tileir.DynamicDim)
			name := fmt.Sprintf("%s_%s%d", base, dims.kind, d)
			dynamic = append(dynamic, name)
			*params = append(*params, tilebuild.Param(name, extent))
			bufs[strings.TrimPrefix(name, "%")] = []int64{v}
			if tn.narrow {
				bufs[strings.TrimPrefix(name, "%")] = []int8{int8(v)}
			}
		}
	}
	pv := &tileir.PartitionViewType{TileShape: tn.tile, View: tv, Padding: tn.padding}
	return b.MakePartitionView(b.MakeTensorView(base, tv, dynamic), pv), pv
}

// indexParams adds an i32 index parameter for each of the first n
// dimensions and returns their names.
func indexParams(n int, params *[]*tileir.Param) []string {
	var names []string
	for d := range n {
		name := fmt.Sprintf("%%i%d", d)
		names = append(names, name)
		*params = append(*params, tilebuild.Param(name, tileir.NewTile(nil, tileir.Int32)))
	}
	return names
}

func viewModule(params []*tileir.Param, b *tilebuild.Builder) *tileir.Module {
	b.Return()
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{Name: "k", Entry: true, Params: params, Operations: b.Ops()}}}
}

// loadKernel returns a kernel that loads the tile of tn, in %src, at the
// index parameters %i0, %i1, ... and stores its elements in order to
// %out through pointers, which shows the order of the tile's elements.
// attrs, if not empty, replaces the attributes of the view load.
func loadKernel(elem tileir.Type, tn tensor, attrs string) (*tileir.Module, map[string]any) {
	var b tilebuild.Builder
	bufs := make(map[string]any)
	ptr := tileir.NewTile(nil, tileir.NewPointer(elem))
	params := []*tileir.Param{tilebuild.Param("%out", ptr), tilebuild.Param("%src", ptr)}
	index := indexParams(tn.rank(), &params)
	tok := b.MakeToken()
	pview, pv := tn.emit(&b, elem, "%src", &params, bufs)
	x, tok := b.LoadView(pview, pv, index, tok)
	if attrs != "" {
		b.Ops()[b.Len()-1].Attributes = attrs
	}
	n := tn.tileElements()
	flat := b.Reshape(x, tileir.NewTile([]int64{n}, elem))
	b.Store(b.OffsetPtrOf(elem, "%out", b.Iota(n), []int64{n}), flat, tok)
	return viewModule(params, &b), bufs
}

// storeKernel returns a kernel that loads a tile's elements in order
// from %in through pointers and stores the tile to tn, in %dst, at the
// index parameters.
func storeKernel(elem tileir.Type, tn tensor) (*tileir.Module, map[string]any) {
	var b tilebuild.Builder
	bufs := make(map[string]any)
	ptr := tileir.NewTile(nil, tileir.NewPointer(elem))
	params := []*tileir.Param{tilebuild.Param("%dst", ptr), tilebuild.Param("%in", ptr)}
	index := indexParams(tn.rank(), &params)
	tok := b.MakeToken()
	n := tn.tileElements()
	flat, tok := b.LoadOf(elem, b.OffsetPtrOf(elem, "%in", b.Iota(n), []int64{n}), tok, []int64{n})
	pview, pv := tn.emit(&b, elem, "%dst", &params, bufs)
	b.StoreView(pview, b.Reshape(flat, pv.TileType()), index, tok)
	return viewModule(params, &b), bufs
}

// copyKernel returns a kernel that copies the tile at the block's index
// from src, in %src, to dst, in %dst. The last three dimensions take
// their index from the block id, x for the last; any before them take
// theirs from index parameters.
func copyKernel(elem tileir.Type, src, dst tensor) (*tileir.Module, map[string]any) {
	var b tilebuild.Builder
	bufs := make(map[string]any)
	ptr := tileir.NewTile(nil, tileir.NewPointer(elem))
	params := []*tileir.Param{tilebuild.Param("%dst", ptr), tilebuild.Param("%src", ptr)}
	rank := src.rank()
	index := indexParams(max(rank-3, 0), &params)
	tok := b.MakeToken()
	x, y, z := b.BlockID()
	index = append(index, []string{z, y, x}[3-min(rank, 3):]...)
	from, fromType := src.emit(&b, elem, "%src", &params, bufs)
	to, _ := dst.emit(&b, elem, "%dst", &params, bufs)
	val, tok := b.LoadView(from, fromType, index, tok)
	b.StoreView(to, val, index, tok)
	return viewModule(params, &b), bufs
}

// setIndex sets the index parameters to index.
func setIndex(bufs map[string]any, index []int64) {
	for d, i := range index {
		bufs[fmt.Sprintf("i%d", d)] = []int32{int32(i)}
	}
}

// ragged are tensors whose extents are one short of, equal to and one
// over a multiple of the tile, and smaller than one tile, in buffers
// whose rows are longer than the tensor's.
var ragged = []tensor{
	{shape: []int64{7}, strides: []int64{1}, tile: []int64{4}},
	{shape: []int64{8}, strides: []int64{2}, tile: []int64{4}},
	{shape: []int64{9}, strides: []int64{1}, tile: []int64{4}},
	{shape: []int64{3}, strides: []int64{3}, tile: []int64{4}},
	{shape: []int64{7, 3}, strides: []int64{6, 1}, tile: []int64{4, 2}},
	{shape: []int64{8, 4}, strides: []int64{7, 1}, tile: []int64{4, 2}},
	{shape: []int64{9, 5}, strides: []int64{8, 1}, tile: []int64{4, 2}},
	{shape: []int64{3, 1}, strides: []int64{4, 1}, tile: []int64{4, 2}},
	{shape: []int64{3, 5}, strides: []int64{1, 4}, tile: []int64{2, 4}}, // column-major
	{shape: []int64{3, 5, 2}, strides: []int64{20, 3, 1}, tile: []int64{2, 4, 1}},
	{shape: []int64{2, 3, 5, 3}, strides: []int64{60, 20, 4, 1}, tile: []int64{1, 2, 4, 2}},
}

// TestViewLoad checks the elements a view load reads, in the tile's
// row-major order, and the padding value it reads outside the tensor,
// for each padding value. The buffer holds its element number plus one
// everywhere, so a read of the wrong element shows.
func TestViewLoad(t *testing.T) {
	negZero32 := float32(math.Copysign(0, -1))
	pads := []struct {
		padding string
		bits    uint32
	}{
		{tileir.PadZero, 0},
		{tileir.PadNegZero, math.Float32bits(negZero32)},
		{tileir.PadNaN, 0x7fc00000},
		{tileir.PadPosInf, 0x7f800000},
		{tileir.PadNegInf, 0xff800000},
	}
	for ti, tn := range ragged {
		for _, static := range []bool{false, true} {
			pad := pads[ti%len(pads)]
			tn.padding, tn.static = pad.padding, static
			name := fmt.Sprintf("%v/tile%v/%s/static=%v", tn.shape, tn.tile, pad.padding, static)
			mod, bufs := loadKernel(tileir.Float32, tn, "")
			src := make([]float32, tn.span()+5)
			for i := range src {
				src[i] = float32(i + 1)
			}
			bufs["src"] = src
			padded := 0
			odometer(tn.tiles(), func(index []int64) {
				out := make([]float32, tn.tileElements())
				bufs["out"] = out
				setIndex(bufs, index)
				if err := EvalBuffers(mod, [3]int{1, 1, 1}, bufs); err != nil {
					t.Fatalf("%s: tile %v: %v", name, index, err)
				}
				tn.eachOf(index, func(e, off int) {
					want := pad.bits
					if off >= 0 {
						want = math.Float32bits(float32(off + 1))
					} else {
						padded++
					}
					if got := math.Float32bits(out[e]); got != want {
						t.Errorf("%s: tile %v element %d = %#08x, want %#08x", name, index, e, got, want)
					}
				})
			})
			total := int64(1)
			for d := range tn.shape {
				total *= tn.tiles()[d] * tn.tile[d]
			}
			inside := int64(1)
			for _, s := range tn.shape {
				inside *= s
			}
			if int64(padded) != total-inside {
				t.Errorf("%s: %d padded elements, want %d", name, padded, total-inside)
			}
		}
	}
}

// TestViewLoadIntegers checks zero padding of integer and boolean tiles.
func TestViewLoadIntegers(t *testing.T) {
	tn := tensor{shape: []int64{3, 3}, strides: []int64{3, 1}, tile: []int64{2, 2}, padding: tileir.PadZero}
	t.Run("i32", func(t *testing.T) {
		mod, bufs := loadKernel(tileir.Int32, tn, "")
		bufs["src"] = []int32{-1, -2, -3, -4, -5, -6, -7, -8, -9}
		out := []int32{99, 99, 99, 99}
		bufs["out"] = out
		setIndex(bufs, []int64{1, 1})
		if err := EvalBuffers(mod, [3]int{1, 1, 1}, bufs); err != nil {
			t.Fatal(err)
		}
		if want := []int32{-9, 0, 0, 0}; !reflect.DeepEqual(out, want) {
			t.Errorf("tile (1,1) = %v, want %v", out, want)
		}
	})
	t.Run("i1", func(t *testing.T) {
		mod, bufs := loadKernel(tileir.Int1, tn, "")
		bufs["src"] = []bool{true, true, true, true, true, true, true, true, true}
		out := []bool{true, true, true, true}
		bufs["out"] = out
		setIndex(bufs, []int64{0, 1})
		if err := EvalBuffers(mod, [3]int{1, 1, 1}, bufs); err != nil {
			t.Fatal(err)
		}
		if want := []bool{true, false, true, false}; !reflect.DeepEqual(out, want) {
			t.Errorf("tile (0,1) = %v, want %v", out, want)
		}
	})
}

// TestViewStore checks that a view store writes each element of the tile
// that is inside the tensor to its place and writes nothing else: not
// the gaps the strides leave between rows, and not the guard region
// after the tensor in the buffer.
func TestViewStore(t *testing.T) {
	const guard = 40
	for _, tn := range ragged {
		for _, static := range []bool{false, true} {
			tn.static = static
			name := fmt.Sprintf("%v/tile%v/static=%v", tn.shape, tn.tile, static)
			mod, bufs := storeKernel(tileir.Float32, tn)
			dst := make([]float32, tn.span()+guard)
			want := make([]float32, len(dst))
			for i := range dst {
				dst[i], want[i] = -1, -1
			}
			bufs["dst"] = dst
			tileNumber := 0
			written := 0
			odometer(tn.tiles(), func(index []int64) {
				tileNumber++
				in := make([]float32, tn.tileElements())
				for e := range in {
					in[e] = float32(1000*tileNumber + e)
				}
				bufs["in"] = in
				setIndex(bufs, index)
				if err := EvalBuffers(mod, [3]int{1, 1, 1}, bufs); err != nil {
					t.Fatalf("%s: tile %v: %v", name, index, err)
				}
				tn.eachOf(index, func(e, off int) {
					if off >= 0 {
						want[off] = in[e]
						written++
					}
				})
			})
			inside := 1
			for _, s := range tn.shape {
				inside *= int(s)
			}
			if written != inside {
				t.Fatalf("%s: the reference wrote %d elements of %d", name, written, inside)
			}
			for i := range dst {
				if dst[i] != want[i] {
					t.Errorf("%s: buffer element %d = %v, want %v", name, i, dst[i], want[i])
				}
			}
		}
	}
}

// TestViewCopy copies a tensor of each rank, tile by tile over the launch
// grid, between two buffers with different strides.
func TestViewCopy(t *testing.T) {
	tests := []struct {
		src, dst tensor
	}{
		{tensor{shape: []int64{13}, strides: []int64{1}, tile: []int64{4}},
			tensor{shape: []int64{13}, strides: []int64{3}, tile: []int64{4}}},
		{tensor{shape: []int64{5, 7}, strides: []int64{7, 1}, tile: []int64{2, 4}},
			tensor{shape: []int64{5, 7}, strides: []int64{1, 5}, tile: []int64{2, 4}}}, // to column-major
		{tensor{shape: []int64{3, 5, 6}, strides: []int64{30, 6, 1}, tile: []int64{2, 2, 4}},
			tensor{shape: []int64{3, 5, 6}, strides: []int64{50, 9, 1}, tile: []int64{2, 2, 4}}},
		{tensor{shape: []int64{3, 2, 5, 3}, strides: []int64{30, 15, 3, 1}, tile: []int64{2, 1, 4, 2}},
			tensor{shape: []int64{3, 2, 5, 3}, strides: []int64{1, 3, 6, 30}, tile: []int64{2, 1, 4, 2}}},
	}
	const guard = 16
	for _, tt := range tests {
		for _, static := range []bool{false, true} {
			src, dst := tt.src, tt.dst
			src.padding, src.static, dst.static = tileir.PadNaN, static, static
			name := fmt.Sprintf("rank%d/static=%v", src.rank(), static)
			mod, bufs := copyKernel(tileir.Float32, src, dst)
			in := make([]float32, src.span())
			for i := range in {
				in[i] = float32(i + 1)
			}
			out := make([]float32, dst.span()+guard)
			want := make([]float32, len(out))
			for i := range out {
				out[i], want[i] = -1, -1
			}
			odometer(src.shape, func(c []int64) {
				from, to := 0, 0
				for d := range c {
					from += int(c[d] * src.strides[d])
					to += int(c[d] * dst.strides[d])
				}
				want[to] = in[from]
			})
			bufs["src"], bufs["dst"] = in, out
			tiles := src.tiles()
			rank := src.rank()
			grid := [3]int{1, 1, 1}
			for d := max(rank-3, 0); d < rank; d++ {
				grid[rank-1-d] = int(tiles[d])
			}
			// Dimensions before the last three are indexed by parameter.
			odometer(tiles[:max(rank-3, 0)], func(index []int64) {
				setIndex(bufs, index)
				if err := EvalBuffers(mod, grid, bufs); err != nil {
					t.Fatalf("%s: %v", name, err)
				}
			})
			if rank <= 3 {
				if err := EvalBuffers(mod, grid, bufs); err != nil {
					t.Fatalf("%s: %v", name, err)
				}
			}
			for i := range out {
				if out[i] != want[i] {
					t.Errorf("%s: buffer element %d = %v, want %v", name, i, out[i], want[i])
				}
			}
		}
	}
}

// TestViewErrors checks what the interpreter refuses to give a value to.
func TestViewErrors(t *testing.T) {
	tn := tensor{shape: []int64{9, 5}, strides: []int64{5, 1}, tile: []int64{4, 2}, padding: tileir.PadZero}
	run := func(tn tensor, attrs string, srcLen int, index ...int64) error {
		mod, bufs := loadKernel(tileir.Float32, tn, attrs)
		bufs["src"], bufs["out"] = make([]float32, srcLen), make([]float32, tn.tileElements())
		setIndex(bufs, index)
		return EvalBuffers(mod, [3]int{1, 1, 1}, bufs)
	}
	noPadding := tn
	noPadding.padding = ""
	const inbounds = "{memory_ordering_semantics = weak, inbounds = [true, false]}"
	tests := []struct {
		name   string
		tn     tensor
		attrs  string
		srcLen int
		index  []int64
		want   string // "" for no error
	}{
		{"last tile", tn, "", 45, []int64{2, 2}, ""},
		{"index past the space in dimension 0", tn, "", 45, []int64{3, 0}, "index 3 of dimension 0 is outside the view's 3 tiles of 4 over 9 elements"},
		{"index past the space in dimension 1", tn, "", 45, []int64{0, 3}, "index 3 of dimension 1 is outside the view's 3 tiles of 2 over 5 elements"},
		{"index is unsigned", tn, "", 45, []int64{-1, 0}, "index 4294967295 of dimension 0 is outside the view's 3 tiles"},
		{"no padding, tile inside", noPadding, "", 45, []int64{1, 1}, ""},
		{"no padding, tile over the edge of dimension 1", noPadding, "", 45, []int64{0, 2}, "through a view with no padding value"},
		{"no padding, tile over the edge of dimension 0", noPadding, "", 45, []int64{2, 0}, "through a view with no padding value"},
		{"view larger than its buffer, tile in the buffer", tn, "", 20, []int64{0, 2}, ""},
		{"view larger than its buffer, tile in the view", tn, "", 20, []int64{1, 0}, "load of view element [4 0] out of bounds [0,20)"},
		{"view larger than its buffer, tile over both", tn, "", 22, []int64{1, 0}, "load of view element [5 0] out of bounds [0,22)"},
		{"inbounds kept", tn, inbounds, 45, []int64{1, 2}, ""},
		{"inbounds broken", tn, inbounds, 45, []int64{2, 0}, "declares dimension 0 in bounds, but the tile at index 2 reaches element 12 of 9"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for _, static := range []bool{false, true} {
				tt.tn.static = static
				err := run(tt.tn, tt.attrs, tt.srcLen, tt.index...)
				switch {
				case tt.want == "" && err != nil:
					t.Errorf("static=%v: %v", static, err)
				case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
					t.Errorf("static=%v: error %v, want one with %q", static, err, tt.want)
				}
			}
		})
	}

	// A store outside the buffer is an error too, and one outside the
	// index space.
	mod, bufs := storeKernel(tileir.Float32, tn)
	bufs["in"] = make([]float32, 8)
	for _, tt := range []struct {
		dstLen int
		index  []int64
		want   string
	}{
		{45, []int64{2, 2}, ""},
		{44, []int64{2, 2}, "store of view element [8 4] out of bounds [0,44)"},
		{45, []int64{0, 3}, "index 3 of dimension 1 is outside"},
	} {
		bufs["dst"] = make([]float32, tt.dstLen)
		setIndex(bufs, tt.index)
		err := EvalBuffers(mod, [3]int{1, 1, 1}, bufs)
		if (tt.want == "") != (err == nil) || err != nil && !strings.Contains(err.Error(), tt.want) {
			t.Errorf("store at %v into %d elements: error %v, want %q", tt.index, tt.dstLen, err, tt.want)
		}
	}

	// Dynamic extents are unsigned: an i8 extent of 200, which is -56
	// signed, is 50 tiles of 4, and tile 50 is outside it though the
	// buffer goes on.
	narrow := tensor{shape: []int64{200}, strides: []int64{1}, tile: []int64{4}, narrow: true}
	if err := run(narrow, "", 210, 49); err != nil {
		t.Errorf("unsigned i8 extent, last tile: %v", err)
	}
	if err := run(narrow, "", 210, 50); err == nil || !strings.Contains(err.Error(), "index 50 of dimension 0 is outside the view's 50 tiles of 4 over 200 elements") {
		t.Errorf("unsigned i8 extent, tile past the end: error %v", err)
	}

	// Strides so large that the element's address overflows are out of
	// bounds, not a wrapped address inside the buffer.
	huge := tensor{shape: []int64{4, 4}, strides: []int64{math.MaxInt64, math.MaxInt64}, tile: []int64{2, 2}, padding: tileir.PadZero}
	if err := run(huge, "", 16, 1, 1); err == nil || !strings.Contains(err.Error(), "out of bounds") {
		t.Errorf("overflowing strides: error %v", err)
	}
}

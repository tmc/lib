package tilebuild_test

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// TestViews checks the text of what the view helpers emit and that a
// kernel built from them encodes, decodes and encodes again to the same
// bytes at every version the encoder writes.
func TestViews(t *testing.T) {
	i32, i64 := tileir.NewTile(nil, tileir.Int32), tileir.NewTile(nil, tileir.Int64)
	tv := &tileir.TensorViewType{
		Shape:       []int64{tileir.DynamicDim, tileir.DynamicDim},
		Strides:     []int64{tileir.DynamicDim, 1},
		ElementType: tileir.Float32,
	}
	pv := &tileir.PartitionViewType{TileShape: []int64{4, 2}, View: tv, Padding: tileir.PadZero}

	var b tilebuild.Builder
	tok := b.MakeToken()
	x, y, _ := b.BlockID()
	tview := b.MakeTensorView("%p", tv, []string{"%h", "%w", "%stride"})
	pview := b.MakePartitionView(tview, pv)
	val, tok := b.LoadView(pview, pv, []string{y, x}, tok)
	b.StoreView(pview, val, []string{y, x}, tok)
	b.Return()
	mod := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name:  "k",
		Entry: true,
		Params: []*tileir.Param{
			tilebuild.Param("%p", ptr), tilebuild.Param("%h", i64), tilebuild.Param("%w", i64), tilebuild.Param("%stride", i64),
		},
		Operations: b.Ops(),
	}}}
	const (
		tvText = "!cuda_tile.tensor_view<?x?xf32, strides=[?,1]>"
		pvText = "!cuda_tile.partition_view<tile=(4x2), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>"
	)
	want := []string{
		"%tok_0 = cuda_tile.make_token : !cuda_tile.token",
		"%bx_1, %by_2, %bz_3 = cuda_tile.get_tile_block_id : () -> (!cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>)",
		"%tview_4 = cuda_tile.make_tensor_view %p, %h, %w, %stride : " + tvText,
		"%pview_5 = cuda_tile.make_partition_view %tview_4 : " + pvText,
		"%ld_6, %tok_7 = cuda_tile.load_view_tko %pview_5, %by_2, %bx_1, %tok_0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4x2xf32>, !cuda_tile.token)",
		"%tok_8 = cuda_tile.store_view_tko %ld_6, %pview_5, %by_2, %bx_1, %tok_7, {memory_ordering_semantics = weak} : !cuda_tile.token",
		"cuda_tile.return",
	}
	ops := b.Ops()
	if len(ops) != len(want) {
		t.Fatalf("%d operations, want %d:\n%s", len(ops), len(want), mod)
	}
	for i, w := range want {
		if got := ops[i].String(); got != w {
			t.Errorf("operation %d:\n got %s\nwant %s", i, got, w)
		}
	}
	if ft, ok := ops[1].TypeVal.(*tileir.FunctionType); !ok || ft.Results[0].String() != i32.String() {
		t.Fatalf("block id is not %s", i32)
	}
	if err := mod.CheckOpTable(); err != nil {
		t.Fatalf("CheckOpTable: %v\n%s", err, mod)
	}
	if _, shapes := mod.Verify(); len(shapes) != 0 {
		t.Errorf("shape errors: %v", shapes)
	}
	for _, v := range tileir.ASTBytecodeVersions() {
		data, err := mod.EncodeBytecodeVersion(v)
		if err != nil {
			t.Fatalf("%s: EncodeBytecodeVersion: %v\n%s", v, err, mod)
		}
		bm, err := tileir.DecodeBytecodeBytes(data)
		if err != nil || bm.Functions[0].BodyDecodeError != nil {
			t.Fatalf("%s: decode: %v, %v", v, err, bm.Functions[0].BodyDecodeError)
		}
		var codes []string
		for _, op := range bm.Functions[0].Operations {
			codes = append(codes, strings.TrimPrefix(op.OpCode, "cuda_tile."))
		}
		if got := strings.Join(codes, " "); got != "make_token get_tile_block_id make_tensor_view make_partition_view load_view_tko store_view_tko return" {
			t.Errorf("%s: decoded operations %s", v, got)
		}
		if got := bm.Functions[0].Operations[3].Type; got != pvText {
			t.Errorf("%s: decoded partition view type %s, want %s", v, got, pvText)
		}
		again, err := bm.ToModule().EncodeBytecodeVersion(v)
		if err != nil || !bytes.Equal(data, again) {
			t.Errorf("%s: decoded module encodes differently: %v", v, err)
		}
	}
	// The text is the encoder's input too: parsing the printed module
	// gives the same bytes.
	parsed, err := tileir.ParseString(mod.String())
	if err != nil {
		t.Fatal(err)
	}
	a, errA := mod.EncodeBytecode()
	p, errP := parsed.EncodeBytecode()
	if errA != nil || errP != nil || !bytes.Equal(a, p) {
		t.Errorf("printed module parses to a different encoding: %v, %v\n%s", errA, errP, mod)
	}
}

// TestViewsStatic checks a view with no dynamic extents and no padding
// value, which takes no operands but the base.
func TestViewsStatic(t *testing.T) {
	tv := &tileir.TensorViewType{Shape: []int64{64}, Strides: []int64{1}, ElementType: tileir.Float32}
	pv := &tileir.PartitionViewType{TileShape: []int64{16}, View: tv}
	var b tilebuild.Builder
	tok := b.MakeToken()
	x, _, _ := b.BlockID()
	pview := b.MakePartitionView(b.MakeTensorView("%p", tv, nil), pv)
	val, tok := b.LoadView(pview, pv, []string{x}, tok)
	b.StoreView(pview, val, []string{x}, tok)
	b.Return()
	mod := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name: "k", Entry: true, Params: []*tileir.Param{tilebuild.Param("%p", ptr)}, Operations: b.Ops(),
	}}}
	text := mod.String()
	for _, want := range []string{
		"cuda_tile.make_tensor_view %p : !cuda_tile.tensor_view<64xf32, strides=[1]>",
		": !cuda_tile.partition_view<tile=(16), tensor_view<64xf32, strides=[1]>>",
		"() -> (!cuda_tile.tile<16xf32>, !cuda_tile.token)",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("no %q in:\n%s", want, text)
		}
	}
	if _, err := mod.EncodeBytecode(); err != nil {
		t.Fatalf("EncodeBytecode: %v\n%s", err, mod)
	}
}

// TestViewKinds checks the text of what the strided and gather/scatter
// view helpers emit, that a kernel built from them parses back from its
// printed form to the same bytes, and that it encodes, decodes and
// encodes again to the same bytes at every version that has the views.
func TestViewKinds(t *testing.T) {
	tv := &tileir.TensorViewType{Shape: []int64{8, 16}, Strides: []int64{16, 1}, ElementType: tileir.Float32}
	sv := &tileir.StridedViewType{TileShape: []int64{4, 2}, TraversalStrides: []int64{3, 2}, View: tv, Padding: tileir.PadZero}
	gv := &tileir.GatherScatterViewType{TileShape: []int64{4, 2}, View: tv, SparseDim: 0, Padding: tileir.PadNaN}
	rows := tileir.NewTile([]int64{4}, tileir.Int32)
	scalar := tileir.NewTile(nil, tileir.Int32)

	var b tilebuild.Builder
	tok := b.MakeToken()
	tview := b.MakeTensorView("%p", tv, nil)
	sview := b.MakeStridedView(tview, sv)
	gview := b.MakeGatherScatterView(tview, gv)
	x, tok := b.LoadView(sview, sv, []string{"%i", "%j"}, tok)
	tok = b.StoreView(gview, x, []string{"%rows", "%j"}, tok)
	y, tok := b.LoadView(gview, gv, []string{"%rows", "%j"}, tok)
	b.StoreView(sview, y, []string{"%i", "%j"}, tok)
	b.Return()
	mod := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name:  "k",
		Entry: true,
		Params: []*tileir.Param{
			tilebuild.Param("%p", ptr), tilebuild.Param("%i", scalar), tilebuild.Param("%j", scalar), tilebuild.Param("%rows", rows),
		},
		Operations: b.Ops(),
	}}}
	text := mod.String()
	for _, want := range []string{
		"%sview_2 = cuda_tile.make_strided_view %tview_1 : !cuda_tile.strided_view<tile=(4x2), traversal_strides=[3,2], padding_value = zero, tensor_view<8x16xf32, strides=[16,1]>>",
		"%gview_3 = cuda_tile.make_gather_scatter_view %tview_1 : !cuda_tile.gather_scatter_view<tile=(4x2), padding_value = nan, tensor_view<8x16xf32, strides=[16,1]>, sparse_dim=0>",
		"cuda_tile.load_view_tko %sview_2, %i, %j, %tok_0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4x2xf32>, !cuda_tile.token)",
		"cuda_tile.store_view_tko %ld_4, %gview_3, %rows, %j, %tok_5, {memory_ordering_semantics = weak} : !cuda_tile.token",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("no %q in:\n%s", want, text)
		}
	}
	if err := mod.CheckOpTable(); err != nil {
		t.Fatalf("CheckOpTable: %v\n%s", err, mod)
	}
	for _, v := range tileir.ASTBytecodeVersions() {
		data, err := mod.EncodeBytecodeVersion(v)
		if v.Minor < 3 {
			if err == nil {
				t.Errorf("%s: the views encode", v)
			}
			continue
		}
		if err != nil {
			t.Fatalf("%s: EncodeBytecodeVersion: %v\n%s", v, err, mod)
		}
		bm, err := tileir.DecodeBytecodeBytes(data)
		if err != nil || bm.Functions[0].BodyDecodeError != nil {
			t.Fatalf("%s: decode: %v, %v", v, err, bm.Functions[0].BodyDecodeError)
		}
		again, err := bm.ToModule().EncodeBytecodeVersion(v)
		if err != nil || !bytes.Equal(data, again) {
			t.Errorf("%s: decoded module encodes differently: %v", v, err)
		}
	}
	parsed, err := tileir.ParseString(text)
	if err != nil {
		t.Fatal(err)
	}
	a, errA := mod.EncodeBytecode()
	p, errP := parsed.EncodeBytecode()
	if errA != nil || errP != nil || !bytes.Equal(a, p) {
		t.Errorf("printed module parses to a different encoding: %v, %v\n%s", errA, errP, text)
	}
}

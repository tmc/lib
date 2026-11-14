package tilebuild_test

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// gridModule builds a kernel that queries the grid and the shapes of a
// view of the given rank, with the result type elem for the shape
// queries, and stores nothing through it.
func gridModule(rank int, elem tileir.Type) (*tileir.Module, *tilebuild.Builder) {
	shape := make([]int64, rank)
	strides := make([]int64, rank)
	tile := make([]int64, rank)
	for i := range shape {
		shape[i], strides[i], tile[i] = tileir.DynamicDim, tileir.DynamicDim, 4
	}
	strides[rank-1] = 1
	tv := &tileir.TensorViewType{Shape: shape, Strides: strides, ElementType: tileir.Float32}
	pv := &tileir.PartitionViewType{TileShape: tile, View: tv, Padding: tileir.PadZero}
	i64 := tileir.NewTile(nil, tileir.Int64)
	params := []*tileir.Param{tilebuild.Param("%p", ptr)}
	var dyn []string
	for i := range 2*rank - 1 {
		n := "%d" + string(rune('a'+i))
		params = append(params, tilebuild.Param(n, i64))
		dyn = append(dyn, n)
	}
	var b tilebuild.Builder
	tok := b.MakeToken()
	b.NumBlocks()
	bx, _, _ := b.BlockID()
	tview := b.MakeTensorView("%p", tv, dyn)
	pview := b.MakePartitionView(tview, pv)
	b.TensorShape(tview, tv, elem)
	b.IndexSpaceShape(pview, pv, elem)
	index := make([]string, rank)
	for i := range index {
		index[i] = bx
	}
	val, tok := b.LoadView(pview, pv, index, tok)
	b.StoreView(pview, val, index, tok)
	b.Return()
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name: "k", Entry: true, Params: params, Operations: b.Ops(),
	}}}, &b
}

func TestGridQueries(t *testing.T) {
	for _, tt := range []struct {
		name string
		rank int
		elem tileir.Type
	}{
		{"rank1/i32", 1, tileir.Int32},
		{"rank2/i32", 2, tileir.Int32},
		{"rank3/i64", 3, tileir.Int64},
	} {
		t.Run(tt.name, func(t *testing.T) {
			mod, _ := gridModule(tt.rank, tt.elem)
			text := mod.String()
			for _, op := range []string{"get_num_tile_blocks", "get_tensor_shape", "get_index_space_shape"} {
				if !strings.Contains(text, "cuda_tile."+op+" ") {
					t.Fatalf("no %s in:\n%s", op, text)
				}
			}
			if err := mod.CheckOpTable(); err != nil {
				t.Fatalf("CheckOpTable: %v\n%s", err, mod)
			}
			for _, v := range tileir.ASTBytecodeVersions() {
				data, err := mod.EncodeBytecodeVersion(v)
				if err != nil {
					t.Fatalf("%s: encode: %v\n%s", v, err, mod)
				}
				bm, err := tileir.DecodeBytecodeBytes(data)
				if err != nil || bm.Functions[0].BodyDecodeError != nil {
					t.Fatalf("%s: decode: %v, %v", v, err, bm.Functions[0].BodyDecodeError)
				}
				var codes []string
				for _, op := range bm.Functions[0].Operations {
					codes = append(codes, strings.TrimPrefix(op.OpCode, "cuda_tile."))
				}
				const want = "make_token get_num_tile_blocks get_tile_block_id make_tensor_view make_partition_view get_tensor_shape get_index_space_shape load_view_tko store_view_tko return"
				if got := strings.Join(codes, " "); got != want {
					t.Errorf("%s: decoded operations %s", v, got)
				}
				for _, i := range []int{5, 6} {
					if got := len(bm.Functions[0].Operations[i].Results); got != tt.rank {
						t.Errorf("%s: decoded operation %d has %d results, want %d", v, i, got, tt.rank)
					}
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
				t.Errorf("printed module parses to a different encoding: %v, %v", errA, errP)
			}
		})
	}
}

// TestGridQueriesRefused checks what the encoder refuses.
func TestGridQueriesRefused(t *testing.T) {
	for _, tt := range []struct {
		name   string
		mutate func(ops []*tileir.Operation)
	}{
		{"too few shape results", func(ops []*tileir.Operation) {
			op := ops[5]
			op.Results = op.Results[:1]
			op.TypeVal = tileir.NewTile(nil, tileir.Int32)
			op.Type = op.TypeVal.String()
		}},
		{"shape of f32", func(ops []*tileir.Operation) {
			f := tileir.NewTile(nil, tileir.Float32)
			ops[5].TypeVal = tileir.NewFunction(nil, []tileir.Type{f, f})
			ops[5].Type = ops[5].TypeVal.String()
		}},
		{"mixed shape results", func(ops []*tileir.Operation) {
			ops[6].TypeVal = tileir.NewFunction(nil, []tileir.Type{tileir.NewTile(nil, tileir.Int32), tileir.NewTile(nil, tileir.Int64)})
			ops[6].Type = ops[6].TypeVal.String()
		}},
		{"index space of a tensor view", func(ops []*tileir.Operation) { ops[6].Operands = ops[5].Operands }},
		{"tensor shape of a partition view", func(ops []*tileir.Operation) { ops[5].Operands = ops[6].Operands }},
		{"two grid results", func(ops []*tileir.Operation) {
			i32 := tileir.NewTile(nil, tileir.Int32)
			ops[1].Results = ops[1].Results[:2]
			ops[1].TypeVal = tileir.NewFunction(nil, []tileir.Type{i32, i32})
			ops[1].Type = ops[1].TypeVal.String()
		}},
		{"grid of i64", func(ops []*tileir.Operation) {
			i64 := tileir.NewTile(nil, tileir.Int64)
			ops[1].TypeVal = tileir.NewFunction(nil, []tileir.Type{i64, i64, i64})
			ops[1].Type = ops[1].TypeVal.String()
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			mod, _ := gridModule(2, tileir.Int32)
			tt.mutate(mod.Functions[0].Operations)
			if _, err := mod.EncodeBytecode(); err == nil {
				t.Errorf("encoded:\n%s", mod)
			}
		})
	}
}

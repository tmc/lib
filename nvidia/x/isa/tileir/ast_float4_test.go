package tileir_test

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestASTBytecodeFloat4Conversions(t *testing.T) {
	v132 := tileir.BytecodeVersion{Major: 13, Minor: 2}
	v133 := tileir.BytecodeVersion{Major: 13, Minor: 3}
	v134 := tileir.BytecodeVersion{Major: 13, Minor: 4}
	v135 := tileir.BytecodeVersion{Major: 13, Minor: 5}

	tests := []struct {
		name       string
		op         string
		from, to   tileir.Type
		attrs      string
		wantReject bool
	}{
		// ftof with f4E2M1FN (nearest_even except -> f8E8M0FNU)
		{name: "ftof f32->f4E2M1FN", op: "cuda_tile.ftof", from: tileir.Float32, to: tileir.Float4E2M1, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f64->f4E2M1FN", op: "cuda_tile.ftof", from: tileir.Float64, to: tileir.Float4E2M1, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f16->f4E2M1FN", op: "cuda_tile.ftof", from: tileir.Float16, to: tileir.Float4E2M1, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof bf16->f4E2M1FN", op: "cuda_tile.ftof", from: tileir.BFloat16, to: tileir.Float4E2M1, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f8E4M3FN->f4E2M1FN", op: "cuda_tile.ftof", from: tileir.Float8E4M3, to: tileir.Float4E2M1, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f8E5M2->f4E2M1FN", op: "cuda_tile.ftof", from: tileir.Float8E5M2, to: tileir.Float4E2M1, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f8E8M0FNU->f4E2M1FN", op: "cuda_tile.ftof", from: tileir.Float8E8M0, to: tileir.Float4E2M1, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f4E2M1FN->f32", op: "cuda_tile.ftof", from: tileir.Float4E2M1, to: tileir.Float32, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f4E2M1FN->f64", op: "cuda_tile.ftof", from: tileir.Float4E2M1, to: tileir.Float64, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f4E2M1FN->f16", op: "cuda_tile.ftof", from: tileir.Float4E2M1, to: tileir.Float16, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f4E2M1FN->bf16", op: "cuda_tile.ftof", from: tileir.Float4E2M1, to: tileir.BFloat16, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f4E2M1FN->f8E4M3FN", op: "cuda_tile.ftof", from: tileir.Float4E2M1, to: tileir.Float8E4M3, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f4E2M1FN->f8E5M2", op: "cuda_tile.ftof", from: tileir.Float4E2M1, to: tileir.Float8E5M2, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f4E2M1FN->f8E8M0FNU zero", op: "cuda_tile.ftof", from: tileir.Float4E2M1, to: tileir.Float8E8M0, attrs: "{rounding_mode = zero}"},
		{name: "ftof f4E2M1FN->f8E8M0FNU positive_inf", op: "cuda_tile.ftof", from: tileir.Float4E2M1, to: tileir.Float8E8M0, attrs: "{rounding_mode = positive_inf}"},
		{name: "ftof identity f4E2M1FN rejected", op: "cuda_tile.ftof", from: tileir.Float4E2M1, to: tileir.Float4E2M1, attrs: "{rounding_mode = nearest_even}", wantReject: true},
		{name: "ftof f32->f4E2M1FN zero rejected", op: "cuda_tile.ftof", from: tileir.Float32, to: tileir.Float4E2M1, attrs: "{rounding_mode = zero}", wantReject: true},
		{name: "ftof f32->f4E2M1FN positive_inf rejected", op: "cuda_tile.ftof", from: tileir.Float32, to: tileir.Float4E2M1, attrs: "{rounding_mode = positive_inf}", wantReject: true},

		// ftoi and itof with f4E2M1FN (Ops.td:2346, 2851)
		{name: "ftoi f4E2M1FN->i32 signed", op: "cuda_tile.ftoi", from: tileir.Float4E2M1, to: tileir.Int32, attrs: "{rounding_mode = nearest_int_to_zero, signedness = signed}"},
		{name: "ftoi f4E2M1FN->i32 unsigned", op: "cuda_tile.ftoi", from: tileir.Float4E2M1, to: tileir.Int32, attrs: "{rounding_mode = nearest_int_to_zero, signedness = unsigned}"},
		{name: "ftoi f4E2M1FN->i8 saturating", op: "cuda_tile.ftoi", from: tileir.Float4E2M1, to: tileir.Int8, attrs: "{rounding_mode = nearest_int_to_zero, signedness = signed, saturating}"},
		{name: "itof i32->f4E2M1FN signed", op: "cuda_tile.itof", from: tileir.Int32, to: tileir.Float4E2M1, attrs: "{rounding_mode = nearest_even, signedness = signed}"},
		{name: "itof i1->f4E2M1FN unsigned", op: "cuda_tile.itof", from: tileir.Int1, to: tileir.Float4E2M1, attrs: "{rounding_mode = nearest_even, signedness = unsigned}"},
		{name: "itof i32->f4E2M1FN zero rejected", op: "cuda_tile.itof", from: tileir.Int32, to: tileir.Float4E2M1, attrs: "{rounding_mode = zero, signedness = signed}", wantReject: true},

		// bitcast, pack, unpack remain refused on f4E2M1FN
		{name: "bitcast f4E2M1FN->i8 rejected", op: "cuda_tile.bitcast", from: tileir.Float4E2M1, to: tileir.Int8, wantReject: true},
		{name: "bitcast i8->f4E2M1FN rejected", op: "cuda_tile.bitcast", from: tileir.Int8, to: tileir.Float4E2M1, wantReject: true},
		{name: "pack f4E2M1FN->i8 rejected", op: "cuda_tile.pack", from: tileir.Float4E2M1, to: tileir.Int8, wantReject: true},
		{name: "unpack i8->f4E2M1FN rejected", op: "cuda_tile.unpack", from: tileir.Int8, to: tileir.Float4E2M1, wantReject: true},
	}

	shape := []int64{4}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			inTile := tileir.NewTile(shape, tt.from)
			outTile := tileir.NewTile(shape, tt.to)
			m := &tileir.Module{Functions: []*tileir.Function{{
				Name:    "k",
				Params:  []*tileir.Param{{Name: "%x", TypeVal: inTile}},
				Returns: []string{outTile.String()},
				Operations: []*tileir.Operation{
					{OpCode: tt.op, Results: []string{"%r"}, Operands: []string{"%x"}, TypeVal: outTile, Attributes: tt.attrs},
					{OpCode: "cuda_tile.return", Operands: []string{"%r"}},
				},
			}}}
			if tt.wantReject {
				for _, v := range []tileir.BytecodeVersion{v133, v134, v135} {
					data, err := m.EncodeBytecodeVersion(v)
					if data != nil || !errors.Is(err, tileir.ErrUnsupportedASTEncoding) {
						t.Fatalf("at %s: encoded %x, err=%v; want ErrUnsupportedASTEncoding", v, data, err)
					}
				}
				return
			}
			if err := m.CheckTarget(tileir.Target{Version: v132, Arch: "sm_100"}); !errors.Is(err, tileir.ErrTarget) {
				t.Fatalf("CheckTarget(13.2) = %v, want ErrTarget", err)
			}
			for _, v := range []tileir.BytecodeVersion{v133, v134, v135} {
				if v == v133 && tt.attrs == "{rounding_mode = nearest_int_to_zero, signedness = signed, saturating}" {
					continue
				}
				bc, err := m.EncodeBytecodeVersion(v)
				if err != nil {
					t.Fatalf("encode at %s: %v", v, err)
				}
				bm, err := tileir.DecodeBytecodeBytes(bc)
				if err != nil || bm.Functions[0].BodyDecodeError != nil {
					t.Fatalf("decode at %s: %v, %v", v, err, bm.Functions[0].BodyDecodeError)
				}
				round, err := bm.ToModule().EncodeBytecodeVersion(v)
				if err != nil || !bytes.Equal(bc, round) {
					t.Fatalf("round-trip at %s: err=%v", v, err)
				}
			}
		})
	}
}

func TestASTBytecodeFloat4ViewRefusals(t *testing.T) {
	v135 := tileir.BytecodeVersion{Major: 13, Minor: 5}
	ptr := tileir.NewTile(nil, tileir.NewPointer(tileir.Float4E2M1))
	i32 := tileir.NewTile(nil, tileir.Int32)
	rows := tileir.NewTile([]int64{4}, tileir.Int32)
	tv := &tileir.TensorViewType{Shape: []int64{8, 16}, Strides: []int64{16, 1}, ElementType: tileir.Float4E2M1}
	pvOut := &tileir.PartitionViewType{TileShape: []int64{4, 8}, View: tv}
	const weak = "{memory_ordering_semantics = weak}"

	stridedMod := func(packStep int64) *tileir.Module {
		sv := &tileir.StridedViewType{
			TileShape: []int64{4, 8}, TraversalStrides: []int64{2, packStep}, View: tv, Padding: tileir.PadZero,
		}
		loadRes := tileir.NewFunction(nil, []tileir.Type{sv.TileType(), tileir.Token})
		return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
			Name:   "strided_f4",
			Entry:  true,
			Params: []*tileir.Param{{Name: "%in", TypeVal: ptr}, {Name: "%out", TypeVal: ptr}},
			Operations: []*tileir.Operation{
				{OpCode: "cuda_tile.make_token", Results: []string{"%t0"}, TypeVal: tileir.Token},
				{OpCode: "cuda_tile.constant", Results: []string{"%c0"}, TypeVal: i32, Attributes: "{value = 0}"},
				{OpCode: "cuda_tile.make_tensor_view", Results: []string{"%tvin"}, Operands: []string{"%in"}, TypeVal: tv},
				{OpCode: "cuda_tile.make_strided_view", Results: []string{"%sv"}, Operands: []string{"%tvin"}, TypeVal: sv},
				{OpCode: "cuda_tile.make_tensor_view", Results: []string{"%tvout"}, Operands: []string{"%out"}, TypeVal: tv},
				{OpCode: "cuda_tile.make_partition_view", Results: []string{"%pv"}, Operands: []string{"%tvout"}, TypeVal: pvOut},
				{OpCode: "cuda_tile.load_view_tko", Results: []string{"%x", "%t1"}, Operands: []string{"%sv", "%c0", "%c0", "%t0"}, Attributes: weak, TypeVal: loadRes},
				{OpCode: "cuda_tile.store_view_tko", Results: []string{"%t2"}, Operands: []string{"%x", "%pv", "%c0", "%c0", "%t1"}, Attributes: weak, TypeVal: tileir.Token},
				{OpCode: "cuda_tile.return"},
			},
		}}}
	}
	if _, err := stridedMod(4).EncodeBytecodeVersion(v135); err != nil {
		t.Fatalf("even 4-bit strided_view packing step rejected: %v", err)
	}
	if data, err := stridedMod(3).EncodeBytecodeVersion(v135); data != nil || !errors.Is(err, tileir.ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), "strided view 4-bit traversal stride 3 along unit-stride axis 1 is odd") {
		t.Fatalf("odd 4-bit strided_view packing step = (%x, %v), want odd traversal stride refusal", data, err)
	}

	gatherMod := func(sparseDim int) *tileir.Module {
		gv := &tileir.GatherScatterViewType{
			TileShape: []int64{4, 8}, View: tv, SparseDim: sparseDim, Padding: tileir.PadZero,
		}
		idxDim0, idxDim1 := "%idx", "%c0"
		idxTy := rows
		if sparseDim == 1 {
			idxDim0, idxDim1 = "%c0", "%idx"
			idxTy = tileir.NewTile([]int64{8}, tileir.Int32)
		}
		loadRes := tileir.NewFunction(nil, []tileir.Type{gv.TileType(), tileir.Token})
		return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
			Name:   "gather_f4",
			Entry:  true,
			Params: []*tileir.Param{{Name: "%in", TypeVal: ptr}, {Name: "%out", TypeVal: ptr}, {Name: "%idx", TypeVal: idxTy}},
			Operations: []*tileir.Operation{
				{OpCode: "cuda_tile.make_token", Results: []string{"%t0"}, TypeVal: tileir.Token},
				{OpCode: "cuda_tile.constant", Results: []string{"%c0"}, TypeVal: i32, Attributes: "{value = 0}"},
				{OpCode: "cuda_tile.make_tensor_view", Results: []string{"%tvin"}, Operands: []string{"%in"}, TypeVal: tv},
				{OpCode: "cuda_tile.make_gather_scatter_view", Results: []string{"%gv"}, Operands: []string{"%tvin"}, TypeVal: gv},
				{OpCode: "cuda_tile.make_tensor_view", Results: []string{"%tvout"}, Operands: []string{"%out"}, TypeVal: tv},
				{OpCode: "cuda_tile.make_partition_view", Results: []string{"%pv"}, Operands: []string{"%tvout"}, TypeVal: pvOut},
				{OpCode: "cuda_tile.load_view_tko", Results: []string{"%x", "%t1"}, Operands: []string{"%gv", idxDim0, idxDim1, "%t0"}, Attributes: weak, TypeVal: loadRes},
				{OpCode: "cuda_tile.store_view_tko", Results: []string{"%t2"}, Operands: []string{"%x", "%pv", "%c0", "%c0", "%t1"}, Attributes: weak, TypeVal: tileir.Token},
				{OpCode: "cuda_tile.return"},
			},
		}}}
	}
	if _, err := gatherMod(0).EncodeBytecodeVersion(v135); err != nil {
		t.Fatalf("non-packing sparse_dim 0 gather_scatter_view rejected: %v", err)
	}
	if data, err := gatherMod(1).EncodeBytecodeVersion(v135); data != nil || !errors.Is(err, tileir.ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), "gather/scatter view of f4E2M1FN cannot use unit-stride packing dimension 1 as sparse_dim") {
		t.Fatalf("packing sparse_dim 1 gather_scatter_view = (%x, %v), want packing sparse_dim refusal", data, err)
	}
}

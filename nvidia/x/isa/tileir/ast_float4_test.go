package tileir_test

import (
	"bytes"
	"errors"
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
	tv := &tileir.TensorViewType{Shape: []int64{8, 16}, Strides: []int64{16, 1}, ElementType: tileir.Float4E2M1}

	oddStep := &tileir.Module{Functions: []*tileir.Function{{
		Name:   "odd_step",
		Entry:  true,
		Params: []*tileir.Param{{Name: "%p", TypeVal: ptr}},
		Operations: []*tileir.Operation{
			{OpCode: "cuda_tile.make_tensor_view", Results: []string{"%tv"}, Operands: []string{"%p"}, TypeVal: tv},
			{OpCode: "cuda_tile.make_strided_view", Results: []string{"%sv"}, Operands: []string{"%tv"}, TypeVal: &tileir.StridedViewType{
				TileShape: []int64{4, 8}, TraversalStrides: []int64{2, 3}, View: tv, Padding: tileir.PadZero,
			}},
			{OpCode: "cuda_tile.return"},
		},
	}}}
	if data, err := oddStep.EncodeBytecodeVersion(v135); data != nil || !errors.Is(err, tileir.ErrUnsupportedASTEncoding) {
		t.Fatalf("odd 4-bit strided_view packing step accepted: %x, %v", data, err)
	}

	sparsePacking := &tileir.Module{Functions: []*tileir.Function{{
		Name:   "sparse_packing",
		Entry:  true,
		Params: []*tileir.Param{{Name: "%p", TypeVal: ptr}},
		Operations: []*tileir.Operation{
			{OpCode: "cuda_tile.make_tensor_view", Results: []string{"%tv"}, Operands: []string{"%p"}, TypeVal: tv},
			{OpCode: "cuda_tile.make_gather_scatter_view", Results: []string{"%gv"}, Operands: []string{"%tv"}, TypeVal: &tileir.GatherScatterViewType{
				TileShape: []int64{4, 8}, View: tv, SparseDim: 1, Padding: tileir.PadZero,
			}},
			{OpCode: "cuda_tile.return"},
		},
	}}}
	if data, err := sparsePacking.EncodeBytecodeVersion(v135); data != nil || !errors.Is(err, tileir.ErrUnsupportedASTEncoding) {
		t.Fatalf("gather_scatter_view with sparse_dim on 4-bit packing dimension accepted: %x, %v", data, err)
	}
}

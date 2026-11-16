package tileir_test

import (
	"bytes"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestASTBytecodeFloat8ViewsAndPointers(t *testing.T) {
	floats8 := []struct {
		name string
		elem tileir.Type
	}{
		{name: "f8E4M3FN", elem: tileir.Float8E4M3},
		{name: "f8E5M2", elem: tileir.Float8E5M2},
		{name: "f8E8M0FNU", elem: tileir.Float8E8M0},
	}

	viewCopy := func(makeOp string, tv *tileir.TensorViewType, view interface {
		tileir.Type
		TileType() *tileir.TileType
	}, idx []tileir.Type) *tileir.Module {
		tile := view.TileType()
		params := []*tileir.Param{{Name: "%p", TypeVal: tileir.NewTile(nil, tileir.NewPointer(tv.ElementType))}}
		var idxNames []string
		for i, it := range idx {
			name := fmt.Sprintf("%%i%d", i)
			idxNames = append(idxNames, name)
			params = append(params, &tileir.Param{Name: name, TypeVal: it})
		}
		weak := "{memory_ordering_semantics = weak}"
		return &tileir.Module{Functions: []*tileir.Function{{
			Name:   "k",
			Entry:  true,
			Params: params,
			Operations: []*tileir.Operation{
				{OpCode: "cuda_tile.make_token", Results: []string{"%tok"}, TypeVal: tileir.Token},
				{OpCode: "cuda_tile.make_tensor_view", Results: []string{"%tv"}, Operands: []string{"%p"}, TypeVal: tv},
				{OpCode: makeOp, Results: []string{"%v"}, Operands: []string{"%tv"}, TypeVal: view},
				{
					OpCode:     "cuda_tile.load_view_tko",
					Results:    []string{"%x", "%t1"},
					Operands:   append(append([]string{"%v"}, idxNames...), "%tok"),
					Attributes: weak,
					TypeVal:    tileir.NewFunction(nil, []tileir.Type{tile, tileir.Token}),
				},
				{
					OpCode:     "cuda_tile.store_view_tko",
					Results:    []string{"%t2"},
					Operands:   append(append([]string{"%x", "%v"}, idxNames...), "%t1"),
					Attributes: weak,
					TypeVal:    tileir.Token,
				},
				{OpCode: "cuda_tile.return"},
			},
		}}}
	}

	for _, dt := range floats8 {
		t.Run(dt.name+"/ptr", func(t *testing.T) {
			tile := tileir.NewTile([]int64{4}, dt.elem)
			ptrTile := tileir.NewTile([]int64{4}, tileir.NewPointer(dt.elem))
			weak := "{memory_ordering_semantics = weak}"
			m := &tileir.Module{Functions: []*tileir.Function{{
				Name:   "k",
				Entry:  true,
				Params: []*tileir.Param{{Name: "%p", TypeVal: ptrTile}},
				Operations: []*tileir.Operation{
					{OpCode: "cuda_tile.make_token", Results: []string{"%tok"}, TypeVal: tileir.Token},
					{OpCode: "cuda_tile.load_ptr_tko", Results: []string{"%v", "%t1"}, Operands: []string{"%p", "%tok"}, Attributes: weak, TypeVal: tileir.NewFunction(nil, []tileir.Type{tile, tileir.Token})},
					{OpCode: "cuda_tile.store_ptr_tko", Results: []string{"%t2"}, Operands: []string{"%p", "%v", "%t1"}, Attributes: weak, TypeVal: tileir.Token},
					{OpCode: "cuda_tile.return"},
				},
			}}}
			assertBytecodeRoundTrip(t, m)
		})

		t.Run(dt.name+"/partition_view", func(t *testing.T) {
			tv := &tileir.TensorViewType{Shape: []int64{8, 16}, Strides: []int64{16, 1}, ElementType: dt.elem}
			pv := &tileir.PartitionViewType{TileShape: []int64{4, 8}, View: tv, Padding: tileir.PadNaN}
			idx := []tileir.Type{tileir.NewTile(nil, tileir.Int32), tileir.NewTile(nil, tileir.Int32)}
			assertBytecodeRoundTrip(t, viewCopy("cuda_tile.make_partition_view", tv, pv, idx))
		})

		t.Run(dt.name+"/strided_view", func(t *testing.T) {
			tv := &tileir.TensorViewType{Shape: []int64{8, 16}, Strides: []int64{16, 1}, ElementType: dt.elem}
			sv := &tileir.StridedViewType{TileShape: []int64{4, 8}, TraversalStrides: []int64{1, 1}, View: tv, Padding: tileir.PadNegZero}
			idx := []tileir.Type{tileir.NewTile(nil, tileir.Int32), tileir.NewTile(nil, tileir.Int32)}
			assertBytecodeRoundTrip(t, viewCopy("cuda_tile.make_strided_view", tv, sv, idx))
		})

		t.Run(dt.name+"/gather_scatter_view", func(t *testing.T) {
			tv := &tileir.TensorViewType{Shape: []int64{8, 16}, Strides: []int64{16, 1}, ElementType: dt.elem}
			gv := &tileir.GatherScatterViewType{TileShape: []int64{4, 8}, View: tv, SparseDim: 0, Padding: tileir.PadZero}
			idx := []tileir.Type{tileir.NewTile([]int64{4}, tileir.Int32), tileir.NewTile(nil, tileir.Int32)}
			assertBytecodeRoundTrip(t, viewCopy("cuda_tile.make_gather_scatter_view", tv, gv, idx))
		})
	}
}

func TestASTBytecodeFloat8Conversions(t *testing.T) {
	tests := []struct {
		name       string
		op         string
		from, to   tileir.Type
		attrs      string
		wantReject bool
	}{
		// bitcast 8-bit floats with i8 and each other
		{name: "bitcast i8->f8E4M3FN", op: "cuda_tile.bitcast", from: tileir.Int8, to: tileir.Float8E4M3},
		{name: "bitcast f8E4M3FN->i8", op: "cuda_tile.bitcast", from: tileir.Float8E4M3, to: tileir.Int8},
		{name: "bitcast i8->f8E5M2", op: "cuda_tile.bitcast", from: tileir.Int8, to: tileir.Float8E5M2},
		{name: "bitcast f8E5M2->i8", op: "cuda_tile.bitcast", from: tileir.Float8E5M2, to: tileir.Int8},
		{name: "bitcast i8->f8E8M0FNU", op: "cuda_tile.bitcast", from: tileir.Int8, to: tileir.Float8E8M0},
		{name: "bitcast f8E4M3FN->f8E5M2", op: "cuda_tile.bitcast", from: tileir.Float8E4M3, to: tileir.Float8E5M2},
		{name: "bitcast f8E4M3FN->f8E8M0FNU", op: "cuda_tile.bitcast", from: tileir.Float8E4M3, to: tileir.Float8E8M0},
		{name: "bitcast width mismatch f8E4M3FN->f16", op: "cuda_tile.bitcast", from: tileir.Float8E4M3, to: tileir.Float16, wantReject: true},
		{name: "bitcast width mismatch f8E4M3FN->i16", op: "cuda_tile.bitcast", from: tileir.Float8E4M3, to: tileir.Int16, wantReject: true},
		{name: "bitcast nonpublic f8E5M3FNU->i8", op: "cuda_tile.bitcast", from: tileir.Float8E5M3, to: tileir.Int8, wantReject: true},

		// ftof with E4M3/E5M2 (nearest_even only)
		{name: "ftof f32->f8E4M3FN", op: "cuda_tile.ftof", from: tileir.Float32, to: tileir.Float8E4M3, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f32->f8E5M2", op: "cuda_tile.ftof", from: tileir.Float32, to: tileir.Float8E5M2, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f16->f8E4M3FN", op: "cuda_tile.ftof", from: tileir.Float16, to: tileir.Float8E4M3, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof bf16->f8E5M2", op: "cuda_tile.ftof", from: tileir.BFloat16, to: tileir.Float8E5M2, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f8E4M3FN->f32", op: "cuda_tile.ftof", from: tileir.Float8E4M3, to: tileir.Float32, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f8E5M2->f16", op: "cuda_tile.ftof", from: tileir.Float8E5M2, to: tileir.Float16, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f8E4M3FN->f8E5M2", op: "cuda_tile.ftof", from: tileir.Float8E4M3, to: tileir.Float8E5M2, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f8E8M0FNU->f32", op: "cuda_tile.ftof", from: tileir.Float8E8M0, to: tileir.Float32, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f8E8M0FNU->f8E4M3FN", op: "cuda_tile.ftof", from: tileir.Float8E8M0, to: tileir.Float8E4M3, attrs: "{rounding_mode = nearest_even}"},
		{name: "ftof f32->f8E4M3FN zero rejected", op: "cuda_tile.ftof", from: tileir.Float32, to: tileir.Float8E4M3, attrs: "{rounding_mode = zero}", wantReject: true},
		{name: "ftof f32->f8E5M2 positive_inf rejected", op: "cuda_tile.ftof", from: tileir.Float32, to: tileir.Float8E5M2, attrs: "{rounding_mode = positive_inf}", wantReject: true},

		// ftof -> f8E8M0FNU (zero or positive_inf only)
		{name: "ftof f32->f8E8M0FNU zero", op: "cuda_tile.ftof", from: tileir.Float32, to: tileir.Float8E8M0, attrs: "{rounding_mode = zero}"},
		{name: "ftof f32->f8E8M0FNU positive_inf", op: "cuda_tile.ftof", from: tileir.Float32, to: tileir.Float8E8M0, attrs: "{rounding_mode = positive_inf}"},
		{name: "ftof bf16->f8E8M0FNU positive_inf", op: "cuda_tile.ftof", from: tileir.BFloat16, to: tileir.Float8E8M0, attrs: "{rounding_mode = positive_inf}"},
		{name: "ftof f8E4M3FN->f8E8M0FNU zero", op: "cuda_tile.ftof", from: tileir.Float8E4M3, to: tileir.Float8E8M0, attrs: "{rounding_mode = zero}"},
		{name: "ftof f32->f8E8M0FNU nearest_even rejected", op: "cuda_tile.ftof", from: tileir.Float32, to: tileir.Float8E8M0, attrs: "{rounding_mode = nearest_even}", wantReject: true},
		{name: "ftof f32->f8E8M0FNU negative_inf rejected", op: "cuda_tile.ftof", from: tileir.Float32, to: tileir.Float8E8M0, attrs: "{rounding_mode = negative_inf}", wantReject: true},
		{name: "ftof f32->f8E8M0FNU extra flush_to_zero rejected", op: "cuda_tile.ftof", from: tileir.Float32, to: tileir.Float8E8M0, attrs: "{rounding_mode = zero, flush_to_zero}", wantReject: true},

		// ftoi and itof
		{name: "ftoi f8E4M3FN->i32", op: "cuda_tile.ftoi", from: tileir.Float8E4M3, to: tileir.Int32, attrs: "{rounding_mode = nearest_int_to_zero, signedness = signed}"},
		{name: "ftoi f8E5M2->i32", op: "cuda_tile.ftoi", from: tileir.Float8E5M2, to: tileir.Int32, attrs: "{rounding_mode = nearest_int_to_zero, signedness = signed}"},
		{name: "ftoi f8E8M0FNU->i32", op: "cuda_tile.ftoi", from: tileir.Float8E8M0, to: tileir.Int32, attrs: "{rounding_mode = nearest_int_to_zero, signedness = unsigned}"},
		{name: "itof i32->f8E4M3FN", op: "cuda_tile.itof", from: tileir.Int32, to: tileir.Float8E4M3, attrs: "{rounding_mode = nearest_even, signedness = signed}"},
		{name: "itof i32->f8E5M2", op: "cuda_tile.itof", from: tileir.Int32, to: tileir.Float8E5M2, attrs: "{rounding_mode = nearest_even, signedness = signed}"},
		{name: "itof i32->f8E8M0FNU rejected", op: "cuda_tile.itof", from: tileir.Int32, to: tileir.Float8E8M0, attrs: "{rounding_mode = nearest_even, signedness = signed}", wantReject: true},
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
				data, err := m.EncodeBytecode()
				if data != nil || !errors.Is(err, tileir.ErrUnsupportedASTEncoding) {
					t.Fatalf("encoded %x, err=%v; want ErrUnsupportedASTEncoding", data, err)
				}
				return
			}
			assertBytecodeRoundTrip(t, m)
		})
	}
}

func TestASTBytecodeSelectNarrowFloats(t *testing.T) {
	shape := []int64{2}
	cond := tileir.NewTile(shape, tileir.Int1)
	tests := []struct {
		name       string
		elem       tileir.Type
		wantReject bool
	}{
		{name: "f8E4M3FN", elem: tileir.Float8E4M3},
		{name: "f8E5M2", elem: tileir.Float8E5M2},
		{name: "f8E8M0FNU", elem: tileir.Float8E8M0},
		{name: "f4E2M1FN rejected", elem: tileir.Float4E2M1, wantReject: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			val := tileir.NewTile(shape, tt.elem)
			m := &tileir.Module{Functions: []*tileir.Function{{
				Name: "k",
				Params: []*tileir.Param{
					{Name: "%c", TypeVal: cond},
					{Name: "%a", TypeVal: val},
					{Name: "%b", TypeVal: val},
				},
				Returns: []string{val.String()},
				Operations: []*tileir.Operation{
					{OpCode: "cuda_tile.select", Results: []string{"%r"}, Operands: []string{"%c", "%a", "%b"}, TypeVal: val},
					{OpCode: "cuda_tile.return", Operands: []string{"%r"}},
				},
			}}}
			if tt.wantReject {
				data, err := m.EncodeBytecode()
				if data != nil || !errors.Is(err, tileir.ErrUnsupportedASTEncoding) {
					t.Fatalf("encoded %x, err=%v; want ErrUnsupportedASTEncoding", data, err)
				}
				return
			}
			assertBytecodeRoundTrip(t, m)
		})
	}
}

func TestASTBytecodePackFloat8Refused(t *testing.T) {
	floats8 := []struct {
		name string
		elem tileir.Type
	}{
		{name: "f8E4M3FN", elem: tileir.Float8E4M3},
		{name: "f8E5M2", elem: tileir.Float8E5M2},
		{name: "f8E8M0FNU", elem: tileir.Float8E8M0},
	}
	for _, dt := range floats8 {
		for _, tc := range []struct {
			op       string
			from, to *tileir.TileType
		}{
			{"pack", tileir.NewTile([]int64{4}, dt.elem), tileir.NewTile([]int64{4}, tileir.Int8)},
			{"unpack", tileir.NewTile([]int64{4}, tileir.Int8), tileir.NewTile([]int64{4}, dt.elem)},
		} {
			t.Run(tc.op+"/"+dt.name, func(t *testing.T) {
				m := &tileir.Module{Functions: []*tileir.Function{{
					Name:    "k",
					Params:  []*tileir.Param{{Name: "%x", TypeVal: tc.from}},
					Returns: []string{tc.to.String()},
					Operations: []*tileir.Operation{
						{OpCode: "cuda_tile." + tc.op, Results: []string{"%r"}, Operands: []string{"%x"}, TypeVal: tc.to},
						{OpCode: "cuda_tile.return", Operands: []string{"%r"}},
					},
				}}}
				data, err := m.EncodeBytecode()
				if data != nil || !errors.Is(err, tileir.ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), "integer or base floating-point") {
					t.Fatalf("%s %s -> %s encoded %x, err=%v; want integer or base floating-point refusal", tc.op, tc.from, tc.to, data, err)
				}
			})
		}
	}
}

// TestFToFE8M0BytecodeVersion checks that ftof into f8E8M0FNU (rounding modes
// zero and positive_inf) and from f8E8M0FNU (nearest_even) encode and decode
// across every AST bytecode version starting at 13.2, matching vendor Ops.td /
// Types.td and tileiras 13.3+ acceptance of bc=13.2 (while tileiras 13.2
// V13.2.86 rejects zero/positive_inf in its own op verifier).
func TestFToFE8M0BytecodeVersion(t *testing.T) {
	v132 := tileir.BytecodeVersion{Major: 13, Minor: 2}
	versions := tileir.ASTBytecodeVersions()
	if len(versions) == 0 || versions[0] != v132 {
		t.Fatalf("ASTBytecodeVersions()[0] = %v, want %v", versions, v132)
	}
	inTile := tileir.NewTile([]int64{4}, tileir.Float32)
	e8m0Tile := tileir.NewTile([]int64{4}, tileir.Float8E8M0)
	for _, rm := range []string{"zero", "positive_inf"} {
		m := &tileir.Module{Functions: []*tileir.Function{{
			Name:    "k",
			Params:  []*tileir.Param{{Name: "%x", TypeVal: inTile}},
			Returns: []string{e8m0Tile.String()},
			Operations: []*tileir.Operation{
				{OpCode: "cuda_tile.ftof", Results: []string{"%r"}, Operands: []string{"%x"}, TypeVal: e8m0Tile, Attributes: "{rounding_mode = " + rm + "}"},
				{OpCode: "cuda_tile.return", Operands: []string{"%r"}},
			},
		}}}
		for _, v := range versions {
			bc, err := m.EncodeBytecodeVersion(v)
			if err != nil {
				t.Fatalf("ftof -> f8E8M0FNU (%s) at %s: %v", rm, v, err)
			}
			bm, err := tileir.DecodeBytecodeBytes(bc)
			if err != nil || bm.Functions[0].BodyDecodeError != nil {
				t.Fatalf("decode (%s) at %s: %v, %v", rm, v, err, bm.Functions[0].BodyDecodeError)
			}
			round, err := bm.ToModule().EncodeBytecodeVersion(v)
			if err != nil || !bytes.Equal(bc, round) {
				t.Fatalf("round-trip (%s) at %s: err=%v", rm, v, err)
			}
		}
	}
	// ftof f8E8M0FNU -> f32 with nearest_even also encodes cleanly at 13.2+.
	widen := &tileir.Module{Functions: []*tileir.Function{{
		Name:    "k",
		Params:  []*tileir.Param{{Name: "%x", TypeVal: e8m0Tile}},
		Returns: []string{inTile.String()},
		Operations: []*tileir.Operation{
			{OpCode: "cuda_tile.ftof", Results: []string{"%r"}, Operands: []string{"%x"}, TypeVal: inTile, Attributes: "{rounding_mode = nearest_even}"},
			{OpCode: "cuda_tile.return", Operands: []string{"%r"}},
		},
	}}}
	if _, err := widen.EncodeBytecodeVersion(v132); err != nil {
		t.Fatalf("ftof f8E8M0FNU -> f32 at 13.2: %v", err)
	}
}

func assertBytecodeRoundTrip(t *testing.T, m *tileir.Module) {
	t.Helper()
	data, err := m.EncodeBytecode()
	if err != nil {
		t.Fatalf("EncodeBytecode: %v", err)
	}
	dec, err := tileir.DecodeBytecodeBytes(data)
	if err != nil {
		t.Fatalf("DecodeBytecodeBytes: %v", err)
	}
	if len(dec.Functions) > 0 && dec.Functions[0].BodyDecodeError != nil {
		t.Fatalf("BodyDecodeError: %v", dec.Functions[0].BodyDecodeError)
	}
	round, err := dec.ToModule().EncodeBytecode()
	if err != nil || !bytes.Equal(data, round) {
		t.Fatalf("round trip mismatch: err=%v", err)
	}
}

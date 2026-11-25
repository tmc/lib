package tileir

import (
	"bytes"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
)

// viewCopy returns a kernel that loads one tile through a partition view
// of a tensor of the given rank and stores it back. The tensor's first
// extent and first stride are dynamic when dynamic is set. Its parameters
// are the base pointer, the dynamic extents if any, and one index for each
// dimension.
func viewCopy(rank int, dynamic bool, padding string) *Module {
	tv := &TensorViewType{ElementType: Float32}
	pv := &PartitionViewType{View: tv, Padding: padding}
	params := []*Param{{Name: "%p", TypeVal: NewTile(nil, NewPointer(Float32))}}
	for d := 0; d < rank; d++ {
		tv.Shape = append(tv.Shape, int64(8<<d))
		tv.Strides = append(tv.Strides, int64(rank-d))
		pv.TileShape = append(pv.TileShape, int64(1<<d))
	}
	var extents []string
	if dynamic {
		tv.Shape[0], tv.Strides[0] = DynamicDim, DynamicDim
		extents = []string{"%n", "%s"}
		params = append(params, &Param{Name: "%n", TypeVal: NewTile(nil, Int64)}, &Param{Name: "%s", TypeVal: NewTile(nil, Int64)})
	}
	var index []string
	for d := 0; d < rank; d++ {
		name := fmt.Sprintf("%%i%d", d)
		index = append(index, name)
		params = append(params, &Param{Name: name, TypeVal: NewTile(nil, Int32)})
	}
	for _, p := range params {
		p.Type = p.TypeVal.String()
	}
	weak := "{memory_ordering_semantics = weak}"
	op := func(code string, t Type, attrs string, results []string, operands ...string) *Operation {
		return &Operation{OpCode: "cuda_tile." + code, Results: results, Operands: operands, Attributes: attrs, TypeVal: t, Type: t.String()}
	}
	ops := []*Operation{
		op("make_token", Token, "", []string{"%tok"}),
		op("make_tensor_view", tv, "", []string{"%tv"}, append([]string{"%p"}, extents...)...),
		op("make_partition_view", pv, "", []string{"%pv"}, "%tv"),
		op("load_view_tko", NewFunction(nil, []Type{pv.TileType(), Token}), weak, []string{"%x", "%t1"},
			append(append([]string{"%pv"}, index...), "%tok")...),
		op("store_view_tko", Token, weak, []string{"%t2"},
			append(append([]string{"%x", "%pv"}, index...), "%t1")...),
		{OpCode: "cuda_tile.return"},
	}
	return &Module{Name: "m", Functions: []*Function{{Name: "k", Entry: true, Params: params, Operations: ops}}}
}

// le32 and le64 spell out integer arrays as the Python reference encoder's
// encode_int_list does (_bytecode/basic.py:52): a count, then each value
// in little-endian order.
func le32(vals ...int32) []byte {
	b := []byte{byte(len(vals))}
	for _, v := range vals {
		b = append(b, byte(v), byte(v>>8), byte(v>>16), byte(v>>24))
	}
	return b
}

var dynLE = []byte{0, 0, 0, 0, 0, 0, 0, 0x80} // DynamicDim, little-endian

// TestViewTypeBytes pins the type table entries of the view types to the
// bytes the reference encoder writes at 13.4 (_bytecode/type.py:122-166),
// worked out by hand from its source.
func TestViewTypeBytes(t *testing.T) {
	tv := &TensorViewType{Shape: []int64{DynamicDim, DynamicDim}, Strides: []int64{DynamicDim, 1}, ElementType: Float32}
	pool := []Type{Int32, Float32, tv}
	one := []byte{1, 0, 0, 0, 0, 0, 0, 0}
	tests := []struct {
		name string
		typ  Type
		ver  BytecodeVersion
		want []byte
	}{
		{
			// tag 14, no optional parameters, element type 1, shape
			// [?, ?], strides [?, 1], and no ptr_attr byte.
			name: "tensor_view<?x?xf32, strides=[?,1]>",
			typ:  tv,
			ver:  BytecodeVersion{Major: 13, Minor: 4},
			want: slices.Concat([]byte{14, 0, 1, 2}, dynLE, dynLE, []byte{2}, dynLE, one),
		},
		{
			// tag 15, padding present, tile [4, 2], tensor view type 2,
			// dim_map [0, 1], padding zero.
			name: "partition_view zero",
			typ:  &PartitionViewType{TileShape: []int64{4, 2}, View: tv, Padding: PadZero},
			ver:  BytecodeVersion{Major: 13, Minor: 4},
			want: slices.Concat([]byte{15, 1}, le32(4, 2), []byte{2}, le32(0, 1), []byte{0}),
		},
		{
			name: "partition_view no padding",
			typ:  &PartitionViewType{TileShape: []int64{4, 2}, View: tv},
			ver:  BytecodeVersion{Major: 13, Minor: 4},
			want: slices.Concat([]byte{15, 0}, le32(4, 2), []byte{2}, le32(0, 1)),
		},
		{
			name: "partition_view neg_inf at 13.5",
			typ:  &PartitionViewType{TileShape: []int64{4, 2}, View: tv, Padding: PadNegInf},
			ver:  BytecodeVersion{Major: 13, Minor: 5},
			want: slices.Concat([]byte{15, 1}, le32(4, 2), []byte{2}, le32(0, 1), []byte{4}),
		},
		{
			// Before the unified bitfield the presence of the padding
			// value is a varint just ahead of it.
			name: "partition_view nan at 13.2",
			typ:  &PartitionViewType{TileShape: []int64{4, 2}, View: tv, Padding: PadNaN},
			ver:  BytecodeVersion{Major: 13, Minor: 2},
			want: slices.Concat([]byte{15}, le32(4, 2), []byte{2}, le32(0, 1), []byte{1, 2}),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := encodeSingleType(tt.typ, pool, tt.ver)
			if !bytes.Equal(got, tt.want) {
				t.Fatalf("encodeSingleType(%s) =\n% x, want\n% x", tt.typ, got, tt.want)
			}
			back, err := decodeASTPoolType(uint64(got[0]), got[1:], pool, tt.ver)
			if err != nil || !typeEqual(back, tt.typ) || back.String() != tt.typ.String() {
				t.Fatalf("decodeASTPoolType = %v, %v, want %s", back, err, tt.typ)
			}
			if lenient := decodeType(uint64(got[0]), got[1:], pool, tt.ver); !typeEqual(lenient, tt.typ) {
				t.Fatalf("decodeType = %v, want %s", lenient, tt.typ)
			}
		})
	}
}

func TestViewTypeMalformed(t *testing.T) {
	tv := &TensorViewType{Shape: []int64{8}, Strides: []int64{1}, ElementType: Float32}
	pool := []Type{Float32, tv}
	v134 := BytecodeVersion{Major: 13, Minor: 4}
	good := encodeSingleType(&PartitionViewType{TileShape: []int64{4}, View: tv, Padding: PadZero}, pool, v134)
	tests := []struct {
		name   string
		mutate func([]byte) []byte
	}{
		{"truncated", func(b []byte) []byte { return b[:len(b)-1] }},
		{"trailing", func(b []byte) []byte { return append(b, 0) }},
		{"unknown flag", func(b []byte) []byte { b[1] = 3; return b }},
		{"padding out of range", func(b []byte) []byte { b[len(b)-1] = 5; return b }},
		{"view is not a tensor view", func(b []byte) []byte { b[7] = 0; return b }},
		{"view out of pool", func(b []byte) []byte { b[7] = 9; return b }},
		{"huge tile rank", func(b []byte) []byte { b[2] = 0x7f; return b }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := tt.mutate(bytes.Clone(good))
			if got, err := decodeASTPoolType(uint64(b[0]), b[1:], pool, v134); err == nil {
				t.Fatalf("decoded % x as %s", b, got)
			}
		})
	}
	tensor := encodeSingleType(tv, pool, v134)
	for _, mutate := range []func([]byte) []byte{
		func(b []byte) []byte { return b[:len(b)-1] },
		func(b []byte) []byte { return append(b, 0) },
		func(b []byte) []byte { b[1] = 1; return b }, // ptr_attr present
		func(b []byte) []byte { b[2] = 7; return b }, // element type out of pool
	} {
		b := mutate(bytes.Clone(tensor))
		if got, err := decodeASTPoolType(uint64(b[0]), b[1:], pool, v134); err == nil {
			t.Fatalf("decoded % x as %s", b, got)
		}
	}
}

func TestViewTypeText(t *testing.T) {
	f32, i32 := Float32, Int32
	tv := &TensorViewType{Shape: []int64{DynamicDim, DynamicDim}, Strides: []int64{DynamicDim, 1}, ElementType: f32}
	tests := []struct {
		typ  Type
		text string
	}{
		{tv, "!cuda_tile.tensor_view<?x?xf32, strides=[?,1]>"},
		{&TensorViewType{Shape: []int64{16}, Strides: []int64{3}, ElementType: i32}, "!cuda_tile.tensor_view<16xi32, strides=[3]>"},
		{&TensorViewType{ElementType: f32}, "!cuda_tile.tensor_view<f32>"},
		{&PartitionViewType{TileShape: []int64{4, 2}, View: tv, Padding: PadZero},
			"!cuda_tile.partition_view<tile=(4x2), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>"},
		{&PartitionViewType{TileShape: []int64{4, 2}, View: tv},
			"!cuda_tile.partition_view<tile=(4x2), tensor_view<?x?xf32, strides=[?,1]>>"},
		{&PartitionViewType{TileShape: []int64{4, 2}, View: tv, Padding: PadNegInf, DimMap: []int32{1, 0}},
			"!cuda_tile.partition_view<tile=(4x2), padding_value = neg_inf, tensor_view<?x?xf32, strides=[?,1]>, dim_map=[1, 0]>"},
		{&PartitionViewType{TileShape: []int64{4, 2}, View: tv, DimMap: []int32{0, 1}},
			"!cuda_tile.partition_view<tile=(4x2), tensor_view<?x?xf32, strides=[?,1]>>"},
	}
	for _, tt := range tests {
		if got := tt.typ.String(); got != tt.text {
			t.Errorf("String() = %s, want %s", got, tt.text)
		}
		got, err := ParseType(tt.text)
		if err != nil || !typeEqual(got, tt.typ) || got.String() != tt.text {
			t.Errorf("ParseType(%s) = %v, %v", tt.text, got, err)
		}
	}
	// The vendor's own spellings: spaces in the lists and an explicit
	// identity dim_map.
	for text, want := range map[string]string{
		"partition_view<tile=(4x2), tensor_view<64x16xf32, strides=[16, 1]>, dim_map=[0, 1]>": "!cuda_tile.partition_view<tile=(4x2), tensor_view<64x16xf32, strides=[16,1]>>",
		"partition_view<tile=(1x4), padding_value=nan, tensor_view<8x2xf32, strides=[2,1]>>":  "!cuda_tile.partition_view<tile=(1x4), padding_value = nan, tensor_view<8x2xf32, strides=[2,1]>>",
	} {
		got, err := ParseType(text)
		if err != nil || got.String() != want {
			t.Errorf("ParseType(%s) = %v, %v, want %s", text, got, err, want)
		}
	}
	for _, text := range []string{
		"tensor_view<4xf32, strides=[a]>",
		"tensor_view<4xf32, stride=[1]>",
		"tensor_view<4xf32, strides=[1], strides=[1]>",
		"partition_view<tensor_view<4xf32, strides=[1]>>",
		"partition_view<tile=(4), padding_value = one, tensor_view<4xf32, strides=[1]>>",
		"partition_view<tile=(4)>",
		"partition_view<tile=(4), tensor_view<4xf32, strides=[1]>, dim_map=[x]>",
		"partition_view<tile=(4), tensor_view<4xf32, strides=[1]>, dim_map=[0], dim_map=[0]>",
	} {
		if got, err := ParseType(text); err == nil {
			t.Errorf("ParseType(%s) = %s, want an error", text, got)
		}
	}
}

// TestTypeEqualViews checks that typeEqual tells apart views that differ
// in any one field. It used to ignore strides, which made the type table
// hand a view the entry of another with the same shape.
func TestTypeEqualViews(t *testing.T) {
	tv := func() *TensorViewType {
		return &TensorViewType{Shape: []int64{8, 4}, Strides: []int64{4, 1}, ElementType: Float32}
	}
	pv := func() *PartitionViewType {
		return &PartitionViewType{TileShape: []int64{4, 2}, View: tv(), Padding: PadZero}
	}
	if !typeEqual(tv(), tv()) || !typeEqual(pv(), pv()) {
		t.Fatal("equal views compare unequal")
	}
	id := pv()
	id.DimMap = []int32{0, 1}
	if !typeEqual(pv(), id) {
		t.Error("explicit identity dim_map differs from none")
	}
	tensors := map[string]func(*TensorViewType){
		"strides": func(v *TensorViewType) { v.Strides[0] = 8 },
		"dynamic": func(v *TensorViewType) { v.Strides[0] = DynamicDim },
		"shape":   func(v *TensorViewType) { v.Shape[1] = 2 },
		"rank":    func(v *TensorViewType) { v.Shape, v.Strides = v.Shape[:1], v.Strides[:1] },
		"element": func(v *TensorViewType) { v.ElementType = Float64 },
	}
	for name, mutate := range tensors {
		v := tv()
		mutate(v)
		if typeEqual(tv(), v) {
			t.Errorf("tensor views that differ in %s compare equal", name)
		}
		p := pv()
		mutate(p.View)
		if typeEqual(pv(), p) {
			t.Errorf("partition views whose tensor views differ in %s compare equal", name)
		}
	}
	for name, mutate := range map[string]func(*PartitionViewType){
		"tile":    func(p *PartitionViewType) { p.TileShape[0] = 2 },
		"padding": func(p *PartitionViewType) { p.Padding = "" },
		"dim_map": func(p *PartitionViewType) { p.DimMap = []int32{1, 0} },
	} {
		p := pv()
		mutate(p)
		if typeEqual(pv(), p) {
			t.Errorf("partition views that differ in %s compare equal", name)
		}
	}
	// Two views that differ only in strides get two type table entries.
	var pool []Type
	a, b := tv(), tv()
	b.Strides[0] = 8
	if registerType(&pool, a) == registerType(&pool, b) {
		t.Error("views with different strides share a type table entry")
	}
}

// TestViewBodyBytes pins the body of a function that uses each view
// operation to the bytes the reference encoder writes at 13.4
// (_bytecode/encodings.py:1276, 1246, 1144 and 2095), worked out by hand
// from its source.
//
// The values are %p 0, %n 1, %s 2, %i0 3, %i1 4, %tok 5, %tv 6, %pv 7,
// %x 8, %t1 9. The types are f32 0, ptr 1, tile<ptr> 2, i64 3, tile<i64> 4,
// i32 5, tile<i32> 6, the signature 7, token 8, the tensor view 9, the
// partition view 10 and tile<1x2xf32> 11.
func TestViewBodyBytes(t *testing.T) {
	for _, version := range astVersions {
		// A file older than 13.4 has no inbounds: not the attribute's
		// bytes, and not an access that is in bounds.
		inbounds := versionAtLeast(version, BytecodeVersion{Major: 13, Minor: 4})
		field := func(elems ...byte) []byte {
			if !inbounds {
				return nil
			}
			return append([]byte{byte(len(elems))}, elems...)
		}
		m := viewCopy(2, true, PadZero)
		m.Functions[0].Operations[4].Attributes = "{memory_ordering_semantics = weak, inbounds = [false, true]}"
		bm, err := m.ToBytecodeVersion(version)
		if !inbounds {
			if !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), `"inbounds" requires bytecode version 13.4`) {
				t.Fatalf("%s: inbounds = [false, true] encodes: %v", version, err)
			}
			m.Functions[0].Operations[4].Attributes = "{memory_ordering_semantics = weak, inbounds = [false, false]}"
			bm, err = m.ToBytecodeVersion(version)
		}
		if err != nil {
			t.Fatal(err)
		}
		want := slices.Concat(
			// make_token: opcode, result type.
			[]byte{0x44, 8},
			// make_tensor_view: opcode 67, one result type, the base, two
			// dynamic shape operands, one dynamic stride operand.
			[]byte{0x43, 1, 9, 0, 1, 1, 1, 2},
			// make_partition_view: opcode 66, result type, tensor view.
			[]byte{0x42, 10, 6},
			// load_view_tko: opcode 62, two result types, flags with the
			// token bit, weak, inbounds [false, false], the view, two
			// indices, the token.
			[]byte{0x3e, 2, 11, 8, 4, 0}, field(0, 0), []byte{7, 2, 3, 4, 5},
			// store_view_tko: opcode 102, one result type, flags with the
			// token bit, weak, inbounds [false, true], the tile, the view,
			// two indices, the token.
			[]byte{0x66, 1, 8, 4, 0}, field(0, 1), []byte{8, 7, 2, 3, 4, 9},
			// return: opcode, no results, no operands.
			[]byte{0x5c, 0, 0},
		)
		if got := bm.Functions[0].BodyBytes; !bytes.Equal(got, want) {
			t.Fatalf("%s body =\n% x, want\n% x", version, got, want)
		}
		wantTypes := []string{
			"f32", "!cuda_tile.ptr<f32>", "!cuda_tile.tile<ptr<f32>>", "i64", "!cuda_tile.tile<i64>", "i32", "!cuda_tile.tile<i32>", "",
			"!cuda_tile.token", "!cuda_tile.tensor_view<?x16xf32, strides=[?,1]>",
			"!cuda_tile.partition_view<tile=(1x2), padding_value = zero, tensor_view<?x16xf32, strides=[?,1]>>",
			"!cuda_tile.tile<1x2xf32>",
		}
		if len(bm.Types) != len(wantTypes) {
			t.Fatalf("%d types, want %d: %v", len(bm.Types), len(wantTypes), bm.Types)
		}
		for i, want := range wantTypes {
			if got := strings.ReplaceAll(bm.Types[i].String(), "!cuda_tile.tile<!cuda_tile.ptr<f32>>", "!cuda_tile.tile<ptr<f32>>"); want != "" && got != want {
				t.Errorf("type %d = %s, want %s", i, got, want)
			}
		}
	}
}

// TestViewRoundTrip checks that a view kernel of each rank survives
// encoding and decoding: the decoded operations print as the originals
// do once the value names are made the same, and they encode to the same
// bytes.
func TestViewRoundTrip(t *testing.T) {
	for _, version := range astVersions {
		for rank := 1; rank <= 4; rank++ {
			for _, dynamic := range []bool{false, true} {
				for _, padding := range []string{"", PadZero, PadNaN} {
					name := fmt.Sprintf("%s/rank%d/dynamic=%v/padding=%s", version, rank, dynamic, padding)
					m := viewCopy(rank, dynamic, padding)
					if rank == 3 && versionAtLeast(version, BytecodeVersion{Major: 13, Minor: 4}) {
						inbounds := "{memory_ordering_semantics = weak, inbounds = [true, false, true]}"
						m.Functions[0].Operations[3].Attributes = inbounds
					}
					data, err := m.EncodeBytecodeVersion(version)
					if err != nil {
						t.Fatalf("%s: %v", name, err)
					}
					bm, err := DecodeBytecodeBytes(data)
					if err != nil {
						t.Fatalf("%s: decode: %v", name, err)
					}
					if err := bm.Functions[0].BodyDecodeError; err != nil {
						t.Fatalf("%s: decode body: %v", name, err)
					}
					got, want := bm.Functions[0].Operations, m.Functions[0].Operations
					if len(got) != len(want) {
						t.Fatalf("%s: %d operations, want %d", name, len(got), len(want))
					}
					rename := map[string]string{}
					for i, p := range m.Functions[0].Params {
						rename[p.Name] = fmt.Sprintf("%%arg%d", i)
					}
					for i, op := range want {
						for j, r := range op.Results {
							rename[r] = got[i].Results[j]
						}
						var operands []string
						for _, o := range op.Operands {
							operands = append(operands, rename[o])
						}
						if got[i].OpCode != op.OpCode || !slices.Equal(got[i].Operands, operands) ||
							got[i].Attributes != op.Attributes || got[i].Type != op.Type || !typeEqual(got[i].TypeVal, op.TypeVal) {
							t.Errorf("%s: operation %d = %s, want %s", name, i, got[i].fields(), op.fields())
						}
					}
					again, err := bm.ToModule().EncodeBytecodeVersion(version)
					if err != nil || !bytes.Equal(data, again) {
						t.Fatalf("%s: decoded module encodes differently: %v", name, err)
					}
				}
			}
		}
	}
}

// TestViewInboundsDefault checks that an absent inbounds, an explicit
// all-false one and an empty attribute dictionary entry are one encoding,
// and that it decodes without the attribute.
func TestViewInboundsDefault(t *testing.T) {
	plain := viewCopy(2, false, "")
	want, err := plain.EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	explicit := viewCopy(2, false, "")
	for _, i := range []int{3, 4} {
		explicit.Functions[0].Operations[i].Attributes = "{memory_ordering_semantics = weak, inbounds = [false, false]}"
	}
	got, err := explicit.EncodeBytecode()
	if err != nil || !bytes.Equal(got, want) {
		t.Fatalf("explicit all-false inbounds encodes differently: %v", err)
	}
	bm, err := DecodeBytecodeBytes(got)
	if err != nil {
		t.Fatal(err)
	}
	for _, i := range []int{3, 4} {
		if attrs := bm.Functions[0].Operations[i].Attributes; attrs != "{memory_ordering_semantics = weak}" {
			t.Errorf("operation %d decodes with attributes %s", i, attrs)
		}
	}
}

// TestViewRefused names what the encoder still refuses of the view
// operations and types.
func TestViewRefused(t *testing.T) {
	op := func(m *Module, i int) *Operation { return m.Functions[0].Operations[i] }
	tv := func(m *Module) *TensorViewType { return op(m, 1).TypeVal.(*TensorViewType) }
	pv := func(m *Module) *PartitionViewType { return op(m, 2).TypeVal.(*PartitionViewType) }
	// retype makes the text of every type agree with its value again.
	retype := func(m *Module) {
		for _, o := range m.Functions[0].Operations {
			if o.TypeVal != nil {
				o.Type = o.TypeVal.String()
			}
		}
	}
	tests := []struct {
		name    string
		rank    int
		dynamic bool
		mutate  func(m *Module)
		want    string
	}{
		{"make_strided_view of a partition view", 2, false, func(m *Module) { op(m, 2).OpCode = "cuda_tile.make_strided_view" }, "make_strided_view result must be a strided view"},
		{"make_gather_scatter_view of a partition view", 2, false, func(m *Module) { op(m, 2).OpCode = "cuda_tile.make_gather_scatter_view" }, "make_gather_scatter_view result must be a gather/scatter view"},
		{"non-identity dim_map", 2, false, func(m *Module) { pv(m).DimMap = []int32{1, 0} }, "non-identity dim_map"},
		{"short dim_map", 2, false, func(m *Module) { pv(m).DimMap = []int32{0} }, "non-identity dim_map"},
		{"integer nan padding", 2, false, func(m *Module) {
			tv(m).ElementType, pv(m).Padding = Int32, PadNaN
			m.Functions[0].Params[0].TypeVal = NewTile(nil, NewPointer(Int32))
			op(m, 3).TypeVal = NewFunction(nil, []Type{pv(m).TileType(), Token})
		}, "padding value nan on a view of i32"},
		{"integer neg_zero padding", 2, false, func(m *Module) {
			tv(m).ElementType, pv(m).Padding = Int32, PadNegZero
			m.Functions[0].Params[0].TypeVal = NewTile(nil, NewPointer(Int32))
			op(m, 3).TypeVal = NewFunction(nil, []Type{pv(m).TileType(), Token})
		}, "padding value neg_zero on a view of i32"},
		{"unknown padding", 2, false, func(m *Module) { pv(m).Padding = "one" }, `unknown padding value "one"`},
		{"tile not a power of two", 2, false, func(m *Module) {
			pv(m).TileShape[1] = 3
			op(m, 3).TypeVal = NewFunction(nil, []Type{pv(m).TileType(), Token})
		}, "powers of two"},
		{"tile rank", 2, false, func(m *Module) { pv(m).TileShape = pv(m).TileShape[:1] }, "tile of rank 1 over a tensor view of rank 2"},
		{"rank-0 tile", 1, false, func(m *Module) { tv(m).Shape, tv(m).Strides, pv(m).TileShape = nil, nil, nil }, "tile of rank 0"},
		{"zero stride", 2, false, func(m *Module) { tv(m).Strides[0] = 0 }, "positive or dynamic"},
		{"negative extent", 2, false, func(m *Module) { tv(m).Shape[1] = -4 }, "positive or dynamic"},
		{"strides rank", 2, false, func(m *Module) { tv(m).Strides = tv(m).Strides[:1] }, "strides of rank 1"},
		{"f8E5M3FNU element", 2, false, func(m *Module) { tv(m).ElementType = Float8E5M3 }, "tensor view element type"},
		{"pointee differs", 2, false, func(m *Module) { m.Functions[0].Params[0].TypeVal = NewTile(nil, NewPointer(Float64)) }, "from a pointer to f64"},
		{"base is a pointer vector", 2, false, func(m *Module) {
			m.Functions[0].Params[0].TypeVal = NewTile([]int64{4}, NewPointer(Float32))
		}, "base must be a scalar pointer"},
		{"base is a number", 2, false, func(m *Module) { op(m, 1).Operands[0] = "%i0" }, "memory pointer must be a scalar"},
		{"missing dynamic operand", 2, true, func(m *Module) { op(m, 1).Operands = op(m, 1).Operands[:2] }, "1 dynamic shape and 1 dynamic stride operands"},
		{"extra dynamic operand", 2, false, func(m *Module) { op(m, 1).Operands = append(op(m, 1).Operands, "%i0") }, "0 dynamic shape and 0 dynamic stride operands"},
		{"dynamic operand types differ", 2, true, func(m *Module) { op(m, 1).Operands[2] = "%i0" }, "must all be of one type"},
		{"dynamic operand is a float", 2, true, func(m *Module) {
			m.Functions[0].Params[1].TypeVal, m.Functions[0].Params[2].TypeVal = NewTile(nil, Float32), NewTile(nil, Float32)
		}, "must be scalar integer tiles"},
		{"dynamic operand is a vector", 2, true, func(m *Module) {
			m.Functions[0].Params[1].TypeVal, m.Functions[0].Params[2].TypeVal = NewTile([]int64{2}, Int64), NewTile([]int64{2}, Int64)
		}, "must be scalar integer tiles"},
		{"partition of another tensor view", 2, false, func(m *Module) {
			other := *tv(m)
			other.Strides = []int64{16, 1}
			pv(m).View = &other
		}, "which is not the view's"},
		{"partition of a tile", 2, false, func(m *Module) { op(m, 2).Operands[0] = "%i0" }, "which is not the view's"},
		{"load through a tensor view", 2, false, func(m *Module) { op(m, 3).Operands[0] = "%tv" }, "not a partition, strided or gather/scatter view"},
		{"too few indices", 2, false, func(m *Module) { op(m, 3).Operands = []string{"%pv", "%i0"} }, "needs 2 index operands"},
		{"too many indices", 2, false, func(m *Module) { op(m, 3).Operands = []string{"%pv", "%i0", "%i1", "%i0", "%tok"} }, "needs 2 index operands"},
		{"index types differ", 2, true, func(m *Module) { op(m, 3).Operands[2] = "%n" }, "must all be of one type"},
		{"index is a tile of the view", 2, false, func(m *Module) { op(m, 4).Operands[2] = "%x" }, "must be scalar integer tiles"},
		{"loaded tile shape", 2, false, func(m *Module) {
			op(m, 3).TypeVal = NewFunction(nil, []Type{NewTile([]int64{2, 2}, Float32), Token})
		}, "through a view of"},
		{"loaded tile element", 2, false, func(m *Module) {
			op(m, 3).TypeVal = NewFunction(nil, []Type{NewTile([]int64{1, 2}, Float64), Token})
		}, "through a view of"},
		{"stored tile", 2, false, func(m *Module) { op(m, 4).Operands[0] = "%i0" }, "through a view of"},
		{"load without token result", 2, false, func(m *Module) { op(m, 3).TypeVal = NewTile([]int64{1, 2}, Float32) }, "multiple result type tuple"},
		{"inbounds length", 2, false, func(m *Module) {
			op(m, 3).Attributes = "{memory_ordering_semantics = weak, inbounds = [true]}"
		}, "inbounds has 1 elements for 2 index operands"},
		{"inbounds element", 2, false, func(m *Module) {
			op(m, 3).Attributes = "{memory_ordering_semantics = weak, inbounds = [true, 1]}"
		}, "attribute inbounds"},
		{"inbounds not a list", 2, false, func(m *Module) {
			op(m, 4).Attributes = "{memory_ordering_semantics = weak, inbounds = true}"
		}, "attribute inbounds"},
		{"memory_scope", 2, false, func(m *Module) {
			op(m, 3).Attributes = "{memory_ordering_semantics = weak, memory_scope = device}"
		}, `memory scope "device" of a weak view access`},
		{"bad optimization_hints", 2, false, func(m *Module) {
			op(m, 4).Attributes = "{memory_ordering_semantics = weak, optimization_hints = bad}"
		}, "optimization_hints"},
		{"relaxed load", 2, false, func(m *Module) { op(m, 3).Attributes = "{memory_ordering_semantics = relaxed}" }, `memory ordering "relaxed"`},
		{"release store", 2, false, func(m *Module) { op(m, 4).Attributes = "{memory_ordering_semantics = release}" }, `memory ordering "release"`},
		{"missing ordering", 2, false, func(m *Module) { op(m, 3).Attributes = "" }, `missing required attribute "memory_ordering_semantics"`},
		{"unknown attribute", 2, false, func(m *Module) {
			op(m, 3).Attributes = "{memory_ordering_semantics = weak, alignment = 4}"
		}, `has no attribute "alignment"`},
		{"attribute on make_tensor_view", 2, false, func(m *Module) { op(m, 1).Attributes = "{inbounds = []}" }, `has no attribute "inbounds"`},
		{"load without token", 2, false, func(m *Module) { op(m, 3).Operands = op(m, 3).Operands[:3] }, "broken memory predecessor token"},
		{"store without token", 2, false, func(m *Module) { op(m, 4).Operands = op(m, 4).Operands[:4] }, "broken memory predecessor token"},
		{"store on a stale token", 2, false, func(m *Module) { op(m, 4).Operands[4] = "%tok" }, "broken memory predecessor token"},
		{"load only", 2, false, func(m *Module) {
			f := m.Functions[0]
			f.Operations = append(f.Operations[:4], f.Operations[5])
		}, "memory entry"},
		{"view of an unused pointer", 2, false, func(m *Module) {
			f := m.Functions[0]
			f.Operations = append(f.Operations[:3], f.Operations[5])
		}, "pointer parameter without memory entry"},
		{"view parameter", 2, false, func(m *Module) {
			f := m.Functions[0]
			f.Params = append(f.Params, &Param{Name: "%v", TypeVal: tv(m)})
		}, "parameter %v of view type"},
		{"view result", 2, false, func(m *Module) {
			m.Functions[0].Entry = false
			m.Functions[0].Returns = []string{tv(m).String()}
		}, "function result of view type"},
		{"not an entry", 2, false, func(m *Module) { m.Functions[0].Entry = false }, "memory route requires void kernel entry"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := viewCopy(tt.rank, tt.dynamic, PadZero)
			tt.mutate(m)
			retype(m)
			for _, p := range m.Functions[0].Params {
				p.Type = p.TypeVal.String()
			}
			data, err := m.EncodeBytecode()
			if data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) {
				t.Fatalf("encoded: %x, %v", data, err)
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error %q does not mention %q", err, tt.want)
			}
		})
	}
}

// TestViewMalformedBody mutates one field of a complete, admitted view
// body. The decoder must refuse each.
func TestViewMalformedBody(t *testing.T) {
	bm, err := viewCopy(2, true, PadZero).ToBytecode()
	if err != nil {
		t.Fatal(err)
	}
	good := bm.Functions[0].BodyBytes
	// The body is that of TestViewBodyBytes: make_token at 0,
	// make_tensor_view at 2, make_partition_view at 10, load_view_tko at
	// 13, store_view_tko at 27.
	tests := []struct {
		name   string
		mutate func(b []byte)
	}{
		{"tensor view result count", func(b []byte) { b[3] = 2 }},
		{"tensor view shape count", func(b []byte) { b[6] = 0 }},
		{"tensor view stride count", func(b []byte) { b[8] = 0 }},
		{"tensor view base", func(b []byte) { b[5] = 3 }},
		{"tensor view result type", func(b []byte) { b[4] = 10 }},
		{"partition view operand", func(b []byte) { b[12] = 0 }},
		{"partition view result type", func(b []byte) { b[11] = 9 }},
		{"load result count", func(b []byte) { b[14] = 1 }},
		{"load unknown flag", func(b []byte) { b[17] |= 8 }},
		{"load memory scope", func(b []byte) { b[17] |= 1 }},
		{"load optimization hints", func(b []byte) { b[17] |= 2 }},
		{"load ordering", func(b []byte) { b[18] = 1 }},
		{"load ordering out of range", func(b []byte) { b[18] = 9 }},
		{"load inbounds length", func(b []byte) { b[19] = 1 }},
		{"load inbounds element", func(b []byte) { b[20] = 2 }},
		{"load view operand", func(b []byte) { b[22] = 6 }},
		{"load index count", func(b []byte) { b[23] = 1 }},
		{"load index type", func(b []byte) { b[24] = 1 }},
		{"load token", func(b []byte) { b[26] = 3 }},
		{"load tile type", func(b []byte) { b[15] = 6 }},
		{"store tile", func(b []byte) { b[35] = 3 }},
		{"store view", func(b []byte) { b[36] = 6 }},
		{"store stale token", func(b []byte) { b[40] = 5 }},
		{"store result type", func(b []byte) { b[29] = 11 }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := bytes.Clone(good)
			tt.mutate(b)
			if bytes.Equal(b, good) {
				t.Fatal("mutation changes nothing")
			}
			if ops, err := decodeASTBody(b, bm.Types, bm.Constants, bm.Strings, bm.Functions[0].Signature, bm.Version); err == nil {
				t.Fatalf("decoded %d operations from a mutated body", len(ops))
			}
		})
	}
	// The token bit clear and the token operand gone is a well-formed
	// frame; it is refused only because the chain is then broken.
	b := slices.Concat(good[:17], []byte{0}, good[18:26], good[27:])
	if _, err := decodeASTBody(b, bm.Types, bm.Constants, bm.Strings, bm.Functions[0].Signature, bm.Version); err == nil || !strings.Contains(err.Error(), "broken memory predecessor token") {
		t.Fatalf("tokenless load: %v", err)
	}
}

// TestViewOperandsOfOtherOps checks that no operation's check mistakes a
// view for a tile: with a view as its first operand each is refused, not
// encoded and not a panic.
func TestViewOperandsOfOtherOps(t *testing.T) {
	for _, o := range astBodyOps() {
		spec := opSpecs["cuda_tile."+o.name]
		if o.name == "make_partition_view" || o.name == "load_view_tko" || o.name == "store_view_tko" {
			continue
		}
		for _, view := range []string{"%tv", "%pv"} {
			m := viewCopy(2, false, PadZero)
			f := m.Functions[0]
			operands := []string{view}
			for len(operands) < len(spec.Operands) {
				operands = append(operands, view)
			}
			probe := &Operation{OpCode: "cuda_tile." + o.name, Operands: operands}
			if spec.NumResults == 1 {
				probe.Results, probe.TypeVal = []string{"%probe"}, NewTile([]int64{4}, Float32)
				probe.Type = probe.TypeVal.String()
			}
			f.Operations = slices.Insert(f.Operations, 3, probe)
			if data, err := m.EncodeBytecode(); data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) {
				t.Errorf("%s of %s: encoded %x, %v", o.name, view, data, err)
			}
		}
	}
}

// TestViewInFor checks that the memory token chain runs through view
// accesses inside a cuda_tile.for body as it does through pointer ones.
func TestViewInFor(t *testing.T) {
	build := func() *Module {
		m := viewCopy(1, false, PadZero)
		f := m.Functions[0]
		i32 := NewTile(nil, Int32)
		cst := func(name, value string) *Operation {
			return &Operation{OpCode: "cuda_tile.constant", Results: []string{name}, TypeVal: i32, Type: i32.String(), Attributes: "{value = " + value + "}"}
		}
		load, store := f.Operations[3], f.Operations[4]
		load.Operands = []string{"%pv", "%iv", "%carried"}
		body := &RegionBlock{
			Args:       []*Param{{Name: "%iv", TypeVal: i32, Type: i32.String()}, {Name: "%carried", TypeVal: Token, Type: Token.String()}},
			Operations: []*Operation{load, store, {OpCode: "cuda_tile.continue", Operands: []string{"%t2"}}},
		}
		loop := &Operation{
			OpCode: "cuda_tile.for", Results: []string{"%done"}, Operands: []string{"%lo", "%hi", "%step", "%tok"},
			TypeVal: Token, Type: Token.String(), Regions: []*Region{{Blocks: []*RegionBlock{body}}},
		}
		f.Operations = append(f.Operations[:3:3], cst("%lo", "0"), cst("%hi", "4"), cst("%step", "1"), loop, &Operation{OpCode: "cuda_tile.return"})
		return m
	}
	m := build()
	data, err := m.EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	bm, err := DecodeBytecodeBytes(data)
	if err != nil || bm.Functions[0].BodyDecodeError != nil {
		t.Fatalf("decode: %v, %v", err, bm.Functions[0].BodyDecodeError)
	}
	again, err := bm.ToModule().EncodeBytecode()
	if err != nil || !bytes.Equal(data, again) {
		t.Fatalf("decoded loop encodes differently: %v", err)
	}
	// The body's load must continue the carried token, not one from
	// outside the loop.
	m = build()
	loop := m.Functions[0].Operations[6]
	loop.Regions[0].Blocks[0].Operations[0].Operands[2] = "%tok"
	if data, err := m.EncodeBytecode(); data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) {
		t.Fatalf("loop body off the token chain encoded: %x, %v", data, err)
	}
	// A view access is a memory effect, which a reduce body may not have;
	// the same rule keeps it out by its region use.
	for _, o := range viewOps() {
		if o.regionBody(false) || !o.regionBody(true) {
			t.Errorf("%s: wrong region use", o.name)
		}
	}
}

func TestViewF4(t *testing.T) {
	retype := func(m *Module) {
		for _, p := range m.Functions[0].Params {
			p.Type = p.TypeVal.String()
		}
		for _, o := range m.Functions[0].Operations {
			if o.TypeVal != nil {
				o.Type = o.TypeVal.String()
			}
		}
	}
	makeF4ViewMod := func(shape, strides, tile []int64, dynamic bool) *Module {
		rank := len(shape)
		if dynamic {
			return viewCopy(rank, true, "")
		}
		m := viewCopy(rank, false, "")
		ops := m.Functions[0].Operations
		tv := ops[1].TypeVal.(*TensorViewType)
		pv := ops[2].TypeVal.(*PartitionViewType)
		tv.ElementType = Float4E2M1
		tv.Shape = shape
		tv.Strides = strides
		pv.TileShape = tile
		m.Functions[0].Params[0].TypeVal = NewTile(nil, NewPointer(Float4E2M1))
		ops[3].TypeVal = NewFunction(nil, []Type{pv.TileType(), Token})
		retype(m)
		return m
	}

	t.Run("valid 4-bit views roundtrip", func(t *testing.T) {
		v135 := BytecodeVersion{Major: 13, Minor: 5}
		cases := []struct {
			name    string
			oddPack bool
			mod     func() *Module
		}{
			{"row major 8x16 tile 1x2", false, func() *Module {
				return makeF4ViewMod([]int64{8, 16}, []int64{16, 1}, []int64{1, 2}, false)
			}},
			{"col major 16x3 tile 2x1", false, func() *Module {
				return makeF4ViewMod([]int64{16, 3}, []int64{1, 16}, []int64{2, 1}, false)
			}},
			{"odd packing view extent row major 16x3 tile 4x2", true, func() *Module {
				return makeF4ViewMod([]int64{16, 3}, []int64{16, 1}, []int64{4, 2}, false)
			}},
			{"odd packing view extent col major 3x16 tile 2x4", true, func() *Module {
				return makeF4ViewMod([]int64{3, 16}, []int64{1, 16}, []int64{2, 4}, false)
			}},
			{"odd packing view extent 1D 3 tile 2", true, func() *Module {
				m := viewCopy(1, false, "")
				ops := m.Functions[0].Operations
				tv := ops[1].TypeVal.(*TensorViewType)
				pv := ops[2].TypeVal.(*PartitionViewType)
				tv.ElementType = Float4E2M1
				tv.Shape = []int64{3}
				tv.Strides = []int64{1}
				pv.TileShape = []int64{2}
				m.Functions[0].Params[0].TypeVal = NewTile(nil, NewPointer(Float4E2M1))
				ops[3].TypeVal = NewFunction(nil, []Type{pv.TileType(), Token})
				retype(m)
				return m
			}},
			{"dynamic dim0 with static even unit-stride dim1", false, func() *Module {
				m := viewCopy(2, true, "")
				ops := m.Functions[0].Operations
				tv := ops[1].TypeVal.(*TensorViewType)
				pv := ops[2].TypeVal.(*PartitionViewType)
				tv.ElementType = Float4E2M1
				tv.Shape = []int64{DynamicDim, 16}
				tv.Strides = []int64{DynamicDim, 1}
				pv.TileShape = []int64{1, 2}
				m.Functions[0].Params[0].TypeVal = NewTile(nil, NewPointer(Float4E2M1))
				ops[3].TypeVal = NewFunction(nil, []Type{pv.TileType(), Token})
				retype(m)
				return m
			}},
			{"1D dynamic shape unit stride", false, func() *Module {
				m := viewCopy(1, true, "")
				ops := m.Functions[0].Operations
				tv := ops[1].TypeVal.(*TensorViewType)
				pv := ops[2].TypeVal.(*PartitionViewType)
				tv.ElementType = Float4E2M1
				tv.Shape = []int64{DynamicDim}
				tv.Strides = []int64{1}
				ops[1].Operands = []string{"%p", "%n"}
				m.Functions[0].Params = []*Param{m.Functions[0].Params[0], m.Functions[0].Params[1], m.Functions[0].Params[3]}
				pv.TileShape = []int64{2}
				m.Functions[0].Params[0].TypeVal = NewTile(nil, NewPointer(Float4E2M1))
				ops[3].TypeVal = NewFunction(nil, []Type{pv.TileType(), Token})
				retype(m)
				return m
			}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				m := tc.mod()
				if tc.oddPack {
					for _, oldVer := range []BytecodeVersion{{Major: 13, Minor: 2}, {Major: 13, Minor: 3}, {Major: 13, Minor: 4}} {
						if _, err := m.EncodeBytecodeVersion(oldVer); !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), "requires bytecode version 13.5") {
							t.Fatalf("EncodeBytecodeVersion(%s) = %v, want ErrUnsupportedASTEncoding mentioning 13.5", oldVer, err)
						}
					}
					if _, err := m.EncodeBytecode(); !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), "requires bytecode version 13.5") {
						t.Fatalf("EncodeBytecode() (13.4 default) = %v, want ErrUnsupportedASTEncoding mentioning 13.5", err)
					}
					data, err := m.EncodeBytecodeVersion(v135)
					if err != nil {
						t.Fatalf("EncodeBytecodeVersion(13.5): %v", err)
					}
					bm, err := DecodeBytecodeBytes(data)
					if err != nil || bm.Functions[0].BodyDecodeError != nil {
						t.Fatalf("decode 13.5: %v, %v", err, bm.Functions[0].BodyDecodeError)
					}
					return
				}
				data, err := m.EncodeBytecode()
				if err != nil {
					t.Fatalf("EncodeBytecode: %v", err)
				}
				bm, err := DecodeBytecodeBytes(data)
				if err != nil || bm.Functions[0].BodyDecodeError != nil {
					t.Fatalf("decode: %v, %v", err, bm.Functions[0].BodyDecodeError)
				}
			})
		}
	})

	t.Run("invalid 4-bit views refused", func(t *testing.T) {
		badViews := []struct {
			name string
			tv   *TensorViewType
			mod  func() *Module
		}{
			{
				name: "0-D view",
				tv:   &TensorViewType{ElementType: Float4E2M1},
			},
			{
				name: "no unit stride 4x16 s=16,2",
				tv:   &TensorViewType{Shape: []int64{4, 16}, Strides: []int64{16, 2}, ElementType: Float4E2M1},
				mod: func() *Module {
					return makeF4ViewMod([]int64{4, 16}, []int64{16, 2}, []int64{2, 2}, false)
				},
			},
			{
				name: "dynamic strides only 4x16 s=?,?",
				tv:   &TensorViewType{Shape: []int64{4, 16}, Strides: []int64{DynamicDim, DynamicDim}, ElementType: Float4E2M1},
				mod: func() *Module {
					m := viewCopy(2, true, "")
					ops := m.Functions[0].Operations
					tv := ops[1].TypeVal.(*TensorViewType)
					pv := ops[2].TypeVal.(*PartitionViewType)
					tv.ElementType = Float4E2M1
					tv.Shape = []int64{4, 16}
					tv.Strides = []int64{DynamicDim, DynamicDim}
					ops[1].Operands = []string{"%p", "%s0", "%s1"}
					m.Functions[0].Params = []*Param{m.Functions[0].Params[0], m.Functions[0].Params[3], m.Functions[0].Params[4]}
					pv.TileShape = []int64{2, 2}
					m.Functions[0].Params[0].TypeVal = NewTile(nil, NewPointer(Float4E2M1))
					ops[3].TypeVal = NewFunction(nil, []Type{pv.TileType(), Token})
					retype(m)
					return m
				},
			},
			{
				name: "no static unit stride 4x? s=4,?",
				tv:   &TensorViewType{Shape: []int64{4, DynamicDim}, Strides: []int64{4, DynamicDim}, ElementType: Float4E2M1},
				mod: func() *Module {
					m := viewCopy(2, true, "")
					ops := m.Functions[0].Operations
					tv := ops[1].TypeVal.(*TensorViewType)
					pv := ops[2].TypeVal.(*PartitionViewType)
					tv.ElementType = Float4E2M1
					tv.Shape = []int64{4, DynamicDim}
					tv.Strides = []int64{4, DynamicDim}
					ops[1].Operands = []string{"%p", "%n", "%s1"}
					m.Functions[0].Params = []*Param{m.Functions[0].Params[0], m.Functions[0].Params[2], m.Functions[0].Params[4]}
					pv.TileShape = []int64{2, 2}
					m.Functions[0].Params[0].TypeVal = NewTile(nil, NewPointer(Float4E2M1))
					ops[3].TypeVal = NewFunction(nil, []Type{pv.TileType(), Token})
					retype(m)
					return m
				},
			},
			{
				name: "multiple static unit strides 16x16 s=1,1",
				tv:   &TensorViewType{Shape: []int64{16, 16}, Strides: []int64{1, 1}, ElementType: Float4E2M1},
				mod: func() *Module {
					return makeF4ViewMod([]int64{16, 16}, []int64{1, 1}, []int64{2, 2}, false)
				},
			},
			{
				name: "multiple static unit strides degenerate 1x16 s=1,1",
				tv:   &TensorViewType{Shape: []int64{1, 16}, Strides: []int64{1, 1}, ElementType: Float4E2M1},
				mod: func() *Module {
					return makeF4ViewMod([]int64{1, 16}, []int64{1, 1}, []int64{2, 2}, false)
				},
			},
			{
				name: "multiple static unit strides 3D 4x1x8 s=8,1,1",
				tv:   &TensorViewType{Shape: []int64{4, 1, 8}, Strides: []int64{8, 1, 1}, ElementType: Float4E2M1},
				mod: func() *Module {
					return makeF4ViewMod([]int64{4, 1, 8}, []int64{8, 1, 1}, []int64{2, 2, 2}, false)
				},
			},
			{
				name: "odd non-unit static stride 4x16 s=1,3",
				tv:   &TensorViewType{Shape: []int64{4, 16}, Strides: []int64{1, 3}, ElementType: Float4E2M1},
				mod: func() *Module {
					return makeF4ViewMod([]int64{4, 16}, []int64{1, 3}, []int64{2, 2}, false)
				},
			},
			{
				name: "odd non-unit static stride 16x4 s=3,1",
				tv:   &TensorViewType{Shape: []int64{16, 4}, Strides: []int64{3, 1}, ElementType: Float4E2M1},
				mod: func() *Module {
					return makeF4ViewMod([]int64{16, 4}, []int64{3, 1}, []int64{2, 2}, false)
				},
			},
		}
		for _, tc := range badViews {
			if err := checkTensorView(tc.tv); err == nil {
				t.Errorf("%s: checkTensorView succeeded, want error", tc.name)
			}
			if tc.mod != nil {
				if _, err := tc.mod().EncodeBytecode(); err == nil {
					t.Errorf("%s: EncodeBytecode succeeded, want error", tc.name)
				}
			}
		}

		// Odd tile element count on partition_view must fail encode.
		mOddTile := makeF4ViewMod([]int64{8, 16}, []int64{16, 1}, []int64{1, 1}, false)
		if _, err := mOddTile.EncodeBytecode(); err == nil {
			t.Errorf("odd 1x1 f4E2M1FN partition tile encoded cleanly, want error")
		}
		// Total tile count is even (2), but the unit-stride packing dimension is odd (1).
		for _, badUnitTile := range []struct {
			name          string
			shape, stride []int64
			tile          []int64
		}{
			{"row-major 2x1 tile over unit dim1", []int64{8, 16}, []int64{16, 1}, []int64{2, 1}},
			{"col-major 1x2 tile over unit dim0", []int64{16, 8}, []int64{1, 16}, []int64{1, 2}},
		} {
			m := makeF4ViewMod(badUnitTile.shape, badUnitTile.stride, badUnitTile.tile, false)
			if _, err := m.EncodeBytecode(); err == nil {
				t.Errorf("%s encoded cleanly, want error", badUnitTile.name)
			}
		}
		svBad := &StridedViewType{
			TileShape:        []int64{2, 1},
			TraversalStrides: []int64{2, 1},
			View:             &TensorViewType{Shape: []int64{8, 16}, Strides: []int64{16, 1}, ElementType: Float4E2M1},
		}
		if err := checkStridedView(svBad); err == nil {
			t.Errorf("strided_view 2x1 over unit-stride dim1 accepted, want error")
		}
		// Special float padding values match vendor verifyPartitionViewLike
		// (Types.cpp:870-887 at cuda-tile v13.5.0).
		for _, pad := range []string{PadNegZero, PadNaN, PadPosInf, PadNegInf} {
			pvPad := &PartitionViewType{
				TileShape: []int64{1, 2},
				Padding:   pad,
				View:      &TensorViewType{Shape: []int64{8, 16}, Strides: []int64{16, 1}, ElementType: Float4E2M1},
			}
			if err := checkPartitionView(pvPad); err != nil {
				t.Errorf("f4E2M1FN partition_view with padding %s: %v", pad, err)
			}
		}
		for _, badTile := range []*TileType{
			NewTile(nil, Float4E2M1),
			NewTile([]int64{3}, Float4E2M1),
			NewTile([]int64{3, 5}, Float4E2M1),
		} {
			if err := checkASTType(badTile); err == nil {
				t.Errorf("checkASTType(%v) succeeded, want error", badTile)
			}
		}
		for _, goodTile := range []*TileType{
			NewTile([]int64{2}, Float4E2M1),
			NewTile([]int64{3, 4}, Float4E2M1),
		} {
			if err := checkASTType(goodTile); err != nil {
				t.Errorf("checkASTType(%v): %v", goodTile, err)
			}
		}
	})

	t.Run("f4 pointer memory ops remain refused", func(t *testing.T) {
		if err := checkMemoryPointer(NewTile([]int64{2}, NewPointer(Float4E2M1))); err == nil {
			t.Errorf("vector ptr<f4E2M1FN> accepted by checkMemoryPointer")
		}
		ptr := NewTile(nil, NewPointer(Float4E2M1))
		idx := NewTile(nil, Int32)
		if err := checkOffset("offset", ptr, []Type{ptr, idx}, nil); err == nil {
			t.Errorf("offset on ptr<f4E2M1FN> accepted")
		}
		loadRes := NewFunction(nil, []Type{NewTile([]int64{2}, Float4E2M1), Token})
		if err := checkMemoryOperands("load_ptr_tko", loadRes, []Type{ptr, Token}, nil); err == nil {
			t.Errorf("load_ptr_tko on ptr<f4E2M1FN> accepted")
		}
		if err := checkMemoryOperands("store_ptr_tko", Token, []Type{ptr, NewTile([]int64{2}, Float4E2M1), Token}, nil); err == nil {
			t.Errorf("store_ptr_tko on ptr<f4E2M1FN> accepted")
		}

		// Pin the full EncodeBytecode path, including offset(scalar ptr<f4E2M1FN>, scalar i64)
		// where checkASTType and checkMemoryPointer both permit the parameter types.
		weak := "{memory_ordering_semantics = weak}"
		ptrVec := NewTile([]int64{2}, NewPointer(Float4E2M1))
		idx64 := NewTile(nil, Int64)
		f4Vec := NewTile([]int64{2}, Float4E2M1)
		f4Scalar := NewTile(nil, Float4E2M1)
		loadScalarRes := NewFunction(nil, []Type{f4Scalar, Token})
		refusedMods := []struct {
			name string
			mod  *Module
			want string
		}{
			{
				name: "offset scalar ptr<f4E2M1FN> with i64",
				mod: &Module{Name: "m", Functions: []*Function{{
					Name:    "k",
					Returns: []string{ptr.String()},
					Params:  []*Param{{Name: "%p", TypeVal: ptr, Type: ptr.String()}, {Name: "%idx", TypeVal: idx64, Type: idx64.String()}},
					Operations: []*Operation{
						{OpCode: "cuda_tile.offset", Results: []string{"%r"}, Operands: []string{"%p", "%idx"}, TypeVal: ptr, Type: ptr.String()},
						{OpCode: "cuda_tile.return", Operands: []string{"%r"}},
					},
				}}},
				want: "memory pointer pointee",
			},
			{
				name: "load_ptr_tko scalar ptr<f4E2M1FN> scalar result",
				mod: &Module{Name: "m", Functions: []*Function{{
					Name:   "k",
					Entry:  true,
					Params: []*Param{{Name: "%p", TypeVal: ptr, Type: ptr.String()}},
					Operations: []*Operation{
						{OpCode: "cuda_tile.make_token", Results: []string{"%tok"}, TypeVal: Token, Type: Token.String()},
						{OpCode: "cuda_tile.load_ptr_tko", Results: []string{"%x", "%t1"}, Operands: []string{"%p", "%tok"}, Attributes: weak, TypeVal: loadScalarRes, Type: loadScalarRes.String()},
						{OpCode: "cuda_tile.return"},
					},
				}}},
				want: "even number of elements",
			},
			{
				name: "load_ptr_tko scalar ptr<f4E2M1FN> vec result",
				mod: &Module{Name: "m", Functions: []*Function{{
					Name:   "k",
					Entry:  true,
					Params: []*Param{{Name: "%p", TypeVal: ptr, Type: ptr.String()}},
					Operations: []*Operation{
						{OpCode: "cuda_tile.make_token", Results: []string{"%tok"}, TypeVal: Token, Type: Token.String()},
						{OpCode: "cuda_tile.load_ptr_tko", Results: []string{"%x", "%t1"}, Operands: []string{"%p", "%tok"}, Attributes: weak, TypeVal: loadRes, Type: loadRes.String()},
						{OpCode: "cuda_tile.return"},
					},
				}}},
				want: "load results must be",
			},
			{
				name: "load_ptr_tko vector ptr<f4E2M1FN>",
				mod: &Module{Name: "m", Functions: []*Function{{
					Name:   "k",
					Entry:  true,
					Params: []*Param{{Name: "%p", TypeVal: ptrVec, Type: ptrVec.String()}},
					Operations: []*Operation{
						{OpCode: "cuda_tile.make_token", Results: []string{"%tok"}, TypeVal: Token, Type: Token.String()},
						{OpCode: "cuda_tile.load_ptr_tko", Results: []string{"%x", "%t1"}, Operands: []string{"%p", "%tok"}, Attributes: weak, TypeVal: loadRes, Type: loadRes.String()},
						{OpCode: "cuda_tile.return"},
					},
				}}},
				want: "scalar f4E2M1FN",
			},
			{
				name: "store_ptr_tko scalar ptr<f4E2M1FN>",
				mod: &Module{Name: "m", Functions: []*Function{{
					Name:   "k",
					Entry:  true,
					Params: []*Param{{Name: "%p", TypeVal: ptr, Type: ptr.String()}, {Name: "%v", TypeVal: f4Vec, Type: f4Vec.String()}},
					Operations: []*Operation{
						{OpCode: "cuda_tile.make_token", Results: []string{"%tok"}, TypeVal: Token, Type: Token.String()},
						{OpCode: "cuda_tile.store_ptr_tko", Results: []string{"%t1"}, Operands: []string{"%p", "%v", "%tok"}, Attributes: weak, TypeVal: Token, Type: Token.String()},
						{OpCode: "cuda_tile.return"},
					},
				}}},
				want: "store value shape/type mismatch",
			},
			{
				name: "store_ptr_tko vector ptr<f4E2M1FN>",
				mod: &Module{Name: "m", Functions: []*Function{{
					Name:   "k",
					Entry:  true,
					Params: []*Param{{Name: "%p", TypeVal: ptrVec, Type: ptrVec.String()}, {Name: "%v", TypeVal: f4Vec, Type: f4Vec.String()}},
					Operations: []*Operation{
						{OpCode: "cuda_tile.make_token", Results: []string{"%tok"}, TypeVal: Token, Type: Token.String()},
						{OpCode: "cuda_tile.store_ptr_tko", Results: []string{"%t1"}, Operands: []string{"%p", "%v", "%tok"}, Attributes: weak, TypeVal: Token, Type: Token.String()},
						{OpCode: "cuda_tile.return"},
					},
				}}},
				want: "scalar f4E2M1FN",
			},
		}
		for _, tc := range refusedMods {
			data, err := tc.mod.EncodeBytecode()
			if data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) {
				t.Errorf("%s: EncodeBytecode = (%x, %v); want ErrUnsupportedASTEncoding", tc.name, data, err)
			}
			if tc.want != "" && err != nil && !strings.Contains(err.Error(), tc.want) {
				t.Errorf("%s: err %q does not mention %q", tc.name, err, tc.want)
			}
		}
	})
}

func TestASTBytecodeInt8NotCapturedByF4(t *testing.T) {
	if err := checkASTType(NewTile([]int64{3}, Int8)); err != nil {
		t.Fatalf("checkASTType(tile<3xi8>) failed: %v", err)
	}

	assertRoundTrip := func(name string, m *Module) {
		t.Helper()
		data, err := m.EncodeBytecode()
		if err != nil {
			t.Fatalf("%s: EncodeBytecode: %v", name, err)
		}
		bm, err := DecodeBytecodeBytes(data)
		if err != nil || bm.Functions[0].BodyDecodeError != nil {
			t.Fatalf("%s: DecodeBytecodeBytes: err=%v body=%v", name, err, bm.Functions[0].BodyDecodeError)
		}
	}

	i32 := NewTile(nil, Int32)
	views := []struct {
		name  string
		shape []int64
		str   []int64
		tile  []int64
	}{
		{"odd unit-stride extent [16,3]", []int64{16, 3}, []int64{16, 1}, []int64{4, 1}},
		{"odd non-unit stride [4,16] s=[1,3]", []int64{4, 16}, []int64{1, 3}, []int64{2, 4}},
		{"even non-unit stride [4,16] s=[16,2]", []int64{4, 16}, []int64{16, 2}, []int64{2, 4}},
		{"odd tile [1,1]", []int64{8, 16}, []int64{16, 1}, []int64{1, 1}},
	}
	for _, v := range views {
		tv := &TensorViewType{Shape: v.shape, Strides: v.str, ElementType: Int8}
		pv := &PartitionViewType{TileShape: v.tile, View: tv}
		assertRoundTrip("partition/"+v.name, accessCopy("make_partition_view", tv, pv, []Type{i32, i32}))

		sv := &StridedViewType{TileShape: v.tile, TraversalStrides: []int64{1, 1}, View: tv}
		assertRoundTrip("strided/"+v.name, accessCopy("make_strided_view", tv, sv, []Type{i32, i32}))

		gv := &GatherScatterViewType{TileShape: v.tile, View: tv, SparseDim: 0}
		assertRoundTrip("gather/"+v.name, accessCopy("make_gather_scatter_view", tv, gv, []Type{NewTile([]int64{v.tile[0]}, Int32), i32}))
	}

	// select on tile<4xi8>
	cond := NewTile([]int64{4}, Int1)
	i8x4 := NewTile([]int64{4}, Int8)
	assertRoundTrip("select/tile<4xi8>", &Module{Name: "m", Functions: []*Function{{
		Name:    "k",
		Returns: []string{i8x4.String()},
		Params: []*Param{
			{Name: "%c", TypeVal: cond, Type: cond.String()},
			{Name: "%a", TypeVal: i8x4, Type: i8x4.String()},
			{Name: "%b", TypeVal: i8x4, Type: i8x4.String()},
		},
		Operations: []*Operation{
			{OpCode: "cuda_tile.select", Results: []string{"%r"}, Operands: []string{"%c", "%a", "%b"}, TypeVal: i8x4, Type: i8x4.String()},
			{OpCode: "cuda_tile.return", Operands: []string{"%r"}},
		},
	}}})

	// offset / load_ptr_tko / store_ptr_tko on ptr<i8>
	weak := "{memory_ordering_semantics = weak}"
	ptrScalar := NewTile(nil, NewPointer(Int8))
	idxScalar := NewTile(nil, Int64)
	i8Scalar := NewTile(nil, Int8)
	assertRoundTrip("ptr/scalar_i8", &Module{Name: "m", Functions: []*Function{{
		Name:  "k",
		Entry: true,
		Params: []*Param{
			{Name: "%p", TypeVal: ptrScalar, Type: ptrScalar.String()},
			{Name: "%i", TypeVal: idxScalar, Type: idxScalar.String()},
		},
		Operations: []*Operation{
			{OpCode: "cuda_tile.make_token", Results: []string{"%tok"}, TypeVal: Token, Type: Token.String()},
			{OpCode: "cuda_tile.offset", Results: []string{"%q"}, Operands: []string{"%p", "%i"}, TypeVal: ptrScalar, Type: ptrScalar.String()},
			{OpCode: "cuda_tile.load_ptr_tko", Results: []string{"%x", "%t1"}, Operands: []string{"%q", "%tok"}, Attributes: weak, TypeVal: NewFunction(nil, []Type{i8Scalar, Token}), Type: NewFunction(nil, []Type{i8Scalar, Token}).String()},
			{OpCode: "cuda_tile.store_ptr_tko", Results: []string{"%t2"}, Operands: []string{"%q", "%x", "%t1"}, Attributes: weak, TypeVal: Token, Type: Token.String()},
			{OpCode: "cuda_tile.return"},
		},
	}}})

	ptrVec := NewTile([]int64{4}, NewPointer(Int8))
	idxVec := NewTile([]int64{4}, Int64)
	assertRoundTrip("ptr/vec4_i8", &Module{Name: "m", Functions: []*Function{{
		Name:  "k",
		Entry: true,
		Params: []*Param{
			{Name: "%p", TypeVal: ptrVec, Type: ptrVec.String()},
			{Name: "%i", TypeVal: idxVec, Type: idxVec.String()},
		},
		Operations: []*Operation{
			{OpCode: "cuda_tile.make_token", Results: []string{"%tok"}, TypeVal: Token, Type: Token.String()},
			{OpCode: "cuda_tile.offset", Results: []string{"%q"}, Operands: []string{"%p", "%i"}, TypeVal: ptrVec, Type: ptrVec.String()},
			{OpCode: "cuda_tile.load_ptr_tko", Results: []string{"%x", "%t1"}, Operands: []string{"%q", "%tok"}, Attributes: weak, TypeVal: NewFunction(nil, []Type{i8x4, Token}), Type: NewFunction(nil, []Type{i8x4, Token}).String()},
			{OpCode: "cuda_tile.store_ptr_tko", Results: []string{"%t2"}, Operands: []string{"%q", "%x", "%t1"}, Attributes: weak, TypeVal: Token, Type: Token.String()},
			{OpCode: "cuda_tile.return"},
		},
	}}})
}

func TestViewOptimizationHintsRoundTrip(t *testing.T) {
	tests := []struct {
		name      string
		loadAttr  string
		storeAttr string
		wantLoad  string
		wantStore string
	}{
		{
			name:      "empty_braces",
			loadAttr:  "{memory_ordering_semantics = weak, optimization_hints = <{}>}",
			storeAttr: "{memory_ordering_semantics = weak, optimization_hints = <{}>}",
			wantLoad:  "{memory_ordering_semantics = weak, optimization_hints = <>}",
			wantStore: "{memory_ordering_semantics = weak, optimization_hints = <>}",
		},
		{
			name:      "sm_103_load_hints",
			loadAttr:  "{memory_ordering_semantics = weak, optimization_hints = <sm_103 = {latency = 4, allow_tma = true}>}",
			storeAttr: "{memory_ordering_semantics = weak}",
			wantLoad:  "{memory_ordering_semantics = weak, optimization_hints = <sm_103 = {allow_tma = true, latency = 4}>}",
			wantStore: "{memory_ordering_semantics = weak}",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := viewCopy(2, false, PadZero)
			ops := m.Functions[0].Operations
			ops[3].Attributes = tt.loadAttr
			ops[4].Attributes = tt.storeAttr

			if err := m.CheckOpTable(); err != nil {
				t.Fatalf("CheckOpTable: %v", err)
			}
			bc, err := m.EncodeBytecode()
			if err != nil {
				t.Fatalf("EncodeBytecode: %v", err)
			}
			bm, err := DecodeBytecodeBytes(bc)
			if err != nil {
				t.Fatalf("DecodeBytecodeBytes: %v", err)
			}
			if bm.Functions[0].BodyDecodeError != nil {
				t.Fatalf("BodyDecodeError: %v", bm.Functions[0].BodyDecodeError)
			}
			dec := bm.ToModule()
			if dec == nil {
				t.Fatal("ToModule returned nil")
			}
			if got := dec.Functions[0].Operations[3].Attributes; got != tt.wantLoad {
				t.Fatalf("decoded load attrs = %q, want %q", got, tt.wantLoad)
			}
			if got := dec.Functions[0].Operations[4].Attributes; got != tt.wantStore {
				t.Fatalf("decoded store attrs = %q, want %q", got, tt.wantStore)
			}
			bc2, err := dec.EncodeBytecode()
			if err != nil {
				t.Fatalf("re-encode: %v", err)
			}
			if !bytes.Equal(bc, bc2) {
				t.Fatal("re-encoded bytecode differs")
			}
			reparsed, err := ParseString(dec.String())
			if err != nil {
				t.Fatalf("ParseString: %v", err)
			}
			bc3, err := reparsed.EncodeBytecode()
			if err != nil {
				t.Fatalf("re-encode reparsed: %v", err)
			}
			if !bytes.Equal(bc, bc3) {
				t.Fatal("re-parsed bytecode differs")
			}
		})
	}
}

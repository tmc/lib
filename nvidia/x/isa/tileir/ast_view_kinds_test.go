package tileir

import (
	"bytes"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
)

// since133 is the first bytecode version with strided and gather/scatter
// views.
var since133 = BytecodeVersion{Major: 13, Minor: 3}

// accessCopy returns a kernel that loads one tile through view, a view
// of tv made by makeOp, and stores it back through it. Its parameters are
// the base pointer of tv, whose extents are all static, and one index
// operand of each type in index.
func accessCopy(makeOp string, tv *TensorViewType, view Type, index []Type) *Module {
	tile := view.(interface{ TileType() *TileType }).TileType()
	params := []*Param{{Name: "%p", TypeVal: NewTile(nil, NewPointer(tv.ElementType))}}
	var names []string
	for i, t := range index {
		name := fmt.Sprintf("%%i%d", i)
		names = append(names, name)
		params = append(params, &Param{Name: name, TypeVal: t})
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
		op("make_tensor_view", tv, "", []string{"%tv"}, "%p"),
		op(makeOp, view, "", []string{"%view"}, "%tv"),
		op("load_view_tko", NewFunction(nil, []Type{tile, Token}), weak, []string{"%x", "%t1"},
			append(append([]string{"%view"}, names...), "%tok")...),
		op("store_view_tko", Token, weak, []string{"%t2"},
			append(append([]string{"%x", "%view"}, names...), "%t1")...),
		{OpCode: "cuda_tile.return"},
	}
	return &Module{Name: "m", Functions: []*Function{{Name: "k", Entry: true, Params: params, Operations: ops}}}
}

// stridedCopy returns accessCopy of a strided view of an 8x16 f32 array.
func stridedCopy(tile, steps []int64, padding string) *Module {
	tv := &TensorViewType{Shape: []int64{8, 16}, Strides: []int64{16, 1}, ElementType: Float32}
	view := &StridedViewType{TileShape: tile, TraversalStrides: steps, View: tv, Padding: padding}
	return accessCopy("make_strided_view", tv, view, []Type{NewTile(nil, Int32), NewTile(nil, Int32)})
}

// gatherCopy returns accessCopy of a gather/scatter view of an 8x16 f32
// array whose sparse dimension is sparse, with a 4x8 tile.
func gatherCopy(sparse int, padding string) *Module {
	tv := &TensorViewType{Shape: []int64{8, 16}, Strides: []int64{16, 1}, ElementType: Float32}
	view := &GatherScatterViewType{TileShape: []int64{4, 8}, View: tv, SparseDim: sparse, Padding: padding}
	index := []Type{NewTile(nil, Int32), NewTile(nil, Int32)}
	index[sparse] = NewTile([]int64{view.TileShape[sparse]}, Int32)
	return accessCopy("make_gather_scatter_view", tv, view, index)
}

// TestStridedViewTypeBytes pins the type table entries of the strided and
// gather/scatter views to the bytes the reference encoder writes
// (_bytecode/type.py:168-195), worked out by hand from its source.
func TestStridedViewTypeBytes(t *testing.T) {
	tv := &TensorViewType{Shape: []int64{DynamicDim, DynamicDim}, Strides: []int64{DynamicDim, 1}, ElementType: Float32}
	pool := []Type{Int32, Float32, tv}
	tests := []struct {
		name string
		typ  Type
		want []byte
	}{
		{
			// tag 21, padding present, tile [4, 2], traversal strides
			// [3, 1], tensor view type 2, dim_map [0, 1], padding zero.
			name: "strided_view zero",
			typ:  &StridedViewType{TileShape: []int64{4, 2}, TraversalStrides: []int64{3, 1}, View: tv, Padding: PadZero},
			want: slices.Concat([]byte{21, 1}, le32(4, 2), le32(3, 1), []byte{2}, le32(0, 1), []byte{0}),
		},
		{
			name: "strided_view no padding",
			typ:  &StridedViewType{TileShape: []int64{4, 2}, TraversalStrides: []int64{4, 2}, View: tv},
			want: slices.Concat([]byte{21, 0}, le32(4, 2), le32(4, 2), []byte{2}, le32(0, 1)),
		},
		{
			name: "strided_view neg_inf",
			typ:  &StridedViewType{TileShape: []int64{8}, TraversalStrides: []int64{5}, View: &TensorViewType{Shape: []int64{16}, Strides: []int64{1}, ElementType: Float32}, Padding: PadNegInf},
			want: slices.Concat([]byte{21, 1}, le32(8), le32(5), []byte{3}, le32(0), []byte{4}),
		},
		{
			// tag 20, padding present, tile [4, 2], tensor view type 2,
			// sparse dimension 1, padding nan.
			name: "gather_scatter_view nan",
			typ:  &GatherScatterViewType{TileShape: []int64{4, 2}, View: tv, SparseDim: 1, Padding: PadNaN},
			want: slices.Concat([]byte{20, 1}, le32(4, 2), []byte{2, 1, 2}),
		},
		{
			name: "gather_scatter_view no padding",
			typ:  &GatherScatterViewType{TileShape: []int64{4, 2}, View: tv},
			want: slices.Concat([]byte{20, 0}, le32(4, 2), []byte{2, 0}),
		},
	}
	// The third pool entry of the 1-D case is its tensor view.
	oneD := pool
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pool := oneD
			if v, ok := tt.typ.(*StridedViewType); ok && len(v.TileShape) == 1 {
				pool = []Type{Int32, Float32, tv, v.View}
			}
			got := encodeSingleType(tt.typ, pool, BytecodeVersion{Major: 13, Minor: 4})
			if !bytes.Equal(got, tt.want) {
				t.Fatalf("encodeSingleType(%s) =\n% x, want\n% x", tt.typ, got, tt.want)
			}
			back, err := decodeASTPoolType(uint64(got[0]), got[1:], pool, since133)
			if err != nil || !typeEqual(back, tt.typ) || back.String() != tt.typ.String() {
				t.Fatalf("decodeASTPoolType = %v, %v, want %s", back, err, tt.typ)
			}
			if lenient := decodeType(uint64(got[0]), got[1:], pool, since133); !typeEqual(lenient, tt.typ) {
				t.Fatalf("decodeType = %v, want %s", lenient, tt.typ)
			}
		})
	}
}

// TestStridedViewTypeMalformed checks that the decoders refuse type table
// entries that are cut short, run on, name a type that is not a tensor
// view or hold an optional parameter that is not defined.
func TestStridedViewTypeMalformed(t *testing.T) {
	tv := &TensorViewType{Shape: []int64{8}, Strides: []int64{1}, ElementType: Float32}
	pool := []Type{Float32, tv}
	for _, typ := range []Type{
		&StridedViewType{TileShape: []int64{4}, TraversalStrides: []int64{2}, View: tv, Padding: PadZero},
		&GatherScatterViewType{TileShape: []int64{4}, View: tv, Padding: PadZero},
	} {
		good := encodeSingleType(typ, pool, since133)
		tests := []struct {
			name   string
			mutate func([]byte) []byte
		}{
			{"truncated", func(b []byte) []byte { return b[:len(b)-1] }},
			{"trailing", func(b []byte) []byte { return append(b, 0) }},
			{"unknown flag", func(b []byte) []byte { b[1] = 3; return b }},
			{"padding out of range", func(b []byte) []byte { b[len(b)-1] = 5; return b }},
			{"huge tile rank", func(b []byte) []byte { b[2] = 0x7f; return b }},
		}
		for _, tt := range tests {
			t.Run(fmt.Sprintf("%s/%s", typ.Kind(), tt.name), func(t *testing.T) {
				b := tt.mutate(bytes.Clone(good))
				if got, err := decodeASTPoolType(uint64(b[0]), b[1:], pool, since133); err == nil {
					t.Fatalf("decoded % x as %s", b, got)
				}
			})
		}
		// The tensor view is entry 1 of the pool.
		for name, pool := range map[string][]Type{
			"view is not a tensor view": {Float32, Float32},
			"view out of pool":          {Float32},
		} {
			t.Run(fmt.Sprintf("%s/%s", typ.Kind(), name), func(t *testing.T) {
				if got, err := decodeASTPoolType(uint64(good[0]), good[1:], pool, since133); err == nil {
					t.Fatalf("decoded % x as %s", good, got)
				}
			})
		}
	}
}

func TestStridedViewTypeText(t *testing.T) {
	tv := &TensorViewType{Shape: []int64{64, 16}, Strides: []int64{16, 1}, ElementType: Float32}
	tests := []struct {
		typ  Type
		text string
	}{
		{&StridedViewType{TileShape: []int64{4, 2}, TraversalStrides: []int64{4, 3}, View: tv},
			"!cuda_tile.strided_view<tile=(4x2), traversal_strides=[4,3], tensor_view<64x16xf32, strides=[16,1]>>"},
		{&StridedViewType{TileShape: []int64{1, 4}, TraversalStrides: []int64{1, 4}, View: tv, Padding: PadNaN},
			"!cuda_tile.strided_view<tile=(1x4), traversal_strides=[1,4], padding_value = nan, tensor_view<64x16xf32, strides=[16,1]>>"},
		{&StridedViewType{TileShape: []int64{4, 2}, TraversalStrides: []int64{4, 3}, View: tv, DimMap: []int32{1, 0}},
			"!cuda_tile.strided_view<tile=(4x2), traversal_strides=[4,3], tensor_view<64x16xf32, strides=[16,1]>, dim_map=[1, 0]>"},
		{&GatherScatterViewType{TileShape: []int64{4, 4}, View: tv},
			"!cuda_tile.gather_scatter_view<tile=(4x4), tensor_view<64x16xf32, strides=[16,1]>, sparse_dim=0>"},
		{&GatherScatterViewType{TileShape: []int64{8, 16}, View: tv, SparseDim: 1, Padding: PadZero},
			"!cuda_tile.gather_scatter_view<tile=(8x16), padding_value = zero, tensor_view<64x16xf32, strides=[16,1]>, sparse_dim=1>"},
	}
	for _, tt := range tests {
		if got := tt.typ.String(); got != tt.text {
			t.Errorf("String() = %s, want %s", got, tt.text)
		}
		got, err := ParseType(strings.TrimPrefix(tt.text, "!cuda_tile."))
		if err != nil || !typeEqual(got, tt.typ) || got.String() != tt.text {
			t.Errorf("ParseType(%s) = %v, %v", tt.text, got, err)
		}
	}
	// The vendor's spellings: spaces in the lists and an explicit identity
	// dim_map.
	got, err := ParseType("strided_view<tile=(4x2), traversal_strides=[4, 3], tensor_view<64x16xf32, strides=[16, 1]>, dim_map=[0, 1]>")
	if want := tests[0].text; err != nil || got.String() != want {
		t.Errorf("ParseType = %v, %v, want %s", got, err, want)
	}
	for _, text := range []string{
		"strided_view<tile=(4), tensor_view<4xf32, strides=[1]>>",
		"strided_view<tile=(4), traversal_strides=[x], tensor_view<4xf32, strides=[1]>>",
		"strided_view<tile=(4), traversal_strides=[1], padding_value = one, tensor_view<4xf32, strides=[1]>>",
		"strided_view<tile=(4), traversal_strides=[1]>",
		"strided_view<tile=(4), traversal_strides=[1], tensor_view<4xf32, strides=[1]>, sparse_dim=0>",
		"gather_scatter_view<tile=(4), tensor_view<4xf32, strides=[1]>>",
		"gather_scatter_view<tile=(4), tensor_view<4xf32, strides=[1]>, sparse_dim=-1>",
		"gather_scatter_view<tile=(4), tensor_view<4xf32, strides=[1]>, sparse_dim=x>",
		"gather_scatter_view<tile=(4), tensor_view<4xf32, strides=[1]>, sparse_dim=0, dim_map=[0]>",
		"gather_scatter_view<sparse_dim=0>",
	} {
		if got, err := ParseType(text); err == nil {
			t.Errorf("ParseType(%s) = %s, want an error", text, got)
		}
	}
}

// TestTypeEqualStridedViews checks that typeEqual tells apart views that
// differ in any one field.
func TestTypeEqualStridedViews(t *testing.T) {
	tv := func() *TensorViewType {
		return &TensorViewType{Shape: []int64{8, 4}, Strides: []int64{4, 1}, ElementType: Float32}
	}
	sv := func() *StridedViewType {
		return &StridedViewType{TileShape: []int64{4, 2}, TraversalStrides: []int64{4, 2}, View: tv(), Padding: PadZero}
	}
	gv := func() *GatherScatterViewType {
		return &GatherScatterViewType{TileShape: []int64{4, 2}, View: tv(), Padding: PadZero}
	}
	if !typeEqual(sv(), sv()) || !typeEqual(gv(), gv()) {
		t.Fatal("equal views compare unequal")
	}
	if typeEqual(sv(), gv()) || typeEqual(gv(), &PartitionViewType{TileShape: []int64{4, 2}, View: tv(), Padding: PadZero}) {
		t.Error("views of different kinds compare equal")
	}
	for name, mutate := range map[string]func(*StridedViewType){
		"tile":    func(v *StridedViewType) { v.TileShape[0] = 2 },
		"strides": func(v *StridedViewType) { v.TraversalStrides[1] = 3 },
		"padding": func(v *StridedViewType) { v.Padding = "" },
		"dim_map": func(v *StridedViewType) { v.DimMap = []int32{1, 0} },
		"tensor":  func(v *StridedViewType) { v.View.Strides[0] = 8 },
	} {
		v := sv()
		mutate(v)
		if typeEqual(sv(), v) {
			t.Errorf("strided views that differ in %s compare equal", name)
		}
	}
	for name, mutate := range map[string]func(*GatherScatterViewType){
		"tile":    func(v *GatherScatterViewType) { v.TileShape[0] = 2 },
		"sparse":  func(v *GatherScatterViewType) { v.SparseDim = 1 },
		"padding": func(v *GatherScatterViewType) { v.Padding = "" },
		"tensor":  func(v *GatherScatterViewType) { v.View.Shape[0] = 4 },
	} {
		v := gv()
		mutate(v)
		if typeEqual(gv(), v) {
			t.Errorf("gather/scatter views that differ in %s compare equal", name)
		}
	}
	var pool []Type
	a, b := sv(), sv()
	b.TraversalStrides[0] = 2
	if registerType(&pool, a) == registerType(&pool, b) {
		t.Error("views with different traversal strides share a type table entry")
	}
}

// TestGatherScatterBodyBytes pins the body of a function that gathers and
// scatters a tile to the bytes the reference encoder writes
// (_bytecode/encodings.py:1231 for make_gather_scatter_view, and the
// load and store of TestViewBodyBytes), worked out by hand from its
// source.
//
// The values are %p 0, %i0 1, %i1 2, %tok 3, %tv 4, %view 5, %x 6, %t1 7.
// The types are f32 0, ptr 1, tile<ptr> 2, i32 3, tile<4xi32> 4,
// tile<i32> 5, the signature 6, token 7, the tensor view 8, the view 9
// and tile<4x8xf32> 10.
func TestGatherScatterBodyBytes(t *testing.T) {
	for _, version := range astVersions {
		if !versionAtLeast(version, since133) {
			continue
		}
		inbounds := versionAtLeast(version, BytecodeVersion{Major: 13, Minor: 4})
		field := func(elems ...byte) []byte {
			if !inbounds {
				return nil
			}
			return append([]byte{byte(len(elems))}, elems...)
		}
		bm, err := gatherCopy(0, PadNaN).ToBytecodeVersion(version)
		if err != nil {
			t.Fatalf("%s: %v", version, err)
		}
		want := slices.Concat(
			// make_token: opcode, result type.
			[]byte{0x44, 7},
			// make_tensor_view: opcode 67, one result type, the base, no
			// dynamic shape operands, no dynamic stride operands.
			[]byte{0x43, 1, 8, 0, 0, 0},
			// make_gather_scatter_view: opcode 115, result type, tensor
			// view.
			[]byte{0x73, 9, 4},
			// load_view_tko: opcode 62, two result types, flags with the
			// token bit, weak, inbounds, the view, two indices, the token.
			[]byte{0x3e, 2, 10, 7, 4, 0}, field(0, 0), []byte{5, 2, 1, 2, 3},
			// store_view_tko: opcode 102, one result type, flags with the
			// token bit, weak, inbounds, the tile, the view, two indices,
			// the token.
			[]byte{0x66, 1, 7, 4, 0}, field(0, 0), []byte{6, 5, 2, 1, 2, 7},
			// return: opcode, no results, no operands.
			[]byte{0x5c, 0, 0},
		)
		if got := bm.Functions[0].BodyBytes; !bytes.Equal(got, want) {
			t.Fatalf("%s body =\n% x, want\n% x", version, got, want)
		}
		wantTypes := []string{
			"f32", "!cuda_tile.ptr<f32>", "!cuda_tile.tile<ptr<f32>>", "i32", "!cuda_tile.tile<4xi32>", "!cuda_tile.tile<i32>", "",
			"!cuda_tile.token", "!cuda_tile.tensor_view<8x16xf32, strides=[16,1]>",
			"!cuda_tile.gather_scatter_view<tile=(4x8), padding_value = nan, tensor_view<8x16xf32, strides=[16,1]>, sparse_dim=0>",
			"!cuda_tile.tile<4x8xf32>",
		}
		if len(bm.Types) != len(wantTypes) {
			t.Fatalf("%d types, want %d: %v", len(bm.Types), len(wantTypes), bm.Types)
		}
		for i, want := range wantTypes {
			if got := strings.ReplaceAll(bm.Types[i].String(), "!cuda_tile.tile<!cuda_tile.ptr<f32>>", "!cuda_tile.tile<ptr<f32>>"); want != "" && got != want {
				t.Errorf("%s: type %d = %s, want %s", version, i, got, want)
			}
		}
	}
}

// TestStridedBodyBytes is TestGatherScatterBodyBytes for a strided view
// (_bytecode/encodings.py:1261).
//
// The values are %p 0, %i0 1, %i1 2, %tok 3, %tv 4, %view 5, %x 6, %t1 7.
// The types are f32 0, ptr 1, tile<ptr> 2, i32 3, tile<i32> 4, the
// signature 5, token 6, the tensor view 7, the view 8 and tile<4x2xf32> 9.
func TestStridedBodyBytes(t *testing.T) {
	for _, version := range astVersions {
		if !versionAtLeast(version, since133) {
			continue
		}
		inbounds := versionAtLeast(version, BytecodeVersion{Major: 13, Minor: 4})
		field := func(elems ...byte) []byte {
			if !inbounds {
				return nil
			}
			return append([]byte{byte(len(elems))}, elems...)
		}
		bm, err := stridedCopy([]int64{4, 2}, []int64{4, 3}, "").ToBytecodeVersion(version)
		if err != nil {
			t.Fatalf("%s: %v", version, err)
		}
		want := slices.Concat(
			[]byte{0x44, 6},
			[]byte{0x43, 1, 7, 0, 0, 0},
			// make_strided_view: opcode 116, result type, tensor view.
			[]byte{0x74, 8, 4},
			[]byte{0x3e, 2, 9, 6, 4, 0}, field(0, 0), []byte{5, 2, 1, 2, 3},
			[]byte{0x66, 1, 6, 4, 0}, field(0, 0), []byte{6, 5, 2, 1, 2, 7},
			[]byte{0x5c, 0, 0},
		)
		if got := bm.Functions[0].BodyBytes; !bytes.Equal(got, want) {
			t.Fatalf("%s body =\n% x, want\n% x", version, got, want)
		}
		wantType := "!cuda_tile.strided_view<tile=(4x2), traversal_strides=[4,3], tensor_view<8x16xf32, strides=[16,1]>>"
		if got := bm.Types[8].String(); got != wantType {
			t.Errorf("%s: type 8 = %s, want %s", version, got, wantType)
		}
	}
}

// TestStridedViewRoundTrip checks that a kernel through each new view
// survives encoding and decoding as TestViewRoundTrip checks the
// partition views do.
func TestStridedViewRoundTrip(t *testing.T) {
	kernels := map[string]func() *Module{
		"strided":              func() *Module { return stridedCopy([]int64{4, 2}, []int64{4, 3}, "") },
		"strided overlap":      func() *Module { return stridedCopy([]int64{4, 8}, []int64{1, 2}, PadZero) },
		"strided gap nan":      func() *Module { return stridedCopy([]int64{2, 2}, []int64{5, 7}, PadNaN) },
		"gather rows":          func() *Module { return gatherCopy(0, "") },
		"gather columns":       func() *Module { return gatherCopy(1, PadZero) },
		"gather columns -inf":  func() *Module { return gatherCopy(1, PadNegInf) },
		"gather rows positive": func() *Module { return gatherCopy(0, PadPosInf) },
	}
	for _, version := range astVersions {
		for name, build := range kernels {
			t.Run(fmt.Sprintf("%s/%s", version, name), func(t *testing.T) {
				m := build()
				data, err := m.EncodeBytecodeVersion(version)
				if !versionAtLeast(version, since133) {
					if !errors.Is(err, ErrUnsupportedASTEncoding) {
						t.Fatalf("encodes at %s: %v", version, err)
					}
					return
				}
				if err != nil {
					t.Fatal(err)
				}
				bm, err := DecodeBytecodeBytes(data)
				if err != nil {
					t.Fatalf("decode: %v", err)
				}
				if err := bm.Functions[0].BodyDecodeError; err != nil {
					t.Fatalf("decode body: %v", err)
				}
				got, want := bm.Functions[0].Operations, m.Functions[0].Operations
				if len(got) != len(want) {
					t.Fatalf("%d operations, want %d", len(got), len(want))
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
						t.Errorf("operation %d = %s, want %s", i, got[i].fields(), op.fields())
					}
				}
				again, err := bm.ToModule().EncodeBytecodeVersion(version)
				if err != nil || !bytes.Equal(data, again) {
					t.Fatalf("decoded module encodes differently: %v", err)
				}
			})
		}
	}
}

// TestStridedViewRefused names what the encoder refuses of the strided
// and gather/scatter views and of the accesses through them.
func TestStridedViewRefused(t *testing.T) {
	op := func(m *Module, i int) *Operation { return m.Functions[0].Operations[i] }
	sv := func(m *Module) *StridedViewType { return op(m, 2).TypeVal.(*StridedViewType) }
	gv := func(m *Module) *GatherScatterViewType { return op(m, 2).TypeVal.(*GatherScatterViewType) }
	// retype makes the text of every type agree with its value again.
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
	strided := func() *Module { return stridedCopy([]int64{4, 2}, []int64{4, 3}, "") }
	gather := func() *Module { return gatherCopy(0, "") }
	tests := []struct {
		name   string
		build  func() *Module
		mutate func(m *Module)
		want   string
	}{
		{"zero traversal stride", strided, func(m *Module) { sv(m).TraversalStrides[1] = 0 }, "traversal strides must be positive"},
		{"negative traversal stride", strided, func(m *Module) { sv(m).TraversalStrides[0] = -1 }, "traversal strides must be positive"},
		{"huge traversal stride", strided, func(m *Module) { sv(m).TraversalStrides[0] = 1 << 31 }, "traversal strides must be positive"},
		{"traversal strides rank", strided, func(m *Module) { sv(m).TraversalStrides = sv(m).TraversalStrides[:1] }, "2 with 1 traversal strides"},
		{"strided dim_map", strided, func(m *Module) { sv(m).DimMap = []int32{1, 0} }, "non-identity dim_map"},
		{"strided tile not a power of two", strided, func(m *Module) { sv(m).TileShape[1] = 3 }, "powers of two"},
		{"strided tile rank", strided, func(m *Module) { sv(m).TileShape = sv(m).TileShape[:1] }, "tile of rank 1 over a tensor view of rank 2"},
		{"strided integer nan", strided, func(m *Module) {
			sv(m).View.ElementType, sv(m).Padding = Int32, PadNaN
			m.Functions[0].Params[0].TypeVal = NewTile(nil, NewPointer(Int32))
		}, "padding value nan on a view of i32"},
		{"strided of another tensor view", strided, func(m *Module) {
			other := *sv(m).View
			other.Strides = []int64{32, 1}
			sv(m).View = &other
		}, "which is not the view's"},
		{"make_strided_view of a tile", strided, func(m *Module) { op(m, 2).Operands[0] = "%i0" }, "which is not the view's"},
		{"gather tile not a power of two", gather, func(m *Module) { gv(m).TileShape[1] = 3 }, "powers of two"},
		{"gather sparse_dim", gather, func(m *Module) { gv(m).SparseDim = 2 }, "sparse_dim 2 outside a tensor view of rank 2"},
		{"gather tile rank", gather, func(m *Module) { gv(m).TileShape = gv(m).TileShape[:1] }, "tile of rank 1 over a tensor view of rank 2"},
		{"gather integer inf", gather, func(m *Module) {
			gv(m).View.ElementType, gv(m).Padding = Int32, PadPosInf
			m.Functions[0].Params[0].TypeVal = NewTile(nil, NewPointer(Int32))
		}, "padding value pos_inf on a view of i32"},
		{"make_gather_scatter_view of a tile", gather, func(m *Module) { op(m, 2).Operands[0] = "%i1" }, "which is not the view's"},
		{"gather index is a scalar", gather, func(m *Module) { m.Functions[0].Params[1].TypeVal = NewTile(nil, Int32) }, "must be a rank-one integer tile"},
		{"gather index is a float tile", gather, func(m *Module) { m.Functions[0].Params[1].TypeVal = NewTile([]int64{4}, Float32) }, "must be a rank-one integer tile"},
		{"gather index is rank two", gather, func(m *Module) { m.Functions[0].Params[1].TypeVal = NewTile([]int64{4, 1}, Int32) }, "must be a rank-one integer tile"},
		{"gather index length", gather, func(m *Module) { m.Functions[0].Params[1].TypeVal = NewTile([]int64{8}, Int32) }, "index of 8 elements at dimension 0, which the view's tile has 4 of"},
		{"gather dense index is a tile", gather, func(m *Module) { m.Functions[0].Params[2].TypeVal = NewTile([]int64{4}, Int32) }, "must be scalar integer tiles"},
		{"gather dense index is a float", gather, func(m *Module) { m.Functions[0].Params[2].TypeVal = NewTile(nil, Float32) }, "must be scalar integer tiles"},
		{"gather index operands", gather, func(m *Module) { op(m, 3).Operands = []string{"%view", "%i0"} }, "needs 2 index operands"},
		{"strided index operands", strided, func(m *Module) { op(m, 3).Operands = []string{"%view", "%i0", "%i1", "%i0", "%tok"} }, "needs 2 index operands"},
		{"strided index types differ", strided, func(m *Module) { m.Functions[0].Params[2].TypeVal = NewTile(nil, Int64) }, "must all be of one type"},
		{"strided index is a vector", strided, func(m *Module) { m.Functions[0].Params[1].TypeVal = NewTile([]int64{4}, Int32) }, "must be scalar integer tiles"},
		{"strided loaded tile", strided, func(m *Module) {
			op(m, 3).TypeVal = NewFunction(nil, []Type{NewTile([]int64{2, 2}, Float32), Token})
		}, "through a view of"},
		{"gather loaded tile", gather, func(m *Module) {
			op(m, 3).TypeVal = NewFunction(nil, []Type{NewTile([]int64{4, 4}, Float32), Token})
		}, "through a view of"},
		{"gather stored tile", gather, func(m *Module) { op(m, 4).Operands[0] = "%i1" }, "through a view of"},
		{"strided inbounds", strided, func(m *Module) {
			op(m, 3).Attributes = "{memory_ordering_semantics = weak, inbounds = [true]}"
		}, "inbounds has 1 elements for 2 index operands"},
		{"gather relaxed load", gather, func(m *Module) { op(m, 3).Attributes = "{memory_ordering_semantics = relaxed}" }, `memory ordering "relaxed"`},
		{"strided load without token", strided, func(m *Module) { op(m, 3).Operands = op(m, 3).Operands[:3] }, "broken memory predecessor token"},
		{"gather store on a stale token", gather, func(m *Module) { op(m, 4).Operands[4] = "%tok" }, "broken memory predecessor token"},
		{"gather view parameter", gather, func(m *Module) {
			f := m.Functions[0]
			f.Params = append(f.Params, &Param{Name: "%v", TypeVal: gv(m)})
		}, "view type"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := tt.build()
			tt.mutate(m)
			retype(m)
			_, err := m.EncodeBytecodeVersion(BytecodeVersion{Major: 13, Minor: 4})
			if !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("encode = %v, want an unsupported error containing %q", err, tt.want)
			}
		})
	}
	// Before 13.3 neither view exists.
	for _, m := range []*Module{strided(), gather()} {
		_, err := m.EncodeBytecodeVersion(BytecodeVersion{Major: 13, Minor: 2})
		if !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), "requires bytecode version 13.3") {
			t.Errorf("encode at 13.2 = %v, want a requires 13.3 error", err)
		}
	}
}

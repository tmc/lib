package tileir

import (
	"bytes"
	"errors"
	"fmt"
	"strings"
	"testing"
)

func shapeOp(code string, t Type, attrs string, results []string, operands ...string) *Operation {
	op := &Operation{OpCode: "cuda_tile." + code, Results: results, Operands: operands, Attributes: attrs, TypeVal: t}
	if t != nil {
		op.Type = t.String()
	}
	return op
}

// shapeKernel returns a kernel that loads %x, an f32 tile of the given
// shape, runs body, which must define %y of that type, and stores %y.
// Its parameters are the pointer %p and one scalar i32 for each
// dimension, %i0 and so on: value 0 and values 1 to the rank. The token
// %tok, the views %tv and %pv, %x and the token of the load follow, so
// the first result of body is value rank+6.
func shapeKernel(shape []int64, body ...*Operation) *Module {
	tv := &TensorViewType{ElementType: Float32}
	pv := &PartitionViewType{View: tv, TileShape: shape}
	params := []*Param{{Name: "%p", TypeVal: NewTile(nil, NewPointer(Float32))}}
	var index []string
	stride := int64(1)
	for d := len(shape) - 1; d >= 0; d-- {
		tv.Shape = append([]int64{shape[d]}, tv.Shape...)
		tv.Strides = append([]int64{stride}, tv.Strides...)
		stride *= shape[d]
	}
	for d := range shape {
		name := fmt.Sprintf("%%i%d", d)
		index = append(index, name)
		params = append(params, &Param{Name: name, TypeVal: NewTile(nil, Int32)})
	}
	for _, p := range params {
		p.Type = p.TypeVal.String()
	}
	weak := "{memory_ordering_semantics = weak}"
	ops := []*Operation{
		shapeOp("make_token", Token, "", []string{"%tok"}),
		shapeOp("make_tensor_view", tv, "", []string{"%tv"}, "%p"),
		shapeOp("make_partition_view", pv, "", []string{"%pv"}, "%tv"),
		shapeOp("load_view_tko", NewFunction(nil, []Type{pv.TileType(), Token}), weak, []string{"%x", "%t1"},
			append(append([]string{"%pv"}, index...), "%tok")...),
	}
	ops = append(ops, body...)
	ops = append(ops,
		shapeOp("store_view_tko", Token, weak, []string{"%t2"}, append(append([]string{"%y", "%pv"}, index...), "%t1")...),
		&Operation{OpCode: "cuda_tile.return"})
	return &Module{Name: "m", Functions: []*Function{{Name: "k", Entry: true, Params: params, Operations: ops}}}
}

func f32(shape ...int64) *TileType { return NewTile(shape, Float32) }

// TestShapeOpBytes checks the encoding of permute, cat, extract and
// insert against the layouts of the Python reference encoder
// (_bytecode/encodings.py: encode_PermuteOp, encode_CatOp,
// encode_ExtractOp and encode_InsertOp): the opcode, the result type,
// which follows a result count for an operation with variadic operands,
// the attribute, and the operands, which follow their count for such an
// operation. An integer attribute is a varint and a dense i32 array a
// count and four little-endian bytes for each element
// (_bytecode/basic.py:52).
func TestShapeOpBytes(t *testing.T) {
	const x, first = 7, 9 // value indices in a rank-three shapeKernel
	tests := []struct {
		name string
		body []*Operation
		typ  Type // of the result of the operation under test
		want func(typ byte) []byte
		text string // the decoded operation's attributes
	}{
		{
			name: "permute",
			body: []*Operation{
				shapeOp("permute", f32(8, 2, 4), "{permutation = [2, 0, 1]}", []string{"%t"}, "%x"),
				shapeOp("reshape", f32(2, 4, 8), "", []string{"%y"}, "%t"),
			},
			typ:  f32(8, 2, 4),
			want: func(typ byte) []byte { return []byte{0x53, typ, 3, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, x} },
			text: "{permutation = [2, 0, 1]}",
		},
		{
			name: "cat",
			body: []*Operation{
				shapeOp("extract", f32(2, 2, 8), "", []string{"%a"}, "%x", "%i0", "%i1", "%i2"),
				shapeOp("cat", f32(2, 4, 8), "{dim = 1}", []string{"%y"}, "%a", "%a"),
			},
			typ:  f32(2, 4, 8),
			want: func(typ byte) []byte { return []byte{0x0C, typ, 1, first, first} },
			text: "{dim = 1}",
		},
		{
			name: "extract",
			body: []*Operation{
				shapeOp("extract", f32(2, 2, 8), "", []string{"%a"}, "%x", "%i0", "%i1", "%i2"),
				shapeOp("cat", f32(2, 4, 8), "{dim = 1}", []string{"%y"}, "%a", "%a"),
			},
			typ:  f32(2, 2, 8),
			want: func(typ byte) []byte { return []byte{0x26, 1, typ, 4, x, 1, 2, 3} },
		},
		{
			name: "insert",
			body: []*Operation{
				shapeOp("extract", f32(2, 2, 8), "", []string{"%a"}, "%x", "%i0", "%i1", "%i2"),
				shapeOp("insert", f32(2, 4, 8), "", []string{"%y"}, "%a", "%x", "%i2", "%i1", "%i0"),
			},
			typ:  f32(2, 4, 8),
			want: func(typ byte) []byte { return []byte{0x76, 1, typ, 5, first, x, 3, 2, 1} },
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := shapeKernel([]int64{2, 4, 8}, tt.body...)
			bm, err := m.ToBytecode()
			if err != nil {
				t.Fatal(err)
			}
			typ := -1
			for i, pt := range bm.Types {
				if pt != nil && typeEqual(pt, tt.typ) {
					typ = i
				}
			}
			if typ < 0 || typ > 0x7f {
				t.Fatalf("type %s has index %d in the pool", tt.typ, typ)
			}
			body := bm.Functions[0].BodyBytes
			if want := tt.want(byte(typ)); !bytes.Contains(body, want) {
				t.Errorf("body % x\ndoes not hold % x", body, want)
			}
			data, err := m.EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			decoded, err := DecodeBytecodeBytes(data)
			if err != nil || decoded.Functions[0].BodyDecodeError != nil {
				t.Fatalf("decode: %v, %v", err, decoded.Functions[0].BodyDecodeError)
			}
			found := false
			for _, op := range decoded.Functions[0].Operations {
				if op.OpCode == "cuda_tile."+tt.name {
					found = true
					if op.Attributes != tt.text {
						t.Errorf("decoded attributes %q, want %q", op.Attributes, tt.text)
					}
				}
			}
			if !found {
				t.Errorf("decoded body has no %s", tt.name)
			}
			round, err := decoded.ToModule().EncodeBytecode()
			if err != nil || !bytes.Equal(round, data) {
				t.Errorf("round trip differs: %v", err)
			}
		})
	}
}

// TestShapeOpRefused checks that the encoder refuses what the vendor
// verifiers of these operations refuse (CudaTile.cpp at v13.5.0:
// CatOp::verify 2243, ExtractOp::verify 2631, InsertOp::verify 2714,
// PermuteOp::verify 5804).
func TestShapeOpRefused(t *testing.T) {
	extract := shapeOp("extract", f32(2, 2, 8), "", []string{"%a"}, "%x", "%i0", "%i1", "%i2")
	back := shapeOp("reshape", f32(2, 4, 8), "", []string{"%y"}, "%t")
	tests := []struct {
		name string
		body []*Operation
		want string
	}{
		{"permute repeats a dimension", []*Operation{
			shapeOp("permute", f32(8, 2, 4), "{permutation = [2, 0, 0]}", []string{"%t"}, "%x"), back,
		}, "does not list each dimension once"},
		{"permute out of range", []*Operation{
			shapeOp("permute", f32(8, 2, 4), "{permutation = [3, 0, 1]}", []string{"%t"}, "%x"), back,
		}, "does not list each dimension once"},
		{"permute of the wrong length", []*Operation{
			shapeOp("permute", f32(8, 2, 4), "{permutation = [1, 0]}", []string{"%t"}, "%x"), back,
		}, "permutation of 2 dimensions"},
		{"permute result is the inverse permutation's", []*Operation{
			shapeOp("permute", f32(4, 8, 2), "{permutation = [2, 0, 1]}", []string{"%t"}, "%x"), back,
		}, "permute result dimension 0 is 4, want 8"},
		{"permute changes rank", []*Operation{
			shapeOp("permute", f32(8, 8), "{permutation = [1, 0]}", []string{"%t"}, "%x"), back,
		}, "result of its rank"},
		{"permute without a permutation", []*Operation{
			shapeOp("permute", f32(8, 2, 4), "", []string{"%t"}, "%x"), back,
		}, "permutation"},
		{"cat along no dimension", []*Operation{
			extract, shapeOp("cat", f32(2, 4, 8), "{dim = 3}", []string{"%y"}, "%a", "%a"),
		}, "is not a dimension"},
		{"cat along the wrong dimension", []*Operation{
			extract, shapeOp("cat", f32(2, 4, 8), "{dim = 0}", []string{"%y"}, "%a", "%a"),
		}, "cat result dimension 0 is 2, want 4"},
		{"cat of different shapes", []*Operation{
			extract, shapeOp("cat", f32(2, 4, 8), "{dim = 1}", []string{"%y"}, "%a", "%x"),
		}, "cat result dimension 1 is 4, want 6"},
		{"cat of operands that differ off the dimension", []*Operation{
			extract, shapeOp("cat", f32(4, 4, 8), "{dim = 0}", []string{"%t"}, "%a", "%x"),
			shapeOp("extract", f32(2, 4, 8), "", []string{"%y"}, "%t", "%i0", "%i1", "%i2"),
		}, "cat operands differ along dimension 1"},
		{"extract of a shape that does not divide", []*Operation{
			shapeOp("extract", f32(2, 3, 8), "", []string{"%a"}, "%x", "%i0", "%i1", "%i2"),
			shapeOp("reshape", f32(2, 4, 8), "", []string{"%y"}, "%x"),
		}, "is not a multiple of the subtile's 3"},
		{"extract with too few indices", []*Operation{
			shapeOp("extract", f32(2, 2, 8), "", []string{"%a"}, "%x", "%i0", "%i1"),
			shapeOp("reshape", f32(2, 4, 8), "", []string{"%y"}, "%x"),
		}, "extract has 2 indices for rank 3"},
		{"extract with a tile for an index", []*Operation{
			shapeOp("extract", f32(2, 2, 8), "", []string{"%a"}, "%x", "%i0", "%i1", "%x"),
			shapeOp("reshape", f32(2, 4, 8), "", []string{"%y"}, "%x"),
		}, "index is not a scalar i32"},
		{"extract changes rank", []*Operation{
			shapeOp("extract", f32(2, 16), "", []string{"%a"}, "%x", "%i0", "%i1", "%i2"),
			shapeOp("reshape", f32(2, 4, 8), "", []string{"%y"}, "%x"),
		}, "tiles of one rank"},
		{"insert into another type", []*Operation{
			extract, shapeOp("insert", f32(2, 8, 4), "", []string{"%t"}, "%a", "%x", "%i0", "%i1", "%i2"), back,
		}, "not of the type of its destination"},
		{"insert of a tile that does not divide", []*Operation{
			shapeOp("reshape", f32(8, 2, 4), "", []string{"%a"}, "%x"),
			shapeOp("insert", f32(2, 4, 8), "", []string{"%y"}, "%a", "%x", "%i0", "%i1", "%i2"),
		}, "is not a multiple of the subtile's 8"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := shapeKernel([]int64{2, 4, 8}, tt.body...).EncodeBytecode()
			if !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("EncodeBytecode: %v, want an unsupported encoding with %q", err, tt.want)
			}
		})
	}
}

// TestInsertVersion checks that insert, new in Tile IR 13.4, is refused
// by name for an older version.
func TestInsertVersion(t *testing.T) {
	m := shapeKernel([]int64{2, 4, 8},
		shapeOp("extract", f32(2, 2, 8), "", []string{"%a"}, "%x", "%i0", "%i1", "%i2"),
		shapeOp("insert", f32(2, 4, 8), "", []string{"%y"}, "%a", "%x", "%i0", "%i1", "%i2"))
	if err := m.CheckOpTableVersion(BytecodeVersion{Major: 13, Minor: 4}); err != nil {
		t.Errorf("13.4: %v", err)
	}
	err := m.CheckOpTableVersion(BytecodeVersion{Major: 13, Minor: 3})
	if !errors.Is(err, ErrOpTable) || !strings.Contains(err.Error(), "cuda_tile.insert requires bytecode version 13.4") {
		t.Errorf("13.3: %v, want insert refused by name", err)
	}
}

package tileir

import (
	"bytes"
	"slices"
	"strings"
	"testing"
)

// TestPtrAttrTypeBytes pins the type table entries of a classified
// pointer and tensor view to the bytes of the reference encoder
// (cutile-python _bytecode/type.py:98-146): the tag, the bitfield with
// bit 0 set, the other parameters, and then the classification as its
// number in the vendor's PtrAttr enumeration (AttrDefs.td:22-27).
func TestPtrAttrTypeBytes(t *testing.T) {
	v134, v135 := BytecodeVersion{Major: 13, Minor: 4}, BytecodeVersion{Major: 13, Minor: 5}
	pool := []Type{Int32, Float32}
	one := []byte{1, 0, 0, 0, 0, 0, 0, 0}
	eight := []byte{8, 0, 0, 0, 0, 0, 0, 0}
	for _, tt := range []struct {
		typ  Type
		ver  BytecodeVersion
		want []byte
	}{
		{&PointerType{Pointee: Float32, Attr: "multicast"}, v135, []byte{12, 1, 1, 2}},
		{&PointerType{Pointee: Float32, Attr: "unicast"}, v135, []byte{12, 1, 1, 1}},
		{&PointerType{Pointee: Float32, Attr: "none"}, v134, []byte{12, 1, 1, 0}},
		{&PointerType{Pointee: Float32}, v135, []byte{12, 0, 1}},
		{&TensorViewType{Shape: []int64{8}, Strides: []int64{1}, ElementType: Float32, Attr: "multicast"}, v135, slices.Concat([]byte{14, 1, 1, 1}, eight, []byte{1}, one, []byte{2})},
		{&TensorViewType{Shape: []int64{8}, Strides: []int64{1}, ElementType: Float32, Attr: "none"}, v134, slices.Concat([]byte{14, 1, 1, 1}, eight, []byte{1}, one, []byte{0})},
	} {
		t.Run(tt.typ.String()+" "+tt.ver.String(), func(t *testing.T) {
			got := encodeSingleType(tt.typ, pool, tt.ver)
			if !bytes.Equal(got, tt.want) {
				t.Fatalf("encodeSingleType = % x, want % x", got, tt.want)
			}
			back, err := decodeASTPoolType(uint64(got[0]), got[1:], pool, tt.ver)
			if err != nil || !typeEqual(back, tt.typ) || back.String() != tt.typ.String() {
				t.Fatalf("decodeASTPoolType = %v, %v, want %s", back, err, tt.typ)
			}
			if lenient := decodeType(uint64(got[0]), got[1:], pool, tt.ver); !typeEqual(lenient, tt.typ) {
				t.Fatalf("decodeType = %v, want %s", lenient, tt.typ)
			}
			parsed, err := ParseType(strings.TrimPrefix(tt.typ.String(), "!cuda_tile."))
			if err != nil || !typeEqual(parsed, tt.typ) {
				t.Fatalf("ParseType(%s) = %v, %v", tt.typ, parsed, err)
			}
		})
	}
}

// TestPtrAttrRefused checks that a classification is written only in a
// file new enough for it, that the decoder refuses one that is not, and
// that classified and unclassified types differ.
func TestPtrAttrRefused(t *testing.T) {
	v133, v134, v135 := BytecodeVersion{Major: 13, Minor: 3}, BytecodeVersion{Major: 13, Minor: 4}, BytecodeVersion{Major: 13, Minor: 5}
	for _, tt := range []struct {
		typ  Type
		ver  BytecodeVersion
		want string
	}{
		{&PointerType{Pointee: Float32, Attr: "multicast"}, v134, "pointer classification multicast requires bytecode version 13.5, writing 13.4"},
		{&TensorViewType{Shape: []int64{8}, Strides: []int64{1}, ElementType: Float32, Attr: "unicast"}, v134, "pointer classification unicast requires bytecode version 13.5"},
		{&PointerType{Pointee: Float32, Attr: "none"}, v133, "pointer classification none requires bytecode version 13.4, writing 13.3"},
		{&PointerType{Pointee: Float32, Attr: "shared"}, v135, `invalid pointer classification "shared"`},
	} {
		if _, err := encodeTypeSection([]Type{Float32, tt.typ}, tt.ver); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("encodeTypeSection(%s) at %s: %v, want %q", tt.typ, tt.ver, err, tt.want)
		}
	}
	pool := []Type{Int32, Float32}
	for _, tt := range []struct {
		name    string
		payload []byte
		ver     BytecodeVersion
	}{
		{"multicast in 13.4", []byte{1, 1, 2}, v134},
		{"out of range", []byte{1, 1, 3}, v135},
		{"missing", []byte{1, 1}, v135},
		{"unknown flag", []byte{2, 1}, v135},
		{"trailing", []byte{0, 1, 2}, v135},
	} {
		if got, err := decodeASTPoolType(uint64(KindPointer), tt.payload, pool, tt.ver); err == nil {
			t.Errorf("%s: decoded % x as %s", tt.name, tt.payload, got)
		}
	}
	if typeEqual(&PointerType{Pointee: Float32, Attr: "none"}, NewPointer(Float32)) {
		t.Error("ptr<f32, none> equals ptr<f32>")
	}
	tv := &TensorViewType{Shape: []int64{8}, Strides: []int64{1}, ElementType: Float32}
	if typeEqual(&TensorViewType{Shape: tv.Shape, Strides: tv.Strides, ElementType: Float32, Attr: "multicast"}, tv) {
		t.Error("a multicast tensor view equals an unclassified one")
	}
	for _, s := range []string{"ptr<f32, multicast>", "ptr<f32, #cuda_tile.ptr_attr<shared>>", "ptr<f32, #cuda_tile.ptr_attr<none>, #cuda_tile.ptr_attr<none>>", "tensor_view<8xf32, strides=[1], #cuda_tile.ptr_attr<bad>>"} {
		if got, err := ParseType(s); err == nil {
			t.Errorf("ParseType(%s) = %s", s, got)
		}
	}
}

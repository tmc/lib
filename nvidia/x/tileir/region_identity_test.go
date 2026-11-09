package tileir

import (
	"bytes"
	"strings"
	"testing"
)

// TestReduceIdentityBytes pins reduce identities to cuda-tile v13.5.0's
// self-contained attribute encoding: an IntegerAttr is tag 1, its type
// index and getZExtValue at the attribute's width as a varint
// (lib/Bytecode/Writer/BytecodeWriter.cpp:1234-1244); a FloatAttr is
// tag 2, its type index and its bits through writeAPInt, a zigzag varint
// for widths 9 to 64 (BytecodeWriter.cpp:104-106, 219-240, 1245-1255).
// The want bytes are written out by hand.
func TestReduceIdentityBytes(t *testing.T) {
	tests := []struct {
		name string
		text string
		want []byte
	}{
		// -1 zero-extended at 32 bits is 0xffffffff, not 64 ones.
		{"i32 -1", "-1 : i32", []byte{1, 0, 0xff, 0xff, 0xff, 0xff, 0x0f}},
		{"i32 min", "-2147483648 : i32", []byte{1, 0, 0x80, 0x80, 0x80, 0x80, 0x08}},
		{"i32 0", "0 : i32", []byte{1, 0, 0}},
		{"i64 -1", "-1 : i64", []byte{1, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01}},
		// f32 bits 0xff800000 zero-extended to 64 bits: zigzag doubles them.
		{"f32 -Inf", "-Inf : f32", []byte{2, 0, 0x80, 0x80, 0x80, 0xf8, 0x1f}},
		{"f32 0", "0e+00 : f32", []byte{2, 0, 0}},
		// f64 -0 has bit 63 set, so zigzag folds it: (b<<1) ^ ^0.
		{"f64 -0", "0x8000000000000000 : f64", []byte{2, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, typ, _ := strings.Cut(tt.text, ":")
			elem, err := ParseType(strings.TrimSpace(typ))
			if err != nil {
				t.Fatal(err)
			}
			e := &astEncoder{bm: &BytecodeModule{}}
			got, err := e.identity(nil, tt.text, elem)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, tt.want) {
				t.Errorf("identity(%q) = % x, want % x", tt.text, got, tt.want)
			}
		})
	}
}

// TestReduceIntegerIdentityRoundTrip checks that an integer reduce with a
// negative identity decodes to the same text and re-encodes to the same
// bytes.
func TestReduceIntegerIdentityRoundTrip(t *testing.T) {
	const text = `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<8xi32>) -> (!cuda_tile.tile<i32>) {
    %3 = cuda_tile.reduce %arg0, {dim = 0, identities = [-1 : i32]} : !cuda_tile.tile<i32> {
    ^bb0(%0: !cuda_tile.tile<i32>, %1: !cuda_tile.tile<i32>):
      %2 = cuda_tile.andi %0, %1 : !cuda_tile.tile<i32>
      cuda_tile.yield %2
    }
    cuda_tile.return %3
  }
}
`
	m, err := ParseString(text)
	if err != nil {
		t.Fatal(err)
	}
	wire, err := m.EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	bm, err := DecodeBytecodeBytes(wire)
	if err != nil {
		t.Fatal(err)
	}
	decoded := bm.ToModule()
	if decoded == nil {
		t.Fatalf("decode: %v", bm.Functions[0].BodyDecodeError)
	}
	if got := decoded.String(); got != text {
		t.Fatalf("decoded text:\n%s\nwant:\n%s", got, text)
	}
	again, err := decoded.EncodeBytecode()
	if err != nil || !bytes.Equal(again, wire) {
		t.Fatalf("re-encode differs: %v", err)
	}
}

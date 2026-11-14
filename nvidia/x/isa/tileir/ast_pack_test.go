package tileir

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

func TestPackBytecode(t *testing.T) {
	vec := func(n int64, elem Type) *TileType { return NewTile([]int64{n}, elem) }
	tests := []struct {
		op       string
		from, to *TileType
	}{
		{"pack", vec(4, Float16), vec(8, Int8)},
		{"pack", vec(4, BFloat16), vec(8, Int8)},
		{"pack", vec(2, Float32), vec(8, Int8)},
		{"pack", vec(2, Int32), vec(8, Int8)},
		{"pack", vec(1, Float64), vec(8, Int8)},
		{"pack", vec(4, Int64), vec(32, Int8)},
		{"pack", vec(8, Int16), vec(16, Int8)},
		{"unpack", vec(8, Int8), vec(4, Float16)},
		{"unpack", vec(8, Int8), vec(2, Float32)},
		{"unpack", vec(8, Int8), vec(1, Int64)},
		{"unpack", vec(32, Int8), vec(16, BFloat16)},
	}
	for _, tt := range tests {
		t.Run(tt.op+"/"+tt.from.String()+"/"+tt.to.String(), func(t *testing.T) {
			m := convertModule(tt.op, tt.from, tt.to, "")
			m.Functions[0].Operations[0].Attributes = denseZero(tt.from)
			data, err := m.EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			bm, err := DecodeBytecodeBytes(data)
			if err != nil {
				t.Fatal(err)
			}
			if err := bm.Functions[0].BodyDecodeError; err != nil {
				t.Fatal(err)
			}
			op := bm.Functions[0].Operations[1]
			if op.OpCode != "cuda_tile."+tt.op || !typeEqual(op.TypeVal, tt.to) {
				t.Errorf("decoded %s %s, want %s %s", op.OpCode, op.TypeVal, tt.op, tt.to)
			}
			again, err := bm.ToModule().EncodeBytecode()
			if err != nil || !bytes.Equal(data, again) {
				t.Errorf("bytecode does not survive a round trip: %v", err)
			}
		})
	}
}

// TestPackRefusals gives each rule of verifyPackUnpackTypes (CudaTile.cpp
// at v13.5.0) an operation that breaks it, and the rules that only this
// codec has.
func TestPackRefusals(t *testing.T) {
	vec := func(n int64, elem Type) *TileType { return NewTile([]int64{n}, elem) }
	tests := []struct {
		name     string
		op       string
		from, to *TileType
		want     string
	}{
		{"pack rank two", "pack", NewTile([]int64{2, 2}, Float32), vec(16, Int8), "rank-one"},
		{"unpack rank two", "unpack", vec(16, Int8), NewTile([]int64{2, 2}, Float32), "rank-one"},
		{"pack same width", "pack", vec(4, Int8), vec(4, Int8), "different widths"},
		{"unpack to i8", "unpack", vec(4, Int8), vec(4, Int8), "different widths"},
		{"pack bytes", "pack", vec(4, Float32), vec(16, Int16), "i8"},
		{"unpack bytes", "unpack", vec(16, Int16), vec(4, Float32), "i8"},
		{"pack count", "pack", vec(4, Float32), vec(8, Int8), "number of bytes"},
		{"unpack count", "unpack", vec(16, Int8), vec(2, Float32), "number of bytes"},
		{"pack i1", "pack", vec(8, Int1), vec(1, Int8), "bit order"},
		{"unpack i1", "unpack", vec(1, Int8), vec(8, Int1), "bit order"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := convertModule(tt.op, tt.from, tt.to, "")
			m.Functions[0].Operations[0].Attributes = denseZero(tt.from)
			data, err := m.EncodeBytecode()
			if data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("accepted or wrong error (want %q): %x %v", tt.want, data, err)
			}
		})
	}
}

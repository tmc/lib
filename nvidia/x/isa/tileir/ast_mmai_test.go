package tileir_test

import (
	"bytes"
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// TestASTBytecodeMmai checks the element types, shapes and attributes
// mmai admits, and that what it admits decodes to the signedness it was
// encoded with.
func TestASTBytecodeMmai(t *testing.T) {
	tests := []struct {
		name       string
		lhs, rhs   tileir.Type
		acc        tileir.Type
		a, b, c    []int64
		attrs      string
		wantAttrs  string
		wantReject bool
	}{
		{name: "signed", lhs: tileir.Int8, rhs: tileir.Int8, acc: tileir.Int32, a: []int64{4, 8}, b: []int64{8, 2}, c: []int64{4, 2},
			attrs: "{signedness_lhs = signed, signedness_rhs = signed}", wantAttrs: "{signedness_lhs = signed, signedness_rhs = signed}"},
		{name: "mixed", lhs: tileir.Int8, rhs: tileir.Int8, acc: tileir.Int32, a: []int64{4, 8}, b: []int64{8, 2}, c: []int64{4, 2},
			attrs: "{signedness_lhs = unsigned, signedness_rhs = signed}", wantAttrs: "{signedness_lhs = unsigned, signedness_rhs = signed}"},
		{name: "batch", lhs: tileir.Int8, rhs: tileir.Int8, acc: tileir.Int32, a: []int64{2, 4, 8}, b: []int64{2, 8, 2}, c: []int64{2, 4, 2},
			attrs: "{signedness_lhs = unsigned, signedness_rhs = unsigned}", wantAttrs: "{signedness_lhs = unsigned, signedness_rhs = unsigned}"},
		{name: "int16 operands", lhs: tileir.Int16, rhs: tileir.Int16, acc: tileir.Int32, a: []int64{4, 8}, b: []int64{8, 2}, c: []int64{4, 2},
			attrs: "{signedness_lhs = signed, signedness_rhs = signed}", wantReject: true},
		{name: "int8 accumulator", lhs: tileir.Int8, rhs: tileir.Int8, acc: tileir.Int8, a: []int64{4, 8}, b: []int64{8, 2}, c: []int64{4, 2},
			attrs: "{signedness_lhs = signed, signedness_rhs = signed}", wantReject: true},
		{name: "float operands", lhs: tileir.Float16, rhs: tileir.Float16, acc: tileir.Int32, a: []int64{4, 8}, b: []int64{8, 2}, c: []int64{4, 2},
			attrs: "{signedness_lhs = signed, signedness_rhs = signed}", wantReject: true},
		{name: "operand types differ", lhs: tileir.Int8, rhs: tileir.Int16, acc: tileir.Int32, a: []int64{4, 8}, b: []int64{8, 2}, c: []int64{4, 2},
			attrs: "{signedness_lhs = signed, signedness_rhs = signed}", wantReject: true},
		{name: "inner extents differ", lhs: tileir.Int8, rhs: tileir.Int8, acc: tileir.Int32, a: []int64{4, 8}, b: []int64{4, 2}, c: []int64{4, 2},
			attrs: "{signedness_lhs = signed, signedness_rhs = signed}", wantReject: true},
		{name: "no signedness", lhs: tileir.Int8, rhs: tileir.Int8, acc: tileir.Int32, a: []int64{4, 8}, b: []int64{8, 2}, c: []int64{4, 2},
			attrs: "", wantReject: true},
		{name: "one signedness", lhs: tileir.Int8, rhs: tileir.Int8, acc: tileir.Int32, a: []int64{4, 8}, b: []int64{8, 2}, c: []int64{4, 2},
			attrs: "{signedness_lhs = signed}", wantReject: true},
		{name: "bad signedness", lhs: tileir.Int8, rhs: tileir.Int8, acc: tileir.Int32, a: []int64{4, 8}, b: []int64{8, 2}, c: []int64{4, 2},
			attrs: "{signedness_lhs = signed, signedness_rhs = both}", wantReject: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a := tileir.NewTile(tt.a, tt.lhs)
			b := tileir.NewTile(tt.b, tt.rhs)
			c := tileir.NewTile(tt.c, tt.acc)
			m := &tileir.Module{Functions: []*tileir.Function{{Name: "mma", Params: []*tileir.Param{
				{Name: "%a", TypeVal: a}, {Name: "%b", TypeVal: b}, {Name: "%c", TypeVal: c},
			}, Returns: []string{c.String()}, Operations: []*tileir.Operation{
				{OpCode: "cuda_tile.mmai", Results: []string{"%r"}, Operands: []string{"%a", "%b", "%c"}, TypeVal: c, Attributes: tt.attrs},
				{OpCode: "cuda_tile.return", Operands: []string{"%r"}},
			}}}}
			data, err := m.EncodeBytecode()
			if tt.wantReject {
				if data != nil || !errors.Is(err, tileir.ErrUnsupportedASTEncoding) {
					t.Fatalf("encoded %x, %v", data, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			decoded, err := tileir.DecodeBytecodeBytes(data)
			if err != nil {
				t.Fatal(err)
			}
			got := decoded.ToModule()
			if attrs := got.Functions[0].Operations[0].Attributes; attrs != tt.wantAttrs {
				t.Errorf("attributes %q, want %q", attrs, tt.wantAttrs)
			}
			round, err := got.EncodeBytecode()
			if err != nil || !bytes.Equal(data, round) {
				t.Fatalf("round trip: %v", err)
			}
		})
	}
}

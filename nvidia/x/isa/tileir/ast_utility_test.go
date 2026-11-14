package tileir

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

// utilityBody returns a module with an i1 tile and an i32 tile, an
// assert of the first, and an assume of the second.
func utilityModule(message, predicate string) *Module {
	i1, i32 := NewTile([]int64{4}, Int1), NewTile([]int64{4}, Int32)
	return &Module{Functions: []*Function{{Name: "k", Entry: true, Operations: []*Operation{
		{OpCode: "cuda_tile.constant", Results: []string{"%c"}, TypeVal: i1, Attributes: denseZero(i1)},
		{OpCode: "cuda_tile.assert", Operands: []string{"%c"}, Attributes: `{message = ` + message + `}`},
		{OpCode: "cuda_tile.constant", Results: []string{"%i"}, TypeVal: i32, Attributes: denseZero(i32)},
		{OpCode: "cuda_tile.assume", Results: []string{"%a"}, Operands: []string{"%i"}, TypeVal: i32, Attributes: `{predicate = ` + predicate + `}`},
		{OpCode: "cuda_tile.return"},
	}}}}
}

func TestAssertAssumeBytecode(t *testing.T) {
	m := utilityModule(`"m"`, "div_by<4>")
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
	ops := bm.Functions[0].Operations
	if ops[1].OpCode != "cuda_tile.assert" || ops[1].Attributes != `{message = "m"}` || len(ops[1].Results) != 0 {
		t.Errorf("assert decoded as %+v", ops[1])
	}
	if ops[3].OpCode != "cuda_tile.assume" || ops[3].Attributes != `{predicate = div_by<4>}` || !typeEqual(ops[3].TypeVal, ops[2].TypeVal) {
		t.Errorf("assume decoded as %+v", ops[3])
	}
	again, err := bm.ToModule().EncodeBytecode()
	if err != nil || !bytes.Equal(data, again) {
		t.Errorf("bytecode does not survive a round trip: %v", err)
	}
}

// TestAssertAssumeRefusals mutates the body of a module that encodes,
// one field at a time, and requires the decoder to refuse each.
func TestAssertAssumeRefusals(t *testing.T) {
	data, err := utilityModule(`"m"`, "div_by<4>").EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	bm, err := DecodeBytecodeBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	fn := bm.Functions[0]
	body := fn.BodyBytes
	// The assert is the frame 5, string, condition; the assume is 6,
	// type, 8, divisor, flags, operand.
	assert := bytes.Index(body, []byte{5})
	assume := bytes.Index(body, []byte{6})
	if assert < 0 || assume < assert || body[assume+2] != 8 {
		t.Fatalf("body % x has no assert and assume frames", body)
	}
	tests := []struct {
		name   string
		mutate func(b []byte)
		want   string
	}{
		{"string index", func(b []byte) { b[assert+1] = 99 }, "string index"},
		{"predicate tag", func(b []byte) { b[assume+2] = 9 }, "attribute tag 9"},
		{"divisor 3", func(b []byte) { b[assume+3] = 3 }, "power of 2"},
		{"divisor 0", func(b []byte) { b[assume+3] = 0 }, "power of 2"},
		{"every and along", func(b []byte) { b[assume+4] = 3 }, "every and along"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := bytes.Clone(body)
			tt.mutate(b)
			ops, err := decodeASTBody(b, bm.Types, bm.Constants, bm.Strings, fn.Signature, bm.Version)
			if err == nil || ops != nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("accepted or wrong error (want %q): %v", tt.want, err)
			}
		})
	}
}

func TestUtilityEncodeRefusals(t *testing.T) {
	tests := []struct {
		name string
		m    *Module
		want string
	}{
		{"predicate bounded", utilityModule(`"m"`, "bounded<0, ?>"), "only div_by"},
		{"predicate every", utilityModule(`"m"`, "div_by<4, every 2 along 0>"), "only div_by"},
		{"predicate divisor 6", utilityModule(`"m"`, "div_by<6>"), "power of 2"},
		{"message not quoted", utilityModule(`m`, "div_by<4>"), "quoted string"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data, err := tt.m.EncodeBytecode()
			if data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("accepted or wrong error (want %q): %v", tt.want, err)
			}
		})
	}
}

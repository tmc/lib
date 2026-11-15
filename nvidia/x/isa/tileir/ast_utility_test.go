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
		{"predicate tag", func(b []byte) { b[assume+2] = 10 }, "attribute tag 10"},
		{"divisor 3", func(b []byte) { b[assume+3] = 3 }, "power of 2"},
		{"divisor 0", func(b []byte) { b[assume+3] = 0 }, "power of 2"},
		{"every without along", func(b []byte) { b[assume+4] = 1 }, "written together"},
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
		{"predicate unknown", utilityModule(`"m"`, "aligned<4>"), "only div_by, same_elements and bounded"},
		{"predicate spelled loosely", utilityModule(`"m"`, "div_by<4,every 2 along 0>"), "write it as div_by<4, every 2 along 0>"},
		{"predicate every with no along", utilityModule(`"m"`, "div_by<4, every 2>"), "want div_by<N>"},
		{"predicate bounded with one bound", utilityModule(`"m"`, "bounded<0>"), "want bounded<LB, UB>"},
		{"predicate bounded spelled loosely", utilityModule(`"m"`, "bounded<+1, ?>"), "write it as bounded<1, ?>"},
		{"predicate every along 1 of rank 1", utilityModule(`"m"`, "div_by<4, every 2 along 1>"), "not a dimension"},
		{"predicate every 5 of 4", utilityModule(`"m"`, "div_by<4, every 5 along 0>"), "every 5"},
		{"predicate same_elements rank", utilityModule(`"m"`, "same_elements<[2, 2]>"), "2 values for a tile of rank 1"},
		{"predicate same_elements 5 of 4", utilityModule(`"m"`, "same_elements<[5]>"), "value 5"},
		{"predicate bounded above i32", utilityModule(`"m"`, "bounded<?, 2147483648>"), "upper bound 2147483648"},
		{"predicate bounded inverted", utilityModule(`"m"`, "bounded<3, 2>"), "above the upper bound"},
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

// printChainModule returns a kernel that loads, prints what it loaded and
// stores it: the print takes the token print names and the store the
// token store names, of %t0 before the load, %t1 of the load, or %t2 of
// the print.
func printChainModule(print, store string) string {
	return `cuda_tile.module @m {
  cuda_tile.entry @k(%p: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %v, %t1 = cuda_tile.load_ptr_tko %p, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %t2 = cuda_tile.print_tko %v, ` + print + `, {str = "v=%f\n"} : !cuda_tile.token
    %t3 = cuda_tile.store_ptr_tko %p, %v, ` + store + `, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}
`
}

// TestPrintMemoryChain checks that a print is a step of the memory token
// chain: the access after it takes the print's token, and one that takes
// the token before it, which the print also takes, is refused.
func TestPrintMemoryChain(t *testing.T) {
	m, err := ParseString(printChainModule("%t1", "%t2"))
	if err != nil {
		t.Fatal(err)
	}
	data, err := m.EncodeBytecode()
	if err != nil {
		t.Fatalf("a store after a print: %v", err)
	}
	bm, err := DecodeBytecodeBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	if err := bm.Functions[0].BodyDecodeError; err != nil {
		t.Fatalf("decode: %v", err)
	}
	if ops := bm.Functions[0].Operations; ops[2].OpCode != "cuda_tile.print_tko" {
		t.Errorf("third operation is %s, want the print", ops[2].OpCode)
	}
	for _, tt := range []struct{ name, print, store string }{
		{"store skips the print", "%t1", "%t1"},
		{"print skips the load", "%t0", "%t2"},
	} {
		m, err = ParseString(printChainModule(tt.print, tt.store))
		if err != nil {
			t.Fatal(err)
		}
		if data, err := m.EncodeBytecode(); data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), "broken memory predecessor token") {
			t.Errorf("%s: %x, %v", tt.name, data, err)
		}
	}
}

// TestAssumePredicates checks that each predicate that is written round
// trips, and that its bytes are the ones the vendor's generated writer
// writes: the tag, then the fields (BytecodeAttrCodeGen.cpp:960-1040).
func TestAssumePredicates(t *testing.T) {
	tests := []struct {
		predicate string
		bytes     []byte // from the tag to the end of the predicate
	}{
		{"div_by<4>", []byte{8, 4, 0}},
		{"div_by<4, every 2 along 0>", []byte{8, 4, 3, 4, 0}},
		{"div_by<1, every 4 along 0>", []byte{8, 1, 3, 8, 0}},
		{"div_by<2, every 0 along 0>", []byte{8, 2, 3, 0, 0}},
		{"same_elements<[2]>", []byte{9, 1, 2, 0, 0, 0, 0, 0, 0, 0}},
		{"same_elements<[4]>", []byte{9, 1, 4, 0, 0, 0, 0, 0, 0, 0}},
		{"bounded<0, ?>", []byte{12, 1, 0}},
		{"bounded<?, 3>", []byte{12, 2, 6}},
		{"bounded<-3, 3>", []byte{12, 3, 5, 6}},
		{"bounded<?, ?>", []byte{12, 0}},
		{"bounded<3, 3>", []byte{12, 3, 6, 6}},
		{"bounded<-2147483648, 2147483647>", []byte{12, 3, 0xff, 0xff, 0xff, 0xff, 0xf, 0xfe, 0xff, 0xff, 0xff, 0xf}},
	}
	for _, tt := range tests {
		t.Run(tt.predicate, func(t *testing.T) {
			data, err := utilityModule(`"m"`, tt.predicate).EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			bm, err := DecodeBytecodeBytes(data)
			if err != nil {
				t.Fatal(err)
			}
			body := bm.Functions[0].BodyBytes
			assume := bytes.Index(body, []byte{6})
			if !bytes.Contains(body[assume:], tt.bytes) {
				t.Errorf("body % x does not hold the predicate bytes % x", body[assume:], tt.bytes)
			}
			ops := bm.Functions[0].Operations
			if len(ops) < 4 || ops[3].Attributes != "{predicate = "+tt.predicate+"}" {
				t.Errorf("decoded %+v, want the predicate %s", ops, tt.predicate)
			}
			again, err := EncodeBytecode(bm)
			if err != nil || !bytes.Equal(data, again) {
				t.Errorf("bytecode does not survive a round trip: %v", err)
			}
		})
	}
}

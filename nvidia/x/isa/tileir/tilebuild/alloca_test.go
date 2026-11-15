package tilebuild_test

import (
	"bytes"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

var v133 = tileir.BytecodeVersion{Major: 13, Minor: 3}

// allocaModule returns a kernel that stores the f32 it loads from %p
// into element 2 of memory that alloca makes, loads it back and stores
// it through %p. attrs, if not empty, replaces the attributes of the
// alloca.
func allocaModule(attrs string) *tileir.Module {
	var b tilebuild.Builder
	tok := b.MakeToken()
	mem := b.Alloca(tileir.Float32, 4, 4)
	if attrs != "" {
		b.Ops()[len(b.Ops())-1].Attributes = attrs
	}
	x, tok := b.LoadOf(tileir.Float32, "%p", tok, nil)
	at := b.OffsetPtrOf(tileir.Float32, mem, b.ConstI64("i", 2, nil), nil)
	tok = b.Store(at, x, tok)
	y, tok := b.LoadOf(tileir.Float32, at, tok, nil)
	b.Store("%p", y, tok)
	b.Return()
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name:       "k",
		Entry:      true,
		Params:     []*tileir.Param{tilebuild.Param("%p", tileir.NewTile(nil, tileir.NewPointer(tileir.Float32)))},
		Operations: b.Ops(),
	}}}
}

// TestAllocaBody checks the bytes of alloca against the frame the
// vendor's encoder writes: the opcode 0x71, the result type, the flags
// varint, whose bit 0 is the global attribute, and num_elem and
// alignment as varints (BytecodeWriter.cpp:1234-1243).
func TestAllocaBody(t *testing.T) {
	m := allocaModule("")
	for _, v := range []tileir.BytecodeVersion{v133, v134, v135} {
		bm, err := m.ToBytecodeVersion(v)
		if err != nil {
			t.Fatalf("%s: %v\n%s", v, err, m)
		}
		ptr := slices.IndexFunc(bm.Types, func(t tileir.Type) bool {
			return t.String() == "!cuda_tile.tile<!cuda_tile.ptr<f32>>"
		})
		if ptr < 0 {
			t.Fatalf("%s: no type tile<ptr<f32>> in %v", v, bm.Types)
		}
		// The make_token frame, then the alloca.
		want := []byte{0x71, byte(ptr), 0, 4, 4}
		if body := bm.Functions[0].BodyBytes; !bytes.Contains(body, want) {
			t.Errorf("%s: body % x does not hold the frame % x", v, body, want)
		}
		code, err := m.EncodeBytecodeVersion(v)
		if err != nil {
			t.Fatal(err)
		}
		dec, err := tileir.DecodeBytecodeBytes(code)
		if err != nil || dec.Functions[0].BodyDecodeError != nil {
			t.Fatalf("%s: decode: %v, %v", v, err, dec.Functions[0].BodyDecodeError)
		}
		op := dec.Functions[0].Operations[1]
		if op.OpCode != "cuda_tile.alloca" || !strings.Contains(op.Attributes, "num_elem = 4") || !strings.Contains(op.Attributes, "alignment = 4") {
			t.Errorf("%s: decoded %s %s", v, op.OpCode, op.Attributes)
		}
		again, err := dec.ToModule().EncodeBytecodeVersion(v)
		if err != nil || !bytes.Equal(code, again) {
			t.Errorf("%s: decoded module does not encode to the same bytes: %v", v, err)
		}
	}
	if err := m.CheckOpTable(); err != nil {
		t.Errorf("CheckOpTable: %v", err)
	}
	if errs := m.VerifyShapes(); len(errs) != 0 {
		t.Errorf("VerifyShapes: %v", errs)
	}
	parsed, err := tileir.ParseString(m.String())
	if err != nil {
		t.Fatal(err)
	}
	a, errA := m.EncodeBytecode()
	p, errP := parsed.EncodeBytecode()
	if errA != nil || errP != nil || !bytes.Equal(a, p) {
		t.Errorf("printed module parses to a different encoding: %v, %v", errA, errP)
	}
}

// TestAllocaRefused checks that the encoder refuses an alloca the
// vendor's verifier would, or that this codec does not support.
func TestAllocaRefused(t *testing.T) {
	for _, tt := range []struct {
		name    string
		version tileir.BytecodeVersion
		attrs   string
		want    string
	}{
		{"13.2", tileir.BytecodeVersion{Major: 13, Minor: 2}, "", "requires bytecode version"},
		{"alignment not a power of two", v134, "{num_elem = 4, alignment = 12}", "alignment \"12\" is not a power of two"},
		{"alignment zero", v134, "{num_elem = 4, alignment = 0}", "is not a power of two"},
		{"alignment below the element", v134, "{num_elem = 4, alignment = 2}", "alignment 2 is less than the 4 bytes of an element"},
		{"no elements", v134, "{num_elem = 0, alignment = 4}", "num_elem \"0\" is not a positive integer"},
		{"global", v134, "{num_elem = 4, alignment = 4, global}", "alloca global"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := allocaModule(tt.attrs).EncodeBytecodeVersion(tt.version)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("encode: %v, want an error with %q", err, tt.want)
			}
		})
	}
	// A tile of pointers is not what alloca returns.
	m := allocaModule("")
	m.Functions[0].Operations[1].TypeVal = tileir.NewTile([]int64{4}, tileir.NewPointer(tileir.Float32))
	m.Functions[0].Operations[1].Type = ""
	if _, err := m.EncodeBytecodeVersion(v134); err == nil || !strings.Contains(err.Error(), "alloca returns a scalar pointer") {
		t.Errorf("encode of a tile of pointers: %v", err)
	}
}

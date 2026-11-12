package tilebuild_test

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

var (
	acqRel = tilebuild.Ordering{Semantics: "acq_rel", Scope: "device"}
	v134   = tileir.BytecodeVersion{Major: 13, Minor: 4}
	v135   = tileir.BytecodeVersion{Major: 13, Minor: 5}
)

// atomicModule returns a kernel that loads a tile of elem through four
// pointers from %p and passes the pointers, the tile and the token to
// emit, which emits atomic operations and returns the last token.
func atomicModule(elem tileir.Type, emit func(b *tilebuild.Builder, ptrs, x, tok string) string) *tileir.Module {
	var b tilebuild.Builder
	tok := b.MakeToken()
	p := b.OffsetPtrOf(elem, "%p", b.Iota(4), lanes)
	x, tok := b.LoadOf(elem, p, tok, lanes)
	emit(&b, p, x, tok)
	b.Return()
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name:       "k",
		Entry:      true,
		Params:     []*tileir.Param{tilebuild.Param("%p", tileir.NewTile(nil, tileir.NewPointer(elem)))},
		Operations: b.Ops(),
	}}}
}

// TestAtomicBody checks the bytes of the two atomic operations against
// frames worked out from the vendor's encoder: the opcode (7 for the
// compare-and-swap, 8 for the read-modify-write), the two result types,
// a flags byte with bit 0 for a mask and bit 1 for a token, the ordering,
// the scope and, for atomic_rmw_tko, the mode, each as its number in the
// vendor's enumeration, and the operands.
func TestAtomicBody(t *testing.T) {
	m := atomicModule(tileir.Int32, func(b *tilebuild.Builder, p, x, tok string) string {
		mask := b.CmpI("less_than", x, x, false, lanes)
		old, tok := b.AtomicRMW(acqRel, "umin", tileir.Int32, p, x, mask, tok, lanes)
		_, tok = b.AtomicCAS(tilebuild.Ordering{Semantics: "relaxed", Scope: "sys"}, tileir.Int32, p, old, x, "", tok, lanes)
		return tok
	})
	bm, err := m.ToBytecodeVersion(v134)
	if err != nil {
		t.Fatal(err)
	}
	// Types 9 and 4 are tile<4xi32> and token. Values: %p 0, the first
	// token 1, the iota 2, the reshape 3, the broadcast 4, the pointers
	// 5, the loaded tile 6, its token 7, the mask 8, the old values 9,
	// the token of the read-modify-write 10.
	want := []byte{
		8, 9, 4, 3, 4 /* acq_rel */, 1 /* device */, 8 /* umin */, 5, 6, 8, 7,
		7, 9, 4, 2, 1 /* relaxed */, 2 /* sys */, 5, 9, 6, 10,
		0x5c, 0, 0, // return
	}
	if body := bm.Functions[0].BodyBytes; !bytes.HasSuffix(body, want) {
		t.Errorf("body % x does not end in the atomic frames % x", body, want)
	}
}

// TestAtomicOpTable checks that every mode of atomic_rmw_tko, and
// atomic_cas_tko, on every element type it works with, is in the
// operation table, passes the shape verifier, and encodes to the same
// body for Tile IR 13.4 and 13.5, which decodes to itself.
func TestAtomicOpTable(t *testing.T) {
	ints := []tileir.Type{tileir.Int32, tileir.Int64}
	floats := []tileir.Type{tileir.Float16, tileir.BFloat16, tileir.Float32, tileir.Float64}
	words := []tileir.Type{tileir.Int32, tileir.Int64, tileir.Float32, tileir.Float64}
	modes := map[string][]tileir.Type{
		"and": ints, "or": ints, "xor": ints, "add": ints, "max": ints, "min": ints, "umax": ints, "umin": ints,
		"addf": floats, "xchg": words, "cas": words,
	}
	n := 0
	for mode, elems := range modes {
		for _, elem := range elems {
			for _, masked := range []bool{false, true} {
				n++
				m := atomicModule(elem, func(b *tilebuild.Builder, p, x, tok string) string {
					mask := ""
					if masked {
						mask = b.Const("m", tileir.Int1, 1, lanes)
					}
					if mode == "cas" {
						_, tok = b.AtomicCAS(acqRel, elem, p, x, x, mask, tok, lanes)
						return tok
					}
					_, tok = b.AtomicRMW(acqRel, mode, elem, p, x, mask, tok, lanes)
					return tok
				})
				name := mode + " of " + elem.String()
				if err := m.CheckOpTable(); err != nil {
					t.Errorf("%s: CheckOpTable: %v", name, err)
				}
				if errs := m.VerifyShapes(); len(errs) != 0 {
					t.Errorf("%s: VerifyShapes: %v", name, errs)
				}
				old, err := m.ToBytecodeVersion(v134)
				if err != nil {
					t.Errorf("%s: encode: %v", name, err)
					continue
				}
				recent, err := m.ToBytecodeVersion(v135)
				if err != nil || !bytes.Equal(old.Functions[0].BodyBytes, recent.Functions[0].BodyBytes) {
					t.Errorf("%s: bodies for 13.4 and 13.5 differ: %v", name, err)
				}
				code, err := m.EncodeBytecodeVersion(v134)
				if err != nil {
					t.Fatal(err)
				}
				dec, err := tileir.DecodeBytecodeBytes(code)
				if err != nil {
					t.Errorf("%s: decode: %v", name, err)
					continue
				}
				again, err := dec.ToModule().EncodeBytecodeVersion(v134)
				if err != nil || !bytes.Equal(code, again) {
					t.Errorf("%s: decoded module does not encode to the same bytes: %v", name, err)
				}
			}
		}
	}
	if n != 2*(8*2+4+4+4) {
		t.Errorf("%d cases", n)
	}
}

// TestAtomicRefused checks that the encoder refuses the atomic
// operations Tile IR does not have, by name.
func TestAtomicRefused(t *testing.T) {
	rmw := func(o tilebuild.Ordering, mode string, elem tileir.Type) *tileir.Module {
		return atomicModule(elem, func(b *tilebuild.Builder, p, x, tok string) string {
			_, tok = b.AtomicRMW(o, mode, elem, p, x, "", tok, lanes)
			return tok
		})
	}
	cas := func(elem tileir.Type) *tileir.Module {
		return atomicModule(elem, func(b *tilebuild.Builder, p, x, tok string) string {
			_, tok = b.AtomicCAS(acqRel, elem, p, x, x, "", tok, lanes)
			return tok
		})
	}
	tests := []struct {
		name string
		m    *tileir.Module
		want string
	}{
		{"weak", rmw(tilebuild.Ordering{Semantics: "weak", Scope: "device"}, "add", tileir.Int32), `memory ordering "weak" of an atomic operation: must be relaxed, acquire, release or acq_rel`},
		{"no scope", rmw(tilebuild.Ordering{Semantics: "acq_rel"}, "add", tileir.Int32), "memory_scope"},
		{"scope", rmw(tilebuild.Ordering{Semantics: "acq_rel", Scope: "block"}, "add", tileir.Int32), "block"},
		{"add of i8", rmw(acqRel, "add", tileir.Int8), "atomic_rmw_tko mode add of i8: works only with i32 and i64"},
		{"umax of i16", rmw(acqRel, "umax", tileir.Int16), "atomic_rmw_tko mode umax of i16: works only with i32 and i64"},
		{"add of f32", rmw(acqRel, "add", tileir.Float32), "atomic_rmw_tko mode add of f32: works only with i32 and i64"},
		{"min of f64", rmw(acqRel, "min", tileir.Float64), "atomic_rmw_tko mode min of f64: works only with i32 and i64"},
		{"addf of i32", rmw(acqRel, "addf", tileir.Int32), "atomic_rmw_tko mode addf of i32: works only with f16, bf16, f32 and f64"},
		{"xchg of f16", rmw(acqRel, "xchg", tileir.Float16), "atomic_rmw_tko mode xchg of f16: works only with integers and floats of 32 or 64 bits"},
		{"xchg of i1", rmw(acqRel, "xchg", tileir.Int1), "atomic_rmw_tko mode xchg of i1"},
		{"mode", rmw(acqRel, "nand", tileir.Int32), "nand"},
		{"cas of i16", cas(tileir.Int16), "atomic_cas_tko of i16: only integers and floats of 32 or 64 bits"},
		{"cas of bf16", cas(tileir.BFloat16), "atomic_cas_tko of bf16: only integers and floats of 32 or 64 bits"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := tt.m.EncodeBytecode()
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("encode: error %v, want one containing %q", err, tt.want)
			}
		})
	}
}

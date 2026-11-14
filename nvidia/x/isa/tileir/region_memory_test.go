package tileir

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

// loopModule returns a kernel whose body, between the bounds %lo, %hi and
// %st, the f32 zero %z and the token %t0 at the top and a void return at
// the bottom, is body.
func loopModule(body string) string {
	return `cuda_tile.module @m {
  cuda_tile.entry @k(%p: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %lo = cuda_tile.constant {value = 0} : !cuda_tile.tile<i64>
    %hi = cuda_tile.constant {value = 4} : !cuda_tile.tile<i64>
    %st = cuda_tile.constant {value = 1} : !cuda_tile.tile<i64>
    %z = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
` + body + `    cuda_tile.return
  }
}
`
}

// TestRegionMemoryNames checks that two loops may name their block values
// alike: a name goes out of scope, token uses included, with its block.
func TestRegionMemoryNames(t *testing.T) {
	m, err := ParseString(loopModule(`    %s, %t2 = cuda_tile.for %lo, %hi, %st, %z, %t0 : () -> (!cuda_tile.tile<f32>, !cuda_tile.token) {
    ^bb0(%i: !cuda_tile.tile<i64>, %acc: !cuda_tile.tile<f32>, %t: !cuda_tile.token):
      %q = cuda_tile.offset %p, %i : !cuda_tile.tile<!cuda_tile.ptr<f32>>
      %v, %t1 = cuda_tile.load_ptr_tko %q, %t, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %a = cuda_tile.addf %acc, %v, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.continue %a, %t1
    }
    %t5 = cuda_tile.for %lo, %hi, %st, %t2 : !cuda_tile.token {
    ^bb0(%i: !cuda_tile.tile<i64>, %t: !cuda_tile.token):
      %q = cuda_tile.offset %p, %i : !cuda_tile.tile<!cuda_tile.ptr<f32>>
      %t1 = cuda_tile.store_ptr_tko %q, %s, %t, {memory_ordering_semantics = weak} : !cuda_tile.token
      cuda_tile.continue %t1
    }
`))
	if err != nil {
		t.Fatal(err)
	}
	data, err := m.EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	bm, err := DecodeBytecodeBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := bm.ToModule().String(), regionTexts["two memory loops"]; got != want {
		t.Fatalf("decoded:\n%s\nwant:\n%s", got, want)
	}
}

func TestRegionMemoryRefusals(t *testing.T) {
	tests := []struct {
		name string
		body string
		want string
	}{
		{"load in reduce", `    %z1 = cuda_tile.reshape %z : !cuda_tile.tile<1xf32>
    %r = cuda_tile.reduce %z1, {dim = 0, identities = [0e+00 : f32]} : !cuda_tile.tile<f32> {
    ^bb0(%a: !cuda_tile.tile<f32>, %b: !cuda_tile.tile<f32>):
      %v, %t1 = cuda_tile.load_ptr_tko %p, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      cuda_tile.yield %v
    }
`, "cuda_tile.load_ptr_tko inside a region"},
		{"load in for without the token", `    %s = cuda_tile.for %lo, %hi, %st, %z : !cuda_tile.tile<f32> {
    ^bb0(%i: !cuda_tile.tile<i64>, %acc: !cuda_tile.tile<f32>):
      %v, %t1 = cuda_tile.load_ptr_tko %p, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      cuda_tile.continue %v
    }
    %t2 = cuda_tile.store_ptr_tko %p, %s, %t0, {memory_ordering_semantics = weak} : !cuda_tile.token
`, "token %t1 must have exactly one consumer"},
		{"continue of a stale token", `    %t2 = cuda_tile.for %lo, %hi, %st, %t0 : !cuda_tile.token {
    ^bb0(%i: !cuda_tile.tile<i64>, %t: !cuda_tile.token):
      %t1 = cuda_tile.store_ptr_tko %p, %z, %t, {memory_ordering_semantics = weak} : !cuda_tile.token
      cuda_tile.continue %t
    }
`, "must have exactly one consumer"},
		{"store after a loop that drops the token", `    %t2 = cuda_tile.for %lo, %hi, %st, %t0 : !cuda_tile.token {
    ^bb0(%i: !cuda_tile.tile<i64>, %t: !cuda_tile.token):
      cuda_tile.continue %t
    }
    %t3 = cuda_tile.store_ptr_tko %p, %z, %t0, {memory_ordering_semantics = weak} : !cuda_tile.token
`, "broken memory predecessor token"},
		{"loop that ends the chain on a load", `    %s, %t2 = cuda_tile.for %lo, %hi, %st, %z, %t0 : () -> (!cuda_tile.tile<f32>, !cuda_tile.token) {
    ^bb0(%i: !cuda_tile.tile<i64>, %acc: !cuda_tile.tile<f32>, %t: !cuda_tile.token):
      %v, %t1 = cuda_tile.load_ptr_tko %p, %t, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      cuda_tile.continue %v, %t1
    }
`, "memory entry must end in store"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, err := ParseString(loopModule(tt.body))
			if err != nil {
				t.Fatal(err)
			}
			data, err := m.EncodeBytecode()
			if data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("EncodeBytecode = %v, want %q", err, tt.want)
			}
		})
	}
}

// TestRegionMemoryDecodeTokens pins a loop that carries the memory token
// to the layout of cuda-tile v13.5.0 and checks that the decoder, like the
// encoder, refuses a body token without exactly one consumer: here the
// loop's f32 value is retyped as a second carried token that the body
// never reads.
func TestRegionMemoryDecodeTokens(t *testing.T) {
	m, err := ParseString(loopModule(`    %s, %t2 = cuda_tile.for %lo, %hi, %st, %z, %t0 : () -> (!cuda_tile.tile<f32>, !cuda_tile.token) {
    ^bb0(%i: !cuda_tile.tile<i64>, %acc: !cuda_tile.tile<f32>, %t: !cuda_tile.token):
      %q = cuda_tile.offset %p, %i : !cuda_tile.tile<!cuda_tile.ptr<f32>>
      %v, %t1 = cuda_tile.load_ptr_tko %q, %t, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %a = cuda_tile.addf %v, %v, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.continue %a, %t1
    }
    %t3 = cuda_tile.store_ptr_tko %p, %s, %t2, {memory_ordering_semantics = weak} : !cuda_tile.token
`))
	if err != nil {
		t.Fatal(err)
	}
	bm, err := m.ToBytecode()
	if err != nil {
		t.Fatal(err)
	}
	index := func(want Type) byte {
		for i, typ := range bm.Types {
			if typeEqual(typ, want) {
				return byte(i)
			}
		}
		t.Fatalf("type %s not in pool", want)
		return 0
	}
	tok, f, i64, ptr := index(Token), index(NewTile(nil, Float32)), index(NewTile(nil, Int64)), index(NewTile(nil, NewPointer(Float32)))
	want := []byte{
		0x44, tok, // make_token, value 1
		0x10, i64, 0, 0x10, i64, 1, 0x10, i64, 2, 0x10, f, 3, // constants, values 2-5
		0x29, 2, f, tok, // for, two results
		0,                // flags
		5, 2, 3, 4, 5, 1, // bounds, step, init values %z and %t0
		1, 1, 3, i64, f, tok, // one region, one block, arguments 6-8
		4,               // four operations
		0x51, ptr, 0, 6, // offset, value 9
		0x3d, f, tok, 0x10, 0, 9, 8, // load from 9 after token 8, values 10-11
		0x02, f, 0, 0, 10, 10, // addf, value 12
		0x11, 0, 2, 12, 11, // continue 12 and token 11
		0x65, tok, 0x08, 0, 0, 6, 7, // store of result 6 after result token 7
		0x5c, 0, 0, // return
	}
	body := bm.Functions[0].BodyBytes
	if !bytes.Equal(body, want) {
		t.Fatalf("body = % x\nwant   % x", body, want)
	}
	b := bytes.Clone(body)
	b[16] = tok // the loop's first result,
	b[23] = 1   // its init value,
	b[29] = tok // its block argument
	b[52] = 11  // and its continued value become tokens
	ops, err := decodeASTBody(b, bm.Types, bm.Constants, bm.Strings, bm.Functions[0].Signature, bm.Version)
	if want := "token value 7 must have exactly one consumer"; ops != nil || err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("decode = %v, want %q", err, want)
	}
}

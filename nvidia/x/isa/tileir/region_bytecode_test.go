package tileir

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

// Region modules in the form the decoder prints them, so that text, AST,
// bytecode, decoded AST and text again must agree exactly.
var regionTexts = map[string]string{
	"for": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<f32>) -> (!cuda_tile.tile<f32>) {
    %0 = cuda_tile.constant {value = dense<"0x00000000">} : !cuda_tile.tile<i32>
    %1 = cuda_tile.constant {value = dense<"0x04000000">} : !cuda_tile.tile<i32>
    %2 = cuda_tile.constant {value = dense<"0x01000000">} : !cuda_tile.tile<i32>
    %6 = cuda_tile.for %0, %1, %2, %arg0 : !cuda_tile.tile<f32> {
    ^bb0(%3: !cuda_tile.tile<i32>, %4: !cuda_tile.tile<f32>):
      %5 = cuda_tile.addf %4, %4, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.continue %5
    }
    cuda_tile.return %6
  }
}
`,
	"reduce": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<8xf32>) -> (!cuda_tile.tile<f32>) {
    %3 = cuda_tile.reduce %arg0, {dim = 0, identities = [0e+00 : f32]} : !cuda_tile.tile<f32> {
    ^bb0(%0: !cuda_tile.tile<f32>, %1: !cuda_tile.tile<f32>):
      %2 = cuda_tile.addf %0, %1, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.yield %2
    }
    cuda_tile.return %3
  }
}
`,
	"reduce in for": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<8xf32>) -> (!cuda_tile.tile<f32>) {
    %0 = cuda_tile.constant {value = dense<"0x00000000">} : !cuda_tile.tile<i32>
    %1 = cuda_tile.constant {value = dense<"0x04000000">} : !cuda_tile.tile<i32>
    %2 = cuda_tile.constant {value = dense<"0x01000000">} : !cuda_tile.tile<i32>
    %3 = cuda_tile.constant {value = dense<"0x00000000">} : !cuda_tile.tile<f32>
    %11 = cuda_tile.for %0, %1, %2, %3 : !cuda_tile.tile<f32> {
    ^bb0(%4: !cuda_tile.tile<i32>, %5: !cuda_tile.tile<f32>):
      %9 = cuda_tile.reduce %arg0, {dim = 0, identities = [-Inf : f32]} : !cuda_tile.tile<f32> {
      ^bb0(%6: !cuda_tile.tile<f32>, %7: !cuda_tile.tile<f32>):
        %8 = cuda_tile.maxf %6, %7 : !cuda_tile.tile<f32>
        cuda_tile.yield %8
      }
      %10 = cuda_tile.addf %5, %9, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.continue %10
    }
    cuda_tile.return %11
  }
}
`,
	"load in for": `cuda_tile.module @kernels {
  cuda_tile.entry @k(%arg0: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %0 = cuda_tile.make_token : !cuda_tile.token
    %1 = cuda_tile.constant {value = dense<"0x0000000000000000">} : !cuda_tile.tile<i64>
    %2 = cuda_tile.constant {value = dense<"0x0400000000000000">} : !cuda_tile.tile<i64>
    %3 = cuda_tile.constant {value = dense<"0x0100000000000000">} : !cuda_tile.tile<i64>
    %4 = cuda_tile.constant {value = dense<"0x00000000">} : !cuda_tile.tile<f32>
    %12, %13 = cuda_tile.for %1, %2, %3, %4, %0 : () -> (!cuda_tile.tile<f32>, !cuda_tile.token) {
    ^bb0(%5: !cuda_tile.tile<i64>, %6: !cuda_tile.tile<f32>, %7: !cuda_tile.token):
      %8 = cuda_tile.offset %arg0, %5 : !cuda_tile.tile<!cuda_tile.ptr<f32>>
      %9, %10 = cuda_tile.load_ptr_tko %8, %7, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %11 = cuda_tile.addf %6, %9, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.continue %11, %10
    }
    %14 = cuda_tile.store_ptr_tko %arg0, %12, %13, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}
`,
	"store in for": `cuda_tile.module @kernels {
  cuda_tile.entry @k(%arg0: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %0 = cuda_tile.make_token : !cuda_tile.token
    %1 = cuda_tile.constant {value = dense<"0x0000000000000000">} : !cuda_tile.tile<i64>
    %2 = cuda_tile.constant {value = dense<"0x0400000000000000">} : !cuda_tile.tile<i64>
    %3 = cuda_tile.constant {value = dense<"0x0100000000000000">} : !cuda_tile.tile<i64>
    %4 = cuda_tile.constant {value = dense<"0x0000803f">} : !cuda_tile.tile<f32>
    %12 = cuda_tile.for %1, %2, %3, %0 : !cuda_tile.token {
    ^bb0(%5: !cuda_tile.tile<i64>, %6: !cuda_tile.token):
      %7 = cuda_tile.offset %arg0, %5 : !cuda_tile.tile<!cuda_tile.ptr<f32>>
      %8, %9 = cuda_tile.load_ptr_tko %7, %6, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %10 = cuda_tile.addf %8, %4, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      %11 = cuda_tile.store_ptr_tko %7, %10, %9, {memory_ordering_semantics = weak} : !cuda_tile.token
      cuda_tile.continue %11
    }
    cuda_tile.return
  }
}
`,
	"two memory loops": `cuda_tile.module @kernels {
  cuda_tile.entry @k(%arg0: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %0 = cuda_tile.make_token : !cuda_tile.token
    %1 = cuda_tile.constant {value = dense<"0x0000000000000000">} : !cuda_tile.tile<i64>
    %2 = cuda_tile.constant {value = dense<"0x0400000000000000">} : !cuda_tile.tile<i64>
    %3 = cuda_tile.constant {value = dense<"0x0100000000000000">} : !cuda_tile.tile<i64>
    %4 = cuda_tile.constant {value = dense<"0x00000000">} : !cuda_tile.tile<f32>
    %12, %13 = cuda_tile.for %1, %2, %3, %4, %0 : () -> (!cuda_tile.tile<f32>, !cuda_tile.token) {
    ^bb0(%5: !cuda_tile.tile<i64>, %6: !cuda_tile.tile<f32>, %7: !cuda_tile.token):
      %8 = cuda_tile.offset %arg0, %5 : !cuda_tile.tile<!cuda_tile.ptr<f32>>
      %9, %10 = cuda_tile.load_ptr_tko %8, %7, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %11 = cuda_tile.addf %6, %9, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.continue %11, %10
    }
    %18 = cuda_tile.for %1, %2, %3, %13 : !cuda_tile.token {
    ^bb0(%14: !cuda_tile.tile<i64>, %15: !cuda_tile.token):
      %16 = cuda_tile.offset %arg0, %14 : !cuda_tile.tile<!cuda_tile.ptr<f32>>
      %17 = cuda_tile.store_ptr_tko %16, %12, %15, {memory_ordering_semantics = weak} : !cuda_tile.token
      cuda_tile.continue %17
    }
    cuda_tile.return
  }
}
`,
	"for without iter values": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<f32>) -> (!cuda_tile.tile<f32>) {
    %0 = cuda_tile.constant {value = dense<"0x00000000">} : !cuda_tile.tile<i32>
    %1 = cuda_tile.constant {value = dense<"0x04000000">} : !cuda_tile.tile<i32>
    %2 = cuda_tile.constant {value = dense<"0x01000000">} : !cuda_tile.tile<i32>
    cuda_tile.for %0, %1, %2 {
    ^bb0(%3: !cuda_tile.tile<i32>):
      cuda_tile.continue
    }
    cuda_tile.return %arg0
  }
}
`,
}

func TestRegionBytecodeRoundTrip(t *testing.T) {
	for name, text := range regionTexts {
		t.Run(name, func(t *testing.T) {
			m, err := ParseString(text)
			if err != nil {
				t.Fatal(err)
			}
			for _, v := range astVersions {
				wire, err := m.EncodeBytecodeVersion(v)
				if err != nil {
					t.Fatalf("%s: %v", v, err)
				}
				bm, err := DecodeBytecodeBytes(wire)
				if err != nil {
					t.Fatal(err)
				}
				decoded := bm.ToModule()
				if decoded == nil {
					t.Fatalf("%s: decode: %v", v, bm.Functions[0].BodyDecodeError)
				}
				if got := decoded.String(); got != text {
					t.Fatalf("%s: decoded text:\n%s\nwant:\n%s", v, got, text)
				}
				again, err := decoded.EncodeBytecodeVersion(v)
				if err != nil || !bytes.Equal(again, wire) {
					t.Fatalf("%s: re-encode differs: %v", v, err)
				}
			}
		})
	}
}

// TestRegionBytecodeLayout pins the reduce body to the layout of
// cuda-tile v13.5.0, written out by hand, and checks that the decoder
// refuses corruptions of its region fields.
func TestRegionBytecodeLayout(t *testing.T) {
	m, err := ParseString(regionTexts["reduce"])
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
	s, f := index(NewTile(nil, Float32)), index(Float32)
	want := []byte{
		0x58, 1, s, // reduce, one result of type tile<f32>
		0,                     // dim
		1, attrTagFloat, f, 0, // one identity: FloatAttr f32 0.0
		1, 0, // one operand, %arg0
		1,       // one region
		1,       // one block
		2, s, s, // two arguments, values 1 and 2
		2,                   // two operations
		0x02, s, 0, 0, 1, 2, // addf: type, flags, nearest_even, operands
		0x6d, 0, 1, 3, // yield: no results, one operand, value 3
		0x5c, 0, 1, 1, // return the reduce result, value 1 again
	}
	body := bm.Functions[0].BodyBytes
	if !bytes.Equal(body, want) {
		t.Fatalf("body = %x\nwant   %x", body, want)
	}
	tests := []struct {
		name string
		off  int
		b    byte
		want string
	}{
		{"two regions", 10, 2, "cuda_tile.reduce expected 1 regions, got 2"},
		{"no regions", 10, 0, "cuda_tile.reduce expected 1 regions, got 0"},
		{"empty region", 11, 0, "cuda_tile.reduce region has 0 blocks, want 1"},
		{"one block argument", 12, 1, "cuda_tile.reduce block has 1 arguments, want 2"},
		{"no operations", 15, 0, "cuda_tile.reduce block is empty"},
		{"addf terminates", 15, 1, "ends in opcode 0x2, want cuda_tile.yield"},
		{"yield of no values", 24, 0, "cuda_tile.yield has 0 operands, want 1"},
		{"return of block value", 29, 2, "undefined operand index"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := bytes.Clone(body)
			b[tt.off] = tt.b
			ops, err := decodeASTBody(b, bm.Types, bm.Constants, bm.Strings, bm.Functions[0].Signature, bm.Version)
			if ops != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("decode = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestRegionEncoderRefusals(t *testing.T) {
	block := func(m *Module) *RegionBlock { return m.Functions[0].Operations[0].Regions[0].Blocks[0] }
	tests := []struct {
		name   string
		text   string
		mutate func(m *Module)
		want   string
	}{
		{"dropped yield", "reduce", func(m *Module) {
			b := block(m)
			b.Operations = b.Operations[:1]
		}, "region 0 does not end in a terminator"},
		{"block arguments", "reduce", func(m *Module) {
			b := block(m)
			b.Args = b.Args[:1]
		}, "cuda_tile.reduce block has 1 arguments, want 2"},
		{"block argument type", "reduce", func(m *Module) {
			a := block(m).Args[0]
			a.Type, a.TypeVal = "!cuda_tile.tile<i32>", NewTile(nil, Int32)
		}, "block argument 0 has type"},
		{"empty region", "reduce", func(m *Module) {
			m.Functions[0].Operations[0].Regions[0].Blocks = nil
		}, "region 0 has 0 blocks, want 1"},
		{"no regions", "reduce", func(m *Module) {
			m.Functions[0].Operations[0].Regions = nil
		}, "cuda_tile.reduce has 0 regions, want 1"},
		{"continue operands", "for", func(m *Module) {
			b := m.Functions[0].Operations[3].Regions[0].Blocks[0]
			b.Operations[1].Operands = nil
		}, "cuda_tile.continue in cuda_tile.for has 0 operands, want 1"},
		{"use outside region", "reduce", func(m *Module) {
			m.Functions[0].Operations[1].Operands = []string{"%2"}
		}, "undefined operand %2"},
		{"identity type", "reduce", func(m *Module) {
			m.Functions[0].Operations[0].Attributes = "{dim = 0, identities = [0 : i32]}"
		}, "must have type f32"},
		{"dim out of range", "reduce", func(m *Module) {
			m.Functions[0].Operations[0].Attributes = "{dim = 1, identities = [0e+00 : f32]}"
		}, "dim 1 out of range"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, err := ParseString(regionTexts[tt.text])
			if err != nil {
				t.Fatal(err)
			}
			tt.mutate(m)
			data, err := m.EncodeBytecode()
			if data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("EncodeBytecode = %v, want %q", err, tt.want)
			}
		})
	}
}

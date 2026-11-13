package tileir

import (
	"bytes"
	"strings"
	"testing"
)

// aggregateTexts are modules with a reduce or a scan, in the form the
// decoder prints them: text, bytecode and text again must agree.
var aggregateTexts = map[string]string{
	"scan": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<8x16xf32>) -> (!cuda_tile.tile<8x16xf32>) {
    %3 = cuda_tile.scan %arg0, {dim = 1, reverse = false, identities = [1e+00 : f32]} : !cuda_tile.tile<8x16xf32> {
    ^bb0(%0: !cuda_tile.tile<f32>, %1: !cuda_tile.tile<f32>):
      %2 = cuda_tile.mulf %0, %1, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.yield %2
    }
    cuda_tile.return %3
  }
}
`,
	"scan reverse i8": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<4xi8>) -> (!cuda_tile.tile<4xi8>) {
    %3 = cuda_tile.scan %arg0, {dim = 0, reverse = true, identities = [0 : i8]} : !cuda_tile.tile<4xi8> {
    ^bb0(%0: !cuda_tile.tile<i8>, %1: !cuda_tile.tile<i8>):
      %2 = cuda_tile.addi %0, %1, {overflow = none} : !cuda_tile.tile<i8>
      cuda_tile.yield %2
    }
    cuda_tile.return %3
  }
}
`,
	"reduce i8 from the least": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<2x4xi8>) -> (!cuda_tile.tile<2xi8>) {
    %3 = cuda_tile.reduce %arg0, {dim = 1, identities = [-128 : i8]} : !cuda_tile.tile<2xi8> {
    ^bb0(%0: !cuda_tile.tile<i8>, %1: !cuda_tile.tile<i8>):
      %2 = cuda_tile.maxi %0, %1, {signedness = signed} : !cuda_tile.tile<i8>
      cuda_tile.yield %2
    }
    cuda_tile.return %3
  }
}
`,
	"reduce i16": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<4xi16>) -> (!cuda_tile.tile<i16>) {
    %3 = cuda_tile.reduce %arg0, {dim = 0, identities = [32767 : i16]} : !cuda_tile.tile<i16> {
    ^bb0(%0: !cuda_tile.tile<i16>, %1: !cuda_tile.tile<i16>):
      %2 = cuda_tile.mini %0, %1, {signedness = signed} : !cuda_tile.tile<i16>
      cuda_tile.yield %2
    }
    cuda_tile.return %3
  }
}
`,
	"reduce f16 from -Inf": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<4xf16>) -> (!cuda_tile.tile<f16>) {
    %3 = cuda_tile.reduce %arg0, {dim = 0, identities = [0xFC00 : f16]} : !cuda_tile.tile<f16> {
    ^bb0(%0: !cuda_tile.tile<f16>, %1: !cuda_tile.tile<f16>):
      %2 = cuda_tile.maxf %0, %1 : !cuda_tile.tile<f16>
      cuda_tile.yield %2
    }
    cuda_tile.return %3
  }
}
`,
	"reduce bf16": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<4xbf16>) -> (!cuda_tile.tile<bf16>) {
    %3 = cuda_tile.reduce %arg0, {dim = 0, identities = [0x3F80 : bf16]} : !cuda_tile.tile<bf16> {
    ^bb0(%0: !cuda_tile.tile<bf16>, %1: !cuda_tile.tile<bf16>):
      %2 = cuda_tile.mulf %0, %1, {rounding_mode = nearest_even} : !cuda_tile.tile<bf16>
      cuda_tile.yield %2
    }
    cuda_tile.return %3
  }
}
`,
	"reduce f64 from -Inf": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<4xf64>) -> (!cuda_tile.tile<f64>) {
    %3 = cuda_tile.reduce %arg0, {dim = 0, identities = [-Inf : f64]} : !cuda_tile.tile<f64> {
    ^bb0(%0: !cuda_tile.tile<f64>, %1: !cuda_tile.tile<f64>):
      %2 = cuda_tile.maxf %0, %1 : !cuda_tile.tile<f64>
      cuda_tile.yield %2
    }
    cuda_tile.return %3
  }
}
`,
	"reduce a value and its index": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<4xf32>, %arg1: !cuda_tile.tile<4xi32>) -> (!cuda_tile.tile<i32>) {
    %7, %8 = cuda_tile.reduce %arg0, %arg1, {dim = 0, identities = [-Inf : f32, 0 : i32]} : () -> (!cuda_tile.tile<f32>, !cuda_tile.tile<i32>) {
    ^bb0(%0: !cuda_tile.tile<f32>, %1: !cuda_tile.tile<f32>, %2: !cuda_tile.tile<i32>, %3: !cuda_tile.tile<i32>):
      %4 = cuda_tile.cmpf %0, %1, {comparison_predicate = greater_than, comparison_ordering = ordered} : !cuda_tile.tile<i1>
      %5 = cuda_tile.select %4, %0, %1 : !cuda_tile.tile<f32>
      %6 = cuda_tile.select %4, %2, %3 : !cuda_tile.tile<i32>
      cuda_tile.yield %5, %6
    }
    cuda_tile.return %8
  }
}
`,
}

func TestAggregateBytecodeRoundTrip(t *testing.T) {
	for name, text := range aggregateTexts {
		t.Run(name, func(t *testing.T) {
			m, err := ParseString(text)
			if err != nil {
				t.Fatal(err)
			}
			if err := m.CheckOpTable(); err != nil {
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

// TestScanBytecodeLayout pins the body of a scan to the layout of
// cuda-tile v13.5.0, written out by hand: that of a reduce
// (TestRegionBytecodeLayout) with its own opcode and one byte, reverse,
// between dim and identities (Ops.td:4673-4676; BytecodeGen.cpp writes
// the attributes in the order of the arguments).
func TestScanBytecodeLayout(t *testing.T) {
	for _, reverse := range []bool{false, true} {
		text := `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<8xf32>) -> (!cuda_tile.tile<8xf32>) {
    %3 = cuda_tile.scan %arg0, {dim = 0, reverse = false, identities = [0e+00 : f32]} : !cuda_tile.tile<8xf32> {
    ^bb0(%0: !cuda_tile.tile<f32>, %1: !cuda_tile.tile<f32>):
      %2 = cuda_tile.addf %0, %1, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.yield %2
    }
    cuda_tile.return %3
  }
}
`
		rev := byte(0)
		if reverse {
			text, rev = strings.Replace(text, "reverse = false", "reverse = true", 1), 1
		}
		m, err := ParseString(text)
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
		v, s, f := index(NewTile([]int64{8}, Float32)), index(NewTile(nil, Float32)), index(Float32)
		want := []byte{
			0x5e, 1, v, // scan, one result of type tile<8xf32>
			0,                     // dim
			rev,                   // reverse
			1, attrTagFloat, f, 0, // one identity: FloatAttr f32 0.0
			1, 0, // one operand, %arg0
			1,       // one region
			1,       // one block
			2, s, s, // two arguments, values 1 and 2
			2,                   // two operations
			0x02, s, 0, 0, 1, 2, // addf: type, flags, nearest_even, operands
			0x6d, 0, 1, 3, // yield: no results, one operand, value 3
			0x5c, 0, 1, 1, // return the scan result, value 1 again
		}
		if body := bm.Functions[0].BodyBytes; !bytes.Equal(body, want) {
			t.Fatalf("reverse = %v: body = %x\nwant   %x", reverse, body, want)
		}
	}
}

func TestAggregateRefusals(t *testing.T) {
	base := aggregateTexts["scan"]
	tests := []struct {
		name, from, to, want string
	}{
		{"scan without reverse", "reverse = false, ", "", "reverse"},
		{"scan that drops its dimension", "!cuda_tile.tile<8x16xf32> {", "!cuda_tile.tile<8xf32> {", "result 0"},
		{"scan dim out of range", "dim = 1", "dim = 2", "out of range"},
		{"decimal identity of a 16-bit float", "", "", "written as its bits"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text := strings.Replace(base, tt.from, tt.to, 1)
			if tt.from == "" {
				text = strings.Replace(aggregateTexts["reduce f16 from -Inf"], "0xFC00", "-Inf", 1)
			}
			if text == base {
				t.Fatal("mutation did not apply")
			}
			m, err := ParseString(text)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := m.EncodeBytecode(); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("EncodeBytecode = %v, want an error about %q", err, tt.want)
			}
		})
	}
}

// TestMmafBatched checks the shapes checkMmaf admits.
func TestMmafBatched(t *testing.T) {
	tile := func(e Type, shape ...int64) Type { return NewTile(shape, e) }
	tests := []struct {
		name    string
		a, b, c Type
		ok      bool
	}{
		{"rank 2", tile(Float32, 4, 8), tile(Float32, 8, 2), tile(Float32, 4, 2), true},
		{"rank 3", tile(Float16, 2, 4, 8), tile(Float16, 2, 8, 2), tile(Float32, 2, 4, 2), true},
		{"batch extents differ", tile(Float32, 2, 4, 8), tile(Float32, 3, 8, 2), tile(Float32, 2, 4, 2), false},
		{"inner extents differ", tile(Float32, 2, 4, 8), tile(Float32, 2, 4, 2), tile(Float32, 2, 4, 2), false},
		{"mixed ranks", tile(Float32, 4, 8), tile(Float32, 2, 8, 2), tile(Float32, 2, 4, 2), false},
		{"rank 4", tile(Float32, 2, 2, 4, 8), tile(Float32, 2, 2, 8, 2), tile(Float32, 2, 2, 4, 2), false},
		{"bf16 into f16", tile(BFloat16, 4, 4), tile(BFloat16, 4, 4), tile(Float16, 4, 4), false},
		{"f64 into f32", tile(Float64, 4, 4), tile(Float64, 4, 4), tile(Float32, 4, 4), false},
	}
	for _, tt := range tests {
		if err := checkMmaf("mmaf", tt.c, []Type{tt.a, tt.b, tt.c}, nil); (err == nil) != tt.ok {
			t.Errorf("%s: checkMmaf = %v, want ok = %v", tt.name, err, tt.ok)
		}
	}
}

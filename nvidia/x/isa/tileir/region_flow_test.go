package tileir

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

// Modules with if and loop in the form the decoder prints them, as
// regionTexts is.
var flowTexts = map[string]string{
	"if": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<f32>, %arg1: !cuda_tile.tile<i1>) -> (!cuda_tile.tile<f32>) {
    %1 = cuda_tile.if %arg1 : !cuda_tile.tile<f32> {
    ^bb0:
      %0 = cuda_tile.addf %arg0, %arg0, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.yield %0
    } {
    ^bb0:
      cuda_tile.yield %arg0
    }
    cuda_tile.return %1
  }
}
`,
	"if without else": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<f32>, %arg1: !cuda_tile.tile<i1>) -> (!cuda_tile.tile<f32>) {
    cuda_tile.if %arg1 {
    ^bb0:
      cuda_tile.yield
    } {
    }
    cuda_tile.return %arg0
  }
}
`,
	"return in if": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<f32>, %arg1: !cuda_tile.tile<i1>) -> (!cuda_tile.tile<f32>) {
    cuda_tile.if %arg1 {
    ^bb0:
      %0 = cuda_tile.addf %arg0, %arg0, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.return %0
    } {
    ^bb0:
      cuda_tile.yield
    }
    cuda_tile.return %arg0
  }
}
`,
	"continue in if in for": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<f32>, %arg1: !cuda_tile.tile<i1>) -> (!cuda_tile.tile<f32>) {
    %0 = cuda_tile.constant {value = dense<"0x00000000">} : !cuda_tile.tile<i32>
    %1 = cuda_tile.constant {value = dense<"0x04000000">} : !cuda_tile.tile<i32>
    %2 = cuda_tile.constant {value = dense<"0x01000000">} : !cuda_tile.tile<i32>
    %6 = cuda_tile.for %0, %1, %2, %arg0 : !cuda_tile.tile<f32> {
    ^bb0(%3: !cuda_tile.tile<i32>, %4: !cuda_tile.tile<f32>):
      cuda_tile.if %arg1 {
      ^bb0:
        cuda_tile.continue %4
      } {
      ^bb0:
        cuda_tile.yield
      }
      %5 = cuda_tile.addf %4, %arg0, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.continue %5
    }
    cuda_tile.return %6
  }
}
`,
	"loop": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<f32>, %arg1: !cuda_tile.tile<i32>) -> (!cuda_tile.tile<f32>) {
    %0 = cuda_tile.constant {value = dense<"0x00000000">} : !cuda_tile.tile<i32>
    %1 = cuda_tile.constant {value = dense<"0x01000000">} : !cuda_tile.tile<i32>
    %7, %8 = cuda_tile.loop %0, %arg0 : () -> (!cuda_tile.tile<i32>, !cuda_tile.tile<f32>) {
    ^bb0(%2: !cuda_tile.tile<i32>, %3: !cuda_tile.tile<f32>):
      %4 = cuda_tile.cmpi %2, %arg1, {comparison_predicate = greater_than_or_equal, signedness = signed} : !cuda_tile.tile<i1>
      cuda_tile.if %4 {
      ^bb0:
        cuda_tile.break %2, %3
      } {
      ^bb0:
        cuda_tile.yield
      }
      %5 = cuda_tile.addf %3, %arg0, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      %6 = cuda_tile.addi %2, %1, {overflow = none} : !cuda_tile.tile<i32>
      cuda_tile.continue %6, %5
    }
    cuda_tile.return %8
  }
}
`,
	"return in loop": `cuda_tile.module @kernels {
  cuda_tile.func @k(%arg0: !cuda_tile.tile<f32>, %arg1: !cuda_tile.tile<i1>) -> (!cuda_tile.tile<f32>) {
    %1 = cuda_tile.loop %arg0 : !cuda_tile.tile<f32> {
    ^bb0(%0: !cuda_tile.tile<f32>):
      cuda_tile.if %arg1 {
      ^bb0:
        cuda_tile.return %0
      } {
      ^bb0:
        cuda_tile.yield
      }
      cuda_tile.break %0
    }
    cuda_tile.return %1
  }
}
`,
	"memory in if": `cuda_tile.module @kernels {
  cuda_tile.entry @k(%arg0: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %arg1: !cuda_tile.tile<i1>) {
    %0 = cuda_tile.make_token : !cuda_tile.token
    %1 = cuda_tile.constant {value = dense<"0x00000000">} : !cuda_tile.tile<f32>
    %4, %5 = cuda_tile.if %arg1 : () -> (!cuda_tile.tile<f32>, !cuda_tile.token) {
    ^bb0:
      %2, %3 = cuda_tile.load_ptr_tko %arg0, %0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      cuda_tile.yield %2, %3
    } {
    ^bb0:
      cuda_tile.yield %1, %0
    }
    cuda_tile.if %arg1 {
    ^bb0:
      %6 = cuda_tile.store_ptr_tko %arg0, %4, %5, {memory_ordering_semantics = weak} : !cuda_tile.token
      cuda_tile.return
    } {
    ^bb0:
      cuda_tile.yield
    }
    %7 = cuda_tile.store_ptr_tko %arg0, %1, %5, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}
`,
	"memory in loop": `cuda_tile.module @kernels {
  cuda_tile.entry @k(%arg0: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %arg1: !cuda_tile.tile<i64>) {
    %0 = cuda_tile.make_token : !cuda_tile.token
    %1 = cuda_tile.constant {value = dense<"0x0000000000000000">} : !cuda_tile.tile<i64>
    %2 = cuda_tile.constant {value = dense<"0x0100000000000000">} : !cuda_tile.tile<i64>
    %3 = cuda_tile.constant {value = dense<"0x00000000">} : !cuda_tile.tile<f32>
    %13, %14, %15 = cuda_tile.loop %1, %3, %0 : () -> (!cuda_tile.tile<i64>, !cuda_tile.tile<f32>, !cuda_tile.token) {
    ^bb0(%4: !cuda_tile.tile<i64>, %5: !cuda_tile.tile<f32>, %6: !cuda_tile.token):
      %7 = cuda_tile.cmpi %4, %arg1, {comparison_predicate = greater_than_or_equal, signedness = signed} : !cuda_tile.tile<i1>
      cuda_tile.if %7 {
      ^bb0:
        cuda_tile.break %4, %5, %6
      } {
      ^bb0:
        cuda_tile.yield
      }
      %8 = cuda_tile.offset %arg0, %4 : !cuda_tile.tile<!cuda_tile.ptr<f32>>
      %9, %10 = cuda_tile.load_ptr_tko %8, %6, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %11 = cuda_tile.addf %5, %9, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      %12 = cuda_tile.addi %4, %2, {overflow = none} : !cuda_tile.tile<i64>
      cuda_tile.continue %12, %11, %10
    }
    %16 = cuda_tile.store_ptr_tko %arg0, %14, %15, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}
`,
}

func TestFlowBytecodeRoundTrip(t *testing.T) {
	for name, text := range flowTexts {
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

// TestFlowBytecodeLayout pins an if and a loop with a break to the
// layout of cuda-tile v13.5.0, written out by hand from the generated
// writer (tools/cuda-tile-tblgen/BytecodeGen.cpp:558-661) and the
// encoder of cutile-python (cuda/tile/_bytecode/encodings.py,
// encode_IfOp, encode_LoopOp, encode_BreakOp), and checks that the
// decoder refuses corruptions of their fields.
func TestFlowBytecodeLayout(t *testing.T) {
	body := func(t *testing.T, name string) (*BytecodeModule, func(Type) byte) {
		t.Helper()
		m, err := ParseString(flowTexts[name])
		if err != nil {
			t.Fatal(err)
		}
		bm, err := m.ToBytecode()
		if err != nil {
			t.Fatal(err)
		}
		return bm, func(want Type) byte {
			for i, typ := range bm.Types {
				if typeEqual(typ, want) {
					return byte(i)
				}
			}
			t.Fatalf("type %s not in pool", want)
			return 0
		}
	}
	type corruption struct {
		name string
		off  int
		b    byte
		want string
	}
	check := func(t *testing.T, bm *BytecodeModule, want []byte, tests []corruption) {
		t.Helper()
		got := bm.Functions[0].BodyBytes
		if !bytes.Equal(got, want) {
			t.Fatalf("body = % x\nwant   % x", got, want)
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				b := bytes.Clone(got)
				b[tt.off] = tt.b
				ops, err := decodeASTBody(b, bm.Types, bm.Constants, bm.Strings, bm.Functions[0].Signature, bm.Version)
				if ops != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Fatalf("decode = %v, want %q", err, tt.want)
				}
			})
		}
	}
	t.Run("if", func(t *testing.T) {
		bm, index := body(t, "if")
		f := index(NewTile(nil, Float32))
		check(t, bm, []byte{
			0x32, 1, f, // if, one result of type tile<f32>
			1,       // the condition, %arg1: one plain operand, so no count
			2,       // two regions
			1, 0, 2, // then: one block, no arguments, two operations
			0x02, f, 0, 0, 0, 0, // addf of %arg0 and %arg0, value 2
			0x6d, 0, 1, 2, // yield value 2
			1, 0, 1, // else: one block, no arguments, one operation
			0x6d, 0, 1, 0, // yield %arg0
			0x5c, 0, 1, 2, // return the if result, value 2 again
		}, []corruption{
			{"condition of type f32", 3, 0, "cuda_tile.if condition must be a scalar i1 tile"},
			{"one region", 4, 1, "cuda_tile.if expected 2 regions, got 1"},
			{"then without a block", 5, 0, "cuda_tile.if region has 0 blocks, want 1"},
			{"block argument", 6, 1, "cuda_tile.if block has 1 arguments, want 0"},
			{"yield of nothing", 16, 0, "cuda_tile.yield has 0 operands, want 1"},
			{"else without a block", 18, 0, "cuda_tile.if region has 0 blocks, want 1"},
			{"else continues", 21, 0x11, "cuda_tile.continue outside a loop"},
			{"else breaks", 21, 0x0a, "cuda_tile.break outside a cuda_tile.loop"},
			{"else yields the condition", 24, 1, "cuda_tile.yield operand 0 has type"},
		})
	})
	t.Run("loop", func(t *testing.T) {
		bm, index := body(t, "loop")
		f, i32, i1 := index(NewTile(nil, Float32)), index(NewTile(nil, Int32)), index(NewTile(nil, Int1))
		check(t, bm, []byte{
			0x10, i32, 0, 0x10, i32, 1, // constants 0 and 1, values 2 and 3
			0x41, 2, i32, f, // loop, two results
			2, 2, 0, // two init values: value 2 and %arg0
			1, 1, 2, i32, f, // one region, one block, arguments 4 and 5
			5,                    // five operations
			0x0f, i1, 5, 1, 4, 1, // cmpi greater_than_or_equal signed of 4 and %arg1, value 6
			0x32, 0, 6, 2, // if value 6, no results, two regions
			1, 0, 1, 0x0a, 0, 2, 4, 5, // then: break with values 4 and 5
			1, 0, 1, 0x6d, 0, 0, // else: yield
			0x02, f, 0, 0, 5, 0, // addf, value 7
			0x03, i32, 0, 4, 3, // addi, value 8
			0x11, 0, 2, 8, 7, // continue with values 8 and 7
			0x5c, 0, 1, 5, // return the second result, value 5 again
		}, []corruption{
			{"break of one value", 34, 1, "cuda_tile.break has 1 operands, want 2"},
			{"break of swapped values", 35, 5, "cuda_tile.break operand 0 has type"},
			{"continue of one value", 56, 1, "cuda_tile.continue has 1 operands, want 2"},
			{"loop ends in yield", 54, 0x6d, "ends in opcode 0x6d, want cuda_tile.continue"},
			{"three init values", 10, 3, "cuda_tile.loop has 3 init values and 2 results"},
		})
	})
}

func TestFlowEncoderRefusals(t *testing.T) {
	ops := func(m *Module) []*Operation { return m.Functions[0].Operations }
	block := func(op *Operation, region int) *RegionBlock { return op.Regions[region].Blocks[0] }
	last := func(b *RegionBlock) *Operation { return b.Operations[len(b.Operations)-1] }
	tests := []struct {
		name   string
		text   string
		mutate func(m *Module)
		want   string
	}{
		{"results without else", "if", func(m *Module) {
			ops(m)[0].Regions[1].Blocks = nil
		}, "cuda_tile.if has results and no else branch"},
		{"one region", "if", func(m *Module) {
			ops(m)[0].Regions = ops(m)[0].Regions[:1]
		}, "cuda_tile.if has 1 regions, want 2"},
		{"condition type", "if", func(m *Module) {
			ops(m)[0].Operands = []string{"%arg0"}
		}, "cuda_tile.if condition must be a scalar i1 tile"},
		{"yield type", "if", func(m *Module) {
			last(block(ops(m)[0], 1)).Operands = []string{"%arg1"}
		}, "cuda_tile.yield operand 0 has type"},
		{"yield arity", "if", func(m *Module) {
			last(block(ops(m)[0], 1)).Operands = nil
		}, "cuda_tile.yield in cuda_tile.if region 1 has 0 operands, want 1"},
		{"continue outside a loop", "if", func(m *Module) {
			last(block(ops(m)[0], 1)).OpCode = "cuda_tile.continue"
		}, "cuda_tile.continue outside a loop"},
		{"break outside a loop", "if", func(m *Module) {
			last(block(ops(m)[0], 1)).OpCode = "cuda_tile.break"
		}, "cuda_tile.break outside a cuda_tile.loop"},
		{"if attribute", "if", func(m *Module) {
			ops(m)[0].Attributes = "{unsignedCmp}"
		}, `cuda_tile.if has no attribute "unsignedCmp"`},
		{"break in for", "continue in if in for", func(m *Module) {
			last(block(block(ops(m)[3], 0).Operations[0], 0)).OpCode = "cuda_tile.break"
		}, "cuda_tile.break outside a cuda_tile.loop"},
		{"return in for", "continue in if in for", func(m *Module) {
			last(block(block(ops(m)[3], 0).Operations[0], 0)).OpCode = "cuda_tile.return"
		}, "cuda_tile.return inside cuda_tile.for"},
		{"for ends in break", "continue in if in for", func(m *Module) {
			last(block(ops(m)[3], 0)).OpCode = "cuda_tile.break"
		}, "cuda_tile.for region ends in cuda_tile.break, want cuda_tile.continue"},
		{"continue arity in if", "continue in if in for", func(m *Module) {
			last(block(block(ops(m)[3], 0).Operations[0], 0)).Operands = nil
		}, "cuda_tile.continue has 0 operands, want 1"},
		{"break arity", "loop", func(m *Module) {
			b := last(block(block(ops(m)[2], 0).Operations[1], 0))
			b.Operands = b.Operands[:1]
		}, "cuda_tile.break has 1 operands, want 2"},
		{"loop ends in yield", "loop", func(m *Module) {
			last(block(ops(m)[2], 0)).OpCode = "cuda_tile.yield"
		}, "cuda_tile.loop region ends in cuda_tile.yield"},
		{"loop results", "loop", func(m *Module) {
			op := ops(m)[2]
			op.Results, op.Type, op.TypeVal = op.Results[:1], "!cuda_tile.tile<i32>", NewTile(nil, Int32)
		}, "cuda_tile.loop has 2 init values and 1 results"},
		{"return type in loop", "return in loop", func(m *Module) {
			last(block(block(ops(m)[0], 0).Operations[0], 0)).Operands = []string{"%arg1"}
		}, "cuda_tile.return operand 0 has type"},
		{"token used on both sides of a yield", "memory in if", func(m *Module) {
			// The else branch stores and still yields the token it
			// was given, which the store has consumed.
			b := block(ops(m)[2], 1)
			st := &Operation{Results: []string{"%t9"}, OpCode: "cuda_tile.store_ptr_tko", Operands: []string{"%arg0", "%1", "%0"}, Attributes: "{memory_ordering_semantics = weak}", Type: "!cuda_tile.token", TypeVal: Token}
			b.Operations = append([]*Operation{st}, b.Operations...)
		}, "must have at least one consumer"},
		{"branch drops its token", "memory in if", func(m *Module) {
			// The then branch loads and yields the token it was
			// given, not the one the load made.
			last(block(ops(m)[2], 0)).Operands[1] = "%0"
		}, "must have at least one consumer"},
		{"store on a token a branch consumed", "memory in if", func(m *Module) {
			// The final store goes back to the first token, which
			// the first if has consumed on both paths.
			st := ops(m)[4]
			st.Operands[len(st.Operands)-1] = "%0"
		}, "broken memory predecessor token"},
		{"no store on any path", "memory in if", func(m *Module) {
			// Without its stores the kernel ends on the load.
			f := m.Functions[0]
			b := block(f.Operations[3], 0)
			b.Operations = b.Operations[1:]
			f.Operations = append(f.Operations[:4], f.Operations[5])
			f.Blocks = nil
		}, "memory entry must end in store"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, err := ParseString(flowTexts[tt.text])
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

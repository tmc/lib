package tileir

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

func TestJoinTokensRoundTrip(t *testing.T) {
	tests := []struct {
		name string
		src  string
	}{
		{
			name: "top_level_parallel_loads_to_store",
			src: `cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %y: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %vx, %t1 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %vy, %t2 = cuda_tile.load_ptr_tko %y, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %t3 = cuda_tile.join_tokens %t1, %t2 : !cuda_tile.token
    %sum = cuda_tile.addf %vx, %vy, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
    %t4 = cuda_tile.store_ptr_tko %z, %sum, %t3, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`,
		},
		{
			name: "store_then_forked_loads_and_print_barrier",
			src: `cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %y: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %zero = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    %t1 = cuda_tile.store_ptr_tko %z, %zero, %t0, {memory_ordering_semantics = weak} : !cuda_tile.token
    %vx, %t2 = cuda_tile.load_ptr_tko %x, %t1, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %vy, %t3 = cuda_tile.load_ptr_tko %y, %t1, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %t4 = cuda_tile.join_tokens %t2, %t3 : !cuda_tile.token
    %sum = cuda_tile.addf %vx, %vy, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
    %t5 = cuda_tile.print_tko %sum, %t4, {str = "%f\n"} : !cuda_tile.token
    %t6 = cuda_tile.store_ptr_tko %z, %sum, %t5, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`,
		},
		{
			name: "parallel_stores_joined_at_exit",
			src: `cuda_tile.module @m {
  cuda_tile.entry @k(%z1: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z2: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %one = cuda_tile.constant {value = 1.0} : !cuda_tile.tile<f32>
    %two = cuda_tile.constant {value = 2.0} : !cuda_tile.tile<f32>
    %t1 = cuda_tile.store_ptr_tko %z1, %one, %t0, {memory_ordering_semantics = weak} : !cuda_tile.token
    %t2 = cuda_tile.store_ptr_tko %z2, %two, %t0, {memory_ordering_semantics = weak} : !cuda_tile.token
    %t3 = cuda_tile.join_tokens %t1, %t2 : !cuda_tile.token
    cuda_tile.return
  }
}`,
		},
		{
			name: "join_tokens_and_make_token_in_if_region",
			src: `cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %y: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %c: !cuda_tile.tile<i1>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %zero = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    %r, %t_if = cuda_tile.if %c : () -> (!cuda_tile.tile<f32>, !cuda_tile.token) {
    ^bb0:
      %tl = cuda_tile.make_token : !cuda_tile.token
      %vx, %t1 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %vy, %t2 = cuda_tile.load_ptr_tko %y, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %t3 = cuda_tile.join_tokens %t1, %t2, %tl : !cuda_tile.token
      %s = cuda_tile.addf %vx, %vy, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.yield %s, %t3
    } {
    ^bb0:
      cuda_tile.yield %zero, %t0
    }
    %t4 = cuda_tile.store_ptr_tko %z, %r, %t_if, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`,
		},
		{
			name: "join_tokens_in_for_region",
			src: `cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %y: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %lo = cuda_tile.constant {value = 0} : !cuda_tile.tile<i64>
    %hi = cuda_tile.constant {value = 4} : !cuda_tile.tile<i64>
    %st = cuda_tile.constant {value = 1} : !cuda_tile.tile<i64>
    %zero = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    %acc_out, %t_for = cuda_tile.for %lo, %hi, %st, %zero, %t0 : () -> (!cuda_tile.tile<f32>, !cuda_tile.token) {
    ^bb0(%i: !cuda_tile.tile<i64>, %acc: !cuda_tile.tile<f32>, %t: !cuda_tile.token):
      %px = cuda_tile.offset %x, %i : !cuda_tile.tile<!cuda_tile.ptr<f32>>
      %py = cuda_tile.offset %y, %i : !cuda_tile.tile<!cuda_tile.ptr<f32>>
      %vx, %t1 = cuda_tile.load_ptr_tko %px, %t, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %vy, %t2 = cuda_tile.load_ptr_tko %py, %t, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %tj = cuda_tile.join_tokens %t1, %t2 : !cuda_tile.token
      %sum = cuda_tile.addf %vx, %vy, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      %next = cuda_tile.addf %acc, %sum, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.continue %next, %tj
    }
    %t_end = cuda_tile.store_ptr_tko %z, %acc_out, %t_for, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`,
		},
		{
			name: "early_return_after_joined_loads_in_if",
			src: `cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %y: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %c: !cuda_tile.tile<i1>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %zero = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    cuda_tile.if %c {
    ^bb0:
      %vx, %t1 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %vy, %t2 = cuda_tile.load_ptr_tko %y, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %eq = cuda_tile.cmpf %vx, %vy, {comparison_predicate = equal, comparison_ordering = ordered} : !cuda_tile.tile<i1>
      cuda_tile.assert %eq, {message = "x != y"}
      %tj = cuda_tile.join_tokens %t1, %t2 : !cuda_tile.token
      cuda_tile.return
    } {
    }
    %t_end = cuda_tile.store_ptr_tko %z, %zero, %t0, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mod, err := ParseString(tt.src)
			if err != nil {
				t.Fatalf("ParseString: %v", err)
			}
			data, err := mod.EncodeBytecode()
			if err != nil {
				t.Fatalf("EncodeBytecode: %v", err)
			}
			bm, err := DecodeBytecodeBytes(data)
			if err != nil {
				t.Fatalf("DecodeBytecodeBytes: %v", err)
			}
			if bm.Functions[0].BodyDecodeError != nil {
				t.Fatalf("BodyDecodeError: %v", bm.Functions[0].BodyDecodeError)
			}
			round, err := bm.ToModule().EncodeBytecode()
			if err != nil {
				t.Fatalf("round-trip EncodeBytecode: %v", err)
			}
			if !bytes.Equal(data, round) {
				t.Fatalf("round-trip bytecode mismatch:\ngot  %x\nwant %x", round, data)
			}
		})
	}
}

func TestJoinTokensRefusals(t *testing.T) {
	tests := []struct {
		name string
		mod  func() *Module
		want string
	}{
		{
			name: "unjoined_parallel_stores",
			mod: func() *Module {
				m, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%z1: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z2: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %one = cuda_tile.constant {value = 1.0} : !cuda_tile.tile<f32>
    %t1 = cuda_tile.store_ptr_tko %z1, %one, %t0, {memory_ordering_semantics = weak} : !cuda_tile.token
    %t2 = cuda_tile.store_ptr_tko %z2, %one, %t0, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`)
				if err != nil {
					t.Fatal(err)
				}
				return m
			},
			want: "broken memory predecessor token",
		},
		{
			name: "store_orphaned_alongside_unjoined_read",
			mod: func() *Module {
				m, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %vx, %t1 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %vy, %t2 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %t3 = cuda_tile.store_ptr_tko %z, %vx, %t1, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`)
				if err != nil {
					t.Fatal(err)
				}
				return m
			},
			want: "broken memory predecessor token",
		},
		{
			name: "reused_consumed_token_after_join",
			mod: func() *Module {
				m, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %vx, %t1 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %vy, %t2 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %t3 = cuda_tile.join_tokens %t1, %t2 : !cuda_tile.token
    %t4 = cuda_tile.store_ptr_tko %z, %vx, %t1, {memory_ordering_semantics = weak} : !cuda_tile.token
    %t5 = cuda_tile.join_tokens %t3, %t4 : !cuda_tile.token
    cuda_tile.return
  }
}`)
				if err != nil {
					t.Fatal(err)
				}
				return m
			},
			want: "broken memory predecessor token",
		},
		{
			name: "reused_root_token_behind_linear_step",
			mod: func() *Module {
				m, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %vx, %t1 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %t2 = cuda_tile.store_ptr_tko %z, %vx, %t1, {memory_ordering_semantics = weak} : !cuda_tile.token
    %vy, %t3 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %t4 = cuda_tile.join_tokens %t2, %t3 : !cuda_tile.token
    cuda_tile.return
  }
}`)
				if err != nil {
					t.Fatal(err)
				}
				return m
			},
			want: "broken memory predecessor token",
		},
		{
			name: "empty_join_tokens",
			mod: func() *Module {
				return &Module{Functions: []*Function{{
					Name:    "empty_join",
					Returns: []string{Token.String()},
					Operations: []*Operation{
						{OpCode: "cuda_tile.join_tokens", Results: []string{"%j"}, TypeVal: Token},
						{OpCode: "cuda_tile.return", Operands: []string{"%j"}},
					},
				}}}
			},
			want: "invalid token operation",
		},
		{
			name: "single_operand_join_tokens",
			mod: func() *Module {
				return &Module{Functions: []*Function{{
					Name:    "one_join",
					Returns: []string{Token.String()},
					Operations: []*Operation{
						{OpCode: "cuda_tile.make_token", Results: []string{"%a"}, TypeVal: Token},
						{OpCode: "cuda_tile.join_tokens", Results: []string{"%j"}, Operands: []string{"%a"}, TypeVal: Token},
						{OpCode: "cuda_tile.return", Operands: []string{"%j"}},
					},
				}}}
			},
			want: "invalid token operation",
		},
		{
			name: "duplicate_operand_join_tokens",
			mod: func() *Module {
				return &Module{Functions: []*Function{{
					Name:    "dup_join",
					Returns: []string{Token.String()},
					Operations: []*Operation{
						{OpCode: "cuda_tile.make_token", Results: []string{"%a"}, TypeVal: Token},
						{OpCode: "cuda_tile.join_tokens", Results: []string{"%j"}, Operands: []string{"%a", "%a"}, TypeVal: Token},
						{OpCode: "cuda_tile.return", Operands: []string{"%j"}},
					},
				}}}
			},
			want: "duplicate token operand",
		},
		{
			name: "join_tokens_inside_reduce_region",
			mod: func() *Module {
				m, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%p: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %z = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    %z1 = cuda_tile.reshape %z : !cuda_tile.tile<1xf32>
    %r = cuda_tile.reduce %z1, {dim = 0, identities = [0e+00 : f32]} : !cuda_tile.tile<f32> {
    ^bb0(%a: !cuda_tile.tile<f32>, %b: !cuda_tile.tile<f32>):
      %tj = cuda_tile.join_tokens %t0, %t0 : !cuda_tile.token
      %s = cuda_tile.addf %a, %b, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.yield %s
    }
    %t1 = cuda_tile.store_ptr_tko %p, %r, %t0, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`)
				if err != nil {
					t.Fatal(err)
				}
				return m
			},
			want: "cuda_tile.join_tokens inside a region",
		},
		{
			name: "make_token_inside_reduce_region",
			mod: func() *Module {
				m, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%p: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %z = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    %z1 = cuda_tile.reshape %z : !cuda_tile.tile<1xf32>
    %r = cuda_tile.reduce %z1, {dim = 0, identities = [0e+00 : f32]} : !cuda_tile.tile<f32> {
    ^bb0(%a: !cuda_tile.tile<f32>, %b: !cuda_tile.tile<f32>):
      %tm = cuda_tile.make_token : !cuda_tile.token
      %s = cuda_tile.addf %a, %b, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.yield %s
    }
    %t1 = cuda_tile.store_ptr_tko %p, %r, %t0, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`)
				if err != nil {
					t.Fatal(err)
				}
				return m
			},
			want: "cuda_tile.make_token inside a region",
		},
		{
			name: "multiple_initial_make_tokens_top_level",
			mod: func() *Module {
				m, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%z: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %t1 = cuda_tile.make_token : !cuda_tile.token
    %tj = cuda_tile.join_tokens %t0, %t1 : !cuda_tile.token
    %zero = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    %t2 = cuda_tile.store_ptr_tko %z, %zero, %tj, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`)
				if err != nil {
					t.Fatal(err)
				}
				return m
			},
			want: "multiple initial memory tokens",
		},
		{
			name: "unjoined_loads_at_early_return_in_if",
			mod: func() *Module {
				m, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %y: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %c: !cuda_tile.tile<i1>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %zero = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    cuda_tile.if %c {
    ^bb0:
      %vx, %t1 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %vy, %t2 = cuda_tile.load_ptr_tko %y, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      cuda_tile.return
    } {
    }
    %t_end = cuda_tile.store_ptr_tko %z, %zero, %t0, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`)
				if err != nil {
					t.Fatal(err)
				}
				return m
			},
			want: "must have at least one consumer",
		},
		{
			name: "joined_loads_without_store_at_top_exit",
			mod: func() *Module {
				m, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %y: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %vx, %t1 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %vy, %t2 = cuda_tile.load_ptr_tko %y, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %tj = cuda_tile.join_tokens %t1, %t2 : !cuda_tile.token
    cuda_tile.return
  }
}`)
				if err != nil {
					t.Fatal(err)
				}
				return m
			},
			want: "memory entry must end in store",
		},
		{
			name: "top_level_unconsumed_token_non_memory",
			mod: func() *Module {
				return &Module{Functions: []*Function{{
					Name:  "unused_top_tok",
					Entry: true,
					Operations: []*Operation{
						{OpCode: "cuda_tile.make_token", Results: []string{"%t0"}, TypeVal: Token},
						{OpCode: "cuda_tile.return"},
					},
				}}}
			},
			want: "token %t0 must have at least one consumer",
		},
		{
			name: "early_return_in_if_leaves_two_live_tokens_used_in_inner_print_loops",
			mod: func() *Module {
				m, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %cond: !cuda_tile.tile<i1>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %zero = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    cuda_tile.if %cond {
    ^bb0:
      %v1, %t1 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %v2, %t2 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      cuda_tile.loop {
      ^bb0:
        %tp1 = cuda_tile.print_tko %t1, {str = "a"} : !cuda_tile.token
        cuda_tile.return
      }
      cuda_tile.loop {
      ^bb0:
        %tp2 = cuda_tile.print_tko %t2, {str = "b"} : !cuda_tile.token
        cuda_tile.return
      }
      cuda_tile.return
    } {
    }
    %tend = cuda_tile.store_ptr_tko %z, %zero, %t0, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`)
				if err != nil {
					t.Fatal(err)
				}
				return m
			},
			want: "broken memory predecessor token",
		},
		{
			name: "loop_continue_carries_stale_token_past_inner_loop",
			mod: func() *Module {
				m, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %zero = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    %lt = cuda_tile.loop %t0 : !cuda_tile.token {
    ^bb0(%ti: !cuda_tile.token):
      %v, %t1 = cuda_tile.load_ptr_tko %x, %ti, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      cuda_tile.loop {
      ^bb0:
        %tp = cuda_tile.print_tko %t1, {str = "a"} : !cuda_tile.token
        cuda_tile.return
      }
      cuda_tile.continue %ti
    }
    %tend = cuda_tile.store_ptr_tko %z, %zero, %lt, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`)
				if err != nil {
					t.Fatal(err)
				}
				return m
			},
			want: "broken memory predecessor token",
		},
		{
			name: "if_yield_leaves_two_live_tokens_used_in_inner_print_loops",
			mod: func() *Module {
				m, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %cond: !cuda_tile.tile<i1>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %zero = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    %it = cuda_tile.if %cond : !cuda_tile.token {
    ^bb0:
      %v1, %t1 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %v2, %t2 = cuda_tile.load_ptr_tko %x, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      cuda_tile.loop {
      ^bb0:
        %tp1 = cuda_tile.print_tko %t1, {str = "a"} : !cuda_tile.token
        cuda_tile.return
      }
      cuda_tile.loop {
      ^bb0:
        %tp2 = cuda_tile.print_tko %t2, {str = "b"} : !cuda_tile.token
        cuda_tile.return
      }
      cuda_tile.yield %t0
    } {
    ^bb0:
      cuda_tile.yield %t0
    }
    %tend = cuda_tile.store_ptr_tko %z, %zero, %it, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`)
				if err != nil {
					t.Fatal(err)
				}
				return m
			},
			want: "broken memory predecessor token",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data, err := tt.mod().EncodeBytecode()
			if data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("EncodeBytecode = (%x, %v), want ErrUnsupportedASTEncoding containing %q", data, err, tt.want)
			}
		})
	}
}

func TestVerifyJoinTokensHazards(t *testing.T) {
	t.Run("joined_loads_clean", func(t *testing.T) {
		mod, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %n: !cuda_tile.tile<i64>, %i: !cuda_tile.tile<i32>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %tvx = cuda_tile.make_tensor_view %x, %n : !cuda_tile.tensor_view<?xf32, strides=[1]>
    %pvx = cuda_tile.make_partition_view %tvx : !cuda_tile.partition_view<tile=(4), !cuda_tile.tensor_view<?xf32, strides=[1]>>
    %tvz = cuda_tile.make_tensor_view %z, %n : !cuda_tile.tensor_view<?xf32, strides=[1]>
    %pvz = cuda_tile.make_partition_view %tvz : !cuda_tile.partition_view<tile=(4), !cuda_tile.tensor_view<?xf32, strides=[1]>>
    %a, %tok1 = cuda_tile.load_view_tko %pvx, %i, %tok0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4xf32>, !cuda_tile.token)
    %b, %tok2 = cuda_tile.load_view_tko %pvx, %i, %tok0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4xf32>, !cuda_tile.token)
    %tok3 = cuda_tile.join_tokens %tok1, %tok2 : !cuda_tile.token
    %s = cuda_tile.addf %a, %b, {rounding_mode = nearest_even} : !cuda_tile.tile<4xf32>
    %tok4 = cuda_tile.store_view_tko %s, %pvz, %i, %tok3, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`)
		if err != nil {
			t.Fatal(err)
		}
		hazards, shapes := mod.Verify()
		if len(shapes) != 0 {
			t.Fatalf("shape errors: %v", shapes)
		}
		for _, h := range hazards {
			// Only the terminal store_view_tko %tok4 has no successor.
			if h.Op == nil || h.Op.OpCode != "cuda_tile.store_view_tko" {
				t.Errorf("unexpected hazard on non-terminal op: %v", h)
			}
		}
	})

	t.Run("unconsumed_join_tokens_propagates_dangling_async_transfer", func(t *testing.T) {
		mod, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %y: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %z: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %n: !cuda_tile.tile<i64>, %i: !cuda_tile.tile<i32>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %tvx = cuda_tile.make_tensor_view %x, %n : !cuda_tile.tensor_view<?xf32, strides=[1]>
    %pvx = cuda_tile.make_partition_view %tvx : !cuda_tile.partition_view<tile=(4), !cuda_tile.tensor_view<?xf32, strides=[1]>>
    %tvy = cuda_tile.make_tensor_view %y, %n : !cuda_tile.tensor_view<?xf32, strides=[1]>
    %pvy = cuda_tile.make_partition_view %tvy : !cuda_tile.partition_view<tile=(4), !cuda_tile.tensor_view<?xf32, strides=[1]>>
    %tvz = cuda_tile.make_tensor_view %z, %n : !cuda_tile.tensor_view<?xf32, strides=[1]>
    %pvz = cuda_tile.make_partition_view %tvz : !cuda_tile.partition_view<tile=(4), !cuda_tile.tensor_view<?xf32, strides=[1]>>
    %a, %tok1 = cuda_tile.load_view_tko %pvx, %i, %tok0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4xf32>, !cuda_tile.token)
    %b, %tok2 = cuda_tile.load_view_tko %pvy, %i, %tok0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4xf32>, !cuda_tile.token)
    %tok3 = cuda_tile.join_tokens %tok1, %tok2 : !cuda_tile.token
    %s = cuda_tile.addf %a, %b, {rounding_mode = nearest_even} : !cuda_tile.tile<4xf32>
    %tok4 = cuda_tile.store_view_tko %s, %pvz, %i, %tok0, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`)
		if err != nil {
			t.Fatal(err)
		}
		hazards, _ := mod.Verify()
		var unconsumedJoin bool
		danglingLoads := 0
		for _, h := range hazards {
			if h.Kind == HazardUnconsumedToken && h.Op != nil && h.Op.OpCode == "cuda_tile.join_tokens" {
				unconsumedJoin = true
			}
			if h.Kind == HazardDanglingAsyncTransfer && h.Op != nil && h.Op.OpCode == "cuda_tile.load_view_tko" {
				danglingLoads++
			}
		}
		if !unconsumedJoin {
			t.Errorf("expected HazardUnconsumedToken on join_tokens, got %v", hazards)
		}
		if danglingLoads != 2 {
			t.Errorf("expected 2 HazardDanglingAsyncTransfer on load_view_tko feeding unconsumed join_tokens, got %d (%v)", danglingLoads, hazards)
		}
	})

	t.Run("unsynchronized_parallel_pointer_stores_detected", func(t *testing.T) {
		mod, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%z: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %i0 = cuda_tile.constant {value = 0} : !cuda_tile.tile<i64>
    %i1 = cuda_tile.constant {value = 1} : !cuda_tile.tile<i64>
    %v = cuda_tile.constant {value = 1.0} : !cuda_tile.tile<f32>
    %p0 = cuda_tile.offset %z, %i0 : !cuda_tile.tile<!cuda_tile.ptr<f32>>
    %p1 = cuda_tile.offset %z, %i1 : !cuda_tile.tile<!cuda_tile.ptr<f32>>
    %tok1 = cuda_tile.store_ptr_tko %p0, %v, %tok0, {memory_ordering_semantics = weak} : !cuda_tile.token
    %tok2 = cuda_tile.store_ptr_tko %p1, %v, %tok0, {memory_ordering_semantics = weak} : !cuda_tile.token
    %tok3 = cuda_tile.join_tokens %tok1, %tok2 : !cuda_tile.token
    cuda_tile.return
  }
}`)
		if err != nil {
			t.Fatal(err)
		}
		hazards, _ := mod.Verify()
		foundWAW := false
		for _, h := range hazards {
			if h.Kind == HazardUnsynchronizedWrite {
				foundWAW = true
			}
		}
		if !foundWAW {
			t.Errorf("expected HazardUnsynchronizedWrite on parallel stores to same base pointer, got %v", hazards)
		}
	})

	t.Run("unsynchronized_parallel_atomic_rmw_detected", func(t *testing.T) {
		mod, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%z: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %i0 = cuda_tile.constant {value = 0} : !cuda_tile.tile<i64>
    %v = cuda_tile.constant {value = 1.0} : !cuda_tile.tile<f32>
    %p0 = cuda_tile.offset %z, %i0 : !cuda_tile.tile<!cuda_tile.ptr<f32>>
    %old, %tok1 = cuda_tile.atomic_rmw_tko %p0, %v, %tok0, {memory_ordering_semantics = acq_rel, memory_scope = device, mode = addf} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %ld, %tok2 = cuda_tile.load_ptr_tko %z, %tok0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %tok3 = cuda_tile.join_tokens %tok1, %tok2 : !cuda_tile.token
    cuda_tile.return
  }
}`)
		if err != nil {
			t.Fatal(err)
		}
		hazards, _ := mod.Verify()
		foundRAW := false
		for _, h := range hazards {
			if h.Kind == HazardUnsynchronizedRead {
				foundRAW = true
			}
		}
		if !foundRAW {
			t.Errorf("expected HazardUnsynchronizedRead on parallel atomic_rmw_tko and load_ptr_tko, got %v", hazards)
		}
	})

	t.Run("unsynchronized_parallel_atomic_cas_detected", func(t *testing.T) {
		mod, err := ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%z: !cuda_tile.tile<!cuda_tile.ptr<i32>>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %i0 = cuda_tile.constant {value = 0} : !cuda_tile.tile<i64>
    %cmp = cuda_tile.constant {value = 0} : !cuda_tile.tile<i32>
    %val = cuda_tile.constant {value = 1} : !cuda_tile.tile<i32>
    %p0 = cuda_tile.offset %z, %i0 : !cuda_tile.tile<!cuda_tile.ptr<i32>>
    %old, %tok1 = cuda_tile.atomic_cas_tko %p0, %cmp, %val, %tok0, {memory_ordering_semantics = acq_rel, memory_scope = device} : () -> (!cuda_tile.tile<i32>, !cuda_tile.token)
    %ld, %tok2 = cuda_tile.load_ptr_tko %z, %tok0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<i32>, !cuda_tile.token)
    %tok3 = cuda_tile.join_tokens %tok1, %tok2 : !cuda_tile.token
    cuda_tile.return
  }
}`)
		if err != nil {
			t.Fatal(err)
		}
		hazards, _ := mod.Verify()
		foundRAW := false
		for _, h := range hazards {
			if h.Kind == HazardUnsynchronizedRead {
				foundRAW = true
			}
		}
		if !foundRAW {
			t.Errorf("expected HazardUnsynchronizedRead on parallel atomic_cas_tko and load_ptr_tko, got %v", hazards)
		}
	})

	t.Run("too_few_join_tokens_operands_shape_error", func(t *testing.T) {
		for _, ops := range [][]*Operation{
			{
				{OpCode: "cuda_tile.join_tokens", Results: []string{"%j"}, TypeVal: Token},
				{OpCode: "cuda_tile.return", Operands: []string{"%j"}},
			},
			{
				{OpCode: "cuda_tile.make_token", Results: []string{"%a"}, TypeVal: Token},
				{OpCode: "cuda_tile.join_tokens", Results: []string{"%j"}, Operands: []string{"%a"}, TypeVal: Token},
				{OpCode: "cuda_tile.return", Operands: []string{"%j"}},
			},
		} {
			mod := &Module{Functions: []*Function{{
				Name:       "bad_join",
				Returns:    []string{Token.String()},
				Operations: ops,
			}}}
			if _, shapes := mod.Verify(); len(shapes) == 0 {
				t.Errorf("Verify accepted join_tokens with %d operands; want ShapeError", len(ops[len(ops)-2].Operands))
			}
		}
	})
}

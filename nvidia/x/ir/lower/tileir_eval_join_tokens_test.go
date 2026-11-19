package lower

import (
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestEvalJoinTokens(t *testing.T) {
	t.Run("top_level_forked_loads", func(t *testing.T) {
		mod, err := tileir.ParseString(`cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %y: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %out: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %idx = cuda_tile.iota : !cuda_tile.tile<4xi64>
    %rx = cuda_tile.reshape %x : !cuda_tile.tile<1x!cuda_tile.ptr<f32>>
    %bx = cuda_tile.broadcast %rx : !cuda_tile.tile<4x!cuda_tile.ptr<f32>>
    %px = cuda_tile.offset %bx, %idx : !cuda_tile.tile<4x!cuda_tile.ptr<f32>>
    %ry = cuda_tile.reshape %y : !cuda_tile.tile<1x!cuda_tile.ptr<f32>>
    %by = cuda_tile.broadcast %ry : !cuda_tile.tile<4x!cuda_tile.ptr<f32>>
    %py = cuda_tile.offset %by, %idx : !cuda_tile.tile<4x!cuda_tile.ptr<f32>>
    %rz = cuda_tile.reshape %out : !cuda_tile.tile<1x!cuda_tile.ptr<f32>>
    %bz = cuda_tile.broadcast %rz : !cuda_tile.tile<4x!cuda_tile.ptr<f32>>
    %pz = cuda_tile.offset %bz, %idx : !cuda_tile.tile<4x!cuda_tile.ptr<f32>>
    %vx, %t1 = cuda_tile.load_ptr_tko %px, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4xf32>, !cuda_tile.token)
    %vy, %t2 = cuda_tile.load_ptr_tko %py, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<4xf32>, !cuda_tile.token)
    %tj = cuda_tile.join_tokens %t1, %t2 : !cuda_tile.token
    %sum = cuda_tile.addf %vx, %vy, {rounding_mode = nearest_even} : !cuda_tile.tile<4xf32>
    %t3 = cuda_tile.store_ptr_tko %pz, %sum, %tj, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`)
		if err != nil {
			t.Fatal(err)
		}
		out := make([]float32, 4)
		err = evalModule(mod, [3]int{1, 1, 1}, map[string][]float32{
			"x":   {1, 2, 3, 4},
			"y":   {10, 20, 30, 40},
			"out": out,
		})
		if err != nil {
			t.Fatal(err)
		}
		want := []float32{11, 22, 33, 44}
		if !slices.Equal(out, want) {
			t.Fatalf("out = %v, want %v", out, want)
		}
	})

	t.Run("if_and_for_regions", func(t *testing.T) {
		src := `cuda_tile.module @m {
  cuda_tile.entry @k(%x: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %y: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %flag: !cuda_tile.tile<!cuda_tile.ptr<f32>>, %out: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %zero = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    %lo = cuda_tile.constant {value = 0} : !cuda_tile.tile<i64>
    %hi = cuda_tile.constant {value = 3} : !cuda_tile.tile<i64>
    %st = cuda_tile.constant {value = 1} : !cuda_tile.tile<i64>
    %f, %tf = cuda_tile.load_ptr_tko %flag, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
    %c = cuda_tile.cmpf %f, %zero, {comparison_predicate = greater_than, comparison_ordering = ordered} : !cuda_tile.tile<i1>
    %r_if, %t_if = cuda_tile.if %c : () -> (!cuda_tile.tile<f32>, !cuda_tile.token) {
    ^bb0:
      %vx0, %t1 = cuda_tile.load_ptr_tko %x, %tf, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %vy0, %t2 = cuda_tile.load_ptr_tko %y, %tf, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %tj = cuda_tile.join_tokens %t1, %t2 : !cuda_tile.token
      %s0 = cuda_tile.addf %vx0, %vy0, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.yield %s0, %tj
    } {
    ^bb0:
      cuda_tile.yield %zero, %tf
    }
    %acc_out, %t_for = cuda_tile.for %lo, %hi, %st, %r_if, %t_if : () -> (!cuda_tile.tile<f32>, !cuda_tile.token) {
    ^bb0(%i: !cuda_tile.tile<i64>, %acc: !cuda_tile.tile<f32>, %t: !cuda_tile.token):
      %px = cuda_tile.offset %x, %i : !cuda_tile.tile<!cuda_tile.ptr<f32>>
      %py = cuda_tile.offset %y, %i : !cuda_tile.tile<!cuda_tile.ptr<f32>>
      %vx, %tl1 = cuda_tile.load_ptr_tko %px, %t, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %vy, %tl2 = cuda_tile.load_ptr_tko %py, %t, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<f32>, !cuda_tile.token)
      %tlj = cuda_tile.join_tokens %tl1, %tl2 : !cuda_tile.token
      %prod = cuda_tile.mulf %vx, %vy, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      %next = cuda_tile.addf %acc, %prod, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.continue %next, %tlj
    }
    %t_end = cuda_tile.store_ptr_tko %out, %acc_out, %t_for, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}`
		mod, err := tileir.ParseString(src)
		if err != nil {
			t.Fatal(err)
		}
		// Dot product of [2,3,4] and [5,6,7] = 10 + 18 + 28 = 56;
		// when flag > 0, starts at x[0]+y[0] = 7 -> 63.
		for _, tt := range []struct {
			flag float32
			want float32
		}{
			{1, 63},
			{-1, 56},
		} {
			out := []float32{-1}
			err := evalModule(mod, [3]int{1, 1, 1}, map[string][]float32{
				"x":    {2, 3, 4},
				"y":    {5, 6, 7},
				"flag": {tt.flag},
				"out":  out,
			})
			if err != nil {
				t.Fatalf("flag=%v: %v", tt.flag, err)
			}
			if out[0] != tt.want {
				t.Fatalf("flag=%v: out = %v, want %v", tt.flag, out[0], tt.want)
			}
		}
	})
}

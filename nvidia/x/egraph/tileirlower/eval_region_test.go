package tileirlower

import (
	"fmt"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/tileir"
)

var (
	scalarF32 = tileir.NewTile(nil, tileir.Float32).String()
	scalarPtr = tileir.NewTile(nil, tileir.NewPointer(tileir.Float32)).String()
	tokenType = tileir.Token.String()
)

// regionKernel wraps body, which computes the scalar %r from the scalar
// f32 parameter %x, in an entry that stores %r to %out.
func regionKernel(body string) string {
	return fmt.Sprintf(`cuda_tile.module @m {
  cuda_tile.entry @k(%%x: %[1]s, %%out: %[2]s) {
    %%t0 = cuda_tile.make_token : %[3]s
%[4]s
    %%t1 = cuda_tile.store_ptr_tko %%out, %%r, %%t0, {memory_ordering_semantics = weak} : %[3]s
    cuda_tile.return
  }
}
`, scalarF32, scalarPtr, tokenType, body)
}

// loopBody sums, for iv in [lb, ub) by step, the reduction under combine
// of the eight values (i+1) + x. carried is what continue passes on.
func loopBody(lb, ub, step int, unsignedCmp bool, combine, carried string) string {
	attrs := ""
	if unsignedCmp {
		attrs = ", {unsignedCmp}"
	}
	if combine == "addf" {
		combine = "addf %a, %b, {rounding_mode = nearest_even}"
	} else {
		combine += " %a, %b"
	}
	return fmt.Sprintf(`    %%c = cuda_tile.constant {value = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]} : !cuda_tile.tile<8xf32>
    %%xr = cuda_tile.reshape %%x : !cuda_tile.tile<1xf32>
    %%xb = cuda_tile.broadcast %%xr : !cuda_tile.tile<8xf32>
    %%v = cuda_tile.addf %%c, %%xb, {rounding_mode = nearest_even} : !cuda_tile.tile<8xf32>
    %%lb = cuda_tile.constant {value = %d} : !cuda_tile.tile<i32>
    %%ub = cuda_tile.constant {value = %d} : !cuda_tile.tile<i32>
    %%st = cuda_tile.constant {value = %d} : !cuda_tile.tile<i32>
    %%z = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    %%r = cuda_tile.for %%lb, %%ub, %%st, %%z%s : !cuda_tile.tile<f32> {
    ^bb0(%%iv: !cuda_tile.tile<i32>, %%acc: !cuda_tile.tile<f32>):
      %%s = cuda_tile.reduce %%v, {dim = 0, identities = [0e+00 : f32]} : !cuda_tile.tile<f32> {
      ^bb0(%%a: !cuda_tile.tile<f32>, %%b: !cuda_tile.tile<f32>):
        %%ab = cuda_tile.%s : !cuda_tile.tile<f32>
        cuda_tile.yield %%ab
      }
      %%n = cuda_tile.addf %%acc, %%s, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.continue %s
    }`, lb, ub, step, attrs, combine, carried)
}

// loopWant computes loopBody's result directly. The values are small
// integers plus a half, so every f32 sum is exact.
func loopWant(x float64, lb, ub, step int, unsignedCmp bool, combine string, carryInit bool) float64 {
	s := 0.0
	for i := range 8 {
		v := float64(i+1) + x
		if combine == "addf" {
			s += v
		} else {
			s = math.Max(s, v)
		}
	}
	less := func(a, b int32) bool { return a < b }
	if unsignedCmp {
		less = func(a, b int32) bool { return uint32(a) < uint32(b) }
	}
	acc := 0.0
	for iv := int32(lb); less(iv, int32(ub)); iv += int32(step) {
		if !carryInit {
			acc += s
		}
	}
	return acc
}

// matrixBody reduces the 2x4 tile [[1 2 3 4] [5 6 7 8]] + x along dim
// with addf, then the remaining vector with maxf.
func matrixBody(dim int) string {
	n := 2
	if dim == 0 {
		n = 4
	}
	return fmt.Sprintf(`    %%c = cuda_tile.constant {value = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]} : !cuda_tile.tile<2x4xf32>
    %%xr = cuda_tile.reshape %%x : !cuda_tile.tile<1x1xf32>
    %%xb = cuda_tile.broadcast %%xr : !cuda_tile.tile<2x4xf32>
    %%v = cuda_tile.addf %%c, %%xb, {rounding_mode = nearest_even} : !cuda_tile.tile<2x4xf32>
    %%sums = cuda_tile.reduce %%v, {dim = %d, identities = [0e+00 : f32]} : !cuda_tile.tile<%dxf32> {
    ^bb0(%%a: !cuda_tile.tile<f32>, %%b: !cuda_tile.tile<f32>):
      %%ab = cuda_tile.addf %%a, %%b, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.yield %%ab
    }
    %%r = cuda_tile.reduce %%sums, {dim = 0, identities = [-Inf : f32]} : !cuda_tile.tile<f32> {
    ^bb0(%%p: !cuda_tile.tile<f32>, %%q: !cuda_tile.tile<f32>):
      %%pq = cuda_tile.maxf %%p, %%q : !cuda_tile.tile<f32>
      cuda_tile.yield %%pq
    }`, dim, n)
}

func matrixWant(x float64, dim int) float64 {
	var sums []float64
	if dim == 1 {
		sums = make([]float64, 2)
	} else {
		sums = make([]float64, 4)
	}
	for i := range 2 {
		for j := range 4 {
			v := float64(i*4+j+1) + x
			if dim == 1 {
				sums[i] += v
			} else {
				sums[j] += v
			}
		}
	}
	m := math.Inf(-1)
	for _, s := range sums {
		m = math.Max(m, s)
	}
	return m
}

// TestEvalRegions interprets for and reduce through evalModule, which
// encodes, decodes and interprets the module, against values computed
// directly in Go. Each mutant must also change the output of its base.
func TestEvalRegions(t *testing.T) {
	const x = 0.5
	tests := []struct {
		name string
		body string
		want float64
		base string // the case this one mutates, if any
	}{
		{"loop", loopBody(0, 5, 1, false, "addf", "%n"), loopWant(x, 0, 5, 1, false, "addf", false), ""},
		{"loop maxf", loopBody(0, 5, 1, false, "maxf", "%n"), loopWant(x, 0, 5, 1, false, "maxf", false), "loop"},
		{"loop step 2", loopBody(0, 5, 2, false, "addf", "%n"), loopWant(x, 0, 5, 2, false, "addf", false), "loop"},
		{"loop continue init", loopBody(0, 5, 1, false, "addf", "%acc"), loopWant(x, 0, 5, 1, false, "addf", true), "loop"},
		{"negative bounds", loopBody(-2, 2, 1, false, "addf", "%n"), loopWant(x, -2, 2, 1, false, "addf", false), ""},
		{"negative bounds unsigned", loopBody(-2, 2, 1, true, "addf", "%n"), loopWant(x, -2, 2, 1, true, "addf", false), "negative bounds"},
		{"matrix dim 1", matrixBody(1), matrixWant(x, 1), ""},
		{"matrix dim 0", matrixBody(0), matrixWant(x, 0), "matrix dim 1"},
	}
	got := make(map[string]float64)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mod, err := tileir.ParseString(regionKernel(tt.body))
			if err != nil {
				t.Fatal(err)
			}
			out := []float32{float32(math.NaN())}
			if err := evalModule(mod, [3]int{1, 1, 1}, map[string][]float32{"x": {x}, "out": out}); err != nil {
				t.Fatal(err)
			}
			got[tt.name] = float64(out[0])
			if got[tt.name] != tt.want {
				t.Fatalf("out = %v, want %v", out[0], tt.want)
			}
			if b, ok := got[tt.base]; ok && b == got[tt.name] {
				t.Fatalf("mutant of %q leaves the output at %v", tt.base, b)
			}
		})
	}
}

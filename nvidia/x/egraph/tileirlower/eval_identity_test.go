package tileirlower

import (
	"fmt"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/tileir"
)

// identityBody reduces the eight values (i+1) * x under combine, starting
// from identity.
func identityBody(combine, identity string) string {
	return fmt.Sprintf(`    %%c = cuda_tile.constant {value = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]} : !cuda_tile.tile<8xf32>
    %%xr = cuda_tile.reshape %%x : !cuda_tile.tile<1xf32>
    %%xb = cuda_tile.broadcast %%xr : !cuda_tile.tile<8xf32>
    %%v = cuda_tile.mulf %%c, %%xb, {rounding_mode = nearest_even} : !cuda_tile.tile<8xf32>
    %%r = cuda_tile.reduce %%v, {dim = 0, identities = [%s : f32]} : !cuda_tile.tile<f32> {
    ^bb0(%%a: !cuda_tile.tile<f32>, %%b: !cuda_tile.tile<f32>):
      %%ab = cuda_tile.%s : !cuda_tile.tile<f32>
      cuda_tile.yield %%ab
    }`, identity, combine)
}

// TestEvalReduceIdentities checks each identity survives encode, decode
// and interpretation, using inputs where a wrong identity changes the
// result.
func TestEvalReduceIdentities(t *testing.T) {
	add := "addf %a, %b, {rounding_mode = nearest_even}"
	mul := "mulf %a, %b, {rounding_mode = nearest_even}"
	negZero := math.Copysign(0, -1)
	tests := []struct {
		name     string
		combine  string
		identity string
		x        float64
		want     float64
	}{
		{"sum +0 over -0", add, "0e+00", negZero, 0},
		{"sum -0 over -0", add, "-0e+00", negZero, negZero},
		{"sum", add, "0e+00", 0.5, 18},
		{"max -inf", "maxf %a, %b", "-Inf", -1, -1},
		{"min +inf", "minf %a, %b", "+Inf", 1, 1},
		{"prod 1", mul, "1e+00", 1, 40320},
		{"max -inf nan input", "maxf %a, %b", "-Inf", math.NaN(), math.Inf(-1)},
		{"max -inf nan propagate", "maxf %a, %b, {propagate_nan}", "-Inf", math.NaN(), math.NaN()},
		{"sum nan identity", add, "0x7FC00000", 1, math.NaN()},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mod, err := tileir.ParseString(regionKernel(identityBody(tt.combine, tt.identity)))
			if err != nil {
				t.Fatal(err)
			}
			out := []float32{42}
			if err := evalModule(mod, [3]int{1, 1, 1}, map[string][]float32{"x": {float32(tt.x)}, "out": out}); err != nil {
				t.Fatal(err)
			}
			got := float64(out[0])
			same := got == tt.want && math.Signbit(got) == math.Signbit(tt.want) || math.IsNaN(got) && math.IsNaN(tt.want)
			if !same {
				t.Fatalf("out = %v (signbit %v), want %v", got, math.Signbit(got), tt.want)
			}
		})
	}
}

package lower

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// TestEvalMaxMinNaN checks maxf and minf with and without propagate_nan:
// without it a NaN operand gives the other operand, and with it the
// result is a NaN, as Go's max and min are; either way +0 is greater
// than -0.
func TestEvalMaxMinNaN(t *testing.T) {
	nan, inf, zero, negzero := math.NaN(), math.Inf(1), 0.0, math.Copysign(0, -1)
	x := []float64{nan, 1, nan, zero, negzero, negzero, math.Inf(-1), 2}
	y := []float64{1, nan, nan, negzero, zero, negzero, inf, -3}
	tests := []struct {
		name string
		emit func(b *tilebuild.Builder, x, y string) string
		want []float64
	}{
		{"maxf", func(b *tilebuild.Builder, x, y string) string {
			return b.MaxF(x, y, tileir.NewTile([]int64{8}, tileir.Float64))
		}, []float64{1, 1, nan, zero, zero, negzero, inf, 2}},
		{"minf", func(b *tilebuild.Builder, x, y string) string {
			return b.MinF(x, y, tileir.NewTile([]int64{8}, tileir.Float64))
		}, []float64{1, 1, nan, negzero, negzero, negzero, math.Inf(-1), -3}},
		{"maxf propagate_nan", func(b *tilebuild.Builder, x, y string) string {
			return b.MaxFNaN(x, y, tileir.NewTile([]int64{8}, tileir.Float64))
		}, []float64{nan, nan, nan, zero, zero, negzero, inf, 2}},
		{"minf propagate_nan", func(b *tilebuild.Builder, x, y string) string {
			return b.MinFNaN(x, y, tileir.NewTile([]int64{8}, tileir.Float64))
		}, []float64{nan, nan, nan, negzero, negzero, negzero, math.Inf(-1), -3}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mod := typedKernel(8, tileir.Float64, tileir.Float64, tt.emit)
			if err := mod.CheckOpTable(); err != nil {
				t.Fatal(err)
			}
			z := make([]float64, 8)
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": x, "y": y, "z": z}); err != nil {
				t.Fatal(err)
			}
			for i, want := range tt.want {
				same := math.IsNaN(want) && math.IsNaN(z[i]) || math.Float64bits(want) == math.Float64bits(z[i])
				if !same {
					t.Errorf("element %d: %v and %v give %v, want %v", i, x[i], y[i], z[i], want)
				}
			}
		})
	}
}

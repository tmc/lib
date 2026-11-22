package attnres_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/attnres"
)

func ExampleMix() {
	out, err := attnres.Mix([]float64{1, 0, 0, 1}, []float64{0, 0}, 2, 1, 2, 0.5)
	fmt.Println(out, err)
	// Output: [0.5 0.5] <nil>
}

func TestMix(t *testing.T) {
	log3 := math.Sqrt2 * math.Log(3)
	for _, test := range []struct {
		name                 string
		sources, queries     []float64
		count, tokens, width int
		epsilon              float64
		want                 []float64
	}{
		{"query and token order", []float64{1, 0, -1, 0, 0, 1, 0, -1}, []float64{log3, 0, 0, log3},
			2, 2, 2, 0.5, []float64{0.75, 0.25, -0.25, -0.75, 0.25, 0.75, -0.75, -0.25}},
		{"stable softmax", []float64{1, 0, 0, 1}, []float64{2000, 1000},
			2, 1, 2, 0.5, []float64{1, 0}},
		{"one source", []float64{3, 0}, []float64{-8, 5},
			1, 1, 2, 4.5, []float64{1, 0}},
		{"independent source norms", []float64{2, 0, 0, 1}, []float64{0, 0},
			2, 1, 2, 0.5, []float64{1 / math.Sqrt(2.5), 0.5}},
		{"zero source values", []float64{0, 0}, []float64{5, 4},
			1, 1, 2, 0.5, []float64{0, 0}},
	} {
		t.Run(test.name, func(t *testing.T) {
			got, err := attnres.Mix(test.sources, test.queries, test.count, test.tokens, test.width, test.epsilon)
			if err != nil || len(got) != len(test.want) {
				t.Fatalf("Mix = %v, %v, want %v", got, err, test.want)
			}
			for i, want := range test.want {
				if math.IsNaN(got[i]) || math.Abs(got[i]-want) > 1e-12 {
					t.Errorf("output element %d = %g, want %g", i, got[i], want)
				}
			}
		})
	}
}

func TestMixInvalid(t *testing.T) {
	for _, test := range []struct {
		name                 string
		sources, queries     []float64
		count, tokens, width int
		epsilon              float64
	}{
		{"no sources", nil, []float64{1}, 0, 1, 1, 1},
		{"no tokens", nil, []float64{1}, 1, 0, 1, 1},
		{"no queries", []float64{1}, nil, 1, 1, 1, 1},
		{"wrong source layout", []float64{1, 1, 1}, []float64{1}, 1, 2, 1, 1},
		{"wrong query width", []float64{1, 1}, []float64{1}, 1, 1, 2, 1},
		{"overflowing shape", []float64{1}, []float64{1}, math.MaxInt/2 + 1, 2, 1, 1},
		{"zero epsilon", []float64{1}, []float64{1}, 1, 1, 1, 0},
		{"nonfinite epsilon", []float64{1}, []float64{1}, 1, 1, 1, math.NaN()},
		{"nonfinite source", []float64{math.NaN()}, []float64{1}, 1, 1, 1, 1},
		{"overflowing norm", []float64{math.MaxFloat64}, []float64{1}, 1, 1, 1, 1},
		{"nonfinite query", []float64{1}, []float64{math.Inf(1)}, 1, 1, 1, 1},
		{"overflowing score", []float64{1, 1}, []float64{math.MaxFloat64, math.MaxFloat64}, 1, 1, 2, 1},
	} {
		t.Run(test.name, func(t *testing.T) {
			got, err := attnres.Mix(test.sources, test.queries, test.count, test.tokens, test.width, test.epsilon)
			if got != nil || err == nil {
				t.Errorf("Mix = %v, %v, want nil and an error", got, err)
			}
		})
	}
}

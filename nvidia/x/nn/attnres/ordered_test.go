package attnres

import (
	"fmt"
	"math"
	"strings"
	"testing"
)

func ExampleOrdered2304Source() {
	fmt.Println(Ordered2304Entry, len(Ordered2304Source()) > 0)
	// Output: attnres_ordered_2304 true
}

func TestOrderedSourceABI(t *testing.T) {
	source := strings.Join(strings.Fields(Ordered2304Source()), " ")
	want := fmt.Sprintf(
		"__launch_bounds__(threads) void %s(const bf16 *stack, const bf16 *last, const bf16 *addend, const float *queries, const bf16 *norm, float *fp32_out, bf16 *bf16_out, unsigned num_stack, float eps, float norm_eps)",
		Ordered2304Entry)
	for _, part := range []string{
		want,
		fmt.Sprintf("constexpr unsigned width = %d;", Ordered2304Width),
		fmt.Sprintf("constexpr unsigned threads = %d;", orderedThreads),
		"constexpr unsigned max_sources = 5;",
	} {
		if !strings.Contains(source, part) {
			t.Errorf("ordered CUDA source is missing %q", part)
		}
	}
}

func TestOrderedShape(t *testing.T) {
	const w = Ordered2304Width
	for _, test := range []struct {
		name                                           string
		stack, last, addend, queries, norm, fp32, bf16 int
		eps, normEps                                   float32
		rows, completed                                uint32
	}{
		{"only last, FP32", 0, w, 0, 2 * w, 0, 2 * w, 0, 1, 0, 2, 0},
		{"full stack, addend and weighted BF16 norm", 4 * w, w, w, 3 * w, 3 * w, 0, 3 * w, 1, 1, 3, 4},
		{"no last", 0, 0, 0, w, 0, w, 0, 1, 0, 0, 0},
		{"too many sources", 5 * w, w, 0, w, 0, w, 0, 1, 0, 0, 0},
		{"bad stack stride", w + 1, w, 0, w, 0, w, 0, 1, 0, 0, 0},
		{"truncated addend", 0, w, w - 1, w, 0, w, 0, 1, 0, 0, 0},
		{"truncated query", 0, w, 0, w - 1, 0, w, 0, 1, 0, 0, 0},
		{"both outputs", 0, w, 0, w, w, w, w, 1, 1, 0, 0},
		{"missing output", 0, w, 0, w, 0, 0, 0, 1, 1, 0, 0},
		{"missing BF16 norm", 0, w, 0, w, 0, 0, w, 1, 1, 0, 0},
		{"nonfinite norm epsilon", 0, w, 0, w, w, 0, w, 1, float32(math.NaN()), 0, 0},
		{"zero source epsilon", 0, w, 0, w, 0, w, 0, 0, 0, 0, 0},
	} {
		t.Run(test.name, func(t *testing.T) {
			rows, completed, err := orderedShape(test.stack, test.last, test.addend, test.queries, test.norm,
				test.fp32, test.bf16, test.eps, test.normEps)
			if (err != nil) != (test.rows == 0) || rows != test.rows || completed != test.completed {
				t.Errorf("orderedShape = %d, %d, %v, want %d, %d", rows, completed, err, test.rows, test.completed)
			}
		})
	}
}

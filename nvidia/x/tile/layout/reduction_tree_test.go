package layout_test

import (
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleSameReductionTree() {
	a, _ := layout.NewLayout(layout.IntShape(4), layout.F2Stride(1, 2))
	b, _ := layout.NewLayout(layout.IntShape(4), layout.F2Stride(1, 3))
	fmt.Println(layout.SameReductionTree(a, b))
	// Output: true
}

func TestSameReductionTree(t *testing.T) {
	// Columns are packed low-bit first, as in the writeup's register/lane order.
	for _, tt := range []struct {
		name   string
		a, b   []int
		levels []int
		want   bool
	}{
		{"one operand", nil, nil, nil, true},
		{"lane controls register", []int{1, 2}, []int{1, 3}, nil, true},
		{"register controls lane", []int{1, 2}, []int{3, 2}, nil, false},
		{"swap register and lane", []int{1, 2}, []int{2, 1}, nil, false},
		{"duplicate operands", []int{1, 2}, []int{1, 1}, nil, false},
		{"prefill and decode", []int{2, 1}, []int{2, 3}, nil, true},
		{"warp controls lower bits", []int{1, 2, 4}, []int{1, 3, 7}, nil, true},
		{"atom swaps bits", []int{1, 2, 4}, []int{2, 1, 7}, []int{2, 1}, true},
		{"atom singular block", []int{1, 2, 4}, []int{3, 3, 4}, []int{2, 1}, false},
		{"crosses atom boundary", []int{1, 2, 4}, []int{1, 6, 4}, []int{2, 1}, false},
		{"scaled atom blocks", []int{1, 2, 4, 8, 16, 32}, []int{2, 1, 4, 8, 33, 16}, []int{4, 2}, true},
		{"different sizes", []int{1, 2}, []int{1}, nil, false},
		{"outside logical range", []int{1, 2}, []int{1, 4}, nil, false},
		{"invalid level width", []int{1, 2}, []int{1, 2}, []int{0, 2}, false},
		{"incomplete levels", []int{1, 2}, []int{1, 2}, []int{1}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			makeLayout := func(cols []int) layout.Layout {
				t.Helper()
				l, err := layout.NewLayout(layout.IntShape(1<<len(cols)), layout.F2Stride(cols...))
				if err != nil {
					t.Fatal(err)
				}
				return l
			}
			a, b := makeLayout(tt.a), makeLayout(tt.b)
			if got := layout.SameReductionTree(a, b, tt.levels...); got != tt.want {
				t.Errorf("SameReductionTree(a, b) = %t, want %t", got, tt.want)
			}
			if got := layout.SameReductionTree(b, a, tt.levels...); got != tt.want {
				t.Errorf("SameReductionTree(b, a) = %t, want %t", got, tt.want)
			}
		})
	}
}

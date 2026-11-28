package qwen35

import (
	"slices"
	"testing"
)

func TestNextLinearRows(t *testing.T) {
	cfg := &Config{LinearNumKeyHeads: 2, LinearNumValueHeads: 4, LinearKeyHeadDim: 1, LinearValueHeadDim: 1}
	got := nextLinearRows(cfg)
	want := [][]int{
		{0, 6, 1, 7, 2, 3, 8, 9},
		{4, 5, 10, 11},
		{2, 3, 6, 7},
		{0, 1, 4, 5},
	}
	for i, part := range got {
		if !slices.Equal(part.rows, want[i]) {
			t.Errorf("projection %d: got %v, want %v", i, part.rows, want[i])
		}
	}
}

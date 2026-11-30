package launchcheck

import (
	"strings"
	"testing"
)

func TestGrid(t *testing.T) {
	for _, tt := range []struct {
		name string
		grid [3]uint64
		axis string
	}{
		{"limit", [3]uint64{1<<31 - 1, 65535, 65535}, ""},
		{"zero", [3]uint64{1, 0, 1}, "y"},
		{"x", [3]uint64{1 << 31, 1, 1}, "x"},
		{"x before narrowing", [3]uint64{1<<32 + 1, 1, 1}, "x"},
		{"y", [3]uint64{1, 65536, 1}, "y"},
		{"z", [3]uint64{1, 1, 65536}, "z"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := Grid(tt.grid[0], tt.grid[1], tt.grid[2])
			if tt.axis == "" && err != nil ||
				tt.axis != "" && (err == nil || !strings.Contains(err.Error(), "grid "+tt.axis)) {
				t.Fatalf("Grid(%v) = %v, want axis %q", tt.grid, err, tt.axis)
			}
		})
	}
}

func ExampleGrid() {
	if err := Grid(256, 2, 1); err != nil {
		panic(err)
	}
	// Output:
}

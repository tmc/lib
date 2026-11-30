package receipt

import (
	"math"
	"strconv"
	"testing"
)

func TestGridDimsLimits(t *testing.T) {
	for _, tt := range []struct {
		name string
		rule GridRule
		n    int64
		want [3]uint32
	}{
		{"largest x", CeilDiv1DGrid(1), math.MaxUint32, [3]uint32{math.MaxUint32, 1, 1}},
		{"oversized x", CeilDiv1DGrid(1), 1 << 32, [3]uint32{}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dims, err := tt.rule.GridDims(tt.n)
			if dims != tt.want || (err != nil) != (tt.want == [3]uint32{}) {
				t.Fatalf("got %v, %v; want %v", dims, err, tt.want)
			}
		})
	}
}

func TestGridDimsNoAdditionOverflow(t *testing.T) {
	if strconv.IntSize < 64 {
		t.Skip("test requires a wide tile")
	}
	elems := int64(1 << 33)
	dims, err := CeilDiv1DGrid(int(elems)).GridDims(math.MaxInt64)
	if want := ([3]uint32{1 << 30, 1, 1}); err != nil || dims != want {
		t.Fatalf("got %v, %v; want %v", dims, err, want)
	}
}

func TestGridDims2DLimits(t *testing.T) {
	grid := Tile2DGrid(4, 4)
	dims, err := grid.GridDims2D(4*math.MaxUint32, 4*math.MaxUint32)
	if want := ([3]uint32{math.MaxUint32, math.MaxUint32, 1}); err != nil || dims != want {
		t.Fatalf("got %v, %v; want %v", dims, err, want)
	}
	for _, shape := range [][2]int64{{1, math.MaxInt64}, {1, 4 << 32}, {4 << 32, 1}, {math.MaxInt64, 1}} {
		if dims, err := grid.GridDims2D(shape[0], shape[1]); err == nil {
			t.Errorf("shape %v unexpectedly admitted as %v", shape, dims)
		}
	}
}

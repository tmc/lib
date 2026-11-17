package shape_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/shape"
)

func ExampleInferGrid_tiled() {
	tensor, _ := shape.New(1000, 96)
	tile, _ := shape.New(128, 32)
	grid, err := shape.InferGrid(tensor, tile)
	fmt.Println(grid, err)
	// Output: (8, 3, 1) <nil>
}

func ExampleGrid3D() {
	grid := shape.Grid3D{X: 8, Y: 3, Z: 1}
	fmt.Println(grid.Dims(), grid.Equal(shape.Grid3D{X: 8, Y: 3, Z: 1}), grid.IsZero())
	// Output: [8 3 1] true false
}

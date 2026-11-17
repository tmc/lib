package egraph_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

func ExampleTileNormalizedProjection_Grid() {
	grid, err := (egraph.TileNormalizedProjection{M: 3, N: 65, K: 17}).Grid()
	fmt.Println(grid, err)
	// Output: [5 3 1] <nil>
}

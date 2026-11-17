package layout_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleSpatialTiling_Validate() {
	f := layout.NewIndexFactorization(
		[]layout.StorageLevel{layout.LevelRegister, layout.LevelShared, layout.LevelDRAM},
		map[layout.StorageLevel]map[string]int{
			layout.LevelRegister: {"M": 1},
			layout.LevelShared:   {"M": 4},
			layout.LevelDRAM:     {"M": 2},
		})
	s := layout.NewSpatialTiling(map[string]int{"M": 2}, map[string]int{"M": 4})
	fmt.Println(s.Validate(f, map[string]int{"M": 8}))
	fmt.Println(s.TotalWarps())
	// Output:
	// <nil>
	// 4
}

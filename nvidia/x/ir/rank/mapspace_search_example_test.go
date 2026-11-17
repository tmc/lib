package rank_test

import (
	"context"
	"fmt"
	cudasearch "github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleLinearPrunedSearch_Search() {
	levels := []layout.StorageLevel{layout.LevelRegister, layout.LevelShared, layout.LevelDRAM}
	fact := layout.NewIndexFactorization(levels, map[layout.StorageLevel]map[string]int{
		layout.LevelRegister: {"B": 1, "M": 1, "N": 1, "K": 1},
		layout.LevelShared:   {"B": 1, "M": 4, "N": 4, "K": 4},
		layout.LevelDRAM:     {"B": 1, "M": 1, "N": 1, "K": 1},
	})
	search := cudasearch.NewLinearPrunedSearch(
		[]layout.IndexFactorization{fact}, nil, nil,
		layout.HardwareConstraints{MaxSharedMemoryPerBlock: 1024},
		map[layout.TensorRole]int{layout.TensorA: 2, layout.TensorB: 2, layout.TensorC: 4},
		map[string]int{"B": 1, "M": 4, "N": 4, "K": 4},
	)
	stats, err := search.Search(context.Background())
	fmt.Println(err, stats.EvaluatedCandidates)
	// Output: <nil> 1
}

package rank_test

import (
	"context"
	"fmt"
	cudasearch "github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleMapSpaceSearchResult() {
	problem := map[string]int{"B": 1, "M": 2, "N": 2, "K": 2}
	fact := layout.NewIndexFactorization([]layout.StorageLevel{layout.LevelL2, layout.LevelDRAM}, map[layout.StorageLevel]map[string]int{
		layout.LevelL2: {"B": 1, "M": 1, "N": 1, "K": 1}, layout.LevelDRAM: problem,
	})
	orders := []layout.LoopPermutation{
		layout.NewLoopPermutation(map[layout.StorageLevel][]string{layout.LevelDRAM: {"K", "M", "N"}}),
		layout.NewLoopPermutation(map[layout.StorageLevel][]string{layout.LevelDRAM: {"M", "N", "K"}}),
	}
	sizes := map[layout.TensorRole]int{layout.TensorA: 1, layout.TensorB: 1, layout.TensorC: 1}
	search := cudasearch.NewLinearPrunedSearch([]layout.IndexFactorization{fact}, orders, nil, layout.HardwareConstraints{}, sizes, problem)
	stats, err := search.Search(context.Background())
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(stats.Best.Mapping.Permutation.Orders[layout.LevelDRAM])
	fmt.Println(stats.Best.Movement.DRAM.TotalBytes, stats.BestIntensity)
	// Output:
	// [M N K]
	// 20 0.8
}

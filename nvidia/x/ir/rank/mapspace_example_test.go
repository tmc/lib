package rank_test

import (
	"context"
	"fmt"
	cudasearch "github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleLinearPrunedSearch_Search_unitFactors() {
	problem := map[string]int{"B": 1, "M": 1, "N": 1, "K": 1}
	fact := layout.NewIndexFactorization(
		[]layout.StorageLevel{layout.LevelRegister, layout.LevelShared, layout.LevelDRAM},
		map[layout.StorageLevel]map[string]int{
			layout.LevelRegister: problem,
			layout.LevelShared:   problem,
			layout.LevelDRAM:     problem,
		})
	dtypes := map[layout.TensorRole]int{layout.TensorA: 4, layout.TensorB: 4, layout.TensorC: 4}
	limits := layout.HardwareConstraints{MaxSharedMemoryPerBlock: 1024, MaxRegistersPerBlock: 1024, MaxThreadsPerBlock: 32}
	perms := []layout.LoopPermutation{{Orders: map[layout.StorageLevel][]string{layout.LevelShared: nil}}}
	search := cudasearch.NewLinearPrunedSearch([]layout.IndexFactorization{fact}, perms, nil, limits, dtypes, problem)
	stats, err := search.Search(context.Background())
	fmt.Println(stats.EvaluatedCandidates, stats.DownstreamSkipped, err)
	// Output: 1 0 <nil>
}

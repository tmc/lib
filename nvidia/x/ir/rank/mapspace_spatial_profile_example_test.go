package rank_test

import (
	"context"
	"fmt"

	cudasearch "github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleLinearPrunedSearch_Search_spatialProfile() {
	levels := []layout.StorageLevel{layout.LevelRegister, layout.LevelShared, layout.LevelL2, layout.LevelDRAM}
	factors := map[layout.StorageLevel]map[string]int{}
	for _, l := range levels {
		factors[l] = map[string]int{"B": 1, "M": 1, "N": 1, "K": 1}
	}
	factors[layout.LevelL2]["M"] = 2
	factors[layout.LevelDRAM]["N"] = 2
	factors[layout.LevelDRAM]["K"] = 2
	search := cudasearch.NewLinearPrunedSearch([]layout.IndexFactorization{layout.NewIndexFactorization(levels, factors)}, nil, nil, layout.HardwareConstraints{}, map[layout.TensorRole]int{layout.TensorA: 1, layout.TensorB: 1, layout.TensorC: 1}, map[string]int{"B": 1, "M": 2, "N": 2, "K": 2})
	search.SpatialTilings = []layout.SpatialTiling{layout.NewSpatialTiling(map[string]int{"M": 2}, nil), layout.NewSpatialTiling(map[string]int{"N": 2}, nil)}
	search.SpatialProfile = &diag.GEMMSpatialProfile{}
	stats, err := search.Search(context.Background())
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(stats.EvaluatedCandidates, stats.Best.Mapping.Spatial.CTAMesh["N"], stats.Best.Movement.DRAM.TotalBytes)
	// Output: 2 2 16
}

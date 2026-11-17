package rank_test

import (
	"bytes"
	"context"
	"fmt"
	cudatensor "github.com/tmc/lib/nvidia/x/ir/graph"
	cudasearch "github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleSearchTimeloopGEMM() {
	g := &cudatensor.EinsumGraph{
		Nodes: []cudatensor.EinsumNode{{
			ID: "mm", Equation: "mk,kn->mn", Inputs: []string{"", ""},
			InputTensors:  []cudatensor.TensorInfo{{Name: "act"}, {Name: "wt"}},
			OutputTensors: []cudatensor.TensorInfo{{Name: "out"}},
		}},
		Shape: map[string]string{"M": "4", "N": "6", "K": "8"},
	}
	canonical, err := cudatensor.CanonicalizeRanks(g)
	if err != nil {
		fmt.Println(err)
		return
	}
	var workload bytes.Buffer
	if err := cudatensor.ExportTimeloopWorkload(canonical, &workload); err != nil {
		fmt.Println(err)
		return
	}

	levels := []layout.StorageLevel{layout.LevelShared, layout.LevelDRAM}
	tiles := func(shared, dram map[string]int) layout.IndexFactorization {
		return layout.NewIndexFactorization(levels, map[layout.StorageLevel]map[string]int{
			layout.LevelShared: shared,
			layout.LevelDRAM:   dram,
		})
	}
	result, err := cudasearch.SearchTimeloopGEMM(context.Background(), &workload, cudasearch.TimeloopGEMMOptions{
		Einsum:       "mm",
		MaxBytes:     1 << 20,
		ElementBytes: map[string]int{"act": 1, "wt": 2, "out": 4},
		Factorizations: []layout.IndexFactorization{
			tiles(map[string]int{"B": 1, "M": 4, "N": 6, "K": 8}, map[string]int{"B": 1, "M": 1, "N": 1, "K": 1}),
			tiles(map[string]int{"B": 1, "M": 2, "N": 3, "K": 4}, map[string]int{"B": 1, "M": 2, "N": 2, "K": 2}),
		},
		Constraints: layout.HardwareConstraints{MaxSharedMemoryPerBlock: 64},
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	stats := result.Stats
	fmt.Println(result.TensorNames[layout.TensorA], result.TensorNames[layout.TensorB], result.TensorNames[layout.TensorC])
	fmt.Println(result.RankNames["A"], result.RankNames["B"], result.RankNames["C"])
	fmt.Println(stats.FactorizationsTested, stats.FactorizationsPruned, stats.EvaluatedCandidates)
	fmt.Println(stats.Best.TotalDRAM().TensorTransfers)
	// Output:
	// act wt out
	// M N K
	// 2 1 1
	// map[A:64 B:192 C:96]
}

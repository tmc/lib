package obsmodel_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func exampleHierarchy() (obsmodel.HierarchyMovement, error) {
	mapping := layout.MapSpace{
		Problem: map[string]int{"B": 1, "M": 2, "N": 2, "K": 2},
		Factorization: layout.NewIndexFactorization(
			[]layout.StorageLevel{layout.LevelL2, layout.LevelDRAM},
			map[layout.StorageLevel]map[string]int{
				layout.LevelL2:   {"B": 1, "M": 1, "N": 1, "K": 1},
				layout.LevelDRAM: {"B": 1, "M": 2, "N": 2, "K": 2},
			}),
		Permutation: layout.NewLoopPermutation(map[layout.StorageLevel][]string{
			layout.LevelDRAM: {"K", "M", "N"},
		}),
	}
	return obsmodel.AnalyticalGEMMHierarchy(mapping, map[layout.TensorRole]int{
		layout.TensorA: 1, layout.TensorB: 1, layout.TensorC: 1,
	})
}

func ExampleAnalyticalGEMMHierarchy() {
	report, err := exampleHierarchy()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(report.Levels[0].ResidentBytes, report.DRAM.ReadBytes, report.DRAM.WriteBytes)
	// Output: 3 16 8
}

func ExampleTensorMovement() {
	report, err := exampleHierarchy()
	if err != nil {
		fmt.Println(err)
		return
	}
	tensor := report.Levels[1].Tensors[layout.TensorC]
	fmt.Println(tensor.ResidentBytes, tensor.ReadBytes, tensor.WriteBytes)
	// Output: 4 4 8
}

func ExampleHierarchyLevel() {
	report, err := exampleHierarchy()
	if err != nil {
		fmt.Println(err)
		return
	}
	level := report.Levels[0]
	fmt.Println(level.Level, level.ResidentBytes)
	// Output: L2 3
}

func ExampleHierarchyMovement() {
	report, err := exampleHierarchy()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("%d levels, %d DRAM bytes, %.3f FLOPs/byte\n", len(report.Levels), report.DRAM.TotalBytes, report.DRAM.OperationalIntensity)
	// Output: 2 levels, 24 DRAM bytes, 0.667 FLOPs/byte
}

package obsmodel_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func spatialExample() (obsmodel.SpatialHierarchyMovement, error) {
	levels := []layout.StorageLevel{layout.LevelRegister, layout.LevelShared, layout.LevelL2, layout.LevelDRAM}
	factors := map[layout.StorageLevel]map[string]int{
		layout.LevelRegister: {"B": 1, "M": 1, "N": 1, "K": 1},
		layout.LevelShared:   {"B": 1, "M": 2, "N": 2, "K": 2},
		layout.LevelL2:       {"B": 1, "M": 2, "N": 1, "K": 1},
		layout.LevelDRAM:     {"B": 1, "M": 1, "N": 1, "K": 1},
	}
	orders := map[layout.StorageLevel][]string{}
	for _, l := range levels {
		orders[l] = []string{"B", "M", "N", "K"}
	}
	mapping := layout.MapSpace{Problem: map[string]int{"B": 1, "M": 4, "N": 2, "K": 2}, Factorization: layout.NewIndexFactorization(levels, factors), Permutation: layout.NewLoopPermutation(orders), Spatial: layout.NewSpatialTiling(map[string]int{"M": 2}, map[string]int{"N": 2})}
	return obsmodel.AnalyticalGEMMSpatial(mapping, map[layout.TensorRole]int{layout.TensorA: 1, layout.TensorB: 1, layout.TensorC: 1}, obsmodel.GEMMSpatialProfile{LaneMesh: map[string]int{"M": 2}})
}

func ExampleAnalyticalGEMMSpatial() {
	r, err := spatialExample()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(r.ComputeInstances, r.Movement.DRAM.TotalBytes)
	fmt.Println(r.Levels[0].Tensors[layout.TensorA].MaxResidentUnionBytes)
	// Output:
	// 8 20
	// 5
}

func ExampleGEMMSpatialProfile() {
	profile := obsmodel.GEMMSpatialProfile{LaneMesh: map[string]int{"M": 2}}
	fmt.Println(profile.LaneMesh["M"])
	// Output: 2
}

func ExampleSpatialTensorMovement() {
	r, err := spatialExample()
	if err != nil {
		fmt.Println(err)
		return
	}
	a := r.Levels[0].Tensors[layout.TensorA]
	fmt.Println(a.PerInstance.ResidentBytes, a.MaxResidentUnionBytes, a.ParentFanout)
	// Output: 1 5 4
}

func ExampleSpatialHierarchyLevel() {
	r, err := spatialExample()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(r.Levels[1].Level, r.Levels[1].Instances)
	// Output: Shared 2
}

func ExampleSpatialHierarchyMovement() {
	r, err := spatialExample()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(r.Movement.Levels[0].Tensors[layout.TensorA].ResidentBytes)
	// Output: 8
}

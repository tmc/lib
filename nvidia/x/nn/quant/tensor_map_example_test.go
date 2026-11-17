package quant_test

import (
	"fmt"

	nnquant "github.com/tmc/lib/nvidia/x/nn/quant"
)

func ExampleBoxDescriptor_ValidateTensorMap() {
	b := nnquant.BoxDescriptor{
		Rank: 2, DataType: nnquant.TypeFloat32, GlobalAddress: 4096,
		GlobalDims: [3]uint64{256, 8, 1}, GlobalStrides: [3]int64{1024, 0, 0},
		BoxDims: [3]uint32{256, 4, 1}, ElementStrides: [3]uint32{1, 1, 1},
	}
	fmt.Println(b.ValidateTensorMap(nnquant.ArchSM121a, nnquant.TensorMapTiledLoad))
	fmt.Println(b.ValidateTensorMap(nnquant.ArchSM121a, nnquant.TensorMapTiledStore))
	// Output:
	// <nil>
	// <nil>
}

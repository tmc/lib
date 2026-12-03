package lean_test

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/ir/lean"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func ExampleVerify() {
	tvC := &tileir.TensorViewType{Shape: []int64{256, 256}, Strides: []int64{256, 1}, ElementType: tileir.BFloat16}
	pvC := &tileir.PartitionViewType{TileShape: []int64{128, 128}, View: tvC, Padding: tileir.PadZero}

	mod := &tileir.Module{
		Name: "example_mod",
		Functions: []*tileir.Function{
			{
				Name:  "fill_c",
				Entry: true,
				Operations: []*tileir.Operation{
					{Results: []string{"%bx", "%by", "%bz"}, OpCode: "cuda_tile.get_tile_block_id"},
					{Results: []string{"%t0"}, OpCode: "cuda_tile.make_token"},
					{Results: []string{"%tvC"}, OpCode: "cuda_tile.make_tensor_view", TypeVal: tvC},
					{Results: []string{"%pvC"}, OpCode: "cuda_tile.make_partition_view", Operands: []string{"%tvC"}, TypeVal: pvC},
					{Results: []string{"%z"}, OpCode: "cuda_tile.constant", Attributes: "{value = 0.0}"},
					{Results: []string{"%t1"}, OpCode: "cuda_tile.store_view_tko", Operands: []string{"%z", "%pvC", "%bx", "%by", "%t0"}},
					{OpCode: "cuda_tile.return"},
				},
			},
		},
	}

	c := contract.LaunchContract{
		KernelName: "fill_c",
		TargetArch: "sm_103a",
		Grid:       contract.DimBounds{Min: contract.Dim3{X: 2, Y: 2, Z: 1}, Max: contract.Dim3{X: 2, Y: 2, Z: 1}},
		Block:      contract.DimBounds{Min: contract.Dim3{X: 128, Y: 1, Z: 1}, Max: contract.Dim3{X: 128, Y: 1, Z: 1}},
		Tensors: []contract.TensorDesc{
			{Name: "C", Role: contract.RoleOutput, Shape: []int64{256, 256}, Strides: []int64{256, 1}, TileShape: []int64{128, 128}, ElemBytes: 2, TMA: true},
		},
		Clauses: []contract.Clause{
			contract.ClauseNoOOB,
			contract.ClauseTMA16BAligned,
			contract.ClauseDisjointWrites,
			contract.ClauseWritesAllElems,
		},
	}

	cert, err := lean.Verify(context.Background(), mod, c, lean.VerifyOptions{DisableLean: true})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println("kernel:", cert.KernelName, "prover:", cert.Prover, "clauses:", len(cert.Clauses))
	// Output:
	// kernel: fill_c prover: structural clauses: 4
}

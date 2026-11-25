package contract_test

import (
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/x/ir/contract"
)

func ExampleCheckHostLaunch() {
	c := contract.LaunchContract{
		KernelName: "bf16_matmul",
		TargetArch: "sm_103a",
		Grid:       contract.DimBounds{Min: contract.Dim3{X: 1, Y: 1, Z: 1}},
		Block:      contract.DimBounds{Min: contract.Dim3{X: 128, Y: 1, Z: 1}},
		Tensors: []contract.TensorDesc{
			{
				Name:      "C",
				Role:      contract.RoleOutput,
				Shape:     []int64{256, 256},
				Strides:   []int64{256, 1},
				TileShape: []int64{128, 128},
				ElemBytes: 2,
				TMA:       true,
			},
		},
		Clauses: []contract.Clause{
			contract.ClauseTMA16BAligned,
			contract.ClauseWritesAllElems,
		},
	}

	err := contract.CheckHostLaunch(c, contract.HostLaunch{
		KernelName: "bf16_matmul",
		TargetArch: "sm_103a",
		Grid:       contract.Dim3{X: 2, Y: 2, Z: 1},
		Block:      contract.Dim3{X: 128, Y: 1, Z: 1},
		Tensors: []contract.HostTensor{
			{Name: "C", BaseAddr: 0x1000, Shape: []int64{256, 256}, Strides: []int64{256, 1}, ElemBytes: 2},
		},
	})
	fmt.Println("ok:", err == nil)
	// Output:
	// ok: true
}

func ExampleProofCertificate_VerifyDigest() {
	ir := []byte("cuda_tile.module @matmul {}")
	cert := &contract.ProofCertificate{
		KernelName:       "bf16_matmul",
		IRSHA256:         contract.SHA256Hex(ir),
		TargetArch:       "sm_103a",
		Clauses:          []contract.Clause{contract.ClauseNoOOB},
		Prover:           contract.ProverLean4,
		ToolchainVersion: "Lean 4.36.0",
		ZeroSorryAx:      true,
		VerifiedAt:       time.Date(2026, 11, 25, 0, 0, 0, 0, time.UTC),
	}
	fmt.Println("verified:", cert.VerifyDigest(ir, nil) == nil)
	// Output:
	// verified: true
}

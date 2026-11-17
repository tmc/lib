package rank_test

import (
	"fmt"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	qualify "github.com/tmc/lib/nvidia/x/ir/rank"
)

func ExampleRankStructuralBeam() {
	gemm := func(name string, k int) cudalower.SkinnyGEMM {
		return cudalower.SkinnyGEMM{Name: name, N: 256, K: k, MaxM: 4, Weight: cudalower.WeightBF16, Out: cudalower.BF16}
	}
	up, down := gemm("up", 256), gemm("down", 256)
	plan := &cudalower.Plan{
		Name: "mlp",
		Inputs: []cudalower.Tensor{
			{Name: "x", DType: cudalower.BF16, Shape: []int{4, 256}},
			{Name: "w_up", DType: cudalower.BF16, Shape: []int{256, 256}},
			{Name: "w_down", DType: cudalower.BF16, Shape: []int{256, 256}},
		},
		Temps:  []cudalower.Tensor{{Name: "h", DType: cudalower.BF16, Shape: []int{4, 256}}},
		Output: cudalower.Tensor{Name: "y", DType: cudalower.BF16, Shape: []int{4, 256}},
		Kernels: []cudalower.PlanKernel{
			{GEMM: &up, M: 4, Args: []string{"x", "w_up", "h"}},
			{GEMM: &down, M: 4, Args: []string{"h", "w_down", "y"}},
		},
	}
	base := qualify.StructuralBeamCandidate{Name: "mlp", Plan: plan, EstimatedNs: 5000}
	staged, err := qualify.StagedCandidates(base, 0, 2, cudalower.StagingSpace{Groups: 2, MaxSegments: 2, Microbatches: []int{2}, Limit: 10})
	if err != nil {
		panic(err)
	}
	ranked, declined := qualify.RankStructuralBeam(append([]qualify.StructuralBeamCandidate{base}, staged...))
	for _, c := range ranked {
		fmt.Println("ranked", c.Name)
	}
	for _, d := range declined {
		fmt.Printf("declined %s (%v): %s\n", d.Candidate.Name, d.Candidate.Staging, d.Reason())
	}
	// Output:
	// ranked mlp
	// declined mlp_staged1 ([0]@1 | [1]@1 x2): no concurrency fact for this device
}

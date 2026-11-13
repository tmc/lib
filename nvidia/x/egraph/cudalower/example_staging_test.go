package cudalower_test

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

func ExamplePlan_CheckStaging() {
	// A row norm feeding a projection, over 4 rows.
	norm := cudalower.RowKernel{
		Name:   "norm",
		D:      256,
		Inputs: []cudalower.RowTensor{{Name: "x", DType: cudalower.F32, Kind: cudalower.RowData}},
		Values: []cudalower.RowValue{
			{Name: "ss", Reduce: "sum", Body: cudalower.MustLambda("(mul $0 $0)"), Args: []string{"x"}},
			{Name: "y", Body: cudalower.MustLambda("(mul $0 (rsqrt (add (div $1 256) 1e-5)))"), Args: []string{"x", "ss"}},
		},
		Outputs: []cudalower.RowTensor{{Name: "out", DType: cudalower.BF16, Kind: cudalower.RowData, Value: "y"}},
	}
	proj := cudalower.SkinnyGEMM{Name: "proj", N: 64, K: 256, MaxM: 4, Weight: cudalower.WeightBF16, Out: cudalower.F32}
	p := &cudalower.Plan{
		Name:   "block",
		Inputs: []cudalower.Tensor{{Name: "x", DType: cudalower.F32, Shape: []int{4, 256}}, {Name: "w", DType: cudalower.BF16, Shape: []int{64, 256}}},
		Temps:  []cudalower.Tensor{{Name: "xn", DType: cudalower.BF16, Shape: []int{4, 256}}},
		Output: cudalower.Tensor{Name: "y", DType: cudalower.F32, Shape: []int{4, 64}},
		Kernels: []cudalower.PlanKernel{
			{Row: &norm, Rows: 4, Args: []string{"x", "xn"}},
			{GEMM: &proj, M: 4, Args: []string{"xn", "w", "y"}},
		},
	}

	// Two segments of one step each, on pools of 1 and 3 SM groups, with
	// the 4 rows streamed through them as 2 microbatches.
	s := cudalower.Staging{
		Segments:     []cudalower.Segment{{Steps: []int{0}, Groups: 1}, {Steps: []int{1}, Groups: 3}},
		Microbatches: 2,
	}
	fmt.Println(p.CheckStaging(s, 4))

	s.Microbatches = 3
	fmt.Println(errors.Is(p.CheckStaging(s, 4), cudalower.ErrStagingSplit))

	s.Microbatches = 2
	s.Segments[0].Steps, s.Segments[1].Steps = []int{1}, []int{0}
	fmt.Println(errors.Is(p.CheckStaging(s, 4), cudalower.ErrStagingDependency))

	all, err := p.Stagings(0, 2, cudalower.StagingSpace{Groups: 4, MaxSegments: 2, Microbatches: []int{1, 2, 4}, Limit: 100})
	fmt.Println(len(all), err)
	// Output:
	// <nil>
	// true
	// true
	// 18 <nil>
}

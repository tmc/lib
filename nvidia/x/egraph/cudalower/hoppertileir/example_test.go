package hoppertileir_test

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower/hoppertileir"
)

func ExampleLower() {
	k := cudalower.RowKernel{
		Name:    "double",
		D:       4,
		Inputs:  []cudalower.RowTensor{{Name: "x", DType: cudalower.F32, Kind: cudalower.RowData}},
		Values:  []cudalower.RowValue{{Name: "y", Body: cudalower.MustLambda("(mul $0 2)"), Args: []string{"x"}}},
		Outputs: []cudalower.RowTensor{{Name: "out", DType: cudalower.F32, Kind: cudalower.RowData, Value: "y"}},
	}
	pk := cudalower.PlanKernel{Row: &k, Rows: 1}
	mod, err := hoppertileir.Lower(pk)
	if err != nil {
		fmt.Println(err)
		return
	}
	out := []float32{float32(math.NaN()), 0, 0, 0}
	bufs := map[string][]float32{"x": {1, 2, 3, 4}, "out": out}
	if err := hoppertileir.Eval(mod, pk, bufs); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(mod.Functions[0].Name, out)
	// Output: double [2 4 6 8]
}

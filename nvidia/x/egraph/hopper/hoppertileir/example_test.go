package hoppertileir_test

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/egraph/hopper"
	"github.com/tmc/lib/nvidia/x/egraph/hopper/hoppertileir"
)

func ExampleLower() {
	k := hopper.RowKernel{
		Name:    "double",
		D:       4,
		Inputs:  []hopper.RowTensor{{Name: "x", DType: hopper.F32, Kind: hopper.RowData}},
		Values:  []hopper.RowValue{{Name: "y", Body: hopper.MustLambda("(mul $0 2)"), Args: []string{"x"}}},
		Outputs: []hopper.RowTensor{{Name: "out", DType: hopper.F32, Kind: hopper.RowData, Value: "y"}},
	}
	pk := hopper.PlanKernel{Row: &k, Rows: 1}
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

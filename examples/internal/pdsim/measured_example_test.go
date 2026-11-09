package pdsim_test

import (
	"fmt"

	"github.com/tmc/lib/examples/internal/pdcost"
	"github.com/tmc/lib/examples/internal/pdsim"
)

func ExampleLoadMeasuredCostModel() {
	_, err := pdsim.LoadMeasuredCostModel("", nil, pdcost.Shape{}, 0)
	fmt.Println(err)
	// Output: pdsim: base model and context length required
}

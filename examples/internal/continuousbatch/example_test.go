package continuousbatch_test

import (
	"fmt"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/pdcost"
)

// affineCost is a stand-in for a fitted *pdcost.Model: 4 ms plus 0.1 ms
// per decode row and 0.02 ms per prompt row.
type affineCost struct{}

func (affineCost) Predict(c pdcost.Composition) (pdcost.Prediction, error) {
	return pdcost.Prediction{StepMS: 4 + 0.1*float64(c.DecodeRows) + 0.02*float64(c.PromptRows)}, nil
}

func ExampleStepPlanner_Plan() {
	p, err := continuousbatch.NewStepPlanner(affineCost{}, 15, []int{128, 256, 512}, 128)
	if err != nil {
		fmt.Println(err)
		return
	}
	plan, err := p.Plan(32, 512, 2000)
	fmt.Printf("%d prompt rows, separate=%v, %.2f ms, %s, %v\n", plan.PromptRows, plan.Separate, plan.PredictedITLMS, plan.Reason, err)
	// Output: 256 prompt rows, separate=false, 12.32 ms, slo, <nil>
}

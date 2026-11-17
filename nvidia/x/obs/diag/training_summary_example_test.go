package diag_test

import (
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleAnalyzeTrainingJSONL() {
	// Constructed application logs and operator/activity bytes; no authentic
	// provider, native run, independent oracle or convergence is qualified.
	input, err := trainingSummaryFixture(nil)
	if err != nil {
		panic(err)
	}
	out, err := diag.AnalyzeTrainingJSONL(context.Background(), input, telemetry.WorkloadLimits{})
	if err != nil {
		panic(err)
	}
	fmt.Println(len(out.Details.Phases), out.Recovery.Updates.Accepted, out.Quality)
	fmt.Println(out.Operators.KernelPopulation.Exact, out.Operators.MemberEdgePopulation.Associated, out.Edges[0].Outcome)
	// Output:
	// 8 2 accepted
	// 1 2 associated
}

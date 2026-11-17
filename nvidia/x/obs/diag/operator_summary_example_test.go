package diag_test

import (
	"bytes"
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleAnalyzeOperatorJSONL() {
	// Constructed raw records and separately retained member inventory.
	// Counts below demonstrate host composition, not native/framework proof.
	activity, supplied, source := operatorSummaryInputs()
	var metadata bytes.Buffer
	if err := telemetry.WriteOperatorContext(&metadata, supplied, telemetry.WorkloadLimits{}); err != nil {
		panic(err)
	}
	summary, err := diag.AnalyzeOperatorJSONL(context.Background(), bytes.NewReader(activity), &metadata, source, telemetry.WorkloadLimits{})
	if err != nil {
		panic(err)
	}
	fmt.Println(summary.KernelPopulation.Total, summary.MemberEdgePopulation.Associated, summary.MemberEdgePopulation.Exact)
	// Output: 1 2 0
}

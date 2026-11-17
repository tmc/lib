package diag_test

import (
	"bytes"
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleAnalyzeOperatorCPUJSON() {
	c, source := cpuSummaryInputs()
	var wire bytes.Buffer
	_ = telemetry.WriteOperatorCPUContext(&wire, c, telemetry.WorkloadLimits{})
	out, err := diag.AnalyzeOperatorCPUJSON(context.Background(), &wire, source, telemetry.WorkloadLimits{})
	fmt.Println(out.ObservedCPUAnnotations, out.NativeAnalysisStatus, out.NativePopulation == nil, err)
	// Output: 1 not_collected true <nil>
}

func ExampleOperatorCPUSummary() {
	c, source := cpuSummaryInputs()
	var wire bytes.Buffer
	_ = telemetry.WriteOperatorCPUContext(&wire, c, telemetry.WorkloadLimits{})
	out, _ := diag.AnalyzeOperatorCPUJSON(context.Background(), &wire, source, telemetry.WorkloadLimits{})
	fmt.Println(out.MembershipStatus, out.Annotations[0].Source.Locator)
	// Output: unavailable user_annotation/0
}

func ExampleOperatorCPUAnnotation() {
	a := diag.OperatorCPUAnnotation{Source: telemetry.OperatorReference{Locator: "user_annotation/0"}}
	fmt.Println(a.Source.Locator)
	// Output: user_annotation/0
}

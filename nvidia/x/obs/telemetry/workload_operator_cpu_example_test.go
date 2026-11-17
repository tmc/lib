package telemetry_test

import (
	"bytes"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleOperatorCPUContext() {
	var c telemetry.OperatorCPUContext
	err := telemetry.WriteOperatorCPUContext(&bytes.Buffer{}, c, telemetry.WorkloadLimits{})
	fmt.Println(err != nil)
	// Output: true
}

func ExampleWriteOperatorCPUContext() {
	c, _ := cpuContextFixture()
	var out bytes.Buffer
	err := telemetry.WriteOperatorCPUContext(&out, c, telemetry.WorkloadLimits{})
	fmt.Println(out.Len() > 0, err)
	// Output: true <nil>
}

func ExampleReadOperatorCPUContext() {
	c, source := cpuContextFixture()
	var out bytes.Buffer
	_ = telemetry.WriteOperatorCPUContext(&out, c, telemetry.WorkloadLimits{})
	_, got, err := telemetry.ReadOperatorCPUContext(&out, source, telemetry.WorkloadLimits{})
	fmt.Println(got.RunID, got.TraceSource.Version, err)
	// Output: run 2.10.0 <nil>
}

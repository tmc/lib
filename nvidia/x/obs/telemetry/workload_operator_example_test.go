package telemetry_test

import (
	"bytes"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleWriteOperatorContext() {
	// Constructed application metadata; no framework or device is invoked.
	c := operatorContextFixture()
	var raw bytes.Buffer
	err := telemetry.WriteOperatorContext(&raw, c, telemetry.WorkloadLimits{})
	fmt.Println(err, raw.Len() > 0)
	// Output: <nil> true
}

func ExampleReadOperatorContext() {
	var raw bytes.Buffer
	if err := telemetry.WriteOperatorContext(&raw, operatorContextFixture(), telemetry.WorkloadLimits{}); err != nil {
		panic(err)
	}
	export, context, err := telemetry.ReadOperatorContext(&raw, operatorSource(), telemetry.WorkloadLimits{})
	fmt.Println(err, context.SourceClass, len(context.Groups), len(export.RawSHA256))
	// Output: <nil> synthetic 0 64
}

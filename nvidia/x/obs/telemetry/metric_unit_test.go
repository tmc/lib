package telemetry_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleLookupMetricUnit() {
	unit, ok := telemetry.LookupMetricUnit(telemetry.MetricPowerUsageMW)
	fmt.Println(unit, ok)
	// Output: milliwatts true
}

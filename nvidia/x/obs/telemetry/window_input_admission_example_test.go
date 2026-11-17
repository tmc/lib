package telemetry_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleAggregateWindowStrict_units() {
	samples := []telemetry.Sample{{Readings: []telemetry.Reading{{
		Name: telemetry.MetricPowerUsageMW, Unit: "W", DeviceUUID: "GPU-example",
		Value: 1, Evidence: telemetry.EvidenceMeasured,
	}}}}
	_, _, err := telemetry.AggregateWindowStrict("measurement", 0, 1, samples, telemetry.WindowOptions{})
	fmt.Println(err != nil)
	// Output: true
}

func ExampleIntegratePowerToEnergy_timeOrder() {
	points := []telemetry.SamplePoint{
		{Timestamp: 0, Value: 1000, Available: true},
		{Timestamp: 1e9, Value: 1000, Available: true},
		{Timestamp: 0, Value: 1000, Available: true},
		{Timestamp: 1e9, Value: 1000, Available: true},
	}
	energy := telemetry.IntegratePowerToEnergy("measurement", "GPU-example", points, 0, 1e9, telemetry.WindowOptions{})
	fmt.Println(energy.Valid, energy.Reason)
	// Output: false non_increasing_sample_time
}

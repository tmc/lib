package telemetry_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleCheckFitness() {
	reading := func(name string, v uint64) telemetry.HealthObservation {
		return telemetry.HealthObservation{SourceID: "nvml", Class: "raw", Reading: telemetry.Reading{
			Name: name, DeviceUUID: "GPU-0", Evidence: telemetry.EvidenceMeasured, IsInt: true, IntValue: v,
		}}
	}
	health := telemetry.HealthSnapshot{
		DeviceStates: map[string]string{"GPU-0": "present"},
		Observations: []telemetry.HealthObservation{
			reading("ecc_uncorrected_errors", 0),
			reading("retired_pages_multiple_single_bit_ecc", 2),
			reading("retired_pages_double_bit_ecc", 0),
			reading("retired_pages_pending", 1),
			reading("repair_pending", 0),
			reading("remap_failure", 0),
		},
	}
	procs := map[string][]telemetry.NVMLProcessFact{"GPU-0": {{PID: 4242}}}
	f := telemetry.CheckFitness([]telemetry.HealthSnapshot{health}, procs, telemetry.FitnessWant{Free: true})
	fmt.Println("fit:", f.Fit())
	for _, why := range f.Unfit {
		fmt.Println("unfit:", why)
	}
	for _, what := range f.Unknown {
		fmt.Println("unknown:", what)
	}
	// Output:
	// fit: false
	// unfit: gpu GPU-0: page retirement pending; reset the GPU
	// unfit: gpu GPU-0: process count 1
	// unknown: gpu GPU-0: fabric_state not observed
}

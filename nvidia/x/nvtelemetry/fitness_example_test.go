package nvtelemetry_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/nvtelemetry"
)

func ExampleCheckFitness() {
	reading := func(name string, v uint64) nvtelemetry.HealthObservation {
		return nvtelemetry.HealthObservation{SourceID: "nvml", Class: "raw", Reading: nvtelemetry.Reading{
			Name: name, DeviceUUID: "GPU-0", Evidence: nvtelemetry.EvidenceMeasured, IsInt: true, IntValue: v,
		}}
	}
	health := nvtelemetry.HealthSnapshot{
		DeviceStates: map[string]string{"GPU-0": "present"},
		Observations: []nvtelemetry.HealthObservation{
			reading("ecc_uncorrected_errors", 0),
			reading("retired_pages_multiple_single_bit_ecc", 2),
			reading("retired_pages_double_bit_ecc", 0),
			reading("retired_pages_pending", 1),
			reading("repair_pending", 0),
			reading("remap_failure", 0),
		},
	}
	procs := map[string][]nvtelemetry.NVMLProcessFact{"GPU-0": {{PID: 4242}}}
	f := nvtelemetry.CheckFitness([]nvtelemetry.HealthSnapshot{health}, procs, nvtelemetry.FitnessWant{Free: true})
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

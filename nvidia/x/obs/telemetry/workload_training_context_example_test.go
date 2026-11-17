package telemetry_test

import (
	"bytes"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleWriteTrainingPhaseContext() {
	// Constructed application context; no optimizer outcome is invented.
	c := phaseContextFixture()
	var raw bytes.Buffer
	err := telemetry.WriteTrainingPhaseContext(&raw, c, telemetry.WorkloadLimits{})
	_, read, err2 := telemetry.ReadTrainingPhaseContext(&raw, telemetry.WorkloadSource{Provider: "application", Version: "training-context-v2", RunID: "run"}, telemetry.WorkloadLimits{})
	fmt.Println(err, err2, read.Phases[0].Phase)
	// Output: <nil> <nil> forward
}

func ExampleReadTrainingPhaseContext() {
	raw := `{"version":2,"run_id":"run","policies":[],"phases":[]}`
	_, c, err := telemetry.ReadTrainingPhaseContext(bytes.NewBufferString(raw), telemetry.WorkloadSource{Provider: "application", Version: "training-context-v2", RunID: "run"}, telemetry.WorkloadLimits{})
	fmt.Println(c.Version, len(c.Phases), err)
	// Output: 2 0 <nil>
}

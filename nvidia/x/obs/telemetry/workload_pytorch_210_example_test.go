package telemetry_test

import (
	"bytes"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"os"
)

func ExampleReadPyTorchAnnotations_cpu210() {
	raw, err := os.ReadFile("testdata/pytorch-2.10.0-cpu-eager.chrome.json")
	if err != nil {
		fmt.Println(err)
		return
	}
	source := telemetry.WorkloadSource{Provider: "pytorch", Version: "2.10.0", RunID: "retained-cpu-run"}
	export, annotations, err := telemetry.ReadPyTorchAnnotations(bytes.NewReader(raw), source, telemetry.WorkloadLimits{})
	if err != nil {
		fmt.Println(err)
		return
	}
	// These are CPU annotation records, not exact CUDA operation identities.
	fmt.Println(len(annotations), len(export.Raw))
	fmt.Println(export.RawSHA256 == "a1cb25063afd88fd84f34d966065d684f68e5cc108728b6ae9d691c65b9ee48a")
	// Output:
	// 2 680713
	// true
}

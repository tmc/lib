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
	fmt.Println(export.RawSHA256 == "fb6a60fc83316a3055d13f46c4f49c962e4e4b11222b52d675eaa0b898cbb2cf")
	// Output:
	// 2 680634
	// true
}

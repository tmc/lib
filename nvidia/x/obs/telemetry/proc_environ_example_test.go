package telemetry_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"strings"
)

func ExampleReadProcEnviron() {
	facts, err := telemetry.ReadProcEnviron(strings.NewReader("SLURM_JOB_ID=999\x00TOKEN=not-retained\x00"))
	fmt.Println(facts.State, facts.SlurmJobID, err)
	// Output: self_reported 999 <nil>
}

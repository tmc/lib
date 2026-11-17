package diag_test

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/obs/bpf"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func ExampleBeginLaunchObservation() {
	artifact, err := kernel.NewArtifact(kernel.KindPTX, []byte(".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry kernel() { ret; }\n"), "kernel", kernel.Schema{}, "sm_80")
	if err != nil {
		panic(err)
	}
	source, err := bpf.NewArtifactSource(artifact, bpf.Geometry{Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{32, 1, 1}})
	if err != nil {
		panic(err)
	}
	evaluator, err := diag.NewEvaluator(4)
	if err != nil {
		panic(err)
	}
	// Supply the existing caller-owned loaded original's view here. This example
	// uses an unready owner and refuses observation without loading or launching.
	owner := new(bpf.LoadedInjection)
	_, err = diag.BeginLaunchObservation(context.Background(), evaluator, source, owner.ObservationReader(), diag.LaunchObservationOptions{
		Source: "example-host-epoch", Sequence: 1,
		Policy: diag.PolicyInfo{Name: "artifact-ptx", Version: "1", Domain: diag.DomainPTXInstrument, Seed: 23},
	})
	fmt.Println(err != nil, len(evaluator.Snapshots()))
	// Output: true 0
}

func ExamplePendingLaunchObservation_Complete() {
	var pending *diag.PendingLaunchObservation
	fmt.Println(pending.Complete(context.Background()) != nil)
	// Output: true
}

package diag_test

import (
	"crypto/sha256"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func ExampleCrashSignature() {
	m, _ := timing.NewThreadEdgeMap(32, 1)
	m.Record(0, 3) // Caller-supplied host model, not device coverage.
	p := diag.CrashIdentity{Kernel: "kernel", Image: sha256.Sum256([]byte("image")), Epoch: "epoch", Trial: "previous", Input: sha256.Sum256([]byte("previous input"))}
	f := p
	f.Trial, f.Input, f.Ordinal = "failure", sha256.Sum256([]byte("failing input")), 1
	r := &diag.Result{Config: diag.Config{Tool: diag.Memcheck}, Outcome: diag.OutcomeSanitizerErrors, Log: diag.ParseLog("========= Invalid __global__ write of size 4 bytes\n========= ERROR SUMMARY: 1 error\n")}
	observation, err := diag.CrashSignature(r, diag.CompletedCrashTrace{Identity: p, Complete: true, MapSize: 32, Bitmap: m.Snapshot()}, f)
	fmt.Println(observation.Preceding.Trial, observation.Failure.Trial, err)
	// Output: previous failure <nil>
}

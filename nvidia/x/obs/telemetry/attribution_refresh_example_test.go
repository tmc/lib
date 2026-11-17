package telemetry_test

import (
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsworkload"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"os"
	"time"
)

func exampleAttributionSource() telemetry.SlurmAttributionSource {
	return telemetry.SlurmAttributionSource{
		Squeue:       "squeue.json",
		Mappings:     "mappings.json",
		Executions:   "executions.json",
		ProcDir:      "proc",
		PIDs:         []uint32{1234},
		BootID:       "boot-1",
		NodeID:       "node-1",
		PIDNamespace: "pid:[4026531836]",
		Snapshot: telemetry.EntitySnapshot{
			SourceRevision: "fixture-squeue-1",
			Authoritative:  true,
			NodeID:         "node-1",
			ClockDomain:    "synthetic_unix_utc",
			ClockEpoch:     "fixture-epoch-1",
			StartNanos:     100,
			EndNanos:       1_000_000_000_000,
		},
	}
}

func ExampleReadSlurmAttributionSnapshot() {
	fsys := os.DirFS("testdata/entity/b690-refresh")
	read, err := telemetry.ReadSlurmAttributionSnapshot(fsys, exampleAttributionSource())
	if err != nil {
		fmt.Println(err)
		return
	}
	s := read.Snapshot
	fmt.Println(len(s.Allocations), len(s.Mappings), len(s.Processes), len(s.Executions), len(read.Withheld))
	// Output: 1 1 1 1 0
}

func ExampleAttributionRefresher() {
	fsys := os.DirFS("testdata/entity/b690-refresh")
	table, _ := telemetry.NewJobAttributionTable(16, int64(time.Hour))
	clock := telemetry.NewFakeClock(0, 200)
	read := func(context.Context) (telemetry.AttributionRead, error) {
		return telemetry.ReadSlurmAttributionSnapshot(fsys, exampleAttributionSource())
	}
	r, err := telemetry.NewAttributionRefresher(table, read, clock, telemetry.RefreshConfig{
		Interval: time.Second, Timeout: time.Second, MaxAge: 5 * time.Second,
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	defer r.Close()
	if err := r.Step(context.Background()); err != nil {
		fmt.Println(err)
		return
	}
	proc := telemetry.EntityProcess{
		Process:           obsworkload.ProcessGenID{PID: 1234, Generation: 1000},
		BootID:            "boot-1",
		NodeID:            "node-1",
		PIDNamespace:      "pid:[4026531836]",
		ExecGeneration:    1,
		HasExecGeneration: true,
	}
	const gpu = "GPU-11111111-2222-3333-4444-555555555555"
	res := r.Resolve(proc, gpu, 200)
	fmt.Println(res.Assignment.State, res.Assignment.Owner.JobID)

	clock.Advance(6 * time.Second)
	res = r.Resolve(proc, gpu, 200)
	fmt.Println(res.Assignment.State, res.Reason, r.Ready())
	// Output:
	// assigned 42
	// unknown source_stale false
}

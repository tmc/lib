package telemetry_test

import (
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsworkload"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleFakeSampler() {
	sampler := telemetry.NewFakeSampler(telemetry.DeviceMetadata{
		UUID:  "GPU-EXAMPLE-1",
		Index: 0,
		Model: "NVIDIA L4",
	})

	sampler.Enqueue([]telemetry.Reading{
		{
			Name:       telemetry.MetricGPUUtilization,
			Unit:       telemetry.UnitPercent,
			Backend:    "fake",
			DeviceUUID: "GPU-EXAMPLE-1",
			Evidence:   telemetry.EvidenceMeasured,
			Value:      78.5,
		},
	})

	readings, err := sampler.Sample(context.Background())
	if err != nil {
		fmt.Printf("error: %v\n", err)
		return
	}

	for _, r := range readings {
		fmt.Printf("%s: %.1f %s (%s)\n", r.Name, r.Value, r.Unit, r.Evidence)
	}

	// Output:
	// gpu_utilization_pct: 78.5 percent (measured)
}

func ExampleParseSlurmCgroupPath() {
	id, err := telemetry.ParseSlurmCgroupPath("/sys/fs/cgroup/system.slice/slurmstepd.scope/job_12345/step_0/task_1")
	if err != nil {
		panic(err)
	}
	fmt.Printf("job=%s step=%s task=%s\n", id.JobID, id.StepID, id.TaskID)
	// Output:
	// job=12345 step=0 task=1
}

func ExampleJobAttributionTable() {
	table, err := telemetry.NewJobAttributionTable(10, 1000)
	if err != nil {
		panic(err)
	}

	snap := telemetry.JobAttributionSnapshot{
		Allocations: []telemetry.SlurmAllocation{
			{
				JobID:     "42",
				TRESAlloc: "gres/gpu=1",
				State:     []string{"RUNNING"},
				Snapshot:  telemetry.EntitySnapshot{SourceRevision: "v1", ClockDomain: "monotonic", ClockEpoch: "boot-1", StartNanos: 10, EndNanos: 500},
			},
		},
		Mappings: []telemetry.SlurmGPUMapping{
			{
				JobID:         "42",
				Device:        telemetry.DeviceMetadata{UUID: "GPU-1"},
				Sharing:       "exclusive",
				Authoritative: true,
				ClockDomain:   "monotonic",
				ClockEpoch:    "boot-1",
				StartNanos:    10,
				EndNanos:      500,
			},
		},
		Processes: []telemetry.ProcEntityFacts{
			{
				Process: telemetry.EntityProcess{
					Process:      obsworkload.ProcessGenID{PID: 100, Generation: 20},
					BootID:       "boot-1",
					NodeID:       "node-1",
					PIDNamespace: "pid:[1]",
				},
				Cgroups: []string{"0::/system.slice/slurmstepd.scope/job_42/step_0/task_0"},
			},
		},
		Executions: []telemetry.EntityAssignment{
			{
				Process: telemetry.EntityProcess{
					Process:           obsworkload.ProcessGenID{PID: 100, Generation: 20},
					BootID:            "boot-1",
					NodeID:            "node-1",
					PIDNamespace:      "pid:[1]",
					ExecGeneration:    1,
					HasExecGeneration: true,
				},
				Device:         telemetry.DeviceMetadata{UUID: "GPU-1"},
				Owner:          telemetry.EntityOwner{JobID: "42"},
				Source:         "process_proof",
				SourceRevision: "v1",
				Authoritative:  true,
				State:          "assigned",
				ClockDomain:    "monotonic",
				ClockEpoch:     "boot-1",
				StartNanos:     10,
				EndNanos:       500,
				Sharing:        "exclusive",
			},
		},
	}

	results, err := table.Refresh(snap, 50)
	if err != nil {
		panic(err)
	}

	fmt.Printf("%d state=%s job=%s device=%s\n",
		len(results),
		results[0].Assignment.State,
		results[0].Assignment.Owner.JobID,
		results[0].Assignment.Device.UUID,
	)
	// Output:
	// 1 state=assigned job=42 device=GPU-1
}

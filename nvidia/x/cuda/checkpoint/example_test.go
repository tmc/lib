package checkpoint_test

import (
	"context"
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/checkpoint"
)

type exampleDriver struct {
	state checkpoint.State
}

func (d *exampleDriver) Lock(context.Context, int, time.Duration) error {
	d.state = checkpoint.StateLocked
	return nil
}

func (d *exampleDriver) Checkpoint(context.Context, int) error {
	d.state = checkpoint.StateCheckpointed
	return nil
}

func (d *exampleDriver) Restore(context.Context, int, []checkpoint.DeviceMap) error {
	d.state = checkpoint.StateLocked
	return nil
}

func (d *exampleDriver) Unlock(context.Context, int) error {
	d.state = checkpoint.StateRunning
	return nil
}

func (d *exampleDriver) State(context.Context, int) (checkpoint.State, error) {
	return d.state, nil
}

func (d *exampleDriver) RestoreThreadID(context.Context, int) (int, error) {
	return 4242, nil
}

func Example() {
	drv := &exampleDriver{state: checkpoint.StateRunning}
	coord, err := checkpoint.NewCoordinator(drv)
	if err != nil {
		panic(err)
	}
	cp, err := coord.Checkpoint(context.Background(), 1234, func(ctx context.Context, pid, restoreTID int) error {
		fmt.Printf("dump pid=%d restoreTID=%d\n", pid, restoreTID)
		return nil
	}, checkpoint.CheckpointOptions{LockTimeout: 5 * time.Second})
	if err != nil {
		panic(err)
	}
	fmt.Printf("after checkpoint: %s\n", cp.FinalState)

	rs, err := coord.Restore(context.Background(), 1234, nil, checkpoint.RestoreOptions{})
	if err != nil {
		panic(err)
	}
	fmt.Printf("after restore: %s\n", rs.FinalState)
	// Output:
	// dump pid=1234 restoreTID=4242
	// after checkpoint: checkpointed
	// after restore: running
}

func ExampleParseUUID() {
	u, err := checkpoint.ParseUUID("12345678-90AB-CDEF-1234-567890ABCDEF")
	if err != nil {
		panic(err)
	}
	fmt.Println(u)
	// Output:
	// GPU-12345678-90ab-cdef-1234-567890abcdef
}

func ExampleParseDeviceMaps() {
	maps, err := checkpoint.ParseDeviceMaps(
		"GPU-11111111-1111-1111-1111-111111111111=GPU-22222222-2222-2222-2222-222222222222",
	)
	if err != nil {
		panic(err)
	}
	fmt.Println(checkpoint.FormatDeviceMaps(maps))
	// Output:
	// GPU-11111111-1111-1111-1111-111111111111=GPU-22222222-2222-2222-2222-222222222222
}

func ExampleCheckCompatibility() {
	srcGPU, _ := checkpoint.ParseUUID("GPU-11111111-1111-1111-1111-111111111111")
	dstGPU, _ := checkpoint.ParseUUID("GPU-22222222-2222-2222-2222-222222222222")

	src := checkpoint.Manifest{
		Version:    checkpoint.ManifestVersion,
		CreatedAt:  time.Date(2026, 11, 23, 20, 0, 0, 0, time.UTC),
		PID:        100,
		RestoreTID: 101,
		Source: checkpoint.HostInfo{
			Arch:          "arm64",
			KernelRelease: "6.11.0",
			DriverVersion: checkpoint.DriverVersion{Major: 570, Minor: 124},
			CUDAVersion:   12080,
			GPUs: []checkpoint.GPUInfo{
				{UUID: srcGPU, Name: "NVIDIA GB10", ComputeCapability: "12.1", MemoryBytes: 128 << 30},
			},
		},
	}
	dst := src.Source
	dst.GPUs = []checkpoint.GPUInfo{
		{UUID: dstGPU, Name: "NVIDIA GB10", ComputeCapability: "12.1", MemoryBytes: 128 << 30},
	}

	res, err := checkpoint.CheckCompatibility(src, dst)
	if err != nil {
		panic(err)
	}
	fmt.Printf("compatible=%v remap=%s\n", res.Compatible, checkpoint.FormatDeviceMaps(res.DeviceMaps))
	// Output:
	// compatible=true remap=GPU-11111111-1111-1111-1111-111111111111=GPU-22222222-2222-2222-2222-222222222222
}

func ExampleCoordinator_Checkpoint() {
	drv := &exampleDriver{state: checkpoint.StateRunning}
	coord, err := checkpoint.NewCoordinator(drv)
	if err != nil {
		panic(err)
	}
	res, err := coord.Checkpoint(context.Background(), 5678, func(ctx context.Context, pid, restoreTID int) error {
		return nil
	}, checkpoint.CheckpointOptions{})
	if err != nil {
		panic(err)
	}
	fmt.Printf("pid=%d restoreTID=%d state=%s\n", res.PID, res.RestoreTID, res.FinalState)
	// Output:
	// pid=5678 restoreTID=4242 state=checkpointed
}

type exampleQuiescer struct{}

func (exampleQuiescer) Quiesce(_ context.Context, pid int) error {
	fmt.Printf("quiesce pid=%d\n", pid)
	return nil
}

func (exampleQuiescer) Resume(_ context.Context, pid int) error {
	fmt.Printf("resume pid=%d\n", pid)
	return nil
}

func ExampleQuiescer() {
	drv := &exampleDriver{state: checkpoint.StateRunning}
	coord, err := checkpoint.NewCoordinator(drv)
	if err != nil {
		panic(err)
	}
	var q exampleQuiescer
	if _, err := coord.Checkpoint(context.Background(), 9001, func(ctx context.Context, pid, restoreTID int) error {
		fmt.Printf("dump pid=%d\n", pid)
		return nil
	}, checkpoint.CheckpointOptions{
		Quiescer:       q,
		QuiesceTimeout: 5 * time.Second,
	}); err != nil {
		panic(err)
	}
	if _, err := coord.Restore(context.Background(), 9001, nil, checkpoint.RestoreOptions{
		Quiescer:      q,
		ResumeTimeout: 5 * time.Second,
	}); err != nil {
		panic(err)
	}
	// Output:
	// quiesce pid=9001
	// dump pid=9001
	// resume pid=9001
}

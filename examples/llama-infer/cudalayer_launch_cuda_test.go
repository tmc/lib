//go:build !darwin && !tpu

package main

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudalayer"
)

// errLaunchStopped stops a recorded launch before it reaches the driver.
var errLaunchStopped = errors.New("launch stopped by test")

// recordLaunches returns a launcher factory for cudalayerRuntime whose
// launches stop before the driver, and the configuration of each one.
// It needs no device.
func recordLaunches(t *testing.T) (func(*cuda.Kernel) *cudalaunch.Launcher, *[]cudalaunch.Description) {
	var got []cudalaunch.Description
	return func(*cuda.Kernel) *cudalaunch.Launcher {
		l := cudalaunch.Kernel(driver.Function(1))
		return l.WithCheck(func([]any) error {
			d, err := l.Describe()
			if err != nil {
				t.Fatal(err)
			}
			got = append(got, d)
			return errLaunchStopped
		})
	}, &got
}

// TestCudalayerLaunchSharedMemory checks that the cudalayer runtime launches
// each decoder kernel with cudalayerThreads threads and the dynamic shared
// memory cudalayer.ProjectionNormConfig.KernelSharedMemoryBytes gives for it.
// RMSNormQKV and ProjectionResidualRMSNorm index one float of it per thread.
func TestCudalayerLaunchSharedMemory(t *testing.T) {
	cfg := &ModelConfig{
		HiddenSize:        2048,
		IntermediateSize:  8192,
		NumAttentionHeads: 32,
		NumKeyValueHeads:  8,
		RmsNormEps:        1e-5,
	}
	norm := cudalayer.ProjectionNormConfig{Dim: cfg.HiddenSize, Threads: cudalayerThreads, Epsilon: cfg.RmsNormEps}
	want := func(entry string) uint32 {
		n, err := norm.KernelSharedMemoryBytes(entry)
		if err != nil {
			t.Fatal(err)
		}
		return uint32(n)
	}
	if want("RMSNormQKV") != 4*cudalayerThreads || want("ProjectionResidualRMSNorm") != 4*cudalayerThreads {
		t.Fatalf("reducing kernels need %d and %d bytes, want %d", want("RMSNormQKV"), want("ProjectionResidualRMSNorm"), 4*cudalayerThreads)
	}
	check := func(what string, got []cudalaunch.Description, entry string) {
		t.Helper()
		if len(got) != 1 {
			t.Fatalf("%s: %d launches recorded, want 1", what, len(got))
		}
		if got[0].SharedMem != want(entry) || got[0].Block != driver.Dims(cudalayerThreads, 1, 1) {
			t.Errorf("%s: launches %s with block %v and %d bytes dynamic smem, want %d threads and %d bytes",
				what, entry, got[0].Block, got[0].SharedMem, cudalayerThreads, want(entry))
		}
	}

	r := &cudalayerRuntime{capacity: 4}
	sp := new(GPUBatchScratchpad)
	w := new(GPULayerWeights)

	// qkv's only launch, and ffn's first, are the two reducing kernels.
	launcher, got := recordLaunches(t)
	if err := r.qkv(launcher, sp, w, cfg, 2); !errors.Is(err, errLaunchStopped) {
		t.Fatalf("qkv: %v, want the recorded launch", err)
	}
	check("qkv", *got, "RMSNormQKV")
	launcher, got = recordLaunches(t)
	if err := r.ffn(launcher, sp, w, cfg, 2); !errors.Is(err, errLaunchStopped) {
		t.Fatalf("ffn: %v, want the recorded launch", err)
	}
	check("ffn", *got, "ProjectionResidualRMSNorm")

	for _, entry := range []string{"RMSNormQKV", "ProjectionResidualRMSNorm", "GateUpSiLU", "DownResidual"} {
		launcher, got := recordLaunches(t)
		if err := r.launch(launcher, nil, entry, cfg, 2); !errors.Is(err, errLaunchStopped) {
			t.Fatalf("launch %s: %v, want the recorded launch", entry, err)
		}
		check("launch", *got, entry)
	}
}

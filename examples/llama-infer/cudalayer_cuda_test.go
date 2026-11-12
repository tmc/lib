//go:build !darwin && !tpu

package main

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
)

// RMSNormQKV and ProjectionResidualRMSNorm reduce through extern
// __shared__ float reduce[blockDim.x], so each launch must request four
// bytes per thread of its block. The launches are stopped before the driver
// sees them, so no device is needed.
func TestCudalayerLaunchSharedMem(t *testing.T) {
	cfg := &ModelConfig{HiddenSize: 2048, IntermediateSize: 8192, NumAttentionHeads: 32, NumKeyValueHeads: 8, RmsNormEps: 1e-5}
	stop := errors.New("stop before launch")
	tests := []struct {
		name string
		run  func(*cudalayerRuntime, func(*cuda.Kernel) *cudalaunch.Launcher) error
	}{
		{"RMSNormQKV", func(r *cudalayerRuntime, l func(*cuda.Kernel) *cudalaunch.Launcher) error {
			return r.qkv(l, &GPUBatchScratchpad{}, &GPULayerWeights{}, cfg, 1)
		}},
		{"ProjectionResidualRMSNorm", func(r *cudalayerRuntime, l func(*cuda.Kernel) *cudalaunch.Launcher) error {
			return r.ffn(l, &GPUBatchScratchpad{}, &GPULayerWeights{}, cfg, 1)
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var got *cudalaunch.Launcher
			launcher := func(*cuda.Kernel) *cudalaunch.Launcher {
				got = cudalaunch.Kernel(driver.Function(1)).WithCheck(func([]any) error { return stop })
				return got
			}
			if err := tt.run(&cudalayerRuntime{capacity: 1}, launcher); !errors.Is(err, stop) {
				t.Fatalf("launch: err = %v, want the stop before launch", err)
			}
			d, err := got.Describe()
			if err != nil {
				t.Fatal(err)
			}
			if want := 4 * d.Block.X * d.Block.Y * d.Block.Z; d.SharedMem != want {
				t.Errorf("launch requests %d bytes dynamic shared memory for a %d-thread block, want %d", d.SharedMem, d.Block.X*d.Block.Y*d.Block.Z, want)
			}
		})
	}
}

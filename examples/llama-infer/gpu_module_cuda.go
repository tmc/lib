//go:build !darwin && !tpu

package main

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

// loadCUDAProgram selects the native artifact when available, otherwise PTX.
// A load failure is reported with its JIT diagnostics, without a format retry.
func loadCUDAProgram(dev *cuda.Device, program *nvrtc.CompiledModule) (*cuda.Module, error) {
	kind := nvrtc.OutputPTX
	if len(program.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	if err := admitModule(&kernel.Default, program.CUBIN()); err != nil {
		return nil, err
	}
	mod, log, err := program.LoadOwnedOutput(dev, kind)
	if err != nil {
		return nil, fmt.Errorf("load CUDA output %d (JIT info %q, error %q): %w", kind, log.Info, log.Error, err)
	}
	return mod, nil
}

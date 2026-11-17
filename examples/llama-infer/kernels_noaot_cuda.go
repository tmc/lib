//go:build !llamaaot && !darwin && !tpu

package main

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// loadServeKernels compiles serve.cu for dev, with or without IKET
// instrumentation, and loads it. A build with the llamaaot tag loads a
// precompiled image instead, when it has one for dev.
func loadServeKernels(dev *cuda.Device, disableIKET bool, noSub ...bool) (*cuda.Module, error) {
	compiled, err := compileServeKernels(dev, disableIKET, noSub...)
	if err != nil {
		return nil, fmt.Errorf("compile kernels: %w", err)
	}
	return loadCUDAProgram(dev, compiled)
}

// loadForwardKernels compiles forward.cu for dev and loads it, returning
// the compiler output.
func loadForwardKernels(dev *cuda.Device) (*cuda.Module, *nvrtc.CompiledModule, error) {
	mod, err := nvrtc.Compile(ForwardKernelsCUDA, forwardKernelOptions(nvrtc.WithDeviceArch(dev))...)
	if err != nil {
		return nil, nil, fmt.Errorf("compile forward kernels: %w", err)
	}
	loaded, err := loadCUDAProgram(dev, mod)
	if err != nil {
		return nil, nil, fmt.Errorf("load module: %w", err)
	}
	return loaded, mod, nil
}

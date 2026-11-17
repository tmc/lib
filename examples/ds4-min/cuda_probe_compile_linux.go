//go:build linux

package main

import (
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

type cudaProbeCompileOperations struct {
	physical func(*cuda.Device) nvrtc.Option
	output   func(nvrtc.OutputKind) nvrtc.Option
	compile  func(string, ...nvrtc.Option) (*nvrtc.CompiledModule, error)
	load     func(*nvrtc.CompiledModule, *cuda.Device, nvrtc.OutputKind) (driver.Module, error)
}

func cudaProbeCompiler() cudaProbeCompileOperations {
	return cudaProbeCompileOperations{
		physical: nvrtc.WithDeviceArch,
		output:   nvrtc.WithOutput,
		compile:  nvrtc.Compile,
		load:     (*nvrtc.CompiledModule).LoadOutput,
	}
}

func compileCUDAProbe(device *cuda.Device, name string, ops cudaProbeCompileOperations) (*nvrtc.CompiledModule, error) {
	return ops.compile(cudaProbeSource, nvrtc.WithName(name), ops.physical(device), ops.output(nvrtc.OutputCUBIN))
}

func loadCUDAProbe(compiled *nvrtc.CompiledModule, device *cuda.Device, ops cudaProbeCompileOperations) (driver.Module, error) {
	return ops.load(compiled, device, nvrtc.OutputCUBIN)
}

//go:build !darwin && !tpu

package main

import (
	"fmt"
	"reflect"
	"slices"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// loadServePDLKernels compiles serve.cu for dev with programmatic dependent
// launch and loads it. The precompiled images do not carry the define, so
// it always compiles.
func loadServePDLKernels(dev *cuda.Device) (*cuda.Module, error) {
	if serveSourceErr != nil {
		return nil, serveSourceErr
	}
	compiled, err := nvrtc.Compile(serveCompileSource(), servePDLKernelOptions(nvrtc.WithDeviceArch(dev))...)
	if err != nil {
		return nil, fmt.Errorf("compile kernels with pdl: %w", err)
	}
	return loadCUDAProgram(dev, compiled)
}

// servePDLSet returns the bound kernels of k that servePDLKernels names.
func servePDLSet(k *serveKernels) map[*cuda.Kernel]bool {
	set := map[*cuda.Kernel]bool{}
	for fn, name := range serveKernelNames(k) {
		if slices.Contains(servePDLKernels, name) {
			set[fn] = true
		}
	}
	return set
}

// serveKernelNames returns the serve.cu entry point name of each bound
// kernel of k.
func serveKernelNames(k *serveKernels) map[*cuda.Kernel]string {
	names := map[*cuda.Kernel]string{}
	v := reflect.ValueOf(k).Elem()
	for i := range v.NumField() {
		if fn, ok := v.Field(i).Interface().(*cuda.Kernel); ok && fn != nil {
			names[fn] = v.Type().Field(i).Tag.Get("cuda")
		}
	}
	return names
}

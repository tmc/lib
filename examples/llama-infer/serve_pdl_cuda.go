//go:build !darwin && !tpu

package main

import (
	"fmt"
	"reflect"
	"slices"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// loadServePDLKernels compiles serve.cu for dev with programmatic dependent
// launch and loads it. The precompiled images do not carry the define, so
// it always compiles.
func loadServePDLKernels(dev *cuda.Device) (*cuda.Module, error) {
	compiled, err := nvrtcx.Compile(serveCompileSource(), servePDLKernelOptions(nvrtcx.WithDeviceArch(dev))...)
	if err != nil {
		return nil, fmt.Errorf("compile kernels with pdl: %w", err)
	}
	return loadCUDAProgram(dev, compiled)
}

// servePDLSet returns the bound kernels of k that servePDLKernels names.
func servePDLSet(k *serveKernels) map[*cuda.Kernel]bool {
	set := map[*cuda.Kernel]bool{}
	v := reflect.ValueOf(k).Elem()
	for i := range v.NumField() {
		name := v.Type().Field(i).Tag.Get("cuda")
		fn, ok := v.Field(i).Interface().(*cuda.Kernel)
		if ok && fn != nil && slices.Contains(servePDLKernels, name) {
			set[fn] = true
		}
	}
	return set
}
